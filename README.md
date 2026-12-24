# Cassiodorus

Cassiodorus is a program intended to vertically integrate and automate all steps of the process of turning
a raw scanned book into an OCRed and typeset document that can be stored and consumed more efficiently while 
not losing any of the visual integrity of a well-designed typeset.

Status: first working pipeline. All ten stages run with real tools (Poppler, DjVuLibre, OpenCV, Tesseract, fête,
potrace, fontTools), and the text is scored against gold transcriptions with `cassiodorus bench`. On the dev books the
adjusted character error rate is 0.65%, on 18 newer and harder books kept to confirm changes 4.6% (December 2026).
Stage 6 corrects misread letters by glyph shape by default (`--set glyphs=0` turns
it off), rebuilds the book's typefaces and holds doubtful words, set in those fonts, against the scan
(`--set font_loop.fonts=0` turns both off, for quicker runs with the text in FreeSerif). Stage 4 takes printed
decoration (frames, ornaments, drop caps) out of the text into an image layer and puts each drop cap's
letter back into its word (`--set decoration=0` turns it off); drop caps that a book uses again and again
become text in fonts of their own (`--set font_loop.initials=0` leaves them as images). Tables are read entry by entry
and set as LaTeX tables of their printed size (`--set special_blocks.tables=0` turns it off). Print that no word and no
image holds is read again or kept as an image (`--set complete_read.leftovers=0` turns it off), and the last stage checks
that all of the scan's ink is in the finished book. What is still missing is in
[docs/status.md](docs/status.md).

Documentation: [docs/fidelity.md](docs/fidelity.md) says what the finished book may change and what it must keep;
[docs/pipeline.md](docs/pipeline.md) how a book moves through the pipeline, with a page for each
stage; [docs/running.md](docs/running.md) covers the work folder, the cache and settings;
[docs/measuring.md](docs/measuring.md) the benchmark; [docs/fonts.md](docs/fonts.md) the rules that rebuilt fonts must
follow; [docs/status.md](docs/status.md) where things stand and what is next; [docs/research.md](docs/research.md) what
experiments and other projects taught us; and [docs/dependencies.md](docs/dependencies.md) lists every package, program,
model and data source with its version and license.

Before layout, a book probe reads three pages with Tesseract's Latin and Fraktur models. The typeface
is Fraktur when the Fraktur model's mean word confidence leads by more than 0.05 (function words
cannot tell: each model reads the other typeface well enough); the languages come from function
words (`shared/text/language_identification.py`). When neither read finds a language, the Greek, Cyrillic and Hebrew models are
tried; one wins only with a higher function-word rate and a higher mean word confidence than the
Latin read (a garbled read of a Latin page can hit short Greek words). That choice picks the
recognition model for the whole book (e.g.
`deu+Latin_ce`, `Fraktur_ce4+frk`, `Latin_vi`). Our fine-tuned models are used when present in
`models/tessdata_mixed` (`toolkit.FINE_TUNED_MODELS_BY_SETTING`).

Then [fête](https://zenodo.org/records/24602222), a transformer that sees the whole page, reads every line again, and its
text is taken where it reads the same line (`--set second_reader=none` turns it off; [docs/stages/complete_read.md](docs/stages/complete_read.md)).

Instead of it (`--set second_reader=kraken`) Kraken re-reads every Latin-script line Tesseract found,
and where the two readings differ, the one with more dictionary words is kept (`shared/text/lexicon.py`: word
lists extracted from Tesseract's language models). `--set kraken_latn=<file>` (or `kraken_latf`)
picks another model under `models/kraken/`. It skips Polish and Romanian books, where it made
results worse. Measured on dev (Dec 2026): Antiqua strata 1.330% -> 1.301%, Fraktur 2.503% -> 2.491%, a
small gain for a GPU and about twice the run time, so it stays off by default. Our fine-tuned Kraken
models (`catmus-ce1.mlmodel`, `frk-ce1.mlmodel`) did worse as second readers than the stock ones
(1.397%, 2.593%), probably because they learned the same errors as Tesseract.

```
uv run cassiodorus run SOURCE --work WORKDIR [--profile local] [--from N] [--to N] [--workers N] [-v|-vv]
    # SOURCE: a PDF, a DjVu file, or a folder of page images; each needs a WORKDIR of its own
    #   where the library offers page photographs too (archive.org: "Single Page Processed JP2 ZIP"), take those: some
    #   PDFs swap letters that look alike, and the run warns of them (docs/stages/ingest.md)
    # --workers: pages read at once (default: usable CPUs less two); -v: progress; -vv: every tool call
    # exit code 1: a stage could not run; 3: the book is made, but ink of the scan is missing from it (see
    #   "ink" in out/report/report.json)
    # --keep outputs: delete page images, stage results and caches once the book is done (it can then be neither
    #   resumed nor typeset with `cassiodorus typeset`)
uv run cassiodorus batch FOLDER --out DIR [--workers N] [--timeout SECONDS] [--limit N] [--retry] [--keep all|outputs]
    # every PDF, DjVu file and folder of page images under FOLDER, each in its own process, with --keep outputs unless
    #   told otherwise; one line per book in DIR/results.jsonl. The same command resumes; --retry runs failed books again
uv run cassiodorus typeset WORKDIR [--workers N]
    # makes WORKDIR/out/latex/book.pdf with LuaLaTeX and holds its pages against the scan: what is missing, added or
    #   out of its place is listed in out/report/finished-pages.json; exit code 3 when print is missing
uv run cassiodorus review WORKDIR --book NAME --public-domain [--pages 20] [--max-dollars 1] [--publish OWNER/REPO]
    # has Google's Gemini compare the pages that measure worst with their scans, and drafts an issue for each kind of
    #   fault (docs/measuring.md); needs GEMINI_API_KEY; --rank-only sends nothing
uv run cassiodorus bench --name RUN [--split dev] [--strata de-fraktur,en] [--books N] [--pages 12] [--set KEY=VALUE]
    # scores the pipeline on gold pages of downloaded corpus books; results in runs/bench/RUN/
    # --same-as RUN: exactly RUN's books, every stage run anew: for the figures of a finished change
    # --from N: only stages N and later, on copies of the --same-as run's work folders (quick experiments)
    # --typeset: also compile the LaTeX and look for each word of the scan near its place: how well its letters
    #   fit measures the rebuilt fonts, how far it stands from its print the setting
    # --set options: preprocess.dpi=N (the scans' true resolution, where what they claim is wrong),
    #   target_letter=PX (upscale small print), tessdata=DIR (other Tesseract models),
    #   tesseract_models=script|lang|lang+script, engine=kraken, glyphs=0 (no glyph corrector),
    #   font_loop.fonts=0 (neither rebuilt typefaces nor the check of doubtful words in them),
    #   font_loop.check=0 (without the word check)
uv run cassiodorus lines --out corpus/lines/NAME [--pages 40]
    # training lines (crop + gold text) from train-split DTA and Wikisource books, aligned to the OCR lines
uv run cassiodorus train-tess --lines corpus/lines/NAME --base models/tessdata_best/Fraktur.traineddata --name NEW
    # fine-tunes a Tesseract float model on those lines; writes models/tessdata_mixed/NEW.traineddata
uv run cassiodorus confusions RUN    # which letters are read for others, from a bench run of train books:
    # rewrites the word check's table, stages/font_loop/letter_confusions.py
uv run cassiodorus stages            # the ten stages
uv run cassiodorus profiles          # the run profiles (local)
PYTHONPATH=src:tests .venv/bin/python -m unittest discover -s tests
```

System programs used (installed with apt): `tesseract-ocr` with the `script-latn` and `script-frak`
models, `poppler-utils`, `djvulibre-bin`, `potrace`, and LuaLaTeX from TeX Live to compile the finished book.
Python packages are in `pyproject.toml` (`uv sync`).

## Models

Our fine-tuned Tesseract models are published as GitHub release files
([releases](https://github.com/mkbertrand/cassiodorus/releases), tag `models-v1`, Apache-2.0 like the
tessdata_best models they are trained from). After cloning, set up `models/` with

```
uv run cassiodorus fetch-models
```

(On macOS, set up Tesseract's model folder first: [docs/macos.md](docs/macos.md).) It downloads them and the tessdata_best models they sit beside (`Latin`, `Fraktur`, `deu`, `eng`, tag
4.1.0), checks every checksum against `src/cassiodorus/offline/release/manifest.json`, and links the
system's Tesseract language models (apt: `tesseract-ocr` and its language packs) into
`models/tessdata_mixed/`. The pipeline uses our models whenever they are there (`toolkit.FINE_TUNED_MODELS_BY_SETTING`),
and stock Tesseract otherwise. `cassiodorus pack-models --tag TAG` builds the files of a new release
and rewrites the manifest.

`models/` itself is git-ignored: `tessdata_best/` holds Tesseract's float models (needed for
fine-tuning), `tessdata_mixed/` the system tessdata with those and our models on top, and `kraken/`
Kraken recognition models from Zenodo (CATMuS-Print Large, CC-BY 4.0; Austrian Newspapers Fraktur,
CC-BY-SA 4.0), needed only for the optional Kraken reader, and fête (Apache-2.0), which `fetch-models` downloads.

Kraken runs from its own environment, `.venv-kraken` (Python 3.12, PyTorch for ROCm 6.4, git-ignored):
`uv venv --python 3.12 .venv-kraken`, then install `torch==2.9.1+rocm6.4 torchvision==0.24.1+rocm6.4`
from `https://download.pytorch.org/whl/rocm6.4` (or `torch` and `torchvision` for your card, or for the processor
alone) and `kraken==7.3`. For fête, the default second reader, also install `timm==1.0.32 python-bidi==0.6.12` and
`git+https://github.com/mittagessen/party@968deb7c75dcc99576f106ef9f6e7e7f3b505a19`, all three with `--no-deps`. Without
this environment the pipeline runs on Tesseract alone and says so in its report.

## License

GPL-3.0-or-later; see [LICENSE](LICENSE). Models and corpus data keep their own licenses, listed in
[docs/dependencies.md](docs/dependencies.md).

## Corpus

`corpus/milestone1.csv` lists the 421 approved milestone-1 books (split per book into train, dev and
test). `python3 -I corpus/download.py` fetches scans and gold transcriptions into `corpus/data/`
(git-ignored): Wikisource scans with every page's wikitext, plus rendered gold for a sample of 12 pages
per dev/test book (an index made of separate page images is saved as `images/NNNN.<ext>`); DTA page images with the TEI transcription from DTA's public bulk download.

`corpus/samples-latin.csv` lists 16 more Latin-script books with harder layouts; pass `--list samples-latin.csv`
to `download.py` and to `cassiodorus bench`.

`corpus/variety.csv` lists 30 more books that keep us from fitting the pipeline to the milestone-1 books: other printing
places (Milwaukee, Kuching, Madras, Auckland, Buenos Aires), other layouts (cookbooks, gazetteers, statistical tables)
and languages the corpus lacked (Norwegian, Finnish, Estonian, Czech, Croatian, Welsh, Breton, Basque, Esperanto).
18 are `dev`. The other 12 are `test`, a fresh check: score them only at checkpoints, and never look at their errors to
decide a change. Pass `--list variety.csv` to `corpus/download.py` and `cassiodorus bench`.

`corpus/scans.csv` names a better scan for a book whose own page images are damaged: where it is (the Internet Archive),
which leaf each page is, and why. The transcription stays the same. So far it holds one book, Pataky's lexicon, whose
images at the DTA have letters swapped by compression. The book then has a name of its own in the benchmark, so runs on
different scans are never compared. `corpus/stress.csv` keeps the damaged scan as a test of bad material, outside dev:
`cassiodorus bench --split dev --list stress.csv --pages 40`.

`corpus/excluded.csv` lists books whose gold cannot measure the pipeline (scan and transcription
numbered differently; newspapers transcribed only in part), with the reason; the benchmark skips them.
It also reports, instead of scoring, any page that matches another gold page better than its own or
whose gold covers only part of the page, by its own account (a table left out) or judging by what was read.

`corpus/typefaces.csv` says which typeface a book is set in, as far as we could tell (so far 11 books, a pilot):
`level` is `exact face`, `family` (a design many foundries sold) or `class only`, with the evidence, the nearest
free font to compare ours with, and what would settle the question. The Missale of 1852 in it is a test book
outside the corpus.

## Training

Recognizers are fine-tuned on the train split only. `cassiodorus lines` runs the pipeline on train
pages, aligns its OCR lines to the gold page text and keeps line crops whose gold segment is cut at
gold line breaks (or, for gold in paragraphs, between words with matching ends) and agrees with the
OCR (`offline/training/training_lines.py`). `cassiodorus train-tess` fine-tunes a Tesseract float model on them
(`offline/training/train_tesseract.py`), optionally adding characters the base model lacks (`--extend`:
Vietnamese letters, Romanian ĭ, long s in Antiqua, and signs such as §); lines holding an added
character are repeated ten times in the training list. Wikisource train books are used through their
page wikitext (`gold_text.convert_wikitext_to_text`), DTA train books through a 60-page sample.

| Model | Base | Training lines | Used for | Dev effect |
| --- | --- | --- | --- | --- |
| `Fraktur_ce4` | Fraktur (best) + § | 54k from 37 DTA Fraktur books, 40k iterations | Fraktur books (frk alongside for German) | Fraktur 2.66% → 2.50%; § read as 8: 173 → 25 |
| `Latin_ce` | Latin (best) | German Antiqua | German Antiqua books | better for German and English; slightly worse for French, Danish, Polish, Catalan |
| `Latin_ml` | Latin (best) + 41 letters | Wikisource lines, many languages | base for Latin_vi | mixed: no clear gain on clean Antiqua |
| `Latin_vi` | Latin_ml + 10 letters | 7.9k from 13 Vietnamese books | Vietnamese books, alone (without vie) | Vietnamese 22.2% → 17.8% |

The defaults are in `toolkit.FINE_TUNED_MODELS_BY_SETTING` and `FINE_TUNED_MODES`.

Kraken models can be fine-tuned with `ketos train` on the same lines (the `.png` / `.gt.txt` pairs),
on the GPU: `catmus-ce1.mlmodel` is CATMuS Print Large fine-tuned on 55k Antiqua lines (validation
accuracy 97.2%).

## Scoring

`src/cassiodorus/offline/evaluation/scoring.py` defines two character error rates per page:

- **strict**: every difference from the transcription counts (NFC, whitespace collapsed);
- **adjusted**: transcription conventions are removed from both sides first (`ADJUSTMENTS`): leader dots, long s,
  r rotunda, Romanian ş ţ with cedilla or comma below, Fraktur ͤ-umlauts, ligature characters,
  line-end hyphens (the word is joined), dash and quote variants, ellipsis, spaces before
  punctuation, invisible characters. Spelling, case and
  letters still count. Small capitals transcribed in capitals on one side and in mixed case on the
  other (KNOWLES / Knowles) count as equal. "Perfect" means an adjusted error count of 0.

Body text (running text and footnotes) and page furniture (running headers, page numbers, catchwords,
signature marks, verse and line numbers in the margin) are scored separately: gold sources record furniture inconsistently. A word split
across a page break is counted where each part is printed (`benchmark.adjust_split_word`). We iterate on
the dev split and score the test split only at checkpoints.

## Layout

| Path | What |
| --- | --- |
| `src/cassiodorus/pipeline.py` | The pipeline: the ten stage functions called in order |
| `src/cassiodorus/shared/model/` | Document model (geometry + meaning) and its JSON round trip |
| `src/cassiodorus/shared/core/` | Shared plumbing: the `@stage` decorator (cache, `--from`/`--to`, network guard, logs), per-stage code fingerprints, tool and model identities, settings, the work folder, page-parallel work, GPU choice, profiles |
| `src/cassiodorus/shared/text/` | Scripts (support level, direction, LaTeX language), language identification from function words, word lists |
| `src/cassiodorus/shared/engines/` | Tesseract (`tesseract_reader.py`, its hOCR, its models by language, the book probe; ruled columns, their footnotes, print it passed over) and Kraken, and what a recognizer gives back |
| `src/cassiodorus/stages/ingest/` | Stage 0: page images at the scan's own resolution from a PDF (pikepdf, Poppler), DjVu (DjVuLibre) or image folder |
| `src/cassiodorus/stages/preprocess/` | Stage 1: scaling, deskewing, evening out the lighting, black-and-white copy (OpenCV) |
| `src/cassiodorus/stages/layout/` | Stage 2: the book probe's decisions, then regions and reading order |
| `src/cassiodorus/stages/first_read/` | Stage 3: the router, script boundaries (first estimate from text, look-alike letters, re-reading words in a new script), blocks read with doubt, specks read as letters |
| `src/cassiodorus/stages/special_blocks/` | Stage 4: printed decoration and rules, drop caps, pictures, staves of music, tables |
| `src/cassiodorus/stages/complete_read/` | Stage 5: the second reading, words read twice, unreadable pages, print that nothing holds, daggers, the drop caps' letters |
| `src/cassiodorus/stages/font_loop/` | Stage 6: font-loop control flow (each pass re-decides word styles and scripts, refines glyph clusters, rebuilds fonts), the glyph clusterer and corrector (`glyph_clusters.py`), the font builder (`font_builder.py` over `average_shapes.py`, `letter_outlines.py`, `font_file.py`), the word check (`word_check.py`), the move of every line to its ink (`line_placing.py`) and signs told by their shape (`accent_marks.py`, `versicles.py`) |
| `src/cassiodorus/stages/structure/` | Stage 7 rules: reading order (torn lines, columns that go on past a figure, side notes) and page furniture. A short line set off above the text, near where the book's pages usually begin, is a page number, or a running header when it carries a page number (at an end, or between dictionary guide words) or is in capitals; margin numbers are line numbers |
| `src/cassiodorus/stages/assets/` | Stage 8: crops of figures and of regions kept as images |
| `src/cassiodorus/stages/emit/` | Stage 9: ALTO 4, page-for-page LuaLaTeX: text as justified boxes of plain text (`latex_blocks.py`), its tables, and the fonts fitted to it (`latex_fonts.py`), the tables as CSV, the check that no ink is missing, quality report |
| `src/cassiodorus/toolkit.py` | The engines a run reads with and its settings (`Toolkit`), `build_default_toolkit` (the approved ones) and `open_resources` |
| `src/cassiodorus/offline/evaluation/` | Gold transcriptions as page text (rendered Wikisource HTML, DTA TEI), edit distance and CER, the typeset pages' ink against the scan, rebuilt fonts against reference fonts and on simulated bad scans of known fonts (`font_simulation.py`), the benchmark runner |
| `src/cassiodorus/offline/page_review/` | The review of finished pages: which look wrong, a vision model's comparison with the scan, faults written up as issues |
| `src/cassiodorus/offline/training/` | Training lines from gold pages; Tesseract fine-tuning |
| `corpus/` | Catalog, selection and download scripts for the gold-standard corpus |
