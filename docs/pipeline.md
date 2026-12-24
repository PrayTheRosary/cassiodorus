# The Cassiodorus pipeline

Cassiodorus turns a scanned book (PDF, DjVu, or a folder of page images) into a page-for-page LuaLaTeX edition, ALTO XML, extracted images and rebuilt fonts, with no human in the loop. This page describes how a book moves through the pipeline, which tool does what at each stage, and what is finished. Licenses of every tool and model are in [dependencies.md](dependencies.md); commands, training and scoring are in the [README](../README.md).

Status, December 2026: every stage runs with real tools. Stage 3 reads every line twice, takes printed decoration
out of the text and reads tables entry by entry; stage 4 corrects letters by glyph shape and rebuilds the book's
typefaces. On the dev split the adjusted character error rate is 0.50% on Antiqua, 0.48% on Fraktur and 0.65% over all
core books; on 18 newer and harder books kept to confirm changes it is 4.6% (runs `fin-dev` and `fin-var`, 2026-12-23).

## Scope

Cassiodorus's pipeline is meant to produce an identical version of the originally intended typeset of a book using LuaLaTeX.  Errors are introduced into scanned PDFs of books in two different places: the scanning process, and the original typesetting. While this pipeline intends to reverse all effects of scanning, certain changes may be made to the original typeset.

1. Page color is always set to white, regardless of the original page color of a book.
2. Wobbly lines, including red and black text misalignments (which are very common) are corrected.
3. Very specific spacing of characters will be approximated to the extent that LaTeX text boxes can. I believe that LaTeX text boxes can meaningfully represent the breadth of typesetting decisions with regards to spacing, and beyond that do not consider any further subtleties (if they exist) to matter.
4. Smudging and uneven inking are corrected.
5. Subtle variations in text color are not guaranteed to be retained. For example, we cannot guarantee that gray and black text will be distinguished from each other.
6. Printed rules (eg in tables, column dividers, borders) will be represented as even lines rather than as pictures.
7. Dirt will be removed.
8. Margin sizing and overall page sizing will be evened out.

With respect to fidelity to the original books, we intend to guarantee:
1. All used font faces will be faithfully reproduced - if a different font is used for a piece of text, that will be reproduced.
2. Each line of text in the book will correspond 1-1 with a line of text in the output book - and each line will have the same text.
3. Color (excluding subtle variations as mentioned above) will be matched.
4. Overall positioning of letters on the page, as much as they can be while keeping chunks of text in single LaTeX text boxes.
5. Textual mistakes made by the typesetters will be retained.
6. Borders and ornamentation will not be removed.

Further rules:
1. For more 'restrained' initial letters, these will be kept as text. For more fancy initial letters, these may be rendered as images.
2. Handwriting will be rendered as images since hand-writing is added after the fact to a book and is an artifact of a specific physical book rather than the intent of the typesetters.

## At a glance

| # | Stage | Input → output | Tools | State |
| --- | --- | --- | --- | --- |
| 0 | Ingest | source file → one master image per page | Poppler (`pdfimages`, `pdftoppm`, `pdfinfo`), DjVuLibre (`ddjvu`, `djvused`, `djvudump`), Pillow | working |
| 1 | Preprocess | master → gray and black-and-white page images, leveled and evened out | OpenCV, NumPy | working; no spread split, and no dewarping beyond lean and curl |
| 2 | Layout | page images → regions and lines; book probe picks typeface, language and model | Tesseract (or Kraken with `engine=kraken`) | working |
| 3 | First read | regions → words with glyph boxes, confidences and scripts | Tesseract; fête as second reader (Kraken instead, as an option); lexicons from Tesseract's models | working |
| 4 | Font loop | words and glyphs → text styles, glyph clusters, rebuilt fonts, corrected labels | OpenCV, potrace, fontTools | all on by default |
| 5 | Structure | regions and lines → reading order, side notes, page furniture marked (headers, page numbers, line numbers) | rules in `stages/structure/` | order and furniture only |
| 6 | Assets | figures and fallback regions → cropped images | OpenCV (`stages/assets/crop_assets.py`) | working |
| 7 | Emit | document model → ALTO 4, LuaLaTeX, tables as CSV, quality report with the ink check | Python's ElementTree (ALTO), OpenCV (ink check); the `.tex` file needs LuaLaTeX | working; text set in the rebuilt fonts, FreeSerif for letters they lack |

```
source.pdf / .djvu / images
        │  0 ingest
        ▼
 pages/NNNN/master.tif ──1 preprocess──▶ gray.png, bilevel.png
        │  2 layout (book probe first: typeface, language, Tesseract model)
        ▼
 regions + lines ──3 first_read─▶ words, glyph boxes, scripts
        │  4 font_loop (styles ⇄ glyph clusters ⇄ fonts ⇄ re-set and compare)
        ▼
 styled, corrected text ──5 structure──▶ order, furniture ──6 assets──▶ crops
        │  7 emit
        ▼
 out/alto/*.xml   out/latex/book.tex   out/images/   out/fonts/   out/tables/*.csv   out/report/report.json
```

## The document model

Every stage reads and writes one document model (`src/cassiodorus/shared/model/`, MODEL_VERSION 2), saved
as `stages/NN-name/book.json` after each stage. A book holds pages; a page holds regions (text,
heading, footnote, figure, table, furniture, line numbers); a text region holds lines; a line holds
words; a word holds glyphs. Every level carries its box on the page, and words and glyphs carry a
confidence. Words also carry a script (ISO 15924, with Latf for Fraktur), a language and a text style;
glyphs carry the cluster they belong to once the font loop has run. A book printed in more than one ink
lists its inks, and words and glyphs name theirs. Coordinates refer to the preprocessed page, not the
master; a page's `rotation` and size say how to get from one to the other.

A stage that has no tool for its slot does not fail: it leaves the model as it found it and adds a
flag that says what was skipped, and the flag reaches the quality report.

## Running, caching and profiles

`cassiodorus run SOURCE --work DIR` creates a working folder:

```
DIR/
  source.pdf | source.djvu | source/   the input, never modified
  pages/0000/                          master.tif, gray.png, bilevel.png, cached Tesseract hOCR
  stages/NN-name/book.json             the document model after stage NN (compact JSON)
  stages/NN-name/manifest.json         what the stage ran on
  run.log                              what every run did, with times and peak memory, and how it ended
  out/alto, out/latex, out/images, out/fonts, out/tables, out/report
```

The code under `src/cassiodorus/` is grouped by folder:

```
cli.py, pipeline.py, toolkit.py   the command line, the stages in order, the tools each stage is given
shared/                         model (the book), core (runs, cache, settings), text, engines (Tesseract,
                                Kraken): any stage may use them
stages/                         one package per stage: ingest, preprocess, layout, first_read,
                                font_loop, structure, assets, emit
offline/                        evaluation (benchmarks, gold text, scoring) and training: run from the
                                command line, never by the pipeline
```

Stage packages are not numbered: `pipeline.STAGES` holds the order, and `tests/test_imports.py` checks
that the stage packages are listed in that order. Packages import each other by absolute name
(`from cassiodorus.shared.model import Book`), so each import shows which group it reaches into.

Each stage is a function in its package's `<package>_stage.py`, and `pipeline.py` calls them in order, each on
the previous one's result. The `@stage` decorator (`shared/core/stage_runner.py`) handles the rest: the cache, the
`--from`/`--to` range, the network guard, timing and logs. A stage never changes the book it is given;
it returns a new one, built with `dataclasses.replace`. Its tools keep no state between calls: the book
probe's decisions travel in the book (`Book.decisions`), and a stage binds the readers to them before
reading.

A stage is skipped when its manifest shows the same input (the previous stage's `book.json`) and the
same key. The key holds the stage's version, the profile's values, the code the stage can run, its tools
and the settings sections it reads.

- **Code** (`shared/core/code_fingerprint.py`): the modules of its own package, those its tools come from, and
  every module these import. Comments and docstrings do not count. So editing the LaTeX writer reruns
  stage 7 only, and editing `toolkit.py`, the command line or the runner reruns nothing by itself.
- **Tools** (`shared/core/tool_identity.py`): the name and every setting of each tool, and the contents of the
  model files it may read, so a model trained again under the same name is read with.

A preprocessing setting reruns stage 1, then the later stages only if the pages came out different.
A stage package imports only shared packages and earlier stages' packages, and `pipeline.py` and
`toolkit.py` never import an offline package; `tests/test_imports.py` keeps it so. A cached stage's output is not loaded, only hashed: a run that resumes at stage 7 of the
Missale does not read its 684 MB stage-3 book. Tesseract's hOCR is cached per page image, model
and page-segmentation mode, so a rerun that changes only later stages does not read again; a cached read is
used only while newer than its page image and its model files. Page
images are rewritten only when their bytes change, so even a rerun of preprocessing keeps those reads.

Stages 1-3 work on several pages at once (`--workers`, default: the CPUs the process may use, less
two). They use threads, since Tesseract and OpenCV do their work outside Python. Tesseract runs in
process through tesserocr: each thread keeps up to two models loaded between pages (one thread each for
OpenMP inside Tesseract), and its hOCR is byte for byte what the `tesseract` program writes, so earlier
cached reads stay valid. Each page's flags
are collected and added in page order, so the output is the same with one worker or many. `-v` logs
each stage, the book probe's decision and page progress with an estimate of the time left; `-vv`
also logs every Tesseract call and flag. The benchmark runs books in parallel instead, one page at a
time within each book, and gives each worker its share of the CPUs for numerical threads.

Profiles (`cassiodorus profiles`) decide which backends may run and how cautious the pipeline is:

| Profile | Backends | Retry on next backend below | Keep as image below | Font-loop passes |
| --- | --- | --- | --- | --- |
| `local` | local only, network blocked | 0.90 | 0.60 | up to 5 |

`local` is the only profile: no remote backend is approved. Under `local`, every stage runs inside a
network guard.

A stage imports the tools it always uses and reads their settings itself. Only what a run chooses among several goes
through a slot of the `Toolkit`, which `toolkit.build_default_toolkit` fills: the layout analyzer and the
recognizers (Tesseract or Kraken), the second reader, and the font loop's parts. Variants for experiments are passed
as settings, by section (`--set section.key=value` on `run` and `bench`; `shared/core/run_settings.py` lists them):
for example `preprocess.enabled=0` (the scans are used as they are), `structure.enabled=0` (the text stays in the
regions and the order it was read in), `first_read.second_reader=kraken`, `first_read.engine=kraken`,
`preprocess.target_letter=28` or `tesseract.models=script`. The older flat names (`second_reader=kraken`) still
work; unknown names are refused. Kraken's worker processes belong to a run: `toolkit.open_resources()` starts them
on first use and stops them when the run ends.

## Stage 0: Ingest

`stages/ingest/page_sources.py` turns the source into one master image per page, at the scan's own resolution, in
color if it has any. pikepdf opens a PDF once and reads what every page draws (`stages/ingest/scan_layers.py`);
Poppler's programs then decode or draw the pages, several at once.

- **A page that is one image** (at least 500 pixels wide) is copied out unchanged by `pdfimages`. A library's stamp
  over it, up to 60 characters of drawn text such as a web address, is left behind.
- **A scan in layers** is drawn by `pdftoppm` at the resolution of its finest layer, so that every pixel of the print
  comes out in its place. The Internet Archive's PDFs lay the print, a mask of 300 dpi or more, over a coarse
  picture of the paper. Only layers that cover a tenth of the page count: the small logos that some libraries add
  have resolutions of their own.
- **A page made on a computer** (drawn text, no scan behind it finer than 1200 pixels across) is drawn at 400 dpi.

DjVu pages are decoded with `ddjvu`, and each page's resolution comes from its own INFO chunk
(`djvused`). A folder of images is taken in name order.

## Stage 1: Preprocess

Many scans claim a resolution that cannot be true: a default of 72 dpi, which would make the pages 34 inches high, or 600
dpi and pages as small as playing cards (27 of the 70 dev books). It gives the finished pages their size, and the
black-and-white copy its window. When the claim would make a page's letters higher than 2.9 mm, or the page
lower than 4.5 or higher than 24 inches, `stages/preprocess/scan_resolution.py` estimates the resolution from the heights
of letters and page, which vary little from book to book, and flags it. On the 43 books with believable claims the
estimate is 11% off at the median. A large folio cannot be told from its pixels: state its resolution with
`--set preprocess.dpi=N`.

`stages/preprocess/clean_pages.py` makes the gray and black-and-white copies that later stages read:

1. **Grayscale and scale.** Small print on low-resolution scans is enlarged until letters reach the
   target height (`target_letter`, off by default); Tesseract reads best at about 20-40 pixels.
2. **Clear the scanner bed.** Dark areas that touch the scan's edge and stay in its outer 15% are painted as
   paper. Once a page is turned, its bed is no longer upright; Tesseract then took whole pages for one
   picture and lost words (Kraszewski: 1.1% CER, 5.2% turned with its bed, 1.5% turned without). A dark area that
   reaches further in may be a picture, and in uneven light shadowed paper is as dark as a bed: both are left alone.
   A white bed beside toned paper goes too, wherever it lies, since nothing printed is much lighter than its paper:
   Tesseract's threshold parted the white from the paper and read nothing (Poincaré: 49.1% CER → 2.5%; a
   Vietnamese schoolbook: nothing read → 7.5%). Only areas wider than the bright halos of a sharpened scan count.
3. **Deskew.** At the right angle the tops of a line's strokes fall on the same few rows, and so do the
   bottoms. `measure_skew` finds each stroke edge to a fraction of a pixel, in the middle of the page
   (borders hold scanner bed and gutter), and takes the angle, up to 4 degrees, whose counts per row
   are the most concentrated. When it beats every clearly different angle by less than 6%, the page is
   left as it is. Checked against the slope of recognized lines on 423 dev pages: median error 0.017
   degrees and 23 pages off by more than 0.15 (sharpness of the whole page's row profile, used until
   2026-12-21: 0.084 and 68). The idea of scoring stroke edges comes from papero-engine. A page is rotated only
   when that is 0.15 degrees or more (`preprocess.min_rotation`): a smaller skew drifts a few pixels
   across a column, which Tesseract absorbs, while rotating resamples every pixel. On the Missale
   sample (pages skewed 0.05-0.1 degrees) rotating cost 1 to 4 points of CER. On dev, 0.15 did a
   little better than 0.2 (36 errors fewer, 6 more, in 850 pages).
   **Lean.** On a page that curls into the gutter, has a crease or lay at a slant to the camera, the lines at the top
   and at the bottom lean differently, and no single turn makes them level; the finished page would copy their slant.
   On 853 dev pages they lean apart by more than 0.5 degrees on 89 and by more than 1 on 29. `estimate_lean` takes the
   angle in seven overlapping parts of the page's height. Where they differ by 0.3 degrees or more, every row is
   straightened by the angle found at its height, in the same resampling as the turn (`straighten`), but only if the
   strokes of the whole page then line up at least 1.05 times better than after any one turn: pages where hatching or
   a table misled a part gain less. Checked against the slopes of the lines read on 140 dev pages, 80 of them picked
   because they lean: 64 straightened, 63 better, the usual slope of a line 0.28 → 0.06 degrees.
   **Curl.** Where a page curls into the gutter, the ends of its lines rise or fall. On 99 of 830 dev pages the first
   or last letters stand off the line through its middle by more than 0.15 of the x-height, on 26 by more than 0.25
   (Keller and Krafft most). The strokes of an upright strip of the page fall on the same rows as those of its middle,
   only higher or lower: `estimate_curl` cuts the page into 40 strips and, from the middle outwards, places each where
   its strokes fit best, at most 0.2 letter heights from its neighbour. On a page of several columns each is measured
   against its own middle: a column set a little lower than its neighbour is no curl. No text is read for this; against
   the letters read, the usual error is 0.01 of the x-height. Each column is then moved by its strip's place, in the same
   resampling as the turn and the lean, when that moves some letters by 0.07 of their height or more and makes the
   strokes line up at least 1.02 times better. On 200 dev pages, 130 of them picked for their curl: 121 straightened,
   119 better, the worse end of a line 0.17 → 0.04 of the x-height. A curl of 1.2 pixels or less is left: on
   Versluys, scanned at 100 dpi, resampling letters 7 pixels high for it cost 25 errors in 1,060 (the only such book on
   dev). Not handled: a curl that differs between the top and the bottom of the page, and letters that are narrower in
   the gutter. Known limit: where the white gap between
   two columns is not recognized (4 of 59 pages of the Missale), the columns are measured as one, and one of them may
   be moved as a whole by a pixel or two (index 38: 2 px).
4. **Make the paper white.** Every page is divided by the tone of its paper, so shadows, stains and yellowing go
   and what is cut from the page has no ground of its own on the finished one (`estimate_paper_tone`, `flatten`). The tone comes
   from a morphological closing at quarter size, which takes the print away. A dark picture would pass for dark
   paper there and be bleached. But light and stains change gradually and a picture starts at an edge: an area darker
   than the paper around it could have become over that distance counts as a picture, and the paper under it is
   filled in from what surrounds it. A page that is mostly picture is left as it is. The three liturgical
   books with red print keep their inks (at most 2 red letters more or fewer on a page).
   **What lies outside the page** goes with it, since on white paper it would be read or cut out as a picture: the
   scanner bed (on a page in shadow only once the paper is even: before, the paper is as dark as the bed, and left
   dark, a table around the page moves Tesseract's threshold until faint print breaks up), strips added to the scan
   with a library's label (`clear_label`: one even tone from side to side), and the edges of the leaves below
   (`clear_edges`: narrow strips along the scan's edge, dark over most of its length, up to clean paper or print). A
   long dark line with print on its outer side is no such edge but a staff or a rule, and stays: without this check the
   words under the last staff of a missal's page went with it. Known limit: on a small scan, letters that stand in the
   gutter's shadow can lose about 3 pixels (Missale 1962, p. 342). Dirt that does not reach the scan's edge, or runs
   along less than half of it, also stays. In a
   photographed book the facing page shows beside the page, and its line ends were read as text: what lies beyond the
   fold is cleared (`clear_facing_page`: the gutter is a band in the outer fifth of the width, dark from top to
   bottom, with something lighter beyond it; only on pages in shadow, 11 of the 12 dev pages that show one). It must
   fade like a shadow and the scan must cut off what lies beyond, so that side notes behind a rule, the outer column
   of a table or a printed frame stay. Tried on all 937 dev pages, in shadow or not, it covers no word of a page that
   has no facing page. Its settings come from one book, Nam Kỳ, and are unproven on others. The shadow on the page's
   side of the fold stays, since lines may begin in it. This
   step comes first, so that the turn, the lean and the curl are measured on the clean page.
   `--set preprocess.flatten_spread=40` evens only pages whose brightness varies by more than 40 gray levels, as before.
5. **Binarize.** Sauvola thresholding makes the black-and-white copy, in the gray copy's frame. The
   local mean and spread come from OpenCV box filters; scikit-image's version gave the same pixels
   but ran slower on several threads than on one.

The master is kept untouched. Spreads (two pages in one image) are not split yet, and a page is not
dewarped beyond its lean and curl. Margins and page sizes are still those of each scan; evening them out (see Scope) is
to be built.

## Stage 2: Layout, and the book probe

Before any page is laid out, the **book probe** (`shared/engines/book_probe.py`)
decides once for the whole book which Tesseract model to use:

1. Pages at 35%, 50% and 65% of the book are read with Tesseract's Latin and Fraktur script models,
   all six reads at once.
2. The book is Fraktur when the Fraktur read's mean word confidence leads by more than 0.05.
   Function words cannot decide this, since each model reads the other typeface well enough. Only when just one of the
   two reads shows a language is it that one.
3. Languages come from function-word rates (`shared/text/language_identification.py`), or for Vietnamese from its distinctive
   letters (ơ ư đ and the stacked tone marks).
4. If no language is found, the Vietnamese model is tried. It wins only if it finds a language, reads
   more function words, and its confidence beats both the Latin read and 0.5.
5. If there is still no language, the Greek, Cyrillic and Hebrew models are tried. One wins only with
   a higher function-word rate, text that is really in its script, and a higher confidence than the
   best read so far.

The result picks the model per book: a language model plus a script model (`deu+Latin_ce`), a
script model alone (`Latin_vi` for Vietnamese), or Fraktur with `frk` for German. Our fine-tuned
models (`toolkit.FINE_TUNED_MODELS_BY_SETTING`) are used whenever they are present in `models/tessdata_mixed`.

A language model is then dropped if it cannot write letters the book uses. Tesseract's `lat` model,
for one, has no æ, œ or ú, so liturgical Latin read with `lat+Latin` came out as "Ecclesise". The
script model's read of the probe pages is compared with each language model's alphabet (its LSTM
character set, cached in `models/alphabets/`). A letter counts when it is used at least 3 times, in
0.1% of the letters, inside words of two letters or more, and in at least two different words, so a
symbol read as a lone "Ø" does not count. On the Missale sample, dropping `lat` brought CER from 9.1%
to 6.9%.

The probe's choices are kept in the book (`Book.decisions`), so a stage run later, in another
process (`--from 3`), reads with the same models.

Layout itself is one full-page Tesseract run per page (page segmentation mode 3). It gives regions,
lines, baselines and text in one pass. This is done around it:

- **Staves are taken out first** (`shared/engines/music_staves.py`). Tesseract reads notes as letters, and a staff that runs
  up to a rule between columns made it read straight across both. A staff is a set of level lines, one usual distance
  apart, that run the width of a column; worn lines are followed over their gaps, and one too faint to be found counts
  when its place between the others has some ink. Text rows and frames are told apart by what stands on the lines.
  Tesseract gets the page and its columns with the staves painted over; the words under the notes stay, and so does a
  drop cap that the clef's stem runs into. In stage 3 each
  staff is kept as a picture in a region of its own: chant (4 lines or fewer) or music. On the 60 test pages of the
  Missale, lines that run across the rule between the columns fell from 91 to 5. On 1,150 pages of
  the 70 dev and check books it finds none.
- **Columns with a printed rule between them are read one by one** (`shared/engines/ruled_columns.py`). Tesseract
  often reads straight across the rule, so that every line mixes two columns. A long thin vertical stroke with lines
  of text on both sides divides the page: what stands above it, the columns, what stands below. The rule is followed
  over its worn parts until a line of print or a printed line crosses it, and the cut bends with it, since letters
  stand close by. A title over the columns can be spaced so wide that the cut would pass between two of its letters,
  and was read in halves ("ORDO", "MINN" for "ORDO MISSÆ."). So the rule also ends where two letters 1.8 times as tall
  as the columns' tall ones stand level and near each other across its line, with no rule printed between them (titles
  on 12 of 825 pages of the Missale; none on 937 dev pages). Letters no larger than the columns' own end it when they
  stand nearer to each other than 0.6 of the space between the columns ("EJUSDEM PRO SANCTIS AD LIBITUM." in a breviary
  of 1888). The cut is moved into the nearest blank row; lines of a frame around the page do not count there. A printed
  line across all columns ends them too: under it
  a newspaper's serial story starts again at the left. Rules close together, or one beside a picture or at a frame,
  divide nothing, so tables stay whole, also inside a column. Columns with only white space between them are left to
  Tesseract: a gutter cannot be told from chance by its width alone.
- **Footnotes under a column go behind the other columns** (`shared/engines/footnotes.py`), as the text runs on in the
  next one. A line with smaller type below it is not enough: newspapers have such lines between articles (52 of 113
  lines across columns on dev). The print below must also begin with a footnote mark, a figure, a star or a short raised word.
  A footnote that goes on from the page before has no mark; it moves when a later line under the same line begins with
  a raised one, and else stays in its column.
- **Print that was passed over is read again** (`shared/engines/unread_print.py`). Ink the size of letters outside every
  word shows where Tesseract left some out: beside drop caps, between rules, at the edge of a narrow column. Each such
  area is read by itself, without the read words, drop caps and rules around it. What reads with a confidence of 0.7 or
  more joins its line or block, or makes a block of its own; noise and pictures read at 0.6 or less, and only lines of
  4 letters or more that read clearly are kept from such an area, or whose surest words do. Within a line that is
  kept, doubtful words of 3 letters or more stay too. When a part of the page has few lines or none, the page's usual line height says what a letter is:
  in the strip above the columns that holds only the running title, Tesseract often reads nothing. A drop cap that was run together with the
  words beside it, and so misread, gives way to them. What is found inside a word that was already read is a leftover of
  its letters.

- **A caption beside other text is read alone** (`shared/engines/side_captions.py`), and so is that text. Tesseract reads
  straight across from a caption to the text that runs around its picture, or from one caption to the next, and types
  of two sizes in one line are misread as well. The place is known by a white strip that runs down between the two,
  with a picture over the caption: ink of which little was read as words. The text on the other side has to keep the
  edge that it has beside the picture; text that goes on under a picture in full width has a space there only by
  chance. Each side counts as read alone unless that is clearly less sure than the mixed reading: then the cut went
  through words. The caption makes a block of its own after the text beside it. Parts of a page that printed rules
  divide are left as they are.

Stage 3 takes the lines of each region from that read (the
cached hOCR file) rather than reading the page again. With
`engine=kraken`, Kraken's baseline segmenter does layout instead; the probe still picks the typeface.

## Stage 3: First read

For each region, the router (`stages/first_read/reader_routing.py`) asks the recognizers its profile allows, in the
order local, rented GPU, API. It moves on only while the best confidence is under the profile's
retry threshold. A region whose best reading stays under the keep-as-image threshold (0.6) is not
transcribed: it is cropped as an image and flagged. Regions in a script the pipeline does not yet
fully support are treated the same way.

Recognizers are unsure of good print too, above all of headings and rubrics in a type they were not trained on. So
once all pages are read, a region with a confidence of 0.45 or more becomes text after all when at least 80% of
its letters stand in words that its languages' word lists or the rest of the book know (`stages/first_read/doubtful_blocks.py`).
On dev 9% of the letters in such regions are wrong, against 29% in all regions between 0.45 and 0.6. Reading them
again alone, or with Tesseract's stock models, did not help. From 20 letters on, 65% is enough, because speckled print
spoils some words of every paragraph and chance finds matter less; but then no more than a tenth of the region's lines
may be mostly unknown words. Staves of music read as letters are such lines, and must stay pictures.

Tesseract's hOCR output gives every word its glyph boxes and confidences. In about 3 words of 1,000 the last
letter's box runs on over the words after it, so it is cut where the next word begins. Because every word carries
its own script, a script change can happen mid-line (`stages/first_read/script_boundaries.py`):

1. Each word gets a first script estimate from its recognized letters, taking into account letters
   that look alike across scripts (Latin o and Greek ο, for example).
2. Words labelled with a script their recognizer does not read are read again from a crop by one
   that does.

The estimate comes from the letters alone, so a Cyrillic word that a Latin-only model read as Latin
letters is not caught here; the font loop is meant to catch it, since it will match no Latin
font well.

**Second reading** (`first_read/second_reading.py`, on by default when fête is installed; `--set second_reader=none` turns it
off). [Fête](https://zenodo.org/records/24602222) is a transformer that sees the whole page and is asked for the lines
Tesseract found, one after another, by their boxes. It makes 28% fewer errors than Tesseract on the dev books,
but knows no letter's place, sometimes reads another line than it was asked for or goes on into the next one, and stops short of print far off in
the line. So, after the decoration is out of the text:

- its text is taken when it has 0.7 of its letters in common with Tesseract's. Else either fête read another line, or
  Tesseract's reading is useless ("Festa =" for "Festa Januarii.", "xwv" for "xiv"). It is the second when fête is sure
  (0.95), its text has every word of 4 letters or more that Tesseract was sure of, no other line of the page says the
  same, and it is about as long as the ink there (`misread_lines.py`). On 77 pages of the Missale that is 80 of 243 such
  lines, most of them figures in the calendar's tables; the others stay as they were;
- words it adds at a line's end that are the words of the lines beside it go: in a table of contents the page numbers
  are often lines of their own, and would stand there twice. The two readers code accents differently (fête writes "ź"
  as a letter and a sign), so words are compared in one coding;
- in Fraktur its "=" after a letter is the hyphen, which is printed as two strokes;
- its letters are fitted to Tesseract's: the same letter keeps its box, letters read for others share theirs, and a
  letter Tesseract lost gets the free space beside its neighbours, or a share of theirs. Stage 4 cuts letters anew from
  the ink, so these places need only be near. Where Tesseract lost several letters or a whole word, there is no space
  left between its boxes, and the word was squeezed into a few pixels: then its place is the ink beside them that no
  letter, picture or rule holds (`unread_ink.py`). Beside a vine there is none, for what stands among its leaves and
  Tesseract did not read is in the image of the decoration, and the word was on the page twice. So where two letters or
  more have no place, pieces of the decoration that go on from the line and are as tall as its letters are theirs, and
  leave the image. A single one may be the drop cap's letter. So do pieces that lie in a word whose letters all have
  places: about one letter a page of the Missale was set as text over its own image. A word that was added is kept whole
  in the comparison: "Psal. 71." has the full stop of "Psal." first, or there would be no room for the number;
- blocks that Tesseract was too unsure of, and that would be kept as images, are asked for too (`isolated_unread.py`): page
  numbers between dashes, headings in capitals, short running titles. fête tells print from dirt: a block it reads with
  a mean confidence of 0.9 is text (0.95 for a single letter), and its words are placed at gaps in the ink that are wide and
  leave each word about the width that its letters need. On
  dev that is 62 of 179 such blocks, and all but two say what is printed; ornaments and the edges of leaves stay below
  0.8. A strip that cuts through the letters of another block stays an image. The line beside such a block gives up the
  words that are now the block's. fête reads one line at a time: of a block of several rows it is asked for each row by
  itself (`stacked_rows.py`), but for rows that another block has already. (Asked for the whole, it read the clearest
  row, which was often the other block's: the line beside a drop cap was lost, and the next one set twice.);
- a word that fête left out stays when it stands two line heights from the rest of its line (the page's number beside a
  running title) and was read with 0.5 confidence. Other words it left out go, and the check for print that nothing
  holds, which runs next, reads their ink again or keeps it.

Books in Vietnamese are left to Tesseract: fête makes four times its errors there (3.9% → 17.1%). It runs in Kraken's
environment as one worker process (`shared/engines/fete_reader.py`, `fete_worker.py`), on a discrete graphics card or an
Apple chip's graphics when there is one (3.4 s a page on a Radeon RX 6900 XT; 9.0 s on an M5, where the processor takes
31.8 s for the same ten dense pages and reads the same text), else on the processor (8 to 9 s a page with 8 threads).
Runs that need
the card at the same time wait for each other. Of the time on 31 pages of 70 lines, 2.2 s each, the page's image takes
0.7 s, finding the lines in it 0.8 s and writing their text 0.6 s; asked for 32 lines at once instead of 128, writing
takes 1.1 s, for the same text, and half precision is no faster on that card. Each line is read by itself, whichever
others are asked for, so its text is kept by its box in `pages/NNNN/fete.json`, for that page image and model: a run that
was stopped goes on where it was, and after a change of layout only the changed lines are read again. Not installed, it is skipped with a flag in the report; a page it fails on keeps
Tesseract's text, with a flag too.

Then words that were read twice go (`double_reads.py`): beside a picture, the areas of letters that are read alone
overlap, and a line that lies in two of them was in the book twice, one over the other. Of two words at one place that
read alike, or of which one is a piece of the other, the one in the longer line stays. In the Missale that is 49 words on
29 pages. Two words at one place that read differently both stay: their boxes may be wrong.

**Kraken as second reader** (optional, `second_reader=kraken`): Kraken re-reads every Latin-script line that
Tesseract found, using CATMuS-Print Large for Antiqua and Austrian Newspapers for Fraktur. Where the
two readings differ, the one with more dictionary words wins. The dictionaries (`shared/text/lexicon.py`) are word
lists extracted from Tesseract's own language models. Kraken runs in its own Python environment, one
worker process per model per pipeline worker, and its results go back over a pipe. It skips Polish and
Romanian books, where it made results worse. It is off by default: on dev it gains only 2-3% of the
error rate for about twice the run time.

**GPUs.** Kraken processes run on discrete GPUs only (`shared/core/gpu.py`). ROCm otherwise opens every AMD GPU
it can see, including an integrated one the desktop needs. Each GPU process is started with
`ROCR_VISIBLE_DEVICES` naming only GPUs with at least 2 GB of their own video memory. Without one, Kraken
runs on the CPU. Run training commands (`ketos train`) the same way, with `ROCR_VISIBLE_DEVICES` set.

### Printed decoration (`first_read/ornaments.py`, `first_read/rule_measurement.py`, `first_read/page_decoration.py`)

Tesseract's layout sees only text. On a decorated page (a missal's frames, a chapter's initial) it
reads a frame's edges as "|", "I" or "`", an ornament as a block it cannot read, and a drop cap as a
tall letter, often the wrong one, sometimes swallowing the word beside it ("Ratres:" read with the F
as one "P"). So the last step of stage 3 (on by default; `--set decoration=0` turns it off) looks for
decoration in each page's ink, in units of the page's line height (the book's, on pages with fewer
than 10 lines; pages with fewer than 5 are skipped):

- **Rules**: long straight strokes, found by morphological opening with long thin kernels (at least
  12% of the page and 6 line heights long, at most 0.6 line heights or 1/80 of their length thick). Each is then measured
  (`rule_measurement.py`): its ends, slope and thickness, step by step along its length. A plain straight one becomes a `Rule` of
  the page, which is drawn as a line; breaks are mended, a worn end is followed as far as it goes, and a double rule makes
  two. One that swells, waves or has ornaments strung on it is no plain line and stays in the image, and so do the
  strokes of a drawing (but not those inside a frame that runs around the page's text) and shadows: an upright stroke to one side of all text that leans by more than 1.2%, or meets no
  other rule and has no counterpart on the other side. Of 1,581 strokes inside the pages of 40 dev books and 40 pages of
  the Missale, 1,455 are drawn; the rest looked at are drawings, dark bars and shadows, and a few rules.
- **Blobs**: what remains, in connected pieces at least 1.7 line heights tall (or 4 wide), leaving
  out thin slivers along the rules and pieces mostly inside words read with confidence 0.6 or more.
- **Drop caps**: blobs of a letter's proportions, 1.7 to 9 line heights tall, with two or more rows
  of ink just right of them (found from the ink, since the first word is often lost), the first level
  with the cap's top, a line just above or below starting where the cap does, and no text to the left
  unless a vertical rule separates it, or a strip of paper that no word crosses in the six lines above and below.
  A fleuron touching the initial below it is cut off at the
  narrow waist between them.
  A word beside or under an initial is sometimes read with a box that reaches over it ("cum" beside an S), and the
  ink in a well-read word is no decoration, so the initial was lost. Such a word first gets the box of its own letters:
  those right of a piece of ink at its start that is 1.8 line heights tall or more and stands with two fifths of its
  width in the box, when they are enough for the word. That holds only where the piece then turns out to be a drop
  cap. On every fourth page of the Missale: 12 more initials (1.8%), 25 words cut, none wrongly; on 108 dev and
  training books one word.
  Tesseract may also read a cap's upper half as letters ("ÆMWBláta" for "Bláta"): a piece with half to four fifths of its
  ink in words is a cap if it stands like one, unless well-read words hold it in two lines (letters that touch). And a
  vine or a frame's corner may reach around a cap, so that the two seemed one ornament: if the whole is no cap, each of its
  pieces is asked, and one that fills a fifth of its box with ink and has a word beside it is one. (A vine's loops fill 16%
  at most, the Missale's caps 26% at least; beside a corner there is no word.) On 784 pages of the Missale these rules
  took 145 more pieces for caps, 132 of them rightly, and lost none of the 3,851 found before; ten of the others are parts
  of large ornaments and stay in the image, in three a letter touches another line's.
- **Ornaments**: the other blobs, except those inside a line of three or more words and at most 3.6 times as tall as the
  words beside them (handwriting, a primer's capitals; a frame's corner that was read as "C" is 4 to 6 times as tall as
  the title beside it, and on 34 pages of the Missale it was lost to such a letter) and those that run off the scan (the table under a photographed book, the gutter's shadow). Ends that thin strokes left apart join their ornament when they are level with it, near,
  and wider than a letter.
- **Frame corners**: the rings and strokes where the lines of a frame around the page meet read as "N", "Z", "IIN" or "C".
  A word at such a corner (within 1.5 line heights of where an upright and a level line longer than half the page end
  together) and not inside the frame is part of it when it lies between two lines of the frame or in strokes that run on
  beyond it. A folio number there has whole letters and stays. In the Missale that takes 844 words on 784 pages; the 128
  looked at, and all of three letters or more, are pieces of the frame. No word of the 52 dev books is touched.
- **Lines read across a picture**: where a picture stands between two words of a line, 4 line heights or more apart,
  the line ends at it, and what stands before it is a block of its own ("Introitus. Psal. 138." left of the engraved
  initial of Easter Sunday).
- **Signs before a word**: a single letter counts as no text, for a drop cap may be read as one; but one with a full
  stop, as tall as the text and right before a word ("V. Glória", as ℣ is read), is text and not a leaf of the vine
  beside it. On 110 pages of the Missale that brings back 9 of 565 such signs.
- **Pictures**: ornaments at least 4 line heights both ways with at most one well-read word in them, 2% of the page or
  more from its edges (on dev, pictures hold 0 or 1 such words, framed newspaper notices 16 to 90). A picture takes in the
  dots, lines and frame within a line height of it, up to the next line of text. A drop cap inside one is part of it.
  A corner of the frame around the page is none: an upright and a level line longer than half the page end in it. (On 59
  pages of the Missale of 1852, 49 corners became pictures without this, and one took a line of text with it.)

Words read out of a picture's shading are known by what surrounds them: a printed word has paper around it. One read with
less than 0.9 whose surroundings are darker than 70% of the brightest spot near it does not count as text here.

Then each page's words that are misreads of the decoration are dropped (those inside a cap, or
starting at its left edge with low confidence; those with 60% of their ink in rules or ornaments), with the
lines and regions left empty, and regions that fell back to an image but hold mostly decoration. Letters in
such a region that are no part of the decoration, such as a running title under a head band, are read alone and
become text, or stay an image of their own when they cannot be read. (Until 2026-12-22 they were lost without a
flag: about 20 running titles in the Missale.) When unread ink lies between a cap and the first word beside it, that stretch is read again and the words
found there are put back.

Each picture becomes a figure region of its own, cut whole from the cleaned grayscale image (`pages/NNNN/pictureN.png`),
transparent only where a word that stays text stands. Until 2026-12-22 pictures were shown by their ink like the rest,
and the black-and-white image has none in broad dark areas: an engraved cow lost its body, stippled drawings were cut down
to their densest part, and a head-piece lost its frame. The benchmark cannot see this, since it compares text only.

All the other decoration but the drawn rules becomes one figure region per page, a transparent image
of its ink (`pages/NNNN/decoration.png`). The black-and-white image leaves the inside of broad strokes white (its
threshold follows the brightness around each pixel), so pixels between two strokes that are about as dark as they are
belong to the layer too: otherwise solid drop caps came out hollow.

Until 2026-12-22 a word read with confidence under 0.5 was dropped wherever it stood above or below a cap in its
column: on nine Missale pages, 48 stretches of ink inside text lines had no word, 19 since. A misread ornament
("SAEIA") also kept its own ornament out of the layer.

Last, over the book, the drop caps get their letters (`stages/first_read/find_initials.py`). A printer used the same few
sets of initials throughout, so the caps are first grouped into **designs** by shape alone: two prints are of one design
when their pictures (32 pixels tall) correlate by 0.76 on average, and no spot of 5 x 5 pixels differs by more than 0.45
in its share of ink. The second condition tells E from F and C from G, which share all but one spot. Without it, half of
the solid letters of five ordinary typefaces fell together; with it, none did, and of 415 initials of the Missale of
1852 only four stand in a group of another letter.

A design's prints settle its letter together. Each letter A-Z is put before the first words beside them (`prepend_initial`:
"Q" + "Uos" → "Quos"; the printed capital after a cap is lowered when the rest of the word is in lower case), and scores
the number of times the book prints the resulting words elsewhere (first words beside caps left out, since Tesseract
repeats the same misreading at every cap: "N illo" as "Nillo"), plus 3 when the word list has them too. Tesseract's reads
of the caps as one capital, in the page and alone (psm 10, scaled to 64 pixels, by the script model and each language
model), count as well; alone they decide only when they name the same letter for two of three prints. "No letter" is an
answer too: an ornament that stands where an initial does has whole words beside it. Where a design's letter is not
clear, each of its caps gets the letter that its own word and reads give, if that scores at least 3 and twice the next.
A reader may have read the cap into the word ("MUnera"). Two capitals and a small letter are no word's own, so the first
counts as a read of the cap and the rest ("Unera") as the word beside it.
The same words then settle two things more. An ornate cap can begin lower than the middle of its first line; where a line
a little higher makes a word with the letter ("S" + "Edérunt") and the cap's own line makes none ("S" + "advérsum") or is
missing, the higher line is its first. On the Missale 28 caps moved, 23 of which had no line, all rightly. And the
capital after a cap may touch it and go with it into its image: where the word beside a cap makes no word with it
("J" + "dica") and one capital alone between them does ("Judica"), that capital is put back; so is an I read as l
("D" + "lléctus"). Ten were restored, nine rightly.
The letter is stored as the line's `initial`: the line's text, ALTO and the benchmark read the whole word, while the
LaTeX sets the words as printed beside the cap. The prints of a design with a letter and at least three of them are
kept with the page (`Page.initials`), for stage 4 to make a font of.

On 150 pages of the Missale, 350 initials of known letter, 313 of them with a line of text beside them: 277 right, 6 wrong,
30 left open. With every cap judged by itself, 194 were right and 11 wrong. On 60 other pages 285 of 393 caps, ornaments
among them, got a letter (227 before). Still missing:

- a second capital touching the cap that is all of its word ("IN illo": the N goes into the cap's image, and the text
  keeps only "illo");
- a misread first word ("Nclina" for "Inclina", read as "Nelina");
- a cap beside a staff of chant with a single line of text under it, since a cap needs two rows beside it.

### Tables (`first_read/table_grid.py`, `first_read/level_ruled_tables.py`, `first_read/table_reading.py`, on by default)

Tesseract takes a table's rows for lines and its columns for spaces: figures alone in their column are lost, signs stand
with the wrong number, a rule is a letter. So tables are found on the page, and each entry is read by itself.

**Finding them.** A table shows itself in one of three ways. By its upright rules: two or more upright lines side by
side that a level rule meets; stems of figures under each other look like a broken line, but show less ink along their
length, and stems of letters stand in words. By its numbers: three or more rows with two numbers or more, or with a
number after other entries, whose print leaves the same upright strips empty. In both, the entries of most columns must
begin, end or have their middles in line, and few words may reach across. Without rules, most entries after the first
column must be figures, or all of one column. Its rows are its rows of print, without the crumbs of a thin level rule
between two groups of rows, which is drawn whole (`broken_level_rules.py`); what stands above is the head, with a first
row that has a number but nothing in the first column ("2.5 cm.").

A page set in columns of running text is searched column by column, so that a table in one of them does not take in the
text beside it; a table whose rules cross the space between them is looked for on the whole page. The sides of a frame
around the page are no rules of a table, and two tables side by side under one rule, such as the months of a calendar, are
two. Lists of a label and a value, with or without leaders, stay lines of text.

The third way is by its level rules (`level_ruled_tables.py`): one above a head a few lines high, one under it, and one
of the same length at the foot. A breviary's Easter tables of 1888 have upright rules of which the scan kept a third, and
its calendar has columns of feasts beside those of numbers. Between such rules at least four columns must be parted by
strips in which at most 3% of the rows print, and a strip must be wide or have an upright rule in it, or a day and its
month ("4 Febr.") would be two columns. An upright rule is drawn whole from a quarter of its length on. A table goes on
over a rule between two groups of rows, but not over a title; and where the columns come twice, as in a calendar with
two months beside each other, it is two. Where two ways find a table in one place, the one
that found upright rules is taken, or else the one with more columns. In
the breviary this finds the calendar's six pages as two tables each and both Easter tables; on the dev pages nothing
changes.

On 937 dev pages it finds 14 tables on 10 pages, in two books, and nothing that is none. The rules were made on
these pages, so they do not confirm them: of the tables in 18 other books it finds one and misses at least six
(docs/status.md).

**Reading them.** Each piece of print goes to the entry it stands in. Dashes, plus signs, ditto marks and leaders' dots
are known by their shape. Any other entry is cut out on white paper and read three or four times (as a line, as a word,
by the Latin model, a single letter as such); what most readings say is taken. Full stops alone before a number are
crumbs of the rule beside it and go. The few figures with another decimal
mark than the rest of the table get the table's. The head is cut where its rules run, so a heading may stand over
several columns, in several lines, or be printed sideways (then it is read turned). Then the second reading sees the
entries as it does lines: signs known by their shape stay, and words beyond the entry's print go. The check for print
that nothing holds, below, leaves entries alone: it read the end of a rule beside "15" as "115".

Ten of the tables were copied by hand (437 entries beside the names in the first column). All of their numbers are read
right. What is wrong is μ, 14 times, read as "u" or another letter, and a brace read as "D". Whole and in their row, by a
measure that knows no columns, are 95% of the entries; without tables 88%, and before the second reading 71%.

**In the document model** a table is a region with lines, and a `Table`: the edges of its columns and rows and, for each
entry, its row, its column, how many it spans, and its lines. The rules stay the page's. Stage 5 leaves tables whole:
their figures are no page or line numbers. ALTO has a `ComposedBlock` of type `table`, with a block for each entry named
after its row and column. For LaTeX see stage 7. `--set first_read.tables=0` turns all of it off.

### Pages that cannot be read (`first_read/unread_pages.py`)

Handwriting is rendered as an image (Scope, above). The readers cannot tell it from print, but they fail at it: of a leaf
written by hand most blocks become images for lack of confidence, and a few words between them are guessed. So when both
readers are done, a page with at least half of its text's area unread becomes one image, of the whole page, without its
guessed words, rules and drop caps, and the report says so. Fourteen of the fifteen handwritten leaves bound into the
Missale of 1852 have 77 to 97% unread; of 1,429 benchmark pages none with a word on it has more than 30%, nor any printed
page of the Missale but four leaves that are blank except for stamps and pencil. Such leaves come together, so for a page
beside one 15% is enough: the fifteenth, an index in short lines that pass for words, has 22%. Blocks in a script without
a reader do not count, or a Latin column beside a Greek one would be lost.

Stage 6 cuts such a page from the color scan and keeps only its ink, so that the paper is white and has no stains, torn
edges or writing that shows through from the other side (`crop_assets.py`): what stage 1's black-and-white page has as
ink, and colored ink too faint for that, told from the paper's stains by not being brown. Pale red rubrics that were gone
from the black-and-white page stay this way. Blocks that could not be read on a printed page keep their paper: their
print may be too faint for this. An engraving over a whole page, whose lettering cannot be read either, is
told from writing by its ink: 18 to 25% of the page is black, against 3% of a written one and 15% at most of a page of
dense writing. It keeps its tones: by its ink alone a breviary's frontispiece was bare black strokes.

Still missing: single handwritten notes on a printed page, and pencil too faint for the black-and-white page.

### Print that nothing holds (`first_read/unclaimed_print.py`, on by default)

Recognition drops print without saying so. On 937 dev pages 0.65% of the ink was in no word and no image: 2,552 pieces
of a letter's size on 423 pages. Nearly all of it stood inside a block of text whose lines lacked the words: the first
letter of a word whose box was cut short ("entralprovinzen"), figures in a table's column, page numbers, a line between
two others, a paragraph of a newspaper's advertisements. On 40 pages of the Missale of 1852 it was also the large
ornamented initials, corner flowers and tailpieces that decoration had missed.

After the pages are read and their decoration is known, `shared/model/ink_claims.py` therefore gives every connected piece
of ink to a word whose box covers half of it, to an image, or to the specks (under 0.03 square line heights and shorter
than a line). A piece too tall for a letter that words cover in part is two letters of neighbouring rows that touch, and
theirs, if no more than 0.7 square line heights of it are bare: on every sixth page of the Missale of 1852 there were 78
such pieces, with 0.5 at most, and two initials and ornaments with 1 and more. (Until 2026-12-23 those counted as the
words' too, and were lost: neither shown nor reported.) `claim_leftovers` deals with what is left, and with words that are stretched over far more letters than
they say:

1. Pieces of a letter's size are gathered into stretches of a row. Each is cut out, cleared of other rows' ink and read
   again together with the words beside it (`TesseractRecognizer.read_alone`, one line).
2. Only words read over the unheld letters count. In place of a word that stood there they must say more, keep most of
   its letters and be read with 0.75 confidence; where no word was, 0.75 again (0.9 for a single letter, and 0.5 when
   four letters or more are as many as the pieces printed). They join the line on whose baseline they stand, or make a
   line of their own. The other words of the line stay as they were.
3. A word that says as much as is printed under it and beside it was read right: only its box grows. So does the box of
   a word whose letter broke in two, and the boxes of two words whose letters touch across the rows. A letter that a
   replaced word held and the new one does not goes to the word beside it, if that says as much; it was lost before on
   five pages of the Missale (the "J" of "Januarii.").
4. Other ink between the text's sides, or beside decoration, is kept as an image of itself, `pNNNN-leftover`, laid over
   the page like the decoration: rules, marks, letters that cannot be read. When an initial touches a letter beside it
   (the N of "IN"), that letter is left out of the image, since its word sets it: the bridge between them, a serif, is
   thin, and the letter stands on its line.
5. Ink over a twentieth of the page or more is a picture wherever it stands. Without a word on it, it becomes a figure
   region cut from the scan; on a leaf without any words, a plate or the cover, that is the whole page, so that the thin
   frame around an engraving and the engraver's name are shown too. Pictures are otherwise only looked for on pages
   with five lines of text, and until 2026-12-23 the Missale's six engravings were left out as shadows. Around words it is a
   frame that runs off the scan, and its ink is kept. The largest piece of real dirt on 784 pages covers 2.1% of its
   page, the smallest such picture 31%.
6. The rest is no print: shadows of the gutter, the scan's edge, stains paler than half of the text's darkness, a
   scanner's watermark. `PageImages.dirt` names a mask of it, so that nothing is dropped without a trace.

On dev: 148 words read, 517 boxes widened, 1,623 pieces kept as images, 1,227 pieces of dirt; 13,360 → 13,237 errors on
the core pages (0.982% → 0.973%), 38 pages better, 9 worse by 1 to 4 errors. On the 18 new books, which it was not tuned
on, 25,505 → 25,441 (5.556% → 5.542%), 22 pages better and 18 worse, most of these because the gold leaves out print
that is now read: page numbers, guide words, line numbers. It takes 0.15 s a page. `--set first_read.leftovers=0` turns
it off. Still open: line numbers that stand close to the text join its lines (Dante's Latin works).

### Daggers (`first_read/daggers.py`)

Neither reader knows the cross that liturgical books print where the priest makes its sign: of the 224 in the 1852
Missale 187 were read as "+", others as "«" or "**". A plus has its bar in the middle, a dagger above it. When at least
three of the book's crosses stand free and two thirds of them have a foot 1.25 times as long as their head, its "+" are
daggers, but for those that stand free and are not, and so is every sign read below 0.6 whose print correlates by 0.76
with their mean. In the Missale 163 of 166 free crosses were daggers and 187 signs changed; in the 52 dev books, the
nine training books and the 18 confirmation books none did. It takes 2 s for the Missale's 825 pages.

## Stage 4: Font loop

Status: `stages/font_loop/loop_control.py` holds the loop's control flow. Two settings choose its parts:

- `font_loop.glyphs` (on by default; `--set font_loop.glyphs=0` turns it off): shape clusters and the
  neighbour corrector (`stages/font_loop/glyph_clusters.py`; results below).
- `font_loop.fonts` (on by default since 2026-12-22; `--set font_loop.fonts=0` turns it off): the font
  builder (`stages/font_loop/font_builder.py`, below). It builds one font per style and stage 7 sets the text in them. The finished fonts then check the doubtful words
  (`stages/font_loop/word_check.py`, below; `--set font_loop.check=0` leaves that out).

With the font builder, a book has a roman style and, when at least 20 words call for them, an italic
and a bold one (`stages/font_loop/text_styles.py`). A word's slant is the horizontal shear, from -10° to 30°, that makes its
ink columns sharpest. Roman and Fraktur words measure 0° (a few -2° to -10°: round letters), italic
ones 11° to 23°: on the English dev pages, 1,505 of 1,592 words measured 0° and every italic word 9°
or more; on the French and Fraktur dev pages, 2 of 4,173 words measured 8° or more. Words of 8° or
more are italic, and so is a short word (under 3 letters) between two italic words. A font's fit
cannot tell italic from heavily inked roman; slant can.

Bold (`stages/font_loop/bold_words.py`) is told by the width of a word's strokes: twice its ink over the length of its
outline, as a share of the x-height, against what is usual for its size of type and its page. How heavy bold is differs:
1.7 times the text's weight in one dev book, 1.24 times in a breviary of 1888, whose headings ("Ad Sextam.") a fixed
limit of 1.4 missed. The words of plain text spread by 4 to 6%, so a bold one is 4.5 of the book's own spreads heavier
than usual, and as one in thousands is so by chance, bold is a stretch of words with six letters or more. When these are
at least 20 words and 0.2% of the book's, whole lines nearer to their weight than to the text's are bold too. Before 2026-12-23 the width was taken from the pixels' distance to the paper, which
comes in steps, and against the book alone: in 9 of 34 dev books 8 to 21% of the words of plain text were "bold", and
in the 1852 Missale 1,400 of 5,500 lines had single words in a heavier font. By the outline and the page it is at most
0.4% in books without bold type, while the headings of those with it (Canada, the Catalan ordinances, the
Marburg newspaper) stay bold. Small capitals are not told apart yet; the line comparer
and re-reading by script are still stand-ins. Stage 7 falls back to FreeSerif Italic or Bold for a
letter the style's font lacks.

**Sizes** (`stages/font_loop/type_sizes.py`). Metal type is cut for each size: the Missale's small print has other
proportions than its text, and one font averaged from both fits neither. The lines of a book, counted by the height
of their small letters, stand in heaps (14, 16.6, 19.7, 23.7 and 37 pixels in the Missale). Heaps with hardly a letter
between them are sizes, and each has fonts of its own: `s0`, `s1` and `s2` for the commonest, `s0-1`, `s2-1` and so on
for the next. A book whose scans differ in scale has one wide heap, and so one size. All lines of a size on a page get
the same x-height (`Line.x_height`), where each had its own measure before, up to 4% off its neighbour's. A smudged or
pale line that measures as another size than its block's is of the block's when its letters are as wide as those. A line
of figures or two capitals is measured by them, each figure against its own height, since old-style figures differ. The
reader often gives a small letter the box of an accented or tall one beside it, or of the whole word; such boxes do not
count, and a line of few or uneven letters is of the size that most of them are about as high as. (The Missale's
"spícias." measured 36 pixels for 24, just the height of the Canon's type, and was set 1.5 times too large, as were some
40 lines in 200 pages.) A height that a book has only a few lines of is no size of the book, but it is one on its page,
if the letters are as wide as it asks for: the Missale has the words of consecration (59 pixels) and the Canon's rubrics
(30) so. Page numbers are of one size, taken together. A letter that a style has fewer than 8 prints of borrows some from the nearest size (`TextStyle.kin`).

Headings in capitals are sorted into founts by the height and then the width of their capitals, against the same
letters in the text: `c0`, `c1` and so on, each with its own font from 60 capitals up. The Missale has nine, among them a
narrow and a wide one of the same height. A heading in the text's own capitals keeps the text's font.

Each pass of the loop:

1. **Re-decides word styles and scripts.** Each word gets a typeface, size, italic, bold and small
   caps, and a style may change inside a word. Pass 1 starts from stage 3's labels; later passes use
   the fonts the previous pass built. A word changes label only when another fits better by a margin.
   It is judged against fonts built without its own glyphs, so a font cannot simply confirm its own
   errors.
2. **Re-reads words whose script changed** with a recognizer for the new script.
3. **Refines the glyph clusters**, one cluster per distinct printed shape. Pass 1 seeds the clusters
   from the labels. Later passes use the previous fonts' glyphs as prototypes, and the previous
   comparison with the scan to see where the fit is poor. They can:
   - move glyphs to the prototype that fits them best;
   - split clusters that hold two shapes, and merge clusters whose prototypes have converged;
   - re-cut touching or broken letters. Pass 1 already re-cuts up to eight rounds against average
     shapes from the recognizer's cuts. Each boundary beside a glyph that fits its letter's average
     shape poorly (1.2 times the median distance) moves to wherever both neighbours fit best, anywhere
     between the two glyphs' outer edges. The first three rounds revisit every boundary; later rounds
     revisit only those beside a glyph that moved. Running sums along the line give all of a boundary's
     candidate shapes at once, and a large book's pages are recut in `--workers` processes. Tesseract's boxes often hand a letter's edge to its
     neighbour (the "o" of "Mon-" drawn inside the "n"). Line ink IoU: English dev 0.806 → 0.822,
     French 0.768 → 0.778, Fraktur 0.796 → 0.834, Le Cid 0.830 → 0.861, Colón 0.824 → 0.855,
     Vietnamese 0.558 → 0.594, Missale 0.789 → 0.804;
   - set aside outliers (blots, damage).
4. **Builds one OpenType font per style** from the clusters: merged shapes, outlines traced with
   potrace, metrics, kerning and mark anchors, written with fontTools.
   Today's parts go by the clusters and never read the fonts of the pass before, so the fonts are built once,
   after the last pass (`FontLoopParts.fonts_each_pass`); the document is the same as with a build in each.
5. **Re-sets every line** in the rebuilt fonts at its measured position and compares it with the scan.
6. **Corrects glyphs** whose image fits another cluster better than its label (a "c" that is
   really an "e").

After a pass that changes no word's style or script, the loop stops when no cluster changed either and
nothing was corrected, or when the match with the scan improved by less than the profile's minimum
gain, even if some cuts still move (a few hundred shift back and forth on every pass without
improving anything). Otherwise it stops at the
pass limit. After the last pass the finished fonts check the doubtful words once.

### The font builder (`stages/font_loop/font_builder.py`)

One font per style, from every glyph stage 3 and the clusterer labelled with a single letter:

1. **Measure.** Each print is warped from the gray page onto a canvas of fixed scale: its line's
   x-height (its type's, above; else the median height of the line's glyph boxes, its region's or page's) becomes
   100 px, the baseline a fixed row, the baseline's slope removed. Each line's paper and ink levels
   (90th and 2nd percentile of gray) map to 0 and 1, so a faint page weighs as much as a dark one. At
   most 400 prints per letter, chosen evenly through the book.
2. **Sort out, align and average.** (`stages/font_loop/print_agreement.py`) The prints under one label are never all alike:
   some are other letters read wrongly, marks, or letters cut in the wrong place, and often there are two cuts of type
   or more. Averaged together they give a smudge. So each print is centred on the ink centroid inside its cut and drawn
   on the canvas reduced three times (125 x 106 pixels), where the scan's noise and wear do not pull the alignment
   about, and the prints of a label are compared with each other:
   - The shape most of them agree on starts from the print that has the most others like it, not from the mean of all. A
     print belongs to it when their correlation inside the letter's cut (`cv2.matchTemplate`, to a fraction of a pixel)
     is close to what the others reach: from 0.72 to 0.9, by how well they fit. On most simulated books 99% of the true
     prints reach 0.87; misread ones have a median of 0.5 to 0.7. A shape of eight prints or fewer is held against the
     mean of its others each time, so that no print vouches for itself.
   - Prints left over that agree among themselves (three or more, 8% of the label's, correlation with the first shape under
     0.94) are the letter's second shape. A capital's first shape is the one with more prints in mixed-case words, which
     sets small capitals and the cuts of headings apart from the text's capitals. The second shape becomes a glyph of
     its own (`E.alt`), which the font maps to the private-use character U+F0000 plus the letter's code point
     (`model.to_alternate_character`).
   - Letters with few prints (60 or fewer) are held against the font's letters that are sure: a "k" that fits the
     book's "h" better than the other k's, or that has no ascender, is left out.

   Every print, not only the sample, is then aligned to its settled shapes, within 5 of the reduced canvas's pixels, or
   16 to the side when its cut is of an unusual width (Tesseract's boxes for thin letters often take in a neighbour),
   so that the spacing below measures every word from where its letters really are. The best 75% of the sampled prints
   that show a shape are averaged at full size.

   The glyphs are taken in reading order and the sample is seeded, so that repeated builds measure the same to within
   0.001 line ink IoU.
3. **Sharpen and trace.** The mean is as soft as the scan, and softer where its prints never line up exactly, so no
   single darkness cuts it right: low, a sharp scan's letters come out too fat; high, thin strokes break or vanish on a
   soft one. The blur is therefore taken out first (`stages/font_loop/shape_sharpening.py`; Richardson and Lucy's method, 20
   rounds: the ink that, blurred again, gives the mean) and the letter is cut at half the darkness of solid ink. All
   letters of a font have the scan's blur; it is read from the steepest edges of the commonest. Solid ink is measured
   inside the font's own wide strokes, because each line's darkest pixels, which set its scale, are darker than the ink
   of heavy or red type. It is one level for the whole font: a level of its own for letters that measured paler, many of
   their prints being red, made the Missale's e, s and t bolder than its u and n. Measured so, a soft scan's solid ink
   comes out darker than any of its pixels (up to 1.15). On simulated pages that is right, but two real German books
   lost by it (line ink IoU 0.756 → 0.730 and 0.794 → 0.785), so it is never taken for darker than the line's ink.
   Beside a letter's cut, and up to 4 reduced pixels inside it, ink counts as the letter's only where three quarters of
   its prints have it: in heavy type the mean of the letters that stand there left slivers at the cut. Half of the
   prints beside each neighbour (or beside none, at a word's start) must have it too: the Missale's j mostly follows e
   and ú, whose strokes stand at the same distance, and it carried a piece of them.
   On the canvas, rows beyond the print's line box (plus 0.05 x-height) are paper: averaged, the lines above and below
   left a faint band, which stage 7 then drew along the baseline of the line above. The glyph is the component with most
   ink between the median cut lines, plus components (accents, the dot of i) whose centre lies over it. It is enlarged
   four times and potrace turns it into curves, which become CFF outlines in font units (1000 per em, x-height 460).
   At the canvas's own size potrace follows the pixels: it needed a corner threshold (`alphamax`) of 0.5, which left
   the outlines faceted; enlarged, its default of 1.0 keeps the serifs.
   Before that, letters are made whole (`stages/font_loop/letter_wholeness.py`). Published fonts agree on how many
   pieces and holes a letter has; of the letters built from 8-page samples of 36 training books, a fifth had too many
   pieces. Where a scan is pale, a hairline falls below half darkness for part of its way and the letter in two. Such
   parts are joined along the darkest path between them, by a stroke with as much ink as the mean shows across it; a
   bowl still open is closed where a hole shows at a lower darkness; specks go, and cracks are filled. An accent or a
   dot is joined to nothing. That left 4% with too many pieces. In simulated books the share of prints set with the
   right pieces and holes rose from 0.68 to 0.76 (pale scans 0.33 → 0.39, soft ones 0.84 → 0.91, few prints 0.60 →
   0.74), and the overlap with the true letters stayed as it was.
   The letters are then made even among each other (`stages/font_loop/letter_evening.py`; the rules are in
   [fonts.md](fonts.md)). A letter of an upright font whose stems lean, by up to 3°, is set upright. Capitals, figures,
   tall letters, short ones and those that hang below the line have a height each, told from where most of them end;
   a flat end within 32 units of its height, or a round within 24, is moved onto it, and the letter between its ends is
   stretched with it. Flat feet by the baseline stand on it, and rounds reach 5 to 22 units past the flat ends. Small
   bumps in flat ends are pressed to a fifth. Which ends are flat is known for the Latin letters, and measured on the outline
   for others: worn feet can look round. An accented lowercase letter gets the plain letter's body under its own accent,
   if the two are of one height within 40 units and of one width within 90: the end of a hairline may be lost in one.
   On books printed and scanned by the simulator, the letters' ends lie half as far from the true font's as before (the
   median: Old Standard 2.8 → 1.1 units, Theano Didot 2.7 → 1.0, a condensed face 2.2 → 0.6, italic 2.8 → 1.0). A face
   whose own feet are uneven loses its unevenness: IM Fell, copied from prints of the 17th century, 2.4 → 6.1. Sixteen
   published fonts pass nearly unchanged: their median letter moves by 0 to 5 units. Fraktur, which stands on points,
   is left out until that is measured.
4. **Space.** Every word gives one equation: its measured ink width equals the sum of its letters'
   ink widths plus their side bearings between them. Least squares (with a pull toward equal bearings
   on symmetric letters and toward a tenth of the x-height for rare ones) gives each letter's left
   and right bearing. It is solved five times, words that lie far off the last solution counting for less: letters cut
   in the wrong place had given one face a full stop wider than its own width. The median remainder per letter pair
   becomes a kerning pair where it is large, though at most 0.3 x-heights, and its prints agree on it. The space is the median word gap less the bearings around it.
   Letters whose outlines would still stand nearer than 15 units are kerned that far apart
   (`stages/font_loop/letter_gaps.py`): in published fonts next to none do, but where ink had spread up to a fifth of a
   book's pairs touched.
5. **Ligatures.** Letter pairs often cast as one sort (fi, fl, ff, ffi, ffl; Fraktur ch, ck, tz and
   long-s pairs) are averaged first as pairs. A pair whose averaged glyph is one joined piece of ink
   becomes a ligature glyph, which the font's `liga` feature substitutes for its letters (so the text
   keeps the letters), and its prints leave the single letters. A letter then seen too rarely on its own
   (German c, nearly always in ch or ck) is built from its prints inside ligatures, clipped to its cut,
   since the font needs it for the substitution to apply. On a 6-page Fraktur book the joined ch, ck
   and ſſ raised the line ink IoU from 0.486 to 0.499. (Fraktur ſt and tz are separate in that face.)
6. **Write.** fontTools writes an OpenType CFF font to `stages/04-font_loop/fonts/<style>-pass<n>.otf`
   with its name, metrics (x-height, cap height), kerning and ligature features.
7. **Place** (`stages/font_loop/letter_positions.py`). Every print's glyph origin in the font is written to its `Glyph.origin`
   (a ligature's on its first letter), and the baseline it stands on to `Glyph.baseline`; stage 7 takes the type's size and spacing from them.
   Metal type stands unevenly, by about 0.02 x-heights up and down and along the line. Those differences are printed,
   not mismeasured: the left and the right half of a letter, measured apart, agree on them, and so do its upper and its
   lower. So a letter stands where it measured, unless it measured wrong (a thin l aligned onto the stem of the i beside
   it), which makes a line dance:
   - up and down, a letter that lies more than about 0.06 x-heights off the level of its word is brought back to it.
     Words have heights of their own, red ones being printed by themselves, but share the tilt of their line;
   - along the line, type does not overlap, but may stand wide, as between the syllables of chant. So the most letters
     whose gaps are the font's or wider count as measured well, and the others are put between them by the font's
     advances, plus the word's own letterspacing.

   Holding every letter to its word's level and to the advances looked steadier on a poor scan, but cost clean books
   0.03 to 0.09 of line ink IoU (Michelet 0.871 → 0.788).
8. **Move to the ink** (`stages/font_loop/line_placing.py`, after the word check). A recognizer cuts pale or touching words
   in the wrong places, and a letter measured from a wrong cut stands wrongly: "Novembris." in pale red half a letter
   too far left. So each line is set once in the finished fonts and held against the page: every letter slides within
   1.5 x-heights of its place to where it explains the most ink, all letters of the line together, in their order and at
   nearly the font's distances. A word moves only if its letters then explain at least 3% more of their ink; all others
   keep their measured places, which are finer. A word whose letters explain less than 60% of their ink even so, its cuts
   being crowded into a part of it, is looked for in its whole box, spread evenly through it and with the font's own
   distances anywhere in it. Each word is compared at its own height and by its own darkness: red words were printed by
   themselves, a little above or below the black ones of their line, and are paler. A word whose letters explain less
   than 85% of their ink where it was measured is also looked for up to 0.9 x-heights higher and lower, and moves there
   if they then explain at least 10% more. It has to fit worse again beyond that height: what fits better and better up
   to the last row compared is print of the next line.
   No letter may move out of its word's box by more than 0.75 x-heights, where other print stands.
   A line whose letters explain less than 85% of its ink is also set in the book's other sizes of the same
   type, and takes the one that explains at least 0.03 more: table entries and dates often measure a size too large.
   A line of fewer than 8 letters tells its size badly, so there it is the other way round: it has the size that most
   letters around it have, in its block or its column of a table, unless its own explains at least 0.03 more.
   A line whose few letters told no size gets the one that explains three quarters of its ink ("V. Glória Patri.").
   Headings in capitals are tried in the same way in each of the book's founts that has their letters, as wide as they
   are printed; and a letter whose font has two shapes for it takes the one that explains more where it stands ("DOMINICA
   XXI." with the X of the text's "xxi"). On those 60 pages headings went from 0.667 to 0.678.
   On 60 pages of the 1852 Missale 1,426 words moved, and the lines' ink IoU went from 0.714 to 0.720 (headings 0.569 →
   0.590, large type 0.582 → 0.614), 365 lines gaining more than 0.03 and none losing as much. Heights and the sizes of
   short lines came later: they set 655 words higher or lower, and 122 lines gained more than 0.03 while 2 lost as much
   (0.778 → 0.780). It takes 15 s there.
   A word whose letters stand on each other's print, less than 0.4 of the font's distance apart, is then laid out anew
   with the font's distances where that explains the most ink, when it explains 0.85 of the word's own there: on the 60
   pages "Postcommunio", "communis" and "Sanctorum" among others, about one word in 2,500.
   Last, the words of three letters or more with a letter that stands on more paper than ink are listed (`loop.json`,
   `words_doubted`), and the report names the pages that have the most: the first to look at. On ten dev books 162 of
   22,260 words were such, 16% of them misread where 1.4% of all are; the others were set in a wrong place. On the 60
   pages they are 81 of 39,481 ("xwv", "Tais", "osténio"). A misread word whose letters look like the right ones ("lorga"
   for "Iorga") is not found this way: the list holds 8% of all misread words.

On the 12 dev pages of Darien, *La Belle France* (21,262 glyphs), stage 4 takes about 55 s
with one page worker and 22 s with eight (`--workers`): the font builder's passes over the pages run in
threads, since OpenCV, which does nearly all of their work, runs outside Python; each pass's per-page sums are added in page order, so a
build is the same however many workers there are. From 100,000 prints on, centring and aligning run in worker
processes instead: their many small steps hold Python's lock, and a print took over twice as long to align
with eight threads as with one. The whole 1852 Missale's three text fonts (787 pages, 1.98 million glyphs) take 239 s
with four workers, 319 s before prints were sorted out by agreement (the correlation inside a letter's cut costs a third
of a phase correlation). A word set in the font from its letters predicts the measured word's ink width within
2.8% (median; 7.2% at the 90th percentile). Known gaps: accented letters with
few prints are noisy; a font has one second shape per letter, so of three cuts under one label (headings beside two sizes of
text) one is dropped; a style that is no typeface at all (the Missale's s1: handwritten notes and misjudged words)
still gets a font, of whatever its prints happen to agree on.

### What the glyph experiments found

The experiment script is `runs/experiments/glyph_probe.py` (not tracked by git). It was run on 12 pages
of a French dev book (Darien, *La Belle France*): 20,550 glyphs, 168 of them misread by Tesseract.
Each glyph is marked right or wrong by aligning the page's letters with gold.

- **Cuts.** Tesseract's glyph boxes are roughly right but drift at ligatures (the "ffl" in
  "siffleur") and at some letter pairs. On worn scans letters both touch and break, so cutting by
  connected ink fails too. What works: cut by columns, move each boundary between neighbours to the
  column with least ink, then re-cut against the letters' average shapes on each pass. A glyph must
  be framed by its cut, not trimmed to its ink, or a sliver of a neighbour shifts the whole shape.
- **Passes improve the clusters.** Over three passes, glyphs fit their letter's average shape more
  closely and false flags fall by about a third (530 to 362) while misreads caught stay level.
- **Misreads are concentrated.** Two systematic confusions are 43% of all misreads: "c" for "e"
  (42) and "," for "." (31). Only 69 of the 168 lie in words the word list rejects; 53 are in real
  words and 52 are punctuation.
- **Average shapes are too blunt; nearest neighbours work.** Average shapes blur the thin crossbar
  that tells "e" from "c", and a letter Tesseract often misreads contaminates its own average.
  Comparing each glyph with its nine most similar glyphs (finer grid, centred on the ink, slightly
  blurred) finds 52% of misreads, including all 42 "c"/"e" confusions, though with many false flags.
- **Corrector rule.** Change a letter only when (1) its neighbours almost all carry another label
  and almost none carry its own, (2) the change makes a word in the word list, and (3) where the
  original word is already a real word, at least 90% of neighbours agree. On pass 3 this changes 56
  letters, 44 of them correctly (79%). The false changes are mostly capitals taken for lowercase
  ("La", "Il") and dropped accents ("où").

### The glyph corrector on the dev books (`glyphs`, on by default)

Built into stage 4 (`stages/font_loop/glyph_clusters.py`) with a stricter rule than the experiment: letters only, no
change of case or accent, only a non-word may become a word, never a real word another real word, a
word printed three times in the book counts as real, and words broken at a line-end hyphen are left
alone. CER on 40 gold pages per dev book, against the same books without it:

| Stratum | Off | On |
| --- | --- | --- |
| French (8 books) | 1.527% | 1.497% (every book better or unchanged) |
| Other Antiqua (en, de, it, da, sv, pt, pl, ca, ro; 14 books changed) | 1.249% | 1.244% |
| German Fraktur | 2.503% | 2.503% |

**Since the first-pass re-cuts (Dec 19)**, the corrector is a clear net gain. On dev-v13's 850 core
pages, rerunning stages 4-7 only: CER 4.421% → 4.404%, 29 books better, 4 marginally worse (Kafka
+0.003, Canada +0.005, an Italian table book +0.010, Vietnamese +0.015 points). A width-and-height
check (a glyph may only become a letter of about its size) blocked more good changes than bad ones
(4.408%) and was dropped. The corrector has been on by default since.

It was first off by default because of false changes, with two causes:

- **The word list misses period spellings and inflected forms.** In Portuguese of 1912, "azas",
  "emfim" and "matto" were right; the modern list rejects them. In German, adjective endings in
  "-em" ("leckerem", "feinſtem") are missing, so "m" becomes "n" ("leckeren"). Then the "non-word to
  word" rule offers no protection. Fix: word lists from the train split's proofread texts, per
  language and period.
- **Shapes are compared at a fixed size, so width is lost.** "m" and "n", "l" and "a" look alike
  once each is scaled to the same box. Fix: compare each glyph's width and height (relative to the
  line's letter height) with those of the letter it would become.

The good changes are the ones the scan supports: "Bölkern" to "Völkern", "Nichtung" to "Richtung",
"gefommen" to "gekommen", "f" to "ſ" in Fraktur, "protundo" to "profundo", "yous" to "vous".

### The initials' fonts (`stages/font_loop/initial_fonts.py`, on by default)

Drop caps are type too: a missal has a few sets of them, used on every page. The prints of each design that stage 3
found are averaged, traced and written to a font exactly as the text's letters are. Designs of one height (to within 6%)
make a face, `initials0`, `initials1`, ...; a letter with a second design of that height goes into the next face, and the tail
of a Q or J does not count as height. Every print gets its face, origin and baseline, stage 6 finds the ink it is printed in and takes it out
of the page's decoration image, and stage 7 sets it as text just before the word it begins. These stay in the
decoration image, as printed:

- prints that a word reaches into ("IN" set so close that the N is in the I's box), or unlike their design's average;
- designs with fewer than three prints, or drawn in more than 60 pieces, which are pictures.

On 40 pages of the Missale of 1852, 281 drop caps and ornaments in their place were found, 197 of them prints of 20 designs with
a letter; 182 are set as text in three faces, red and black as printed, and the fonts take 3 seconds to build. One design of three
prints has the wrong letter (an I run together with the N beside it, taken for T), but those prints stay images.
`--set font_loop.initials=0` leaves all drop caps in the image.

### Accents that the readers do not know (`stages/font_loop/accent_marks.py`, on with the glyph corrector)

Both readers are nearly always right about á, é, ó and ú, but Tesseract has no ǽ, and fête misses a third of those in the
1852 Missale: "quæsumus" stood there 189 times beside 827 "quǽsumus". After the last pass, before the fonts are built,
the strip from 0.95 to 1.95 x-heights above each letter is compared with the mean strips of the typeface's plain and
accented prints of that letter. On 130 Missale pages the two stand 15 times their spread apart for æ, and 10 to 12
times for a, e, o and u. Where at least a tenth as many plain letters bear the mark as were read with it, and 2% of the
plain ones, the readers do not know the letter, and those prints get it. So 147 æ of 2,318 became ǽ on these pages, all
of the 41 nearest the bar rightly. For a, e, o and u it is 0.1 to 0.3%, and there the ink above is of the line above, a
rule or dirt. On 98 benchmark books it acted on one at first: 17 r become ř in a Czech book ("Trebíč" → "Třebíč"), all
rightly. Read again with better boxes, two more had letters changed. In a Polish novel 96 e become é, rightly as far as
looked at, and its errors fall from 70 to 28. In Pataky's dictionary 85 a became ä, all wrongly: its headwords are larger
than their lines, and reach into the strip themselves. A letter whose strip is dark right above the x-height, by 0.25 more
than its typeface's plain letters are, is therefore left alone (2026-12-23).
Marks below a letter (ç, ț, ę) are not looked for, nor is i, whose dot is in the way.

### ℣ and ℟ (`stages/font_loop/versicles.py`, on with the glyph corrector)

A versicle and its response are marked by V and R with a stroke through them. Both readers give the bare letter, or W.
The prints of a V or R that stands alone before a point are laid on the same typeface's capital from the beginnings of
words. When they add at least 1% to its ink, and lack no more than a quarter of that elsewhere, they are the sign; then
each print is told from the letter by the stroke's own pixels. On 130 Missale pages the lone V adds 7.2% and lacks 0.1%,
the R 1.7% and 0.1%; lone S, N, I and B differ by nothing. 340 of about 363 signs are found, and none of the plain "V."
and "R." became one; most of the missed ones are a page of small blurred print. It changes nothing in 98 benchmark
books, none of which has the signs.

### The word check (`stages/font_loop/word_check.py`, on when fonts are built)

The glyph corrector votes on one letter at a time, and cannot turn "rn" into "m" or decide between two real words.
Once the fonts are built, the word check takes whole words:

1. **Other readings.** `letter_confusions.py` lists the letters recognizers read for others, by script ("c" for "e", "m" for
   "rn", "c" for "c'"). It is counted on train books alone:
   `cassiodorus bench --name NAME --split train --pages 8`, then `cassiodorus confusions NAME`.
2. **Likely ones.** A reading is tried when the book prints it at least three times as often as the word that was read;
   being in a word list counts as one print. Words read with a confidence of 0.95 or more, single letters, and
   the parts of a word split at a line's end are left alone, and so are numbers. Where the second reader's word took
   the place of another that Tesseract had read (`Word.find_first`), that one is tried too, whatever the confidence.
3. **The scan decides.** The word's own ink is cut from the page: pieces that run in from the lines above and below,
   from the words beside it or from a rule are left out. Each reading is drawn in the font of the word's style at
   20 pixels per x-height, and its columns are matched with the scan's, a little stretch allowed. The word
   changes when another reading is nearer by 5% (10% from a confidence of 0.9), or by less the more often the book
   prints it, but never when it is farther. A reading that only takes an accent away must be nearer by 20%: that is the
   direction in which old spellings ("cêra") would be modernized. The new letters take the place of the old ones by
   their widths.
4. **Between the two readers.** Where they differ, fête is right seven times as often, so Tesseract's word returns only
   for a reason that the two are known to give. It must have been read with a confidence of 0.7 or more. If the words
   differ in accents alone, or in a figure read as a letter ("1." and "l."), its word must be nearer by 8%; if they
   differ in other letters, it must stand in a word list where fête's does not ("cloaks" and
   "eloaks"), and be at most 10% farther. Accents that only Tesseract saw return so, never those that only fête saw.

On 28 training books (8 pages each) the readers differ on 1,090 words of which one is right: fête's 956 times,
Tesseract's 134. The rule mends 48 of these and breaks 6, about the same on either half of the books; the error rate of
13 books fell and none rose (all pages 2.707% → 2.692%). On dev, with a doubled letter beside initials gone too,
0.657% → 0.649%: 21 books better, 4 worse, the most by 0.012 points.

With the fonts built, against the same runs without the check (2026-12-22):

| Books | CER without | With | Books better, worse |
| --- | --- | --- | --- |
| dev, 836 core pages | 3.473% | 3.441% | 38, 1 (by 3 characters) |
| the 18 new books, not used to set the limits | 5.867% | 5.838% | 15, 2 |

The worst is a Sicilian-Italian dictionary (15 characters), where nearly every word is rare. On the whole Missale of
1852 the check takes 22 s with 4 workers, needs no memory beyond the book, and changes 2,381 of 361,428 words. Of 84
changes drawn at random and read against the scan, 67 were right, 1 broke a right word and 16 changed one misreading
into another (a ℟ read as letters, "hoec" into "hoe" for "hoc").

What the numbers behind it say (dev books, words judged against the gold):

- Neither half is enough alone. Counts without the font broke more words than they mended (56 against 34 on 15 books,
  below a confidence of 0.9), and by shape alone nearly one correct word in ten loses to some other word.
- Stray ink was the largest source of wrong changes: it made words look wider, and the wider reading won ("Dómine" for
  "Dómini"). Leaving it out took the check from 238 words mended and 52 broken to 365 and 50.
- Readings that add or swap an accent are the surest (88 mended, 2 broken: "juž" → "już", "incît" → "încît").
- The size at which words are compared, the blur and the stretch allowed hardly matter. Weights fitted to shape, counts
  and confidence did no better than these limits on books left out of the fit.

Changes are listed in the stage's `loop.json`, under `words`.

## Stage 5: Structure

`stages/structure/page_furniture.py` marks page furniture so it is kept out of the running text. Lines are first grouped
into rows. A short row set off above the text near where the book's pages usually begin is marked as
either:

- a **page number**, when it is a number;
- a **running header**, when it holds a page number at one end or between dictionary guide words,
  or when it is in capitals in a book where at least 30% of pages begin with a short line in
  capitals.

At most two rows at the top and two at the bottom are considered. Numbers standing alone in the margin
beside the text are verse or line numbers. A mark on the paper read as a line (signs only, or one or two letters read
with less than 0.6) counts for nothing at the top: between a header and the text it filled the gap that sets the header
off, and three dev pages had theirs in the text.

A header whose page number was misread ("72" as "n") reads like any short line, and a dictionary's guide words carry no
number at all. The book shows where its headers stand: when at least 30% of the pages with a header, and three, have it
at the height of this page's top row, and the row is set off from the text, it is a header whatever was read there. This
begins after the first page with a header, since title pages stand before it. A header read in pieces is one when any
piece reads like one.

At the bottom, a short row set off below the text is a page number, a catchword (one word) or a **signature mark**, and
the last only when it is written like one: it ends in a sheet number of at most three digits ("Krafft, Lehrb. d. Landw.
III. 11") and does not begin like a note, or it is at most four characters long ("B 2"). What ends in the lowest 3% of
the scan is a label of the library or of who made the scan, and stays out of the text too (of these rows on dev, the
printed ones end above 96% of the height and the labels below 97%). Above such a label, or a longer one, only a page
number is looked for. Anything else is text: the last words of a paragraph,
a note, the date under a foreword. Before, every such row became a signature mark: of 156 on dev nearly all were labels
and 11 were text. Dev without Pataky 1.343% → 1.329%, no page worse; the new books 5.743% → 5.732%, one page worse by 7
errors and one by 1.

**Order.** Layout sometimes reads a block before one that stands above it in the same column. `stages/structure/reading_order.py`
puts such blocks right: of two blocks about equally wide and over each other, the upper one comes first. Blocks side by
side keep layout's order, and so does a block across two columns: moving those spoiled a newspaper (0.87% → 4.49%). Two
dev pages and four of the new books' changed, no book got worse (dev 3.453% → 3.447%, Marinetti 1.38% → 0.61%).
Before that, lines that layout tore in two are made whole (`join_split_lines`): a block of one line that stands inside
another block, level with exactly one of its lines, about as high, and at most two line heights beside it. Left alone,
the piece is read before or after the whole column. A side note stands outside the column, a table's figures farther off. Nothing is joined across a printed upright rule.
A block that another one of its column stands between is cut apart too: layout made one block of the first lines of a
page of Krafft and a speck at its foot, and read it last.

**Columns that go on past a figure** (`stages/structure/interrupted_columns.py`). Layout reads a page in columns by sections: where a
figure or a heading cuts one column, first what stands above it in all columns, then what stands below. Often the text of
each column just goes on below ("...eine der beiden Teile ein-", figure, "treten muß"). The text says which it is: each
joint of two blocks is scored (a hyphen before the rest of a word that the word lists know +3, before another small
letter +1, before a capital -2; a small letter after an unfinished sentence +1, after a full stop -1), and two sections
are read as one, column by column, when that scores at least 2 higher. Tuned on training pages. Of 1,911 training pages
it changes 6: four got better (11,584 → 781 errors: Röll, a Polish encyclopedia, a newspaper), none worse. It changes none
of the 937 dev pages.

Numbers under each other can also belong to the text: the page numbers of a table of contents, the figures of a table.
Line numbers count lines, so they never stand on neighbouring rows, nor rise faster than the lines between them. A
column of three or more numbers that mostly does either is text, and each number goes into the row it is printed on
(layout often reads such a column as blocks of its own). The distance between rows is taken inside each block, since the
rows of two columns may lie between each other. Before, a contents page of the Fraktur book Krafft lost all of
its 82 page numbers this way. On dev four books got better and none worse (core 3.441% → 3.426%); verse numbers stay out.
Of the new books only a page of trade tables changed. Its score got worse (the core 5.731% → 5.745%), since its
transcription gives the tables in another order, but 27 of the 28 numbers moved are now on the row they are printed on. The
other crossed a printed column rule, which this stage does not see yet.

`stages/structure/side_notes.py` finds **side notes**: narrow regions of letters that stand clear of the text column,
level with it. They are typed as marginalia and read just before the paragraph they stand beside. Layout had put them
after all of the page's text; on dev an Italian book of statutes went from 9.41% to 2.70% CER, and the core from
3.886% to 3.798%. On photographed pages whose lines layout tears apart, a torn-off half of a line can pass for one (the
Vietnamese dev book: 16.1% → 16.4%).

Paragraphs, headings, footnote links and line-end hyphens are not yet analyzed as structure.

## Stage 6: Assets

Figures, and regions kept as images, are cropped into `out/images/` (`stages/assets/crop_assets.py`): from the
master, turned and scaled as stage 1 did it, when the scan is in color (`stages/assets/page_color.py`), else from the
cleaned grayscale image. The page's paper is made white as in stage 1, channel by channel, wherever the page is
stained or in shadow, except on a page that shows none (a dark plate to its edges). The decoration layer of stage 3
keeps its transparency and gets the page's colors.

**Inks** (`stages/assets/ink_colors.py`). Rubrics are red in liturgical books, and the finished book has to show it:

- Each letter's color is measured against the paper of its own line, since scans have color casts and paper
  yellows, and compared by hue and strength (Lab a and b) with the ink most of the book is printed in.
  An ink's color is that of the letters' darkest pixels, since the fonts are set in solid ink: with the soft edges in
  the mean the Missale's red came out paler, (222, 60, 62) for (221, 43, 46).
- Letters 30 or more away from it are gathered by hue into the book's few other inks; an ink needs 20 letters. All
  words in an ink get exactly the same color, and the usual ink is written as black.
- An ink reaches from its commonest hue to where its letters end or those of the next ink begin, 30 to 60 degrees to
  either side. The Missale's red spreads over 20 degrees, a breviary's of 1888 over 90, which a fixed reach of 30 cut
  into a rose and an orange.
- The rest of an ink can be paler: a letter is in it from halfway between its own page's black and that ink. On a page
  of thin red print on yellowed paper (a breviary of 1888) this marks 637 letters instead of 271; on 14 pages of
  two missals with strong reds, no letter changed.
- A word may change ink once: after its first capitals, signs or figures ("Deus" with a red D), or where two words were
  read as one ("Ps.Beátus"). Else it is in one ink, by the average over its letters: a thin letter or a full stop alone
  shows too little ink to tell. On 37 pages of the breviary 591 words had letters on both sides of the limit, and
  107 change ink now, nearly all of them words with a red capital.
- A sign in another ink that was read into the word after it is a word of its own: in the Passions of a missal a red C, S
  or † says who sings ("CRespóndit" is "C Respóndit"). It is one when what follows begins with a capital and the book
  prints it elsewhere as a word; so "PAramenta", a drop cap read as a letter, stays whole. In the Missale 40 are parted,
  33 of them rightly; the other seven are misread drop caps ("DRæsens" for "Præsens").
- A gray scan, or a book in one ink, is written without colors.
- Drop caps count as words of one letter, so a red initial is set in the same red as the rubrics.

On 9 pages of an 825-page missal, 23,097 letters fall into two groups: nearly all within 10 of the usual ink or
beyond 55, with 61 in between. In 21 dev books in one ink that were scanned in color (about 150,000 letters), none
reaches 30; of the 40 past 20, 39 are in photographs under uneven light. How often a word gets the wrong ink has
not been measured: that needs pages marked by hand, from a public-domain book with red print.

## Stage 7: Emit

- **ALTO 4** (`stages/emit/alto_xml.py`): one XML file per page with regions, lines, words, glyphs, confidences
  and the processing record. ALTO keeps color with the font (`FONTCOLOR`), so a style has one entry per ink.
  The image it names is the cleaned page (`pages/NNNN/gray.png`), which its positions refer to. Until 2026-12-22 it
  named the scan, which stage 1 turns on about 30% of pages: words then lay up to 4.7 mm beside the print.
- **LuaLaTeX** (`stages/emit/latex_page.py`): one PDF page per scanned page at the same size. The rebuilt fonts carry the
  book's letters with their spacing, kerning and ligatures, so LaTeX sets the text as the printer did, and the `.tex` file
  can be read and corrected: no letter, word or line is placed by hand.

  **Blocks of text** (`stages/emit/latex_blocks.py`). A column of lines is one box (`\cebox`) with its measured place and width,
  its type size and its leading. In it stands plain text with the book's line breaks (`\cebr`), and TeX justifies the
  lines. How a line stands between the edges that several of the column's lines share says what it is: justified, the last
  of a paragraph, indented (`\ceindent`), beside a drop cap or a picture (`\cehang`, `\cedrop`), centered, set right. Lines
  that begin and end at the same places beside a picture are a justified block, not lines set right; a line centered beside
  one is centered in the room that is left. Where most lines of a column share their middle but not their edges, as on a
  title page, all of them are centered and the widest tells the box. Each size of type in a column has its own leading. A line more than a fifth of
  the leading off its place begins a paragraph, unless the next line is back in place and it was only measured a little
  off; `\vskip` makes up what the leading does not. A title over two columns has a box of its own, as wide as it is: in the
  first column's box it was squeezed to half its width. A line that fits two columns equally well, as a heading of the
  second does when the first begins with such a title, goes to the one whose last line it stands under. A gap after a sentence is a double space where the printer made it one (`\cegap`: it stretches with the line's
  other spaces), one three times as wide as the others an `\hfill`
  ("Introitus.     Ps. 33."); in lines that are not justified, words stand as far
  apart as in the book (verse is often set wide), and clearly wider gaps are kept (`\hspace`), so that the syllables of a
  chant stand under their notes. Words printed with their letters apart have a wider face of their font,
  capitals in a narrower or wider cut (less than 0.85 or more than 1.2 times the width) are scaled. A line that would not
  fit even with narrow spaces is scaled to its width (`\cefit`), as is all text in a font that was not rebuilt.

  *The type's size* comes from how far the letters of its words stand from each other, compared with the font: on 115
  pages of the 1852 Missale the height of the letters gave 10.1 to 10.5 pt for lines of one type, their distances a steady
  10.3, and with that size letters stand a third nearer to their print within a word (0.22 pt in the middle, 0.31 before).
  Spacing every pair of letters anew gained almost nothing more. Lines within 6% of one size are of one type, which is the
  same in the whole book; a page that was photographed from nearer or farther is scaled as a whole (five of 12 pages of
  one dev book by about 4%). Where the words do not tell, the size comes from the ink height of x-height letters (a, c, e, m,
  n, o, ...): one per block, the median of its lines, and a line keeps its own only where enough letters show one that
  clearly differs. A line in capitals has none; from five letters on it is measured by its font's capitals.

  *How near this comes to the print:* over 45 dev books (12 pages each) half the words stand within 0.8 pt of their print
  sideways, and in the middle book 98% within 5 pt. Until 2026-12-23 every letter was set at its measured place: pixel for
  pixel nearer, but lines wobbled, readers of the PDF found torn words, and the Missale's sample pages took ten times as
  much `.tex` that nobody could edit.

  **The baseline** (`shared/model/line_measures.py`) of a line, which its box and the font builder use, is where the letters
  stand: a line fitted through the feet of the line's flat-footed letters (i, k, l, m, n, r, u), since Tesseract's baseline
  sits up to 6 px below the ink and tilts by up to ±5 px end to end, differently on every line. Only feet that most of the
  line's letters agree on count: a letter cut with ink of the line below tipped the whole line ("passióne, nobis
  profíciant" in the Missale). A slope that is neither level nor Tesseract's has to hold 8 more letters for each x-height
  by which it tips the line's ends. Where a line has 10 feet or more over most of its width and a quadratic fits them
  clearly better than a straight line (F > 10), the baseline is that curve: a page that curls into the gutter bends its
  lines. 96 of 222 English dev lines curve (by 3 px in the middle, median), 137 of 471 French, 8 of 163 Fraktur. In print
  they were straight, and so they are set.

  **Fonts and languages** (`stages/emit/latex_words.py`). Font, size, language, direction and ink switch wherever a word or part
  of a word does: directions use LuaTeX's `\textdir`, languages use polyglossia. French is declared with polyglossia's
  `autospacing` and `autospaceguillemets` off: it put a space of its own before ; : ! ?. Words are set in the font stage 4
  rebuilt for their style (words without one take the body style's when its script matches); a letter the font lacks, with
  its accents, is switched to FreeSerif (Italic, Bold). LuaLaTeX loads the current font afresh at every new size, and
  FreeSerif takes 10 MB each time, so each box names its rebuilt font before its size, and no font carries a fallback of
  its own: the whole Missale had passed 15 GB at page 400. Otherwise text is set in FreeSerif, which stays the main font
  either way, since polyglossia checks that it covers every script the book's languages use.

  **The text in the PDF** (`stages/emit/latex_fonts.py`). XReader, Evince and other readers built on poppler do not use
  the order in which a PDF holds its text: they work out words, lines and columns from the letters' places, their
  advances and the font's size. Text given beside the letters (ActualText) does not help: a selected word that has
  it is painted as an empty box. Poppler takes words less than 0.7 to 1 font sizes apart for neighbours in a column, and
  lines up to 1.5 font sizes apart. The Missale's columns stand 0.5 apart and its lines 1.0, so the copies of its fonts in
  `out/latex/fonts/` get two thirds of their true size as their nominal one, with glyphs half again as large (`Scale` in
  the `.tex` file, whose sizes stay true). What is still missing between the columns is the paper beside the first and the
  last letter of each line: in such a book these have forms that leave it out, which a few lines of Lua (`margins.lua`)
  put there when TeX has broken the lines. The letters stand where they stood. A letter printed in its font's second shape
  (`Glyph.variant`, a small capital) has a character that the PDF gives as the letter it is.

  The document names its images and fonts from its own folder, so `out/` can be moved or sent whole.
  Figures and image fallbacks are placed at their boxes, and rules are drawn as lines under them, in their ink. Each
  page's picture sits in a box of no height, so TeX never breaks a page itself and the PDF has exactly one page per
  scan. The `.tex` file is written but not compiled by the pipeline: `cassiodorus typeset WORKDIR` does that, or `lualatex book.tex` (not
  `luatex`, which is plain TeX without LaTeX).
- **Tables** (`stages/emit/latex_tables.py`) are LaTeX tables (`tabular`, with the `array` package) of the printed size:
  every column has its measured width and every row its measured height, so an entry can be corrected, added or taken
  out without moving the rest. In its cell an entry stands at its measured place, set like any line; a heading over
  several columns is a `\multicolumn`, one printed sideways is turned. The rules that run along the table's rows and
  columns are the table's, at their measured place, length and thickness and in their ink, and take no room; the page
  draws the others. The commands for this (`\ceat`, `\cerow`, `\celevel`, column types `E` and `U`) are explained at the
  top of the module and are in the preamble only of books with tables. The contents of each table are also written as
  data (`stages/emit/table_csv.py`): `out/tables/p0012-table0.csv` has a row for each row, as printed, without leaders.
- **Quality report** (`stages/emit/quality_report.py`): every flag raised along the way, per page and region.
- **Ink check** (`stages/emit/ink_check.py`): the last step. It gives every piece of the ink of the black-and-white page
  images to the finished book's words, to its image files (which it opens: an image that was never cut holds nothing),
  to the drop caps that have a font, to the drawn rules, to the dirt stage 3 set aside, or to the specks. What is left is missing from the
  book. The report's `ink` section says whether the book is `complete`, the shares of the ink, and per page how many
  pieces are missing and where the largest stand (where an image shows a piece only in part, the rest counts as one: a
  rule that touched the frame of a page was once lost unseen); `crowded_words` lists words over far more print than they say, whose
  text is doubtful though their ink is held. When ink is missing, `cassiodorus run` says on which pages and ends with
  exit code 3. The check sees the page as stage 1 left it, so it cannot tell when the clean-up there took print away,
  and it does not judge whether words were read right.

**Corrections** (`stages/emit/rule_corrections.py`). Up to here the book model says where things stand on the scan. The LaTeX is
made from a copy in which small faults of the press and the scan are mended, as the Scope section asks. So far these are
the printed rules. Each is measured again in the gray image, by the darkness across it: in the black-and-white one a
hairline is two or three pixels thick, and the frame of the 1852 Missale came out twice as heavy as printed. Rules that ran
together there become two again, pieces of a worn rule are joined, those within 1.5° of level or upright are made so,
corners are closed, the two halves of a double rule end together, and thicknesses that lie close together are made one.
Of the Missale's 19,201 rules 10,667 were off level by more than 0.25 pt, by 5 pt at most, and none is now; the usual
thickness goes from 0.62 to 0.32 pt; and ends of double rules lie more than half a point apart in 13% instead of 72%.
It takes 15 s for 825 pages. ALTO and the check of the ink keep the scan's places. The report's `corrections` section
(`stages/emit/correction_summary.py`) lists the rules that were farthest out of level and the pages that moved farthest, the
largest first, so that a wrong correction shows.

**Edges and lines of text** (`stages/emit/latex_blocks.py`). A column's leading is the middle of many pairs of lines far from each
other, and its place is fitted to all its lines, not to the first alone. Columns above each other whose edges differ by less
than 0.2 em share those of the longest. Lines of columns side by side are not brought to one level: they miss it by 0.3 pt
in the middle, as far as can be told in the print too.

**Page size and margins** (`stages/emit/page_margins.py`). Pages lie a little differently on their scans and are cut to slightly
different sizes. In the finished book every page has the book's usual size (a folded plate or a cover that differs by more
than 8% keeps its own), and all that is on a page moves together to where print usually stands on that side of the book. The
page's rules, the edges its lines share, its running header, its first and its last line vote on the step; pages with nothing
in common with the others move as their neighbors do. Nothing changes its place against the rest of its page. Judged by
things that took no part in the vote, the usual distance from the middle falls from 2.6 to 1.0 pt at the right edge of the
text (62 book sides of the dev books), from 1.8 to 0.5 pt at the running header (37), and in the Missale from 2.9 to 0.3 pt
at the outer rules of the frame. The Missale's frames are not all equally high (540 to 552 pt), so their heads line up and
their feet do not.

**Finished pages** (`stages/emit/finished_pages.py`, `cassiodorus typeset WORKDIR`). The ink check asks whether the book model
holds all ink; it cannot see what LaTeX makes of that. `cassiodorus typeset` makes `book.pdf` and lays every page on its scan,
the scan moved as the page was for its margins. What has no counterpart within 2.4 pt is *displaced* when the same print stands
up to 14 pt aside or 9 pt above or below, else *missing* from the page or *added* to it; dirt and pieces smaller than half a
letter of a heading do not count. `out/report/finished-pages.json` lists the pages by kind, the worst first, with boxes in
points. It takes about a minute for 825 pages, after LuaLaTeX's six. The exit code is 3 when print is missing.

## Measuring

Every `cassiodorus run` writes each stage's time and peak memory to `run.log` in its work folder. Run a
change to stages 3-7 on a whole book as well as on the benchmark's 12-40 page samples: memory and time
that grow with the book do not show on a sample.

`cassiodorus bench --from N --same-as RUN` reruns only the later stages on copies of another run's work
folders, and `--typeset` also compiles the pages and looks for each word of the scan near its place on them
(`offline/evaluation/typeset_check.py`): how well its letters fit once laid on their print measures the rebuilt fonts, how far
they stood from it the setting. Until 2026-12-23 it compared lines where they stood ("line ink IoU" in this file and in
status.md); figures from before and after do not compare. Experiments on stages 1-3 run faster with
`--set font_loop.fonts=0`; compare only runs that agree in it, since the word check changes the text.

`python -m cassiodorus.offline.evaluation.typeface_comparison REBUILT.otf REFERENCE.otf` holds a rebuilt font against another font
at the same x-height: proportions, stems and hairlines, and letter by letter the outlines (ink shared, weight, shape,
rounded corners), widths and side bearings, with the letters missing or mistaken. `--work WORK --style s0` also holds
both against the letters on the book's own pages, and `--picture OUT.png` draws them side by side. The nearest free
font for a book is in `corpus/typefaces.csv`, but a revival is a redrawing: only a page set in a known font shows
what the font builder itself changes.

`python -m cassiodorus.offline.evaluation.font_simulation FONT.otf --text TEXT.txt --out FOLDER` makes such pages and measures it:
text set in the font, printed and scanned in ten grades (clean, worn, soft, low resolution, black and white, too much ink,
too little, few pages, many misread letters, red print), labelled with the mistakes stage 3 makes, rebuilt, and every
letter held against the true one. `--second FONT.otf` sets 28% of the text in another cut. "IoU" is the ink the median
letter shares with the true one, "worst" the worst tenth's, "whole" the share of prints set with as many pieces of ink and
of paper as the true letter. A change to the font builder should gain there and on real books: simulated soft scans once
asked for thinner letters than real ones have.

Since prints are sorted out by agreement and cut at solid ink (2026-12-23), over 13 kinds of book each (the ten grades
and three with several cuts):

| Letters of | median IoU | worst tenth | whole |
|---|---|---|---|
| 7 fonts it was developed on | 0.879 → 0.911 | 0.584 → 0.730 | 0.61 → 0.70 |
| 6 fonts it was never tuned on | 0.879 → 0.918 | 0.576 → 0.742 | 0.62 → 0.73 |

Line ink IoU on six dev books: Drude 0.714 → 0.756, Keller 0.757 → 0.792, *Church and State* 0.832 → 0.864, Darien 0.774 →
0.793, Marinetti 0.793 → 0.842, Colón 0.817 → 0.860; and on six more that no choice was made on: Kafka 0.754 → 0.763, Mayer
0.733 → 0.767, Pataky (Fraktur) 0.650 → 0.705, Le Cid 0.824 → 0.869, Garibaldi 0.809 → 0.844, Nam Kỳ 0.583 → 0.615. In the
1852 Missale, words of the main font against the gray page cut at half darkness: 0.845 → 0.878, the worst tenth 0.672 →
0.768.

`--typeset` scores against the black-and-white page, where sharp gray scans get
up to a quarter more ink than half way between paper and ink (Kafka 1925: 24%), so there it prefers a font that is too
fat; `typefaces` reads the gray page.

`cassiodorus bench` runs stages 0-5 on gold pages of corpus books and scores body text and page
furniture separately with strict and adjusted character error rates; "perfect" means zero adjusted
errors. Gold is the text printed on the page, so `offline/evaluation/gold_text.py` drops what a transcription adds: notes
by Wikisource's editors (under the heading "Anmerkungen (Wikisource)"), the part of a footnote printed on the next page
(German Wikisource marks where it turns), and the DTA's repeats of a footnote at each of its marks and the names its
editors put over the entries of a lexicon (a heading of nothing but `<supplied>` text). Pages whose
transcription says it leaves something out (an empty TEI table, a `gap`, a passage kept on another language's
Wikisource) are not scored: what we read there would count as errors. Until 2026-12-22 they were, 12 of the 850 core dev pages with 13% of the errors:
a core CER of 4.405% then is 3.894% now. Work happens on the dev split; the test split is scored only at checkpoints. See the README's
Corpus, Training and Scoring sections.
