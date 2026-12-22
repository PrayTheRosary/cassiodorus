# Status and next steps

Handover, 2026-12-22. Read this before picking up work; [pipeline.md](pipeline.md) has the details.

## Where things stand

- Code is grouped as `shared/`, `stages/` and `offline/` (see pipeline.md). `cli.py`, `pipeline.py`
  and `tools.py` stay at the top level.
- **Font builder.** Stage 4 with `--set typography.fonts=1` rebuilds the book's typefaces. Line ink
  IoU between our render and the scan (dev):

  | Book | IoU |
  |---|---|
  | English | 0.822 |
  | French | 0.778 |
  | Fraktur | 0.834 |
  | Missale | 0.804 |
  | Le Cid | 0.861 |
  | Colón | 0.855 |

  The large gain came from re-cutting glyph boundaries in pass 1 (`stages/typography/glyphs.py`,
  `FIRST_RECUTS`).
- **Glyph corrector**: on by default since 2026-12-19 (`--set glyphs=0` turns it off). Dev core CER
  4.421% → 4.404%.
- **Word check** (2026-12-22): once the fonts are built, doubtful words are set in them and held against the scan
  (`stages/typography/wordcheck.py`; `--set typography.check=0` turns it off). Dev 3.473% → 3.441%, the new books 5.867% →
  5.838%, 2,381 words changed on the Missale. It only runs with `typography.fonts=1`, which is off by default. Next for it:
  a second round over the changed words ("hoec" → "hoe" → "hoc"), readings with two errors, more lost apostrophes, and
  whether fonts rebuilt from the corrected text are worth another pass.
- **Models release** `models-v1` is published on GitHub; a fresh clone sets up `models/` with
  `cassiodorus fetch-models`.
- **Architecture review (2026-12-21)**, commits 086a7a2908 and 729671fbf9: whole-book stage 4, exact cache
  keys, `run.log`, `bench --from` and `--typeset`, GitHub unit tests, `tesseract.py` and `fonts.py` split
  by job. The eight stages, the JSON document model (825 pages load in 25 s and 2.1 GB) and Python stay.
- **Measuring:**
  - Fonts: the lab scripts in `runs/fontlab/` (git-ignored). `exp.sh NAME SED` runs the three dev
    books; `bookcheck.sh` and `full.sh` run other books and the Missale.
  - CER of later stages only: `cassiodorus bench --name NEW --same-as OLD --from 4` reruns stages 4 on, on
    copies of OLD's work folders. The baseline is `runs/bench/st2-dev`.
  - Fonts: the same with `--typeset --set typography.fonts=1` gives line ink IoU per book.

## Large books

An 825-page book (the Missale, 1.95M glyphs) froze the desktop in stage 4 on 2026-12-19: the glyph
corrector held a 9 KB shape per glyph and Linux swapped instead of stopping the run. Since then every
command stops itself (exit 75, finished stages kept) when available memory falls under max(10% of RAM,
2 GiB) (`shared/core/memguard.py`), and stage 4 has been made to fit whole books (2026-12-21):

- the corrector searches neighbours only for letters it may change (8% of the Missale's glyphs);
- glyph images are bytes in one array, and searches run on all `--workers`;
- the font loop stops when a pass no longer improves the match (most dev books: 2 passes, not 5).
- boundaries are re-cut from running sums, and pages are shared among processes (`shared/core/processes.py`).

Measured on 2026-12-21, after which no check is open:

| Stage 4 on the whole Missale | Before the faster re-cut | After |
|---|---|---|
| Pass 1 | 1,187 s | 353 s |
| Pass 2 | 519 s | 173 s |
| Whole stage | 1,747 s | 561 s |
| Peak memory | 7.2 GB | 7.3 GB |
| Mean match after each pass | 0.5184, 0.5188 | 0.5184, 0.5188 |
| Letters corrected | 251 | 252 |

Both runs shared the machine with benchmarks, so the times are rough.

- Dev core CER with glyph images as bytes and the faster re-cut: 4.405%, as before; no book got worse.
- The new stopping rule stays: mean line IoU over six books is 0.819 under both rules, and no book differs by more
  than 0.001.
- Don't run a full recognition benchmark beside a whole-book run: the memory guard stopped the Missale that way.

With rebuilt fonts (`typography.fonts=1`) the whole Missale takes 31 minutes from PDF to LaTeX (2026-12-22, 8 workers,
nothing beside it; `runs/missale-final`):

| Stage | Time | Peak memory |
|---|---|---|
| 0 and 1, ingest and preprocess | 58 s | 1.1 GB |
| 2, layout | 589 s | 2.5 GB |
| 3, recognize | 222 s | 3.0 GB |
| 4, typography (1,923 s the night before, 1,285 s beside a benchmark) | 733 s | 9.6 GB |
| 5 to 7, structure, assets, emit | 239 s | 7.1 GB |
| `lualatex book.tex` | 339 s | 1.0 GB |

Against the run of the night before: pages of 5.2 x 8.6 inches instead of 25 x 42, 497 pictures wider than 100 px
instead of 763 (the difference is text now), and a running title on 667 pages instead of 564 (12 lost theirs, 115
gained one).
What shows most now is first words missing beside drop caps, and ǽ set as æ or left out (step 6). The PDF
has 1 GB, nearly all of it the grain of the scan in rules and drop caps, kept without loss: about 1.3 MB per page.
Coarser colors or JPEG would shrink it; how much grain to give up is a question for the maintainer.

## Next steps, in order

The aim now is continuous improvement on dev, and new books so that we do not overfit to it.

1. **Skew detection in stage 1**: done (2026-12-22), with ideas from
   [papero-engine](https://github.com/joshpuckett/papero-engine) but our own code (pipeline.md, stage 1). Dev core CER
   3.886% → 3.803%: 2,420 errors fewer on 111 pages, 1,180 more on 117.
   Better: Vietnamese 16.1% → 14.1%, *Prosector* 16.4% → 15.2%, the Marburg newspaper 2.2% → 1.4%, Keller 3.3% → 2.8%.
   Worse: Kraszewski 1.13% → 1.46% (one page: 30 → 118 errors), Marinetti 1.38% → 1.73% (one page: 17 → 100), the
   Latin *Historia* 11.4% → 12.9% (3 pages). Not done: resizing and rotating in one resampling, and recording the
   confidence as a flag.
2. **New books against overfitting.** `corpus/variety.csv` lists 30 books the maintainer approved on 2026-12-21, from
   printing places, layouts and languages the corpus lacked (README, "Corpus"). Download them with
   `python3 -I corpus/download.py --list variety.csv` (resumable; Wikisource answers HTTP 429 often, so it takes hours).
   18 are `dev`; the other 12 are `test`, a fresh check that nobody scores or looks at before a checkpoint.
   All 30 are downloaded. First score of the 18 (`bench --split dev --list variety.csv`, `runs/bench/variety1`, 213
   pages): core 10.31%. Now 5.87% (`runs/bench/db3-var`), from three changes in pipeline.md, stages 1 and 2: a white
   scanner bed becomes paper (a Vietnamese schoolbook: nothing read → 7.5%), columns with a printed rule between them
   are read one by one, and print that Tesseract passed over is read again. What remains there:
   - four pages of printed tables hold a fifth of the errors (Sarawak Gazette pages 16, 18 and 20, Auckland page 71).
     Reading tables is a decision about scope for the maintainer;
   - phonetic text (*Glossaire des patois*, pages 70 and 83) that no model we have can read;
   - footnotes that go on from the page before have no mark, and stay in their column (Dalgado, pages 140 and 221);
   - the Estonian index (pages 95 and 104), a blurred scan with narrow columns, loses more than with simpler rules;
   - columns with only white space between them, when Tesseract mixes them (*Diccionario Isleño*, page 74).
3. **Errors on dev by cause** (2026-12-22, `runs/bench/arch-stop`; script: `runs/experiments/triage/triage.py RUN OUT`).
   12 of the 850 core pages held 13% of the errors only because their transcription leaves out a table or a passage;
   they are no longer scored (pipeline.md, "Measuring"). Core CER 4.405% on 850 pages is 3.894% on the 838 left.
   Since then the gold also leaves out editors' notes and repeated footnotes: the same output scores 3.651% → 3.534%.
   Columns and print passed over (step 2) took it from 3.538% on the same pages to 3.473%.
   **The baselines are now `runs/bench/st2-dev` (836 pages, core 3.426%) and `runs/bench/st2-var` (the new books,
   213 pages, 5.745%)**, both with fonts and the word check. Without fonts they are `db3-dev` (3.473%) and `db3-var`
   (5.867%, scored while the gold of Auckland page 71 still held wiki code, 0.1 points of it). Compare only runs
   scored by the same rules, and look for "Left out" under the table: a book that failed in one run is not in its
   totals.
   - Headings, rubrics and paragraphs in speckled print that were read right but with little confidence were kept as
     pictures. They are text now when their words are known (pipeline.md, stage 3): 31 blocks on dev and the new books.
     Now and then a staff of music with a line of text still becomes text that way (Missale, page index 232).
   - Dev did not show that running titles got lost (running titles are scored apart, and few dev books have rules
     between columns). After a change to the layout, also count them on a whole book.
   - *Pataky* has 57% of what remains, at 27% CER. Its scan is damaged: lossy compression swapped letters for
     look-alikes ("6ia Jugend"), and 72 regions were left as images because nothing read them with confidence. Look at
     the other books by themselves (24,652 errors) or its noise hides every change. A better scan would be a
     decision for the maintainer.
   - Of the other books' errors, 22% are misread letters, 22% lost text, 15% extra text, 14% text in the wrong place,
     10% garbled stretches; punctuation, digits, accents, spaces and case make up the rest.
   - Lost text: the Vietnamese book.
   - Wrong place: captions beside text (Krafft). Columns (the Marburg newspaper) are solved: 1.41% → 0.87%. Side notes
     (*Documenti principali*) were the largest part and are now read beside their paragraphs: core 3.886% → 3.798%.
4. **Decoration step (task #22)**: measured on dev (2026-12-22), and it stays on. Off, 18 pages get slightly worse; on,
   it cost about 230 errors, nearly all on three photographed Vietnamese pages, where the dark table around the book was
   taken for one ornament as large as the page. A dark mass that runs off the scan no longer counts, and that book reads
   the same with the step on or off (13.5%): dev core CER is 3.664% with the step, 3.667% without it. Fixed at the
   same time, on the Missale: words deleted anywhere above or below a drop cap, ornaments hidden by a misreading of
   themselves, hollow drop caps (pipeline.md, "Printed decoration"). Remaining Missale issues:
   - a second capital touching the cap ("IN illo": the N goes into the cap's image);
   - misread first words ("Nelina") leave the cap unlettered;
   - chant staves are kept as ornaments;
   - drop caps are read with Tesseract's stock models, not the ones the book probe chose;
   - about two stretches of ink per page still have no word (`runs/experiments/triage/lostink.py WORK` lists them). Print
     that was passed over and reads badly the second time too is left out without a flag, such as two running titles of the
     Missale (page indexes 487 and 549). It should stay a picture when it looks like letters, but dev has to show first
     how to tell it from dirt.

   The lab scripts are in `runs/ornaments/` (`probe.py`, `sheet.py`, `trial.py`).
5. **Missale setting problems (task #23):** with `typography.fonts=1` the book is set in its own bold type. Left to
   check: single lines at the wrong size and letter-spaced headings. Consider turning fonts on by default.
   The page size was wrong in many books, because their scans claim an impossible resolution (72, 400 or 600 dpi: the
   Missale's PDF pages were 25 x 42 inches). Stage 1 now estimates the resolution of such books (27 of the 70 dev books).
   An estimate cannot tell a folio from an octavo: state the Missale's own with `--set preprocess.dpi=N`, where N is
   the page image's height in pixels divided by the printed page's height in inches.
6. **Fine-tune `lat` on Church Latin (task #21).** Needed: ǽ, ℣ and ℟, plus æ, œ and the acutes.
   - Orthography rules are in the memory note *church-latin-orthography*. Never normalize spelling.
   - Wikisource has few proofread Church Latin books; more sources are needed.
7. **Text in the original's colors** (asked for by the maintainer, 2026-12-21; matters most in Catholic liturgical
   books, whose rubrics are red). Done: words, single letters, drop caps, ornaments and figures keep their color in the
   LaTeX, and words and letters in ALTO (pipeline.md, stage 6). Still to do:
   - measure it: the share of words given the right ink, on pages marked by hand. The maintainer listed eight
     liturgical books for this on 2026-12-22, free to use by their decision: a Breviary of 1888 in four volumes (clean
     print, red headings, ℣ and ℟, red and ornamental drop caps), Martyrologies of 1859 and 1902, the Missal of 1962,
     and the Missal of 1852 that has been our whole-book test all along (archive.org `10496511bsb`). They are in
     `corpus/data/ia/`; the downloader does not know this source yet, and none of them has a transcription;
   - books with a third ink, or with text on a tinted ground, have not been seen yet;
   - ALTO does not give the color of a drop cap's letter, which it reads as part of the first word.
8. **Page clean-up beyond skew** (to be scoped with the maintainer). Stage 1 now paints the scanner bed as paper. Still
   open, in order of the errors they seem to cost:
   - photographed pages under uneven light, where shadowed paper is as dark as the bed (the Vietnamese dev book);
   - pages whose lines curve or lean differently across the page: no single angle fits them (Civilprozessordnung);
   - a strip of the facing page at the edge, read as text.
   Pictures are shown whole since 2026-12-22 (pipeline.md, "Printed decoration"). Still open there: a label at the very
   edge of a picture can be cut by its box (Versluys, the A and C beside two drawings); a newspaper's title in large type
   counts as pictures, one a word or letter (Marburger Zeitung); print showing through from the back of the leaf is
   visible behind Krafft's pictures.
9. **Container image** (Docker or Podman) and a devcontainer. Proposed to the user; not yet approved.
10. **Font builder, remaining issues:**
   - spurious alternates;
   - lines with no x-height letters;
   - display headings;
   - Vietnamese thin print.

## Plan: rules, dividers and tables (proposed 2026-12-22, not yet approved)

Printed lines and tables should not end up as pictures. Today all rules, ornaments and drop caps of a page are one
picture, and a block that nothing could read is another. Measured on 70 books (1,150 pages, runs `wc4-dev`, `wc4-var`):

- Of 834 rules (these books and three liturgical ones), 87% are one plain straight stroke, 7% are broken by the
  scan, 3% are double and 2% bend a little: nearly all can be drawn as lines.
- Of 803 long strokes, 334 touch the edge of the page. Of 6 drawn at random 5 were the border of the scan and one a
  printed frame, so the edge alone does not decide.
- Of 519 text blocks kept as pictures because nothing read them, about 180 hold no ink, a rule or a strip of the page's
  edge, 255 hold letters and 85 are mixed. Reading the letters again in other ways and taking what three readings agree
  on gives back headings and page numbers ("Capítol 15.", "- 19 -"), but few of the errors: 27 blocks on dev.

In this order, each step of use without the next:

1. **What is not print is no picture**: scan borders, blocks without ink. Blocks of letters that three readings agree on
   become text. A rule for the borders was measured on the layers of `wc4-dev` and `wc4-var`: drop a piece at least 5% of
   the page's height long, within 2% of its width of an edge, and wholly to one side of all lines of text. That is 320 of
   1,128 long pieces, and none of the one printed frame near an edge (Eesti); 24 pieces looked at, one a book, were all
   the scan's. At 3% it takes a piece of that frame. The new books were looked at for this, so they do not confirm it.
2. **Rules as lines**: a page lists its rules (place, length, thickness, ink, single or double). LaTeX draws them
   with `\rule`, ALTO names them `GraphicalElement`. What does not fit a straight stroke stays in the picture.
   Checked by drawing them over the scan. It also takes the grain of the scan in the rules out of the PDF (rules and
   drop caps together are nearly all of the Missale's 1 GB).
3. **Dividers guide the reading**: nothing is joined across a vertical rule (stage 5 did once in 28 joins).
4. **Tables as rows**: rows and columns from the rules and from aligned words, each cell read by itself, the text in row
   order. The words keep their printed places, so LaTeX needs no table commands.
5. **Cells in ALTO**, for readers who want the data. Only if the maintainer wants tables as data.

## Findings on the open issues (2026-12-22)

- **#6 dictionaries**: 64% of all dev errors are one book, Pataky, and they come from its scan: its compression swapped
  letters in the image. Another scan of the same printing (archive.org `bub_gb_4ikPAAAAYAAJ`) scores 6.8% on 10 pages
  where ours scores 30.8%. With it dev would be about 1.8%, by a change of material and not of the pipeline. Without
  Pataky dev is 1.33%. Changing the scan is the maintainer's decision.
- **#7 newspapers**: Marburger Zeitung is at 0.87% (7.8% when the issue was written).
- **#8 tables**: Krafft is at 3.3% (8.3%), the Documenti at 2.7% (9.4%): side notes and page numbers of contents, not
  tables, were most of it. The worst tables are now in the Sarawak Gazette, for the plan above.
- **#4 Greek**: whole pages read with the installed `ell`, 6 pages a book: 8.2%, 10.4%, 11.3% and 36.8% (the
  constitution of Crete). `grc` is not installed.
- **#5 Cyrillic**: the same way, Kobrynska 2.4% with `ukr` and the psalms 9.6% with `rus` (18.0% with `ukr`), so the book
  probe has to choose the model.
- **#2 shared missal**: the Missale of 1852 (archive.org `10496511bsb`) is free to use. `corpus/download.py` cannot fetch
  from archive.org yet, which #3 needs too.
- **#9 Vietnamese**: 13.3% (16.1%), without new training.
- **#10 corrector speed**: its search was made faster on 2026-12-21 ("Large books"). #1 has not been looked at.

## Working economically

Agent sessions pay for their whole context on every call, so:
- one session per topic; read parts of files, not whole ones (pipeline.md is 43 KB);
- let scripts summarize errors and logs into about 20 lines;
- try an idea on the affected books with `bench --from`, then run all of dev once per batch of ideas;
- start long jobs in the background and wait once, rather than checking on them;
- edit code during a run only if the run uses a copy: `runs/experiments/arch/bench.sh` runs the
  benchmark on a frozen copy of `src/`.

## External services

Gemini (Google AI) may be used for bulk visual triage, comparing rendered pages with scans, and for
draft transcriptions to cross-check against Tesseract and Kraken. The rules:
- the user's key bills their account: try about 20 pages first and report the cost before doing more;
- public-domain pages only, never `~/Documents/Library`;
- the key is read from the environment variable `GEMINI_API_KEY`, never written to files or logs;
- only from offline tools, never under the `local` profile;
- plain HTTP from the standard library, with a generic User-Agent.
