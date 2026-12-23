# Status and next steps

Handover, 2026-12-23. Read this before picking up work; [pipeline.md](pipeline.md) has the details.

## Where things stand

- Code is grouped as `shared/`, `stages/` and `offline/` (see pipeline.md). `cli.py`, `pipeline.py`
  and `toolkit.py` stay at the top level.
- **Font builder** (on by default since 2026-12-22, `--set font_loop.fonts=0` turns it off). Stage 4 rebuilds the
  book's typefaces. Line ink IoU between our render and the scan (dev):

  | Book | IoU |
  |---|---|
  | English | 0.822 |
  | French | 0.778 |
  | Fraktur | 0.834 |
  | Missale | 0.804 |
  | Le Cid | 0.861 |
  | Colón | 0.855 |

  The large gain came from re-cutting glyph boundaries in pass 1 (`stages/font_loop/glyph_clusters.py`,
  `MAX_FIRST_PASS_RECUT_ROUNDS`).
- **Level lines, whole letters, one font per size** (2026-12-23), after the maintainer found the 1852 Missale's text
  wobbling and its fonts smudged. Measured on 60 of its pages, 5,592 lines (docs/pipeline.md, stages 2 to 4 and "The font
  builder"):
  - *Lines:* a line is held level when letters' boxes reach into the next one (41 lines were tilted by more than an
    x-height, now 5). A letter keeps the small unevenness it was printed with (about 0.02 x-heights; metal type is
    uneven), and only one that was measured wrongly is brought back to its word: 2.6% of letters stood more than 0.06
    x-heights off, now 0.4%.
  - *Columns:* what looked like broken columns were pages of chant: staves were read as text across the divider. Staves
    of music are now found first and drawn as pictures with their notes (91 lines crossed a divider, now 5).
  - *Letters:* a letter is averaged only from prints that agree, and cut at solid ink; every size of type and every fount
    of heading capitals has a font of its own. `offline/evaluation/font_simulation.py` prints, scans and mislabels pages in known
    fonts to measure this: the median rebuilt letter shares 0.918 of its ink with the true one (0.879 before), the worst
    tenth 0.742 (0.576), over 6 fonts it was not tuned on.
  - *Places:* every line is set in the finished fonts and held against the page, and words move to where they explain its
    ink, along the line and up or down; this also finds the type size, a heading's fount and which of a letter's two
    shapes was printed. A short table entry has its column's size.
  - *Neighbours:* the j carried a piece of the e or ú that mostly stands before it. Ink beside a letter must now be there
    whatever letter stands next to it.
  - *False bold:* single words of plain text no longer come out in a heavier font (1,404 lines of 5,500 had one).
  - Line ink IoU on the 60 pages: 0.714 → 0.780.
  - Dev: line ink IoU 0.6663 → 0.7150, better on all 46 books with rebuilt fonts; core CER 0.657% → 0.649%, 21 books
    better and 4 worse, the most by 0.012 points (runs `ref-dev`, `fin-dev`).
  - *Sizes:* where the reader boxed several letters of a small line as tall as their accented neighbours, the line was set
    in the type of the Canon, half as large again ("spícias.", page index 199); 36 lines on 200 pages.
  - *Letters over the next word:* Tesseract's box for a word's last letter sometimes runs on to the end of the line, and
    the word was spread over it (once in 900 words). It ends where the next word begins now (`engines/hocr_parser.py`).
- **Text boxes** (2026-12-23), a design rule of the maintainer: *letters, words and lines are never placed by hand. The
  rebuilt font carries spacing, kerning and ligatures; blocks of text are native LaTeX boxes that TeX justifies. If plain
  setting misses the print, polish the font or the type's size.* Stage 7 was rewritten for it (`emit/latex_blocks.py`,
  `emit/latex_words.py`; docs/pipeline.md, "Blocks of text"). The `.tex` file is plain text that can be edited, a tenth as long.
  On 45 dev books (12 pages each) half the words stand within 0.8 pt of their print. What stood wrong was mostly the type's
  size, not the spacing. Left: two lines of small print beside a heading are set in the heading's line ("Statio", 60).
- **Selecting text in the PDF** (2026-12-23): in XReader, selected text ran across both columns of the Missale and showed
  empty boxes for letters. Readers built on poppler work out columns from distances, not from the file; the PDF's copies of
  the fonts are fitted to the book so that these come out right (`emit/latex_fonts.py`; docs/pipeline.md, "The text in the PDF").
  On the whole Missale (825 pages, run `missale-steady`) 716 of 749 pages of two columns select column by column; 33 still
  run together, mostly by one line that is wider than its column. 99.9% of the words come out whole.
- **Lined up as the printer meant it** (2026-12-23; "Scope" in docs/pipeline.md): a corrections step just before the LaTeX
  (docs/pipeline.md, stage 7).
  - *Rules* are level, joined and as thin as printed: 10,667 of the Missale's 19,201 were off level by more than a quarter
    point, now none; the ends of its double rules stood more than half a point apart in 72% of cases, now 13%.
  - *Pages* have one size and even margins: 823 of 825 pages, moved by 2.0 pt across and 1.2 pt down (median), 20 at most.
    Judged by things that had no part in finding the moves, on 62 sides of dev books the right edge of the text now
    spreads by 0.96 pt (2.64 before), and the running title by 0.54 pt (1.78).
  - *Columns:* blocks that begin at almost the same place begin at the same place, and lines keep one distance.
  - *Shown:* the report's `corrections` section lists them, the largest first.
- **The finished PDF is held against the scan** (2026-12-23; `cassiodorus typeset WORKDIR`, docs/pipeline.md, "Finished
  pages"): each page is laid on its scan, moved as the page was, and print that is missing, added or out of its place is
  listed. On the Missale's 825 pages it found titles over both columns squeezed into the first, the line after "Léctio
  Epístolæ" 11 pt too far right on most pages that have one, and paragraphs that crept up where the printer had added a
  little space; all fixed in `emit/latex_blocks.py`.
  On 116 pages spread over the book, print out of its place fell from 347 pieces to 268 and missing print by 63%; on the
  52 dev books, words not found near their place fell from 1.32% to 1.21% (runs `par0-dev`, `par1-dev`).
  - Then what it had shown in the reading was fixed in stages 3 and 6: 132 drop caps of the Missale that had been read as
    letters of the text or swallowed by a vine beside them are caps; the frame's corners, read as "N", "Z" or "C" 844
    times, are decoration; a red "C", "S" or "†" that says who sings in the Passions is a word of its own ("C Respóndit").
    The dev books read as before (core 0.646%, run `caps2-dev`). How the finished Missale looks with it is not yet measured.
    A title spaced so wide that the cut between the columns fell between two letters is read whole ("ORDO MISSÆ." was
    "ORDO" and "MINN"; 12 pages).
    Handwritten leaves (790–804) are one picture each, ink on white paper, no longer a patchwork of crops and guessed
    words; 28 drop caps that hung on their second line or on none have their first; a capital lost beside its cap is
    restored ("Udica"); short words of ornate titles ("IN", "SS.") are text and no longer an ornament as well. Lines
    beside the great pictures were set twice, or half as text and half in the picture's image: each is there once.
- **Pictures that were lost** (2026-12-23): the Missale's six full-page engravings and its covers were left out as
  shadows in every run so far, and no check said so; a corner of the printed frame was missing on 34 pages, read as
  letters. Both are fixed (docs/pipeline.md, "Print that nothing holds" and "Printed decoration"). To find such faults,
  compare finished pages with their scans tile by tile: ink on one side and none on the other.
- **Crosses** (2026-12-23): the Missale's 224 crosses were read as "+" (187), "«" or "**"; they are daggers now
  (`first_read/daggers.py`).
- **ǽ** (2026-12-23): Tesseract has no ǽ and fête misses a third of the Missale's. The strip above the letter, compared
  with the typeface's own æ and ǽ, now tells them (`font_loop/accent_marks.py`; docs/pipeline.md, "Accents that the readers do
  not know").
- **℣ and ℟** (2026-12-23): both readers give V and R. Laid on the capitals of the running text, the lone ones show their
  stroke (`font_loop/versicles.py`; docs/pipeline.md, "℣ and ℟"): 1,781 ℣ and 329 ℟ in the Missale.
- **Red as printed** (2026-12-23): an ink's color is taken from the middle of its strokes, not from their pale edges.
- **Fonts between the two readers** (2026-12-23): where fête and Tesseract differ, the rebuilt font is asked which word is
  printed (docs/pipeline.md, "The word check"). On 28 training books it mends 48 words and breaks 6.
- **Ink as a check on the text** (measured 2026-12-23 on ten dev books, 22,260 words): of the 1% of words whose letters
  explain least of their ink, 13% are misread, ten times the usual share; they hold 9% of all misread words. Most misread
  words fit their ink all but perfectly ("lorga" for "Iorga"), so this finds places to look at, not corrections. Words with
  a letter that stands on more paper than ink are listed in `font_loop/loop.json` (`words_doubted`), and the report
  names the pages with the most.
- **Glyph corrector**: on by default since 2026-12-19 (`--set glyphs=0` turns it off). Dev core CER
  4.421% → 4.404%.
- **Word check** (2026-12-22): once the fonts are built, doubtful words are set in them and held against the scan
  (`stages/font_loop/word_check.py`; `--set font_loop.check=0` turns it off). Dev 3.473% → 3.441%, the new books 5.867% →
  5.838%, 2,381 words changed on the Missale. It runs whenever fonts are built. Next for it:
  a second round over the changed words ("hoec" → "hoe" → "hoc"), readings with two errors, more lost apostrophes, and
  whether fonts rebuilt from the corrected text are worth another pass.
- **Baseline** (2026-12-23, runs `even-dev` and `fin-var`): dev core 0.646% on 836 pages (0.649% before the fixes of sizes
  and of letters over the next word, run `fin-dev`), the 18 books kept for confirmation 4.596% on 213 pages before those
  fixes, none of them worse than the day before (0.657% and 4.614%, runs `cols-dev` and `cols-var`). Compare new runs with
  these. The 18 are not quite untouched: three early changes came from looking at their errors ("Next
  steps", 2).
- **How it got there** (2026-12-22, run `tab2-dev`): dev core without Pataky, 796 pages, everything on: 0.644% (8,771 errors);
  with Pataky 0.668%. Before tables, run `fr-dev`: 0.652% (8,869) and 0.675%; 16 pages got better and 3 worse. The 18 books
  kept for confirmation: 4.843% → 4.812% (22,230 → 22,088, runs `fete-var` and `tab-var`; 11 pages better, 2 worse by 4
  errors together). The scorer no longer counts leaders (dots up to a page number), which the transcriptions leave
  out; it changes 5 of 836 pages. By the scorer before it `fr-dev` has 0.667%. The runs named below were scored by that
  one; their `results.jsonl` still say so.
- **Before the second reading** (run `lo-dev`): dev core without Pataky, everything else on: 0.941% (12,806 errors);
  the run before the fonts, the word check and the ink check, `cap2-dev`: 0.971%.
- **Second reading** (2026-12-22, `first_read/second_reading.py`; `--set second_reader=none` turns it off): fête reads every line
  again. Dev core without Pataky 0.941% → 0.682% (12,806 → 9,275 errors, runs `lo-dev`, `fete-dev`; a fix since then
  takes 190 more away: page numbers beside a table of contents were read twice). The 18 books it was not tuned on:
  5.478% → 4.842% (25,147 → 22,227, runs `one-var`, `fete-var`); two of them got worse, a Czech one by 7 errors and the
  Sicilian dictionary (Traina) by 394: fête drops some of its accents and misreads the sign ‖ between its senses. On 40
  pages of the Missale 999 of 3,825 lines changed, and ǽ is read for the first time. ℣ and ℟ are read as V. and
  W. by both readers; Vietnamese is left to Tesseract; Greek and Cyrillic have not been tried.
  Since then fête also reads the blocks that Tesseract was too unsure of (`first_read/isolated_unread.py`), such as page numbers and
  short headings, which stayed pictures: dev core with Pataky 0.668% → 0.657% (runs `tab2-dev`, `cols-dev`; 182 errors
  fewer on 12 pages, 27 more on 7, most of these for print that is read right but is not in the gold's text). Two
  mistakes found on the way: words of the line beside were not recognized as such when they had accents, and the first
  words of a line, read as a block of their own, stood there twice.
- **Tables, columns and doubtful blocks on books they were not tuned on** (2026-12-22, runs `tab-var`, `cols-var`): the 18
  new books 4.812% → 4.613%, 1,083 errors fewer and 170 more on 213 pages. 649 of them are one page of Dalgado whose
  columns are now read in order. Worse: a page of the Auckland handbook (+66) and one of the Sarawak Gazette (+57).
- **Models release** `models-v1` is published on GitHub; a fresh clone sets up `models/` with
  `cassiodorus fetch-models`.
- **Architecture review (2026-12-21)**, commits 086a7a2908 and 729671fbf9: whole-book stage 4, exact cache
  keys, `run.log`, `bench --from` and `--typeset`, GitHub unit tests, `tesseract_reader.py` and `font_builder.py` split
  by job. The eight stages, the JSON document model (825 pages load in 25 s and 2.1 GB) and Python stay.
- **Measuring:**
  - Fonts: the lab scripts in `runs/fontlab/` (git-ignored). `exp.sh NAME SED` runs the three dev
    books; `bookcheck.sh` and `full.sh` run other books and the Missale.
  - CER of later stages only: `cassiodorus bench --name NEW --same-as OLD --from 4` reruns stages 4 on, on
    copies of OLD's work folders. The baseline is named above.
  - Fonts and setting: the same with `--typeset` gives per book how well words fit their print and how far they stand from
    it (until 2026-12-23: line ink IoU).

## Large books

An 825-page book (the Missale, 1.95M glyphs) froze the desktop in stage 4 on 2026-12-19: the glyph
corrector held a 9 KB shape per glyph and Linux swapped instead of stopping the run. Since then every
command stops itself (exit 75, finished stages kept) when available memory falls under max(10% of RAM,
2 GiB) (`shared/core/memory_guard.py`), and stage 4 has been made to fit whole books (2026-12-21):

- the corrector searches neighbours only for letters it may change (8% of the Missale's glyphs);
- glyph images are bytes in one array, and searches run on all `--workers`;
- the font loop stops when a pass no longer improves the match (most dev books: 2 passes, not 5).
- boundaries are re-cut from running sums, and pages are shared among processes (`shared/core/worker_processes.py`).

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

The second reading is by far the slowest step: about 2.2 s a page on the graphics card since it reads 128 lines at a time
(2026-12-23; 2.7 s before, with the same text), so half an hour for the whole Missale. `--set second_reader=none` leaves
it out.
Its answers are kept per page and used again where the page image and the lines are the same.

Without it, and with rebuilt fonts, the whole Missale takes 31 minutes from PDF to LaTeX (2026-12-22, 8 workers,
nothing beside it; `runs/missale-final`):

| Stage | Time | Peak memory |
|---|---|---|
| 0 and 1, ingest and preprocess | 58 s | 1.1 GB |
| 2, layout | 589 s | 2.5 GB |
| 3, first_read | 222 s | 3.0 GB |
| 4, font_loop (1,923 s the night before, 1,285 s beside a benchmark) | 733 s | 9.6 GB |
| 5 to 7, structure, assets, emit | 239 s | 7.1 GB |
| `lualatex book.tex` | 339 s | 1.0 GB |

The run of 2026-12-23 (`runs/missale-steady`, second reading on, its answers kept from an earlier run, benchmarks beside
it): layout 125 s, first_read 660 s and 3.2 GB, font_loop 1,577 s and 7.7 GB, assets 406 s and 5.4 GB, emit 125 s and
5.3 GB.

Against the run of the night before: pages of 5.2 x 8.6 inches instead of 25 x 42, 497 pictures wider than 100 px
instead of 763 (the difference is text now), and a running title on 667 pages instead of 564 (12 lost theirs, 115
gained one).
The PDF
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
     Tables are read since 2026-12-22, but these are mostly not found yet (the plan below, step 4);
   - phonetic text (*Glossaire des patois*, pages 70 and 83) that no model we have can read;
   - footnotes that go on from the page before have no mark; since 2026-12-22 they move with the page's others;
   - the Estonian index (pages 95 and 104), a blurred scan with narrow columns, loses more than with simpler rules;
   - columns with only white space between them, when Tesseract mixes them (*Diccionario Isleño*, page 74).
   Columns that a figure cuts are read on as wholes when their text goes on (2026-12-22, `structure/interrupted_columns.py`): four
   training pages went from 11,584 errors to 781. A printed rule between columns is now seen beside bold print too:
   three more pages of a newspaper (Allgemeine Zeitung 1860), 14,920 → 6,684 errors with the rest of the pipeline since.
3. **Errors on dev by cause** (2026-12-22, `runs/bench/arch-stop`; script: `runs/experiments/triage/triage.py RUN OUT`).
   12 of the 850 core pages held 13% of the errors only because their transcription leaves out a table or a passage;
   they are no longer scored (pipeline.md, "Measuring"). Core CER 4.405% on 850 pages is 3.894% on the 838 left.
   Since then the gold also leaves out editors' notes and repeated footnotes: the same output scores 3.651% → 3.534%.
   Columns and print passed over (step 2) took it from 3.538% on the same pages to 3.473%.
   What follows is the history of the baselines; today's are at the top of this page.
   **The baselines then were `runs/bench/st2-dev` (836 pages, core 3.426%) and `runs/bench/st2-var` (the new books,
   213 pages, 5.745%)**, both with fonts and the word check. Without fonts they are `db3-dev` (3.473%) and `db3-var`
   (5.867%, scored while the gold of Auckland page 71 still held wiki code, 0.1 points of it). Compare only runs
   scored by the same rules, and look for "Left out" under the table: a book that failed in one run is not in its
   totals.
   **Later on 2026-12-22 the dev baseline became `runs/bench/nb-dev`: 836 pages, core 1.374%, without fonts.**
   Most of the step down from 3.447% is no progress of the pipeline: *Pataky* is now read from another scan
   (`corpus/scans.csv`; 26.7% → 5.6%), and its gold no longer holds the names that the DTA's editors put over each entry
   (→ 1.9%). The other 51 books went from 1.343% to 1.329%. Runs older than this have the book under its old name; a
   comparison lists it as left out. Headers known by their height and torn lines made whole then gave **1.331%
   (`jn2-nb`; without Pataky 1.289%) and 5.682% on the new books (`jn2-var`)**. A new run from stage 1 on takes its pages
   from `base-dev` (`--same-as base-dev`), which links to the books of `or2-dev` and the new Pataky.
   Leveling lines that lean (stage 1) brings the 51 books to 1.257% (`ln3-dev`): 485 errors fewer in the Vietnamese
   book, 39 more in the others together. Pataky and the new books have not been read with it yet.
   - Headings, rubrics and paragraphs in speckled print that were read right but with little confidence were kept as
     pictures. They are text now when their words are known (pipeline.md, stage 3): 31 blocks on dev and the new books.
     Now and then a staff of music with a line of text still becomes text that way (Missale, page index 232).
   - Dev did not show that running titles got lost (running titles are scored apart, and few dev books have rules
     between columns). After a change to the layout, also count them on a whole book.
   - *Pataky* had 57% of what remained, at 27% CER, because its scan was damaged: lossy compression swapped letters for
     look-alikes ("6ia Jugend"). The maintainer agreed to Harvard's scan of the same printing on 2026-12-22. The damaged
     one is kept as a stress test, outside dev: `bench --split dev --list stress.csv --pages 40`.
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

   The lab scripts are in `runs/ornaments/` (`book_probe.py`, `sheet.py`, `trial.py`).
5. **Missale setting problems (task #23):** with rebuilt fonts the book is set in its own bold type. Lines
   in capitals have their printed size and width since 2026-12-22. Left: fonts of their own for headings ("Unfinished
   work" below), and letter-spaced headings.
   The page size was wrong in many books, because their scans claim an impossible resolution (72, 400 or 600 dpi: the
   Missale's PDF pages were 25 x 42 inches). Stage 1 now estimates the resolution of such books (27 of the 70 dev books).
   An estimate cannot tell a folio from an octavo: state the Missale's own with `--set preprocess.dpi=N`, where N is
   the page image's height in pixels divided by the printed page's height in inches.
6. **Fine-tune `lat` on Church Latin (task #21).** Less pressing since stage 4 tells ǽ, ℣ and ℟ by their shapes; æ, œ and
   the acutes would still gain.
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
   - lines in small capitals or with few letters (lines in capitals are sized since 2026-12-22);
   - display headings ("Unfinished work" below);
   - Vietnamese thin print.

## Plan: rules, dividers and tables (2026-12-22)

Decided by the maintainer on 2026-12-22: tables are real LaTeX tables, sized to match the original book (measured column
widths, row heights and rules). Proposed with it, and built: rules as clean straight lines of their measured thickness,
and the tables' contents as data (CSV, ALTO).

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
2. **Rules as lines**: done on 2026-12-22 (`first_read/rule_measurement.py`): a page lists its rules (ends, thickness, ink). LaTeX
   draws them (`\Line` of pict2e, which takes any slope), ALTO names them `GraphicalElement`. The text of six books rich
   in rules did not change (138 pages, 3,440 errors before and after). Rules shorter than 12% of the page, such as the
   pieces of a table's upright rules between two rows, are found with the table they belong to.
3. **Dividers guide the reading**: done on 2026-12-22. Stage 5 joins nothing across an upright rule. Outside tables only
   one line of the dev books ran across one.
4. **Tables**: done on 2026-12-22 (`first_read/table_grid.py`, `first_read/table_reading.py`, `emit/latex_tables.py`; pipeline.md, stages 3
   and 7). On 937 dev pages 14 tables are found, all of them tables. In ten copied by hand every number is right; whole
   and in their row are 95% of the entries, without tables 88%. LaTeX sets them as `tabular` of the measured sizes. Open:
   - μ is read as "u", and now and then a brace as a letter; headings standing clear above a table without rules stay
     lines of the page (Krafft, page 16);
   - **many tables of other books are still missed.** Only two dev books have tables, and the first rules were made on
     them. They were widened on 58 tables of 10 training books (2026-12-22): of the 40 with three columns or more it finds
     16, ten before; lists of a label and a value stay lines of text on purpose. On 1,940 training pages it takes two
     for a table that are at most lists with rules. For the 18 books kept for confirmation see "Tables, columns and
     doubtful blocks" above;
   - the calendar and the Easter tables of the Missale (pages 27 to 34) are found and set. They stand in the page's
     ornamental frame, whose box held every rule inside it, so on eleven such pages the rules stayed a picture. The
     two-row tables of page 25, with Roman numerals, are not found;
   - a table is not carried on from one page to the next, and one printed sideways on its page is not found.
5. **Cells as data**: done on 2026-12-22. ALTO names every entry by its row and column, and `out/tables/` has a CSV file
   for each table (`emit/table_csv.py`).

## Findings on the open issues (2026-12-22)

- **#6 dictionaries**: 64% of all dev errors were one book, Pataky, and came from its scan: its compression swapped
  letters in the image. Read from another scan of the same printing (archive.org `bub_gb_4ikPAAAAYAAJ`), and without the
  names its editors added to the transcription, it was at 1.9% instead of 26.7%; now 0.93%.
- **#7 newspapers**: Marburger Zeitung is at 0.35% (7.8% when the issue was written).
- **#8 tables**: Krafft is at 1.8% (8.3%), the Documenti at 2.2% (9.4%): side notes and page numbers of contents, not
  tables, were most of it. The worst tables are now in the Sarawak Gazette, for the plan above.
- **#4 Greek**: whole pages read with the installed `ell`, 6 pages a book: 8.2%, 10.4%, 11.3% and 36.8% (the
  constitution of Crete). `grc` is not installed.
- **#5 Cyrillic**: the same way, Kobrynska 2.4% with `ukr` and the psalms 9.6% with `rus` (18.0% with `ukr`), so the book
  probe has to choose the model.
- **#2 shared missal**: the Missale of 1852 (archive.org `10496511bsb`) is free to use. `corpus/download.py` fetches page
  images from archive.org now, but only for books of the DTA that `corpus/scans.csv` lists; #3 needs it for whole books.
- **#9 Vietnamese**: 4.6% (16.1%), without new training; the second Vietnamese book, of the new ones, is at 7.4%.
- **#10 corrector speed**: its search was made faster on 2026-12-21 ("Large books"). #1 has not been looked at.

## What other projects do (survey, 2026-12-22)

Looked at for methods we could use; read about, not run. "Idea" means our own code after their method, without a new
dependency. The rest needs the maintainer's approval.

| Stage | Project (license) | What it has that we lack | Verdict |
|---|---|---|---|
| 3 | [fête](https://zenodo.org/records/24602222) (Apache-2.0, 250 MB), a model for Kraken 7.3, which we have | reads each line with the whole page in view, tolerates badly cut lines, 33 languages with Greek, Russian and Ukrainian. Its reported error rates mix handwriting and print, and test pages are not kept apart from training | **in use** since 2026-12-22 as second reader; not yet tried for #4 and #5 |
| 3 | [AT-ST](https://arxiv.org/abs/2104.13037) | trains a second model on the lines the first one read with most confidence: up to 38% fewer errors on print | idea, with the Tesseract training we have; try on one long book |
| 3, 4 | [shape redundancy](https://arxiv.org/abs/2508.14557) (code without a license) | corrects letters by the book's own shapes only. Helps a weak reader (33.2% → 32.0%) and *harms* a good one (6.1% → 6.6%), but flags a good one's errors better than chance | a shape may flag a letter, but something else (a known word) should agree before it is changed, as our word check asks |
| 4 | [img2bez](https://github.com/fontgarden/img2bez) (Apache-2.0 or MIT, Rust) | outlines as a type designer draws them: points at the extremes, straight stems, few points; made for clean images | idea: do it on our averaged letters, after potrace; compare with the known typefaces |
| 4 | [Uigurica](https://github.com/ozgur05/uiguricafont) (no license) | per letter: how often each pixel is inked, how much the edge varies, how sure the shape is | idea: report the same, so weak letters are known |
| 5 | [Origami](https://ceur-ws.org/Vol-2723/long20.pdf), [eynollah](https://github.com/qurator-spk/eynollah) (Apache-2.0) | neural networks find printed rules (level, upright, and between table columns), and the reading order and the joining of blocks respect them; eynollah also learned the reading order | respecting rules is step 3 of the plan above, and Origami's three kinds of rule are worth copying; the networks would be large new dependencies: only to compare with, offline |
| 5 | [TableVision](https://arxiv.org/abs/2610.17448) | checks a table's figures by its own printed totals | idea, if tables are wanted as data (step 5) |
| 6, 7 | [archive-pdf-tools](https://github.com/internetarchive/archive-pdf-tools) (AGPL-3.0) | splits a page into black ink, its color and paper, each packed its own way: 3 to 15 times smaller | idea for the size of our PDFs |
| after | [HIPE-OCRepair](https://arxiv.org/abs/2607.08143), [EditVeto](https://arxiv.org/abs/2611.05539) | language models that correct text; the best were trained on such text, all tend to change what was right, and their score ignores spelling conventions | not for us: they normalize, and see no image. EditVeto's gate, which judges each change by itself, is what our word check does |
| all | [FineBooks](https://finebooks-bhl-ocr-leaderboard.static.hf.space/index.html), [a study of Greek editions](https://arxiv.org/abs/2605.27750) | open vision-language models read old Antiqua well, but invent fluent text and lose the place of words | not in the pipeline; perhaps offline, to find pages worth a look |

For stage 1: [BookNet](https://arxiv.org/abs/2601.21938) flattens photographs of an open book with a neural network that
looks at both pages together. [bleed-through-cleaner](https://github.com/AdrianoEttari/bleed-through-cleaner) (Apache-2.0)
removes show-through from one side alone, without the other side of the leaf, by sorting a page's tones into groups: made
for manuscripts, but worth comparing with our own step on a printed page. We found no project that rebuilds a book's
typefaces and sets its pages again with them.

## Working economically

Agent sessions pay for their whole context on every call, so:
- one session per topic; read parts of files, not whole ones (pipeline.md is 86 KB);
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

## Unfinished work (2026-12-22, evening)

- **All ink in text or images** (asked for by the maintainer on 2026-12-22): done. Stage 3 deals with print that nothing
  holds (docs/pipeline.md, "Print that nothing holds") and stage 7 checks the finished book ("Ink check"; exit code 3
  when ink is missing). Open: line numbers close to the text join its lines; dotted leaders are specks; the check starts
  from the page as stage 1 left it, so a second check of stage 1's own clearing against the untouched scan is missing.
- **Rebuilt letters, what is left:** letters with few prints have wavy edges; a font has one second shape per letter, so
  of three cuts under one label one is lost; a style that is no typeface (handwritten notes, misjudged words) still gets a
  font. `typeset_check.py` compares with the scan's ink cut at half darkness, which is unfair on soft scans, so it should blur
  our page as the scan is before it compares.
- **Seen on the Missale, still open** (page indexes): several rows of a heading read as one line, so that the others are
  lost, on 288, 389, 513 ("DIE VI.") and 549 (4 of 72,050 lines); "Æc" beside an initial H read as "Ac" (412); a small
  initial I lost (38, "1. IN Missa"); an initial put to the wrong line ("S Introitus."). The first word beside an initial
  is the least sure one: the readers see it without its first letter.
- **Headings:** each fount of capitals has its own font since 2026-12-23. The frame above the feast of March 25 (page
  index 458) is read as large letters, and pages 785 to 789, a supplement in another typeface, are set in the book's own.
- **Initials as a typeface of their own** (asked for by the maintainer on 2026-12-22): done. Drop caps are set as text in
  fonts built from their own prints, in red or black as printed (docs/pipeline.md, "The initials' fonts"; test data and
  pictures in `runs/experiments/initials/`, the 40-page sample in `work40/`). Open: text caught with a letter ("I" with
  "N") keeps 15 of 197 prints on the sample as images; initials without a line beside them (one in ten) are lettered by
  their design only; large woodcut initials whose designs fall together.
