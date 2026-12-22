# Status and next steps

Handover, 2026-12-21. Read this before picking up work; [pipeline.md](pipeline.md) has the details.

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
- **Models release** `models-v1` is published on GitHub; a fresh clone sets up `models/` with
  `cassiodorus fetch-models`.
- **Architecture review (2026-12-21)**, commits 086a7a2908 and 729671fbf9: whole-book stage 4, exact cache
  keys, `run.log`, `bench --from` and `--typeset`, GitHub unit tests, `tesseract.py` and `fonts.py` split
  by job. The eight stages, the JSON document model (825 pages load in 25 s and 2.1 GB) and Python stay.
- **Measuring:**
  - Fonts: the lab scripts in `runs/fontlab/` (git-ignored). `exp.sh NAME SED` runs the three dev
    books; `bookcheck.sh` and `full.sh` run other books and the Missale.
  - CER of later stages only: `cassiodorus bench --name NEW --same-as OLD --from 4` reruns stages 4 on, on
    copies of OLD's work folders. The baseline is `runs/bench/base-1222b`.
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

With rebuilt fonts (`typography.fonts=1`), the whole Missale runs through all stages (2026-12-22). Stage 4 took 1,923 s,
1,617 s once prints were aligned in worker processes, and 1,285 s once they were aligned on the reduced canvas (peak
memory 9.6 GB; each time a benchmark ran beside it). Not yet in that figure: fonts are now built once, after the last
pass, not in each (about 300 s less), and italic and bold words are told apart in worker processes (it took 93 s
on one core). The finished LaTeX compiles in 1.5 GB (pipeline.md,
stage 7). Pages look close to the scans; what shows most is lines left as pictures, first words missing
beside drop caps, and ǽ set as æ or left out (step 6).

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
   Next: a first score of the 18 (`bench --split dev --list variety.csv`), then their errors by cause (step 3's script).
3. **Errors on dev by cause** (2026-12-22, `runs/bench/arch-stop`; script: `runs/experiments/triage/triage.py RUN OUT`).
   12 of the 850 core pages held 13% of the errors only because their transcription leaves out a table or a passage;
   they are no longer scored (pipeline.md, "Measuring"). Core CER 4.405% on 850 pages is 3.894% on the 838 left.
   Since then the gold also leaves out editors' notes and repeated footnotes: the same output scores 3.651% → 3.534%.
   **The baseline is now `runs/bench/base-1222b` (836 pages, core 3.534%).** Compare only runs scored by the same rules.
   - *Pataky* has 57% of what remains, at 27% CER. Its scan is damaged: lossy compression swapped letters for
     look-alikes ("6ia Jugend"), and 72 regions were left as images because nothing read them with confidence. Look at
     the other books by themselves (24,652 errors) or its noise hides every change. A better scan would be a
     decision for the maintainer.
   - Of the other books' errors, 22% are misread letters, 22% lost text, 15% extra text, 14% text in the wrong place,
     10% garbled stretches; punctuation, digits, accents, spaces and case make up the rest.
   - Lost text: the Vietnamese book.
   - Wrong place: captions beside text (Krafft), columns (the Marburg newspaper). Side notes (*Documenti principali*)
     were the largest part and are now read beside their paragraphs: core 3.886% → 3.798%.
4. **Decoration step (task #22)**: measured on dev (2026-12-22), and it stays on. Off, 18 pages get slightly worse; on, it
   cost about 230 errors, nearly all on three photographed Vietnamese pages, where the dark table around the book was
   taken for one ornament as large as the page. A dark mass that runs off the scan no longer counts, and that book reads
   the same with the step on or off (13.5%): dev core CER is 3.664% with the step, 3.667% without it. Fixed at the same time, on the Missale: words deleted anywhere above or
   below a drop cap, ornaments hidden by a misreading of themselves, hollow drop caps (pipeline.md, "Printed
   decoration"). Remaining Missale issues:
   - a second capital touching the cap ("IN illo": the N goes into the cap's image);
   - misread first words ("Nelina") leave the cap unlettered;
   - chant staves are kept as ornaments;
   - drop caps are read with Tesseract's stock models, not the ones the book probe chose;
   - about two stretches of ink per page still have no word (`runs/experiments/triage/lostink.py WORK` lists them).

   The lab scripts are in `runs/ornaments/` (`probe.py`, `sheet.py`, `trial.py`).
5. **Missale setting problems (task #23):** with `typography.fonts=1` the book is set in its own bold type. Left to
   check: single lines at the wrong size and letter-spaced headings. Consider turning fonts on by default.
   The page size is wrong in many books, because their scans claim an impossible resolution (72, 400 or 600 dpi: the
   Missale's PDF pages are 25 x 42 inches). Estimate the resolution when the claimed one is implausible.
6. **Fine-tune `lat` on Church Latin (task #21).** Needed: ǽ, ℣ and ℟, plus æ, œ and the acutes.
   - Orthography rules are in the memory note *church-latin-orthography*. Never normalize spelling.
   - Wikisource has few proofread Church Latin books; more sources are needed.
7. **Text in the original's colors** (asked for by the maintainer, 2026-12-21; matters most in Catholic liturgical
   books, whose rubrics are red). Done: words, single letters, drop caps, ornaments and figures keep their color in the
   LaTeX, and words and letters in ALTO (pipeline.md, stage 6). Still to do:
   - measure it: the share of words given the right ink, on pages marked by hand. This needs a public-domain
     liturgical book with red print (issue 2); the maintainer is making a list of such books. The Missale can only be
     checked on the maintainer's machine;
   - books with a third ink, or with text on a tinted ground, have not been seen yet;
   - ALTO does not give the color of a drop cap's letter, which it reads as part of the first word.
8. **Page clean-up beyond skew** (to be scoped with the maintainer). Stage 1 now paints the scanner bed as paper. Still
   open, in order of the errors they seem to cost:
   - photographed pages under uneven light, where shadowed paper is as dark as the bed (the Vietnamese dev book);
   - pages whose lines curve or lean differently across the page: no single angle fits them (Civilprozessordnung);
   - a strip of the facing page at the edge, read as text.
9. **Container image** (Docker or Podman) and a devcontainer. Proposed to the user; not yet approved.
10. **Font builder, remaining issues:**
   - spurious alternates;
   - lines with no x-height letters;
   - display headings;
   - Vietnamese thin print.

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
- public-domain pages only, never `~/Documents/Library` or the Missale;
- the key is read from the environment variable `GEMINI_API_KEY`, never written to files or logs;
- only from offline tools, never under the `local` profile;
- plain HTTP from the standard library, with a generic User-Agent.
