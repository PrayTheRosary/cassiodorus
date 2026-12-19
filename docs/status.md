# Status and next steps

Handover, 2026-12-19. Read this before picking up work; [pipeline.md](pipeline.md) has the details.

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
- **Models release.** `dist/models-v1` is ready. Publish with `git push origin master`, then
  `gh release create models-v1 dist/models-v1/* --title 'Fine-tuned models (models-v1)' --notes-file dist/models-v1/release-notes.md`.
  A fresh clone sets up `models/` with `cassiodorus fetch-models`.
- **Measuring:**
  - Fonts: the lab scripts in `runs/fontlab/` (git-ignored). `exp.sh NAME SED` runs the three dev
    books; `bookcheck.sh` and `full.sh` run other books and the Missale.
  - CER: `runs/fontlab/rebench.py NAME [key=value]` reruns stages 4-7 on copies of dev-v13's work
    folders, about 20 s plus the stage time. The baseline is `runs/bench/rb-base`.

## Memory on large books (2026-12-19)

An 825-page book (the Missale, 1.95M glyphs) froze the desktop in stage 4: the glyph corrector held a
9 KB shape per glyph and Linux swapped instead of stopping the run. Fixed in 9bb165485a: the corrector
keeps only 64-number projections and its neighbour search works in bounded blocks; every command now
stops itself (exit 75, finished stages kept) when available memory falls under max(10% of RAM, 2 GiB)
(`shared/core/memguard.py`). Dev CER unchanged. On the Missale, stage 4 then peaked at 10.5 GB with
no swap through pass 1 and the corrector's shape step; the test was stopped during the corrector's
neighbour search, which had run 25 minutes without finishing or logging progress.

## Next steps, in order

0. **Speed up the corrector's neighbour search on large books** (memory is already bounded). It has no
   progress line, and on the Missale it ran for 25+ minutes. Log progress, measure it, then consider a
   cheaper search (e.g. neighbours only among glyphs of the few labels a shape is closest to).

1. **Measure the decoration step on dev (task #22, mostly done).** Stage 3 now takes frames,
   ornaments and drop caps out of the text into an image layer per page, puts each drop cap's letter
   back (`Line.initial`), and stage 6 has a cropper (pipeline.md, "Printed decoration"). It is on by
   default but **not yet measured on dev**: run `runs/ornaments/rebench3.py NAME` (stages 3-7 on
   copies of dev-v13's work folders) with `decoration=0` and `decoration=1` and compare. Turn it off
   by default if dev gets worse. Remaining Missale issues:
   - a second capital touching the cap ("IN illo": the N goes into the cap's image);
   - misread first words ("Nelina") leave the cap unlettered;
   - chant staves are kept as ornaments; the ornament crops are the gray image, not the colour scan.

   The lab scripts are in `runs/ornaments/` (`probe.py` draws a page's decoration, `sheet.py` makes
   contact sheets of caps and ornaments, `trial.py` runs the step on chosen pages).
2. **Missale setting problems (task #23):**
   - single lines set at the wrong size ("Mundet et" huge, "populum" tiny);
   - letter-spaced headings;
   - the book is mostly bold but renders regular.

   Check with `typography.fonts=1`, and consider turning fonts on by default.
3. **Fine-tune `lat` on Church Latin (task #21).** Needed: ǽ, ℣ and ℟, plus æ, œ and the acutes.
   - Orthography rules are in the memory note *church-latin-orthography*. Never normalize spelling.
   - Wikisource has few proofread Church Latin books; more sources are needed.
4. **Container image** (Docker or Podman) and a devcontainer. Proposed to the user; not yet approved.
5. **Font builder, remaining issues:**
   - spurious alternates;
   - lines with no x-height letters;
   - display headings;
   - Vietnamese thin print.

## External services

Gemini (Google AI) may be used for bulk visual triage, comparing rendered pages with scans, and for
draft transcriptions to cross-check against Tesseract and Kraken. The rules:
- public-domain pages only, never `~/Documents/Library`;
- the key is read from the environment variable `GEMINI_API_KEY`, never written to files or logs;
- only from offline tools, never under the `local` profile;
- plain HTTP from the standard library, with a generic User-Agent.
