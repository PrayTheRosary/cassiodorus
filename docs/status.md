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
- **Glyph corrector** (`--set glyphs=1`). Now a net gain: dev core CER 4.421% → 4.404%. It is still
  off by default.
- **Models release.** `dist/models-v1` is ready. Publish with `git push origin master`, then
  `gh release create models-v1 dist/models-v1/* --title 'Fine-tuned models (models-v1)' --notes-file dist/models-v1/release-notes.md`.
  A fresh clone sets up `models/` with `cassiodorus fetch-models`.
- **Measuring:**
  - Fonts: the lab scripts in `runs/fontlab/` (git-ignored). `exp.sh NAME SED` runs the three dev
    books; `bookcheck.sh` and `full.sh` run other books and the Missale.
  - CER: `runs/fontlab/rebench.py NAME [key=value]` reruns stages 4-7 on copies of dev-v13's work
    folders, about 20 s plus the stage time. The baseline is `runs/bench/rb-base`.

## Next steps, in order

1. **Turn the glyph corrector on by default** (`glyphs=1`), and update pipeline.md and README.
2. **Missale image regions (task #22).** Layout finds only text regions, and there is no cropper, so
   emit draws empty `\framebox`es. Work needed:
   - detect drop caps, ornaments and the page frame (OpenCV);
   - implement the `cropper` slot;
   - put each drop cap's letter back into its first word ("Espice" → "Respice");
   - drop the frame fragments read as "|", "`" and "I".

   The user's full Missale run is in `test/` (`test/out/latex/book.pdf`).
3. **Missale setting problems (task #23):**
   - single lines set at the wrong size ("Mundet et" huge, "populum" tiny);
   - letter-spaced headings;
   - the book is mostly bold but renders regular.

   Check with `typography.fonts=1`, and consider turning fonts on by default.
4. **Fine-tune `lat` on Church Latin (task #21).** Needed: ǽ, ℣ and ℟, plus æ, œ and the acutes.
   - Orthography rules are in the memory note *church-latin-orthography*. Never normalize spelling.
   - Wikisource has few proofread Church Latin books; more sources are needed.
5. **Container image** (Docker or Podman) and a devcontainer. Proposed to the user; not yet approved.
6. **Font builder, remaining issues:**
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
