# The Cassiodorus pipeline

Cassiodorus turns a scanned book (PDF, DjVu, or a folder of page images) into a page-for-page LuaLaTeX edition, ALTO
XML, extracted images and rebuilt fonts, with no human in the loop. This page says what the finished book must be, and
how a book moves through the pipeline. The details have pages of their own:

| Page | What it covers |
| --- | --- |
| [stages/ingest.md](stages/ingest.md) | Stage 0: page images out of the source |
| [stages/preprocess.md](stages/preprocess.md) | Stage 1: true resolution, white paper, level lines |
| [stages/layout.md](stages/layout.md) | Stage 2: the book probe, regions and lines |
| [stages/first_read.md](stages/first_read.md) | Stage 3: reading twice, unreadable pages, print that nothing holds, daggers |
| [stages/decoration.md](stages/decoration.md) | Stage 3: rules, ornaments, pictures, drop caps and their letters |
| [stages/tables.md](stages/tables.md) | Stage 3: finding tables and reading their entries |
| [stages/font_loop.md](stages/font_loop.md) | Stage 4: styles, sizes, glyph clusters, signs told by shape, the word check |
| [stages/font_builder.md](stages/font_builder.md) | Stage 4: how a typeface is rebuilt from its prints |
| [stages/structure.md](stages/structure.md) | Stage 5: reading order, page furniture, side notes |
| [stages/assets.md](stages/assets.md) | Stage 6: images and inks |
| [stages/emit.md](stages/emit.md) | Stage 7: ALTO, LaTeX, corrections, reports, the finished pages |
| [fonts.md](fonts.md) | The rules a rebuilt font has to keep |
| [running.md](running.md) | Running a book: work folder, cache, tools, settings, memory |
| [measuring.md](measuring.md) | The benchmark, gold text, and how fonts and setting are measured |
| [status.md](status.md) | Where things stand, and what is next |
| [dependencies.md](dependencies.md) | Licenses of every tool and model |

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
| 0 | Ingest | source file → one master image per page | pikepdf, Poppler (`pdfimages`, `pdftoppm`), DjVuLibre (`ddjvu`, `djvused`), Pillow | working |
| 1 | Preprocess | master → gray and black-and-white page images, leveled and evened out | OpenCV, NumPy | working; no spread split, and no dewarping beyond lean and curl |
| 2 | Layout | page images → regions and lines; book probe picks typeface, language and model | Tesseract (or Kraken with `engine=kraken`) | working |
| 3 | First read | regions → words with glyph boxes, confidences and scripts | Tesseract; fête as second reader (Kraken instead, as an option); lexicons from Tesseract's models | working |
| 4 | Font loop | words and glyphs → text styles, glyph clusters, rebuilt fonts, corrected labels | OpenCV, potrace, fontTools | all on by default |
| 5 | Structure | regions and lines → reading order, side notes, page furniture marked (headers, page numbers, line numbers) | rules in `stages/structure/` | order and furniture only; no paragraphs, headings or note links |
| 6 | Assets | figures and fallback regions → cropped images | OpenCV (`stages/assets/crop_assets.py`) | working |
| 7 | Emit | document model → ALTO 4, LuaLaTeX, tables as CSV, quality report with the ink check; `cassiodorus typeset` makes the PDF and holds it against the scan | Python's ElementTree (ALTO), OpenCV (ink check), LuaLaTeX (`typeset`) | working; text set in the rebuilt fonts, FreeSerif for letters they lack |

```
source.pdf / .djvu / images
        │  0 ingest
        ▼
 pages/NNNN/master.* ──1 preprocess──▶ gray.png, bilevel.png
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
