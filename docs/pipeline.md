# The Cassiodorus pipeline

Cassiodorus turns a scanned book (PDF, DjVu, or a folder of page images) into a page-for-page LuaLaTeX edition, ALTO
XML, extracted images and rebuilt fonts, with no human in the loop. This page says how a book moves through the pipeline.
What the finished book may change and what it must keep is in [fidelity.md](fidelity.md), and the details have pages of
their own:

| Page | What it covers |
| --- | --- |
| [fidelity.md](fidelity.md) | What may differ from the scan and what may not; the page review reads it too |
| [stages/ingest.md](stages/ingest.md) | Stage 0: page images out of the source |
| [stages/preprocess.md](stages/preprocess.md) | Stage 1: true resolution, white paper, level lines |
| [stages/layout.md](stages/layout.md) | Stage 2: the book probe, regions and lines |
| [stages/first_read.md](stages/first_read.md) | Stage 3: Tesseract's text, doubtful blocks, scripts, specks read as letters |
| [stages/decoration.md](stages/decoration.md) | Stage 4: rules, ornaments, pictures, drop caps and their letters |
| [stages/tables.md](stages/tables.md) | Stage 4: finding tables and reading their entries |
| [stages/complete_read.md](stages/complete_read.md) | Stage 5: the second reading, unreadable pages, print that nothing holds, daggers |
| [stages/font_loop.md](stages/font_loop.md) | Stage 6: styles, sizes, glyph clusters, signs told by shape, the word check |
| [stages/font_builder.md](stages/font_builder.md) | Stage 6: how a typeface is rebuilt from its prints |
| [stages/structure.md](stages/structure.md) | Stage 7: reading order, page furniture, side notes |
| [stages/assets.md](stages/assets.md) | Stage 8: images and inks |
| [stages/emit.md](stages/emit.md) | Stage 9: ALTO, LaTeX, corrections, reports, the finished pages |
| [fonts.md](fonts.md) | The rules a rebuilt font has to keep |
| [running.md](running.md) | Running a book: work folder, cache, tools, settings, memory |
| [measuring.md](measuring.md) | The benchmark, gold text, and how fonts and setting are measured |
| [status.md](status.md) | Where things stand, and what is next |
| [dependencies.md](dependencies.md) | Licenses of every tool and model |

## Scope

Cassiodorus's pipeline is meant to produce an identical version of the originally intended typeset of a book using LuaLaTeX. However, because of errors introduced in various places, as well as other considerations like taking advantage of native features, we may correct certain features in a way that diverges with the original scan. Things we may change as well as things we won't change are listed in [Fidelity](fidelity.md).

## At a glance

| # | Stage | Input → output | Tools | State |
| --- | --- | --- | --- | --- |
| 0 | Ingest | source file → one master image per page | pikepdf, Poppler (`pdfimages`, `pdftoppm`), DjVuLibre (`ddjvu`, `djvused`), Pillow | working |
| 1 | Preprocess | master → gray and black-and-white page images, leveled and evened out | OpenCV, NumPy | working; no spread split, and no dewarping beyond lean and curl |
| 2 | Layout | page images → regions and lines; book probe picks typeface, language and model | Tesseract (or Kraken with `engine=kraken`) | working |
| 3 | First read | regions → words with glyph boxes, confidences and scripts | Tesseract; lexicons from its models | working |
| 4 | Special blocks | words → decoration, drop caps, pictures and tables set apart from them | OpenCV, Tesseract (table entries) | working |
| 5 | Complete read | words and unread print → every line read twice, all print in a word or an image, drop caps lettered | fête as second reader (Kraken instead, as an option), Tesseract | working |
| 6 | Font loop | words and glyphs → text styles, glyph clusters, rebuilt fonts, corrected labels | OpenCV, potrace, fontTools | all on by default |
| 7 | Structure | regions and lines → reading order, side notes, page furniture marked (headers, page numbers, line numbers) | rules in `stages/structure/` | order and furniture only; no paragraphs, headings or note links |
| 8 | Assets | figures and fallback regions → cropped images | OpenCV (`stages/assets/crop_assets.py`) | working |
| 9 | Emit | document model → ALTO 4, LuaLaTeX, tables as CSV, quality report with the ink check; `cassiodorus typeset` makes the PDF and holds it against the scan | Python's ElementTree (ALTO), OpenCV (ink check), LuaLaTeX (`typeset`) | working; text set in the rebuilt fonts, FreeSerif for letters they lack |

```
source.pdf / .djvu / images
        │  0 ingest
        ▼
 pages/NNNN/master.* ──1 preprocess──▶ gray.png, bilevel.png
        │  2 layout (book probe first: typeface, language, Tesseract model)
        ▼
 regions + lines ──3 first_read─▶ words, glyph boxes, scripts
        │  4 special_blocks (decoration, drop caps, tables; doubtful_blocks.json shows where)
        ▼
 text, decoration layer, tables ──5 complete_read─▶ every line read twice, drop_caps.json lettered
        │  6 font_loop (styles ⇄ glyph clusters ⇄ fonts ⇄ re-set and compare)
        ▼
 styled, corrected text ──7 structure──▶ order, furniture ──8 assets──▶ crops
        │  9 emit
        ▼
 out/alto/*.xml   out/latex/book.tex   out/images/   out/text/   out/tables/*.csv   out/report/report.json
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

Two stages also leave a file beside their `book.json`, with what a later stage needs and the book has no place for
(`shared/core/stage_sidecar.py`): `03-first_read/doubtful_blocks.json` has what was read of the blocks kept as images, and
`04-special_blocks/drop_caps.json` the drop caps found, which get their letters in stage 5.

A stage that has no tool for its slot does not fail: it leaves the model as it found it and adds a
flag that says what was skipped, and the flag reaches the quality report.
