# clear-eyes

Turns scanned book PDFs into a page-for-page LuaLaTeX edition, extracted images, ALTO XML and rebuilt
OpenType versions of the book's typefaces, with no human in the loop.

Status: skeleton. The document model, stage contracts, routing, writers and tests are in place and use
only the Python standard library. Every external tool waits for its cost/benefit review.

```
uv run clear-eyes stages            # the eight stages
uv run clear-eyes profiles          # local / hybrid / max-quality
uv run clear-eyes run BOOK.pdf --work WORKDIR [--profile local] [--from N] [--to N]
PYTHONPATH=src:tests python3 -m unittest discover -s tests
```

Layout:

| Path | What |
| --- | --- |
| `src/clear_eyes/model/` | Document model (geometry + meaning) and its JSON round trip |
| `src/clear_eyes/stages.py` | The eight stages; each degrades with a flag when its tool slot is empty |
| `src/clear_eyes/pipeline.py` | Stage runner with per-stage caching and the network guard |
| `src/clear_eyes/tools.py` | Tool slots (`Toolkit`) and the interfaces for extract, preprocess, structure, crop |
| `src/clear_eyes/backends/` | Recognizer, layout and judge interfaces; router; remote-result cache |
| `src/clear_eyes/typography.py` | Font-loop control flow: each pass re-decides word styles and scripts, then rebuilds fonts |
| `src/clear_eyes/boundaries.py` | Script boundaries: first estimate from text, look-alike letters, re-reading words in a new script |
| `src/clear_eyes/emit/` | ALTO 4, page-for-page LuaLaTeX, quality report |
| `src/clear_eyes/scripts.py` | Script plugins (support level, direction, LaTeX language) |
| `corpus/` | Catalog and selection scripts for the gold-standard book corpus |
