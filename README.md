# clear-eyes

Turns scanned book PDFs into a page-for-page LuaLaTeX edition, extracted images, ALTO XML and rebuilt
OpenType versions of the book's typefaces, with no human in the loop.

Status: first working pipeline. Stages 0-3 and 5 run with real tools (Poppler, DjVuLibre, OpenCV,
scikit-image, Tesseract), scored against gold transcriptions with `clear-eyes bench`. The typography
loop, the judge and the cropper are still empty slots (see "Open items").

```
uv run clear-eyes run SOURCE --work WORKDIR [--profile local] [--from N] [--to N]
    # SOURCE: a PDF, a DjVu file, or a folder of page images
uv run clear-eyes bench --name RUN [--split dev] [--strata de-fraktur,en] [--books N] [--pages 12] [--set KEY=VALUE]
    # scores the pipeline on gold pages of downloaded corpus books; results in runs/bench/RUN/
uv run clear-eyes stages            # the eight stages
uv run clear-eyes profiles          # local / hybrid / max-quality
PYTHONPATH=src:tests .venv/bin/python -m unittest discover -s tests
```

System programs used (installed with apt): `tesseract-ocr` with the `script-latn` and `script-frak`
models, `poppler-utils`, `djvulibre-bin`, `potrace`, `fontforge`, LuaLaTeX from TeX Live.
Python packages are in `pyproject.toml` (`uv sync`).

## Corpus

`corpus/milestone1.csv` lists the 421 approved milestone-1 books (split per book into train, dev and
test). `python3 -I corpus/download.py` fetches scans and gold transcriptions into `corpus/data/`
(git-ignored): Wikisource scans with every page's wikitext, plus rendered gold for a sample of 12 pages
per dev/test book; DTA page images with the TEI transcription from DTA's public bulk download.

## Scoring

`src/clear_eyes/evaluation.py` defines two character error rates per page:

- **strict**: every difference from the transcription counts (NFC, whitespace collapsed);
- **adjusted**: transcription conventions are removed from both sides first (`ADJUSTMENTS`): long s,
  r rotunda, Fraktur ͤ-umlauts, ligature characters, line-end hyphens (the word is joined), dash and
  quote variants, ellipsis, spaces before punctuation, invisible characters. Spelling, case and
  letters still count. "Perfect" means an adjusted error count of 0.

Body text (running text and footnotes) and page furniture (running headers, page numbers, catchwords,
signature marks) are scored separately: gold sources record furniture inconsistently. A word split
across a page break is counted where each part is printed (`bench.split_word_adjust`). We iterate on
the dev split and score the test split only at checkpoints.

## Layout

| Path | What |
| --- | --- |
| `src/clear_eyes/model/` | Document model (geometry + meaning) and its JSON round trip |
| `src/clear_eyes/stages.py` | The eight stages; each degrades with a flag when its tool slot is empty |
| `src/clear_eyes/pipeline.py` | Stage runner; a stage's cache key covers its input, profile, code and tools |
| `src/clear_eyes/tools.py` | Tool slots (`Toolkit`), their interfaces, and `default_toolkit` (the approved tools) |
| `src/clear_eyes/adapters/` | Wrappers around external tools: sources (Poppler, DjVuLibre), preprocess (OpenCV), Tesseract |
| `src/clear_eyes/structure.py` | Stage 5 rules: page furniture |
| `src/clear_eyes/backends/` | Recognizer, layout and judge interfaces; router; remote-result cache |
| `src/clear_eyes/typography.py` | Font-loop control flow: each pass re-decides word styles and scripts, then rebuilds fonts |
| `src/clear_eyes/boundaries.py` | Script boundaries: first estimate from text, look-alike letters, re-reading words in a new script |
| `src/clear_eyes/emit/` | ALTO 4, page-for-page LuaLaTeX, quality report |
| `src/clear_eyes/scripts.py` | Script plugins (support level, direction, LaTeX language) |
| `src/clear_eyes/gold.py` | Gold transcriptions as page text (rendered Wikisource HTML, DTA TEI) |
| `src/clear_eyes/evaluation.py` | Edit distance, strict and adjusted CER |
| `src/clear_eyes/bench.py` | The benchmark runner |
| `corpus/` | Catalog, selection and download scripts for the gold-standard corpus |

## Open items

- Typeface (Antiqua/Fraktur) is chosen per region by Tesseract confidence, which barely separates the
  two; a real script tagger is next.
- Preprocessing does not yet split spreads, dewarp or crop page edges.
- Typography loop, judge and cropper slots are empty; output fonts are the placeholder.
- Wikisource indexes whose scans are separate page images (no single file) are not downloaded yet.
