# Dependencies and licenses

Everything Cassiodorus runs, the models it loads, and the data it trains and scores on, with
versions as installed on the development machine (December 2026). Package licenses are taken from
each package's own metadata. For system programs and models, they come from the project or the
distribution. "Runs as" says how a tool is used: a separate program the pipeline calls (its license
stays separate from ours), a library loaded into our process, or a separate Python environment.

Cassiodorus itself has no license yet. The spec sheet recommends Apache-2.0, with every GPL tool
used only as a separate program. The table below follows that rule: no GPL or AGPL code is loaded
into the pipeline's own process.

## Python packages (main environment, `uv sync`)

| Package | Version | License | Runs as | Used for |
| --- | --- | --- | --- | --- |
| NumPy | 2.5.5 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | library | image arrays everywhere |
| OpenCV (`opencv-python-headless`) | 5.1.0.95 | Apache-2.0 | library | deskew, lighting, binarization, crops (stages 1-3, training lines) |
| scikit-image | 0.26.0 | BSD-3-Clause | library | Sauvola binarization (stage 1) |
| Pillow | 13.0.0 | MIT-CMU (HPND) | library | reading and writing page images (stage 0, training) |
| fontTools | 4.69.1 | MIT | library | installed for the font loop's font builder (stage 4); not used yet |
| pikepdf | 10.18.4 | MPL-2.0 | library | installed for PDF inspection; not used yet |
| lxml (dev group) | 6.2.1 | BSD-3-Clause | library | installed for TEI/ALTO work; not used yet (the code uses Python's ElementTree) |

Pulled in by those: SciPy 1.18.1 (BSD-3-Clause), ImageIO 2.38.2 (BSD-2-Clause), tifffile 2026.12.12
(BSD-3-Clause), NetworkX 3.7 (BSD-3-Clause), lazy-loader 0.6 (BSD-3-Clause), packaging 26.4
(Apache-2.0 OR BSD-2-Clause). Python 3.12 itself is under the PSF License 2.0, and uv, which manages
the environments, is MIT OR Apache-2.0.

## Kraken environment (`.venv-kraken`, separate process)

Kraken runs only in its own environment and is reached through a worker process
(`engines/kraken_worker.py`), for the optional second reader, `engine=kraken`, and model
fine-tuning (`ketos`).

| Package | Version | License | Used for |
| --- | --- | --- | --- |
| Kraken (with `ketos`) | 7.3 | Apache-2.0 | line recognition, baseline layout, fine-tuning |
| PyTorch | 2.9.1+rocm6.4 | BSD-3-Clause | neural network runtime on the AMD GPU |
| torchvision | 0.24.1+rocm6.4 | BSD-3-Clause | image transforms for Kraken |
| pytorch-triton-rocm | 3.5.1 | MIT | GPU kernels for PyTorch |
| Lightning / PyTorch Lightning | 2.6.6 | Apache-2.0 | Kraken's training loop |
| torchmetrics | 1.9.0 | Apache-2.0 | training metrics |
| coremltools | 9.0 | BSD-3-Clause | reading and writing `.mlmodel` files |
| safetensors | 0.7.0 | Apache-2.0 | checkpoint weights |
| Shapely | 2.1.2 | BSD-3-Clause | line polygons |
| scikit-learn | 1.7.2 | BSD-3-Clause | used by Kraken |
| SciPy / scikit-image / NumPy / Pillow / lxml | 1.16.3 / 0.26.0 / 2.4.6 / 13.0.0 / 6.2.1 | as above | used by Kraken |
| pyarrow | 26.0.1 | Apache-2.0 | Kraken's binary training datasets |
| regex | 2026.12.10 | Apache-2.0 AND CNRI-Python | text normalization |
| jsonschema, rich, click, platformdirs, Jinja2, threadpoolctl | various | MIT or BSD-3-Clause | Kraken's command line and output |

The ROCm 6.4 runtime that ships inside the PyTorch wheels is mostly under MIT and Apache-2.0 licenses.

## System programs (Ubuntu 24.04 packages)

All of these run as separate programs, called through `subprocess`.

| Program | Package and version | License | Used for |
| --- | --- | --- | --- |
| Tesseract (`tesseract`, `combine_tessdata`, `lstmtraining`, `unicharset_extractor`, `merge_unicharsets`, `dawg2wordlist`) | `tesseract-ocr` 5.3.4 | Apache-2.0 | layout and recognition (stages 2-3), word lists (`text/lexicon.py`), fine-tuning |
| Poppler (`pdfimages`, `pdftoppm`, `pdfinfo`) | `poppler-utils` 24.02.0 | GPL-2.0-or-later (parts GPL-3.0) | PDF page extraction (stage 0) |
| DjVuLibre (`ddjvu`, `djvused`, `djvudump`) | `djvulibre-bin` 3.5.28 | GPL-2.0-or-later | DjVu page extraction (stage 0) |
| LuaLaTeX (LuaHBTeX 1.17.0, TeX Live 2023) | `texlive-luatex` 2023.20240207 | GPL-2.0-or-later (LuaTeX); TeX Live packages under free licenses, mostly LPPL-1.3c | typesetting the emitted `.tex` (stage 7 output; not run by the pipeline) |
| polyglossia, fontspec | in TeX Live 2023 | LPPL-1.3c | languages and fonts in the emitted LaTeX |
| potrace | `potrace` 1.16 | GPL-3.0-or-later | planned: tracing glyph outlines in the font loop (stage 4); not used yet |
| FontForge | `fontforge` 20230101 | GPL-3.0-or-later (some parts BSD) | planned: font clean-up and checks in the font loop; not used yet |

## Fonts

| Font | Source | License | Used for |
| --- | --- | --- | --- |
| FreeSerif (GNU FreeFont) | TeX Live; also `fonts-freefont-otf` 20211204 | GPL-3.0-or-later with the font exception (embedding in documents does not make them GPL) | placeholder text font in the LaTeX output until rebuilt fonts exist |

## Models

All models are git-ignored and live under `models/`.

| Model | Source | License | Used for |
| --- | --- | --- | --- |
| Tesseract `script/Latin`, `script/Fraktur`, language models (`deu`, `frk`, `fra`, `vie`, `ell`, `rus`, `heb`, …) | `tesseract-ocr-script-*` and `tesseract-ocr-*` packages (tessdata_fast 4.1.0) and tessdata_best (float), from the Tesseract project | Apache-2.0 | recognition, the book probe, base models for fine-tuning |
| `radical-stroke.txt` | Tesseract langdata_lstm | Apache-2.0 | required by Tesseract training |
| Word lists `models/lexicons/*.txt` | extracted from Tesseract's language models with `dawg2wordlist` | Apache-2.0 (derived from tessdata) | choosing between two readings (second reader) |
| Our fine-tuned Tesseract models: `Fraktur_ce4`, `Latin_ce`, `Latin_ml`, `Latin_vi` | trained here from tessdata_best on corpus lines | Apache-2.0 base; see the training-data note below | default recognition models when present |
| CATMuS-Print Large (`catmus-print-large.mlmodel`) | Zenodo | CC-BY-4.0 (attribution required) | Kraken second reader, Antiqua |
| Austrian Newspapers Fraktur (`austriannewspapers.mlmodel`) | Zenodo | CC-BY-SA-4.0 (attribution, share-alike) | Kraken second reader, Fraktur |
| Our fine-tuned Kraken models: `catmus-ce1.mlmodel`, `frk-ce1.mlmodel` | trained here from the two above | inherit CC-BY-4.0 and CC-BY-SA-4.0 respectively; see the training-data note below | experiments only; not used by default |

## Corpus and gold data

The corpus lives in `corpus/data/` (git-ignored) and is used for training and scoring only; none of
it is redistributed.

| Source | What | License |
| --- | --- | --- |
| Wikisource (several languages) | page scans | public domain in the US: the corpus only takes books published in 1930 or earlier |
| Wikisource | proofread transcriptions (wikitext and rendered pages) | CC-BY-SA-4.0 (Wikimedia text license) |
| Deutsches Textarchiv (DTA) | page images | public domain scans of pre-1930 books |
| Deutsches Textarchiv (DTA) | TEI transcriptions | set per book in each file's `<licence>`. Of 92 downloaded books: 55 CC-BY-SA-4.0, 17 CC0-1.0, 13 CC-BY-4.0, 6 CC-BY-NC-3.0-DE, 1 CC-BY-SA-2.0-DE |
| `~/Documents/Library` | modern books, in copyright | local testing only: never committed, never sent to a service, never used in anything shared |

**Training-data note.** Our fine-tuned models learn from these transcriptions. Before any of those
models is published, check two things. First, whether the share-alike terms (CC-BY-SA from Wikisource
and most of DTA, and from the Austrian Newspapers base model) carry over to a model trained on them.
Second, whether the 6 DTA books under CC-BY-NC were in the training lines. If they were, retrain
without them or keep the models non-commercial. A model kept for our own use raises no question.
