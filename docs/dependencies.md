# Dependencies and licenses

Everything Cassiodorus runs, the models it loads, and the data it trains and scores on, with
versions as installed on the development machine (December 2026). Package licenses are taken from
each package's own metadata. For system programs and models, they come from the project or the
distribution. "Runs as" says how a tool is used: a library loaded into our process, a separate
program the pipeline calls, or a separate Python environment.

## Cassiodorus's license

Cassiodorus is licensed under the **GNU General Public License, version 3 or later**
(GPL-3.0-or-later); the text is in [LICENSE](../LICENSE). Every code dependency below is under a
license that is compatible with it:
- Apache-2.0, MIT, BSD, PSF and MPL-2.0 can all be combined into a GPL-3.0 program;
- Poppler, DjVuLibre, potrace, FontForge and LuaTeX are GPL-2.0-or-later or GPL-3.0-or-later.

GPL tools may therefore be linked or imported directly; they need not be kept in separate processes.
A tool still runs as a separate program where that is simpler or faster, or where no maintained
Python binding exists. Kraken stays in its own environment for a different reason: it needs PyTorch
for ROCm and its own pinned versions. Adding any new library still needs its cost/benefit review
(AGENTS.md).

Two exceptions to the license compatibility:
- AGPL code (for example PyMuPDF) would be compatible too, but it would add the AGPL's
  network-service terms to the whole program, so it is not used.
- The models and the corpus are data, not code. Their own licenses (below) apply to them and to
  anything trained from them, separately from the GPL.

## Python packages (main environment, `uv sync`)

| Package | Version | License | Runs as | Used for |
| --- | --- | --- | --- | --- |
| NumPy | 2.5.5 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | library | image arrays everywhere |
| OpenCV (`opencv-python-headless`) | 5.1.0.95 | Apache-2.0 | library | deskew, lighting, binarization, crops, the ink check (stages 1-4, 6 and 7, training lines) |
| Pillow | 13.0.0 | MIT-CMU (HPND) | library | reading and writing page images (stage 0, training) |
| fontTools | 4.69.1 | MIT | library | writing the rebuilt fonts (stage 6), and measuring their letters for the word check and the LaTeX (stages 6 and 9) |
| pikepdf | 10.18.4 | MPL-2.0 | library | PDF structure in stage 0: page count, the images each page draws and their resolution |
| tesserocr | 2.13.0, built from source against the system libtesseract 5.3.4 and Leptonica 1.82 (`[tool.uv] no-binary-package`) | MIT | library | Tesseract in process for the probe, layout and recognition (stages 2-3); models stay loaded per worker thread |
| lxml (dev group) | 6.2.1 | BSD-3-Clause | library | installed for TEI/ALTO work; not used yet (the code uses Python's ElementTree) |

Pulled in by those: packaging 26.4 (Apache-2.0 OR BSD-2-Clause). scikit-image was used for Sauvola
binarization until OpenCV box filters replaced it (the same pixels, 4-5 times faster); it and what it
pulled in (SciPy, ImageIO, tifffile, NetworkX, lazy-loader) left the main environment. Python 3.12 itself is under the PSF License 2.0, and uv, which manages
the environments, is MIT OR Apache-2.0.

## Kraken environment (`.venv-kraken`, separate process)

Kraken runs only in its own environment and is reached through a worker process
(`shared/engines/kraken_worker.py`), for the optional second reader, `engine=kraken`, and model
fine-tuning (`ketos`). Fête, the default second reader, runs there too (`shared/engines/fete_worker.py`); the maintainer
approved it and what it needs on 2026-12-22.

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
| party (`party-atr`) | commit 968deb7c75 of `mittagessen/party` | Apache-2.0 | runs fête |
| timm | 1.0.32 | Apache-2.0 | fête's image encoder, used by party |
| python-bidi | 0.6.12 | LGPL | used by party |
| Shapely | 2.1.2 | BSD-3-Clause | line polygons |
| scikit-learn | 1.7.2 | BSD-3-Clause | used by Kraken |
| SciPy / scikit-image / NumPy / Pillow / lxml | 1.16.3 / 0.26.0 / 2.4.6 / 13.0.0 / 6.2.1 | as above | used by Kraken |
| pyarrow | 26.0.1 | Apache-2.0 | Kraken's binary training datasets |
| regex | 2026.12.10 | Apache-2.0 AND CNRI-Python | text normalization |
| jsonschema, rich, click, platformdirs, Jinja2, threadpoolctl | various | MIT or BSD-3-Clause | Kraken's command line and output |

The ROCm 6.4 runtime that ships inside the PyTorch wheels is mostly under MIT and Apache-2.0 licenses.

## System programs (Ubuntu 24.04 packages)

These run as separate programs, called through `subprocess`. Where a binding would be cleaner or
faster, it is listed under "Python bindings considered" below.

| Program | Package and version | License | Used for |
| --- | --- | --- | --- |
| Tesseract programs (`tesseract`, `combine_tessdata`, `lstmtraining`, `unicharset_extractor`, `merge_unicharsets`, `dawg2wordlist`) | `tesseract-ocr` 5.3.4 | Apache-2.0 | model alphabets and word lists (`shared/text/lexicon.py`), fine-tuning; reading pages goes through the library (tesserocr, above) |
| libtesseract, Leptonica (headers to build tesserocr) | `libtesseract-dev` 5.3.4, `libleptonica-dev` 1.82.0 | Apache-2.0, BSD-2-Clause | linked into tesserocr |
| Poppler (`pdfimages`, `pdftoppm`, `pdftocairo`, `pdftohtml`) | `poppler-utils` 24.02.0 | GPL-2.0-or-later (parts GPL-3.0) | PDF page extraction and rendering (stage 0), the finished pages (stage 9, `review`); `pdfinfo` and `pdftotext` in tests |
| DjVuLibre (`ddjvu`, `djvused`) | `djvulibre-bin` 3.5.28 | GPL-2.0-or-later | DjVu page extraction and page resolution (stage 0) |
| LuaLaTeX (LuaHBTeX 1.17.0, TeX Live 2023) | `texlive-luatex` 2023.20240207 | GPL-2.0-or-later (LuaTeX); TeX Live packages under free licenses, mostly LPPL-1.3c | typesetting the emitted `.tex` (stage 9 output; not run by the pipeline) |
| polyglossia, fontspec, pict2e, array, graphicx, color | in TeX Live 2023 | LPPL-1.3c | languages, fonts, drawn rules, tables, images and inks in the emitted LaTeX |
| potrace | `potrace` 1.16 | GPL-3.0-or-later | tracing the outlines of rebuilt letters and initials (stage 6) |
| FontForge | `fontforge` 20230101 | GPL-3.0-or-later (some parts BSD) | not used: potrace and fontTools build the fonts. It was planned for cleaning them up |

## Python bindings considered

With the GPL-3.0 license, any of these may be imported directly. Each one is a new library and needs
approval before it is added.

| Binding | License | Would replace | Saving measured or estimated | Cost | Status |
| --- | --- | --- | --- | --- | --- |
| tesserocr | MIT (binds Apache-2.0 libtesseract) | starting the `tesseract` program for each page read and crop | 0.5 s per full-page read (1.58 s to 1.08 s on one page); the Missale check sample 50 s to 43 s; output byte-identical on all seven check samples | a compiled extension built against `libtesseract-dev` and `libleptonica-dev` | adopted (December 2026) |
| python-djvulibre | GPL-2.0-or-later | `ddjvu` and `djvused` | about 0.1-0.2 s per page, and pages decoded straight to memory | needs `libdjvulibre-dev` to build; releases are infrequent | not worth it yet |
| python-poppler (poppler-cpp) | GPL-2.0-or-later | `pdftoppm`, `pdfimages` | small: rendering time dominates, not process start | build against `libpoppler-cpp-dev`; thinly maintained | not worth it |
| FontForge's `fontforge` module | GPL-3.0-or-later | the planned font clean-up step | none: there is no such step | the Ubuntu module is built for the system Python 3.12; the pipeline runs on Python 3.14 | only if that step is built |
| pypotrace, potracer | GPL-2.0 | starting the `potrace` program (stage 6) | not measured | pypotrace is unmaintained; potracer is pure Python and slow | not worth it: the program is used |

The Tesseract training tools (`lstmtraining`, `combine_tessdata`, `dawg2wordlist`) have no Python
binding and stay separate programs.

## Fonts

| Font | Source | License | Used for |
| --- | --- | --- | --- |
| FreeSerif (GNU FreeFont) | TeX Live; also `fonts-freefont-otf` 20211204 | GPL-3.0-or-later with the font exception (embedding in documents does not make them GPL) | main font of the LaTeX output: letters that the rebuilt fonts lack, and all text with `font_loop.fonts=0` |

Fonts that rebuilt fonts are compared with (`offline/evaluation/typeface_comparison.py`, `corpus/typefaces.csv`). None is part of
the project or needed to run it; those from the Google Fonts repository are loaded from a downloaded file.

| Font | Source | License |
| --- | --- | --- |
| Old Standard | TeX Live `oldstandard` | OFL-1.1 |
| yfrak | TeX Live `yfonts-otf` | OFL-1.1 |
| UnifrakturMaguntia | Google Fonts repository | OFL-1.1 |
| IM Fell English | TeX Live `imfellenglish` | OFL-1.1 |
| Libre Caslon Text | Google Fonts repository | OFL-1.1 |

## Models

All models are git-ignored and live under `models/`.

| Model | Source | License | Used for |
| --- | --- | --- | --- |
| Tesseract `script/Latin`, `script/Fraktur`, language models (`deu`, `frk`, `fra`, `vie`, `ell`, `rus`, `heb`, …) | `tesseract-ocr-script-*` and `tesseract-ocr-*` packages (tessdata_fast 4.1.0) and tessdata_best (float), from the Tesseract project | Apache-2.0 | recognition, the book probe, base models for fine-tuning |
| `radical-stroke.txt` | Tesseract langdata_lstm | Apache-2.0 | required by Tesseract training |
| Word lists `models/lexicons/*.txt` | extracted from Tesseract's language models with `dawg2wordlist` | Apache-2.0 (derived from tessdata) | choosing between two readings (second reader) |
| Our fine-tuned Tesseract models: `Fraktur_ce4`, `Latin_ce`, `Latin_ml`, `Latin_vi` | trained here from tessdata_best on corpus lines | Apache-2.0, as their base (see the training-data note below) | default recognition models when present |
| CATMuS-Print Large (`catmus-print-large.mlmodel`) | Zenodo | CC-BY-4.0 (attribution required) | Kraken second reader, Antiqua |
| Austrian Newspapers Fraktur (`austriannewspapers.mlmodel`) | Zenodo | CC-BY-SA-4.0 (attribution, share-alike) | Kraken second reader, Fraktur |
| Fête (`fete.safetensors`, 250 MB) | [Zenodo 24602222](https://zenodo.org/records/24602222), Benjamin Kiessling | Apache-2.0 | second reading of every line, by default |
| Our fine-tuned Kraken models: `catmus-ce1.mlmodel`, `frk-ce1.mlmodel` | trained here from the two above | inherit CC-BY-4.0 and CC-BY-SA-4.0 respectively; see the training-data note below | experiments only; not used by default |

## Hosted services

None in the pipeline. Offline commands use one, asked for by the maintainer (2026-12-23):

| Service | Used by | What it gets | Terms |
| --- | --- | --- | --- |
| Google Gemini API (`gemini-4-hydrogen`) | `cassiodorus review` | pictures of pages of public-domain books, scan and finished page | paid tier: Google says it does not use the content to improve its products; the user's key bills the user |

`cassiodorus review --publish` and the project's issues use GitHub through its `gh` program (MIT).

## Corpus and gold data

The corpus lives in `corpus/data/` (git-ignored) and is used for training and scoring only; none of
it is redistributed.

| Source | What | License |
| --- | --- | --- |
| Wikisource (several languages) | page scans | public domain in the US: the corpus only takes books published in 1930 or earlier |
| Wikisource | proofread transcriptions (wikitext and rendered pages) | CC-BY-SA-4.0 (Wikimedia text license) |
| Deutsches Textarchiv (DTA) | page images | public domain scans of pre-1930 books |
| Internet Archive, item `bub_gb_4ikPAAAAYAAJ` (`corpus/scans.csv`) | page images of Pataky's lexicon, vol. 2 (1898), Harvard's copy scanned by Google | Public Domain Mark 1.0, by the item's own record |
| Deutsches Textarchiv (DTA) | TEI transcriptions | set per book in each file's `<licence>`. Of 92 downloaded books: 55 CC-BY-SA-4.0, 17 CC0-1.0, 13 CC-BY-4.0, 6 CC-BY-NC-3.0-DE, 1 CC-BY-SA-2.0-DE |
| `~/Documents/Library` | modern books, in copyright | local testing only: never committed, never sent to a service, never used in anything shared |

**Training-data note.** Our fine-tuned models learn from these transcriptions. The project's
position (decided 2026-12-19): the licenses of the training text do not carry over to the trained
weights, so a fine-tuned model is licensed as its base model is. Sharing one therefore follows the
base model's terms: Apache-2.0 for the Tesseract models (keep the license and notices, and say the
model was fine-tuned), CC-BY-4.0 for models from CATMuS-Print (attribution) and CC-BY-SA-4.0 for
models from Austrian Newspapers (attribution, share-alike). The Library books are never training
data in any case.
