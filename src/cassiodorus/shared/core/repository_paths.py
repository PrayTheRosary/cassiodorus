"""Where the repository keeps what the code reads: models, word lists, the Kraken environment."""

from __future__ import annotations

from pathlib import Path

# src/cassiodorus/shared/core/repository_paths.py -> the repository
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
# resolved: this path is part of cache keys, and copies of the code (a frozen one for a benchmark) link to one folder
MODELS_FOLDER = (REPOSITORY_ROOT / "models").resolve()
# Tesseract's own models: where Ubuntu's packages put them; where there is no such folder (macOS),
# one flat folder of links that you make once (docs/macos.md).
_UBUNTU_TESSDATA_FOLDER = Path("/usr/share/tesseract-ocr/5/tessdata")
SYSTEM_TESSDATA_FOLDER = (_UBUNTU_TESSDATA_FOLDER
                          if _UBUNTU_TESSDATA_FOLDER.is_dir() else MODELS_FOLDER / "tessdata_flat")
