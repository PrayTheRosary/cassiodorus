"""Where the repository keeps what the code reads: models, word lists, the Kraken environment."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # src/cassiodorus/core/paths.py -> the repository
MODELS = ROOT / "models"
