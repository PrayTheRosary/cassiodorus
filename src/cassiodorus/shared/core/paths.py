"""Where the repository keeps what the code reads: models, word lists, the Kraken environment."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # src/cassiodorus/shared/core/paths.py -> the repository
# resolved: this path is part of cache keys, and copies of the code (a frozen one for a benchmark) link to one folder
MODELS = (ROOT / "models").resolve()
