"""Word lists per language, for judging which of two readings of a line is more plausible.

The lists come from Tesseract's own language models: each .traineddata holds a word list (a DAWG) that
Tesseract's dawg2wordlist tool writes out as text. They are modern-spelling lists of tens of thousands
of forms; that is enough to tell a reading made of words from one made of misread letters, which is
all they are used for. Written once to models/lexicons/<tesseract code>.txt.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from cassiodorus.shared.core.paths import MODELS as REPO_MODELS

LEXICONS = REPO_MODELS / "lexicons"
TESSDATA = Path("/usr/share/tesseract-ocr/5/tessdata")
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
HISTORIC = str.maketrans({"ſ": "s", "ꝛ": "r"})  # printed forms the modern lists spell otherwise


def _extract(code: str, dest: Path) -> None:
    model = TESSDATA / f"{code}.traineddata"
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / f"{code}."
        subprocess.run(["combine_tessdata", "-u", str(model), str(prefix)], capture_output=True, check=True)
        out = Path(tmp) / "words.txt"
        subprocess.run(["dawg2wordlist", f"{prefix}lstm-unicharset", f"{prefix}lstm-word-dawg", str(out)],
                       capture_output=True, check=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(out.read_text())


@lru_cache(maxsize=None)
def lexicon(code: str) -> frozenset[str]:
    """Words of one Tesseract language model (e.g. "deu"), lower-cased; empty if the model is missing."""
    path = LEXICONS / f"{code}.txt"
    if not path.exists():
        if not (TESSDATA / f"{code}.traineddata").exists():
            return frozenset()
        _extract(code, path)
    return frozenset(w.lower() for w in path.read_text().split())


def words(text: str) -> list[str]:
    """Words of two or more letters, lower-cased, historic letter forms modernised."""
    return [w for w in WORD.findall(text.translate(HISTORIC).lower()) if len(w) >= 2]


def known(text: str, lexicons: list[frozenset[str]]) -> tuple[int, int]:
    """(words found in any of the lexicons, words) for a piece of text."""
    found = words(text)
    return sum(1 for w in found if any(w in lex for lex in lexicons)), len(found)
