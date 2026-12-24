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
import unicodedata
from functools import lru_cache
from pathlib import Path

from cassiodorus.shared.core.repository_paths import MODELS_FOLDER as REPO_MODELS, SYSTEM_TESSDATA_FOLDER as TESSDATA

LEXICONS_DIR = REPO_MODELS / "lexicons"
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
HISTORIC_LETTER_FORMS = str.maketrans({"ſ": "s", "ꝛ": "r"})  # printed forms the modern lists spell otherwise


def count_known_words(text: str, lexicons: list[frozenset[str]]) -> tuple[int, int]:
    """(words found in any of the lexicons, words) for a piece of text."""
    found = split_into_words(text)
    return sum(1 for w in found if any(w in lex for lex in lexicons)), len(found)


def fold_word(word: str) -> str:
    """A word for counting: lower case, without accents (é, ë), long s as s."""
    decomposed = unicodedata.normalize("NFD", word.replace("ſ", "s").lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def split_into_words(text: str) -> list[str]:
    """Words of two or more letters, lower-cased, historic letter forms modernised."""
    return [w for w in WORD_PATTERN.findall(text.translate(HISTORIC_LETTER_FORMS).lower()) if len(w) >= 2]


@lru_cache(maxsize=None)
def load_lexicon(code: str) -> frozenset[str]:
    """Words of one Tesseract language model (e.g. "deu"), lower-cased; empty if the model is missing."""
    path = LEXICONS_DIR / f"{code}.txt"
    if not path.exists():
        if not (TESSDATA / f"{code}.traineddata").exists():
            return frozenset()
        _extract_lexicon(code, path)
    return frozenset(w.lower() for w in path.read_text().split())


def _extract_lexicon(code: str, lexicon_path: Path) -> None:
    model_path = TESSDATA / f"{code}.traineddata"
    with tempfile.TemporaryDirectory() as temp_dir:
        prefix = Path(temp_dir) / f"{code}."
        subprocess.run(["combine_tessdata", "-u", str(model_path), str(prefix)], capture_output=True, check=True)
        words_path = Path(temp_dir) / "words.txt"
        subprocess.run(["dawg2wordlist", f"{prefix}lstm-unicharset", f"{prefix}lstm-word-dawg", str(words_path)],
                       capture_output=True, check=True)
        lexicon_path.parent.mkdir(parents=True, exist_ok=True)
        lexicon_path.write_text(words_path.read_text())
