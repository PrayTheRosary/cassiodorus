"""Accuracy against gold transcriptions: character and word error rates.

Pure Python on purpose (no tool decision needed). Quadratic per line, which is fine for line-level
scoring; a whole-book alignment would be a Rust candidate if profiling shows it matters.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate over NFC code points, whitespace collapsed."""
    ref, hyp = _norm(reference), _norm(hypothesis)
    return levenshtein(ref, hyp) / max(len(ref), 1)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = _norm(reference).split(), _norm(hypothesis).split()
    return levenshtein(ref, hyp) / max(len(ref), 1)
