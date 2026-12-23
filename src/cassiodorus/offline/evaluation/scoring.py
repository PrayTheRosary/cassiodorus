"""Accuracy against gold transcriptions: character and word error rates, strict and adjusted.

Two scores per page:
- strict: NFC code points, whitespace collapsed. Every difference from the transcription counts.
- adjusted: both sides first pass through `adjust`, which removes differences that are transcription
  conventions rather than reading errors (see ADJUSTMENTS), and small capitals written as capitals on
  one side and in mixed case on the other count as the same (`match_small_caps`). This is the score
  "perfect" is measured on.

Pure Python. Edit distance uses the bit-parallel algorithm of Myers (1999), with Python integers as
bit vectors, so a 3,000-character page takes milliseconds rather than seconds.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass


# Transcription conventions that differ between gold sources and are not reading errors.
# Each entry: (what it covers, pattern, replacement). Applied in order, after NFC.
ADJUSTMENTS: list[tuple[str, re.Pattern, str]] = [
    ("invisible characters: soft hyphen, zero-width space/joiners, BOM",
     re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]"), ""),
    ("long s and r rotunda written as s and r", re.compile("[ſ]"), "s"),
    ("r rotunda", re.compile("[ꝛ]"), "r"),
    ("s and t with comma below or with cedilla (one Romanian letter, typed both ways)", re.compile("[şș]"), "ș"),
    ("", re.compile("[ŞȘ]"), "Ș"),
    ("", re.compile("[ţț]"), "ț"),
    ("", re.compile("[ŢȚ]"), "Ț"),
    ("Fraktur umlaut written as a small e above the vowel (aͤ oͤ uͤ) or as a plain umlaut",
     re.compile("([aouAOU])\u0364"), "\\1\u0308"),
    ("line-end hyphen variants (¬, ⸗, =, -) followed by a line break: the word is joined",
     re.compile(r"[\-\u00ac\u2e17\u2010\u2011=]\s*\n\s*"), ""),
    ("hyphen and dash variants", re.compile("[\u2010\u2011\u2012\u2013\u2014\u2015\u2e3a\u2e3b\u2e17]"), "-"),
    ("single quotes and apostrophes", re.compile("[\u2018\u2019\u201a\u201b\u2032\u02bc`´]"), "'"),
    ("double quotes", re.compile("[\u201c\u201d\u201e\u201f\u2033]"), '"'),
    ("leaders: dots set apart by spaces, up to the end of a line or to the page number there",
     re.compile(r"\.?(?:[ \t]+[.·])+(?=[ \t]+(?:\d+(?:-\d+)?|[ivxlcIVXLC]+(?:-[ivxlcIVXLC]+)?)[ \t]*(?:\n|$))"
                r"|\.?(?:[ \t]+[.·]){2,}[ \t]*(?=\n|$)"), ""),
    ("ellipsis character", re.compile("\u2026"), "..."),
    ("space before closing punctuation (French and Catalan spacing)", re.compile(r"\s+([,.;:!?)\]»›])"), "\\1"),
    ("space after an elided apostrophe (Italian and French print: nell' immenso)",
     re.compile(r"(?<=\w')\s+(?=\w)"), ""),
    ("space after opening brackets and guillemets", re.compile(r"([(\[«‹])\s+"), "\\1"),
    ("space on either side of double quotes and guillemets (spaced quotes in old print; » opens in German, "
     "closes in French)", re.compile(r"\s*([\"«»‹›])\s*"), "\\1"),
    ("spaces between asterisks (* * * as a section break or an omission)", re.compile(r"(?<=\*)\s+(?=\*)"), ""),
    ("any run of whitespace", re.compile(r"\s+"), " "),
]

_LIGATURE_SPELLINGS = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})


_WORD_PATTERN = re.compile(r"[^\W\d_]{2,}")


@dataclass
class PageScore:
    chars: int  # adjusted reference length
    errors: int  # adjusted edit distance
    strict_chars: int
    strict_errors: int
    words: int
    word_errors: int  # on adjusted text

    @property
    def cer(self) -> float:
        return self.errors / max(self.chars, 1)

    @property
    def strict_cer(self) -> float:
        return self.strict_errors / max(self.strict_chars, 1)

    @property
    def wer(self) -> float:
        return self.word_errors / max(self.words, 1)

    @property
    def perfect(self) -> bool:
        return self.errors == 0


def sum_scores(scores: list[PageScore]) -> PageScore:
    return PageScore(*(sum(getattr(s, f) for s in scores) for f in
                       ("chars", "errors", "strict_chars", "strict_errors", "words", "word_errors")))


def compute_cer(reference: str, hypothesis: str) -> float:
    """Strict character error rate over NFC code points, whitespace collapsed."""
    strict_reference, strict_hypothesis = _normalize_strict(reference), _normalize_strict(hypothesis)
    return measure_edit_distance(strict_reference, strict_hypothesis) / max(len(strict_reference), 1)


def compute_wer(reference: str, hypothesis: str) -> float:
    reference_words, hypothesis_words = _normalize_strict(reference).split(), _normalize_strict(hypothesis).split()
    return measure_edit_distance(reference_words, hypothesis_words) / max(len(reference_words), 1)


def score_page(reference: str, hypothesis: str) -> PageScore:
    strict_reference, strict_hypothesis = _normalize_strict(reference), _normalize_strict(hypothesis)
    adjusted_reference, adjusted_hypothesis = (adjust(t) for t in match_small_caps(reference, hypothesis))
    return PageScore(len(adjusted_reference), measure_edit_distance(adjusted_reference, adjusted_hypothesis),
                     len(strict_reference), measure_edit_distance(strict_reference, strict_hypothesis),
                     len(adjusted_reference.split()), measure_edit_distance(adjusted_reference.split(),
                                                                            adjusted_hypothesis.split()))


def adjust(text: str) -> str:
    """Remove transcription-convention differences (see ADJUSTMENTS); keep spelling, case and letters."""
    text = unicodedata.normalize("NFC", text).translate(_LIGATURE_SPELLINGS)
    for _what, pattern, replacement in ADJUSTMENTS:
        text = pattern.sub(replacement, text)
    return unicodedata.normalize("NFC", text).strip()


def match_small_caps(reference: str, hypothesis: str) -> tuple[str, str]:
    """Words in capitals on one side and in mixed case on the other, with the same letters, are taken
    as small capitals transcribed two ways (KNOWLES / Knowles): both sides get the mixed-case form.
    A word is matched against the other side's words anywhere on the page."""
    def collect_mixed_case(text: str) -> dict[str, str]:
        return {w.casefold(): w for w in _WORD_PATTERN.findall(text) if not w.isupper()}

    def recase(text: str, mixed_case_words: dict[str, str]) -> str:
        return _WORD_PATTERN.sub(lambda m: mixed_case_words.get(m.group().casefold(), m.group())
                                 if m.group().isupper() else m.group(),
                                 text)

    return recase(reference, collect_mixed_case(hypothesis)), recase(hypothesis, collect_mixed_case(reference))


def measure_edit_distance(a: Sequence, b: Sequence) -> int:
    """Edit distance (insert, delete, substitute; each costs 1) between two sequences of hashables."""
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    if m == 0:
        return len(a)
    peq: dict = {}
    for i, y in enumerate(b):
        peq[y] = peq.get(y, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for x in a:
        eq = peq.get(x, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def _normalize_strict(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())
