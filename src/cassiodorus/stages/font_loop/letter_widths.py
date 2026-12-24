"""How wide a book's letters are as a rule, and the words whose letters were cut apart in the wrong places.

Tesseract's boxes for the letters of a word are now and then a letter off, most of all in a table's entries of one word:
where the "M" of "Maji" is pale in the middle, its halves get the boxes of "M" and "a", and every letter after them the
box of the one before. In the calendar of a Breviary nearly every "Maji" was cut so, and the font's "j" became an "a".
In a quarter of a sample's words some letter was cut more than half a letter off.

The rest of the book knows better. A word's letters share its width as they do in the other words they stand in. A word
whose cuts say something else is cut again by that, unless the new cuts run through more ink than its own.

Widths are measured against each other within a word, so neither the size of the type nor its style has to be known, and
each different word counts a few times at most, or the commonest mistake would become the rule. A letter with an accent
that stands in too few words has the width of the letter without it: Tesseract gave the "Ë" of the only "NOË," one of
its dots, and the comma the rest."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

MAX_SAMPLES_PER_WORD = 3  # how often a word that occurs many times counts
MIN_WORDS_FOR_WIDTH = 5  # different words a letter must stand in for its width to be known
MEASURING_ROUNDS = 3  # a word's scale comes from the widths of its letters, which come from the words' scales
MAX_CUT_OFFSET_LETTERS = 0.3  # mean letters of its word that a cut may lie from its usual place


def measure_usual_widths(cut_words: Iterable[tuple[tuple[str, ...], Sequence[float]]]) -> dict[str, float]:
    """Each letter's usual width, in no unit but that of the others. `cut_words`: the letters of each word, and the
    columns at which it is cut, one more than it has letters."""
    sample_counts: Counter[tuple[str, ...]] = Counter()
    samples: list[tuple[tuple[str, ...], np.ndarray]] = []
    for letters, cuts in cut_words:
        if len(letters) > 1 and sample_counts[letters] < MAX_SAMPLES_PER_WORD:
            sample_counts[letters] += 1
            widths = np.maximum(np.diff(np.asarray(cuts, np.float64)), 0.0)
            if widths.sum() > 0:
                samples.append((letters, widths))
    words_by_letter = Counter(letter for word in sample_counts for letter in set(word))
    usual_widths = {letter: 1.0 for letter in words_by_letter}
    for _ in range(MEASURING_ROUNDS):
        widths_by_letter: dict[str, list[float]] = defaultdict(list)
        for letters, widths in samples:
            scale = sum(usual_widths[letter] for letter in letters) / widths.sum()
            for letter, width in zip(letters, widths):
                widths_by_letter[letter].append(width * scale)
        usual_widths = {letter: max(float(np.median(found)), 1e-3) for letter, found in widths_by_letter.items()}
    return {letter: width for letter, width in usual_widths.items() if words_by_letter[letter] >= MIN_WORDS_FOR_WIDTH}


def place_usual_cuts(letters: Sequence[str], left: float, right: float,
                     usual_widths: dict[str, float]) -> np.ndarray | None:
    """Where a word from `left` to `right` is cut if its letters have their usual widths; None if one is not known, nor
    that of the letter without its accents."""
    widths = [usual_widths.get(letter, usual_widths.get(_drop_accents(letter))) for letter in letters]
    if None in widths:
        return None
    return left + (right - left) * np.concatenate(([0.0], np.cumsum(widths))) / sum(widths)


def measure_cut_offset(cuts: Sequence[float], usual_cuts: np.ndarray) -> float:
    """How far a word's cuts lie from the usual ones at most, in mean letters of the word."""
    mean_width = (usual_cuts[-1] - usual_cuts[0]) / (len(usual_cuts) - 1)
    return float(np.abs(np.asarray(cuts, np.float64) - usual_cuts).max() / max(mean_width, 1e-6))


def _drop_accents(letter: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", letter) if not unicodedata.combining(c))
