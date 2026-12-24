"""A word's letters told apart by the paper between them.

In good print most letters stand by themselves. Where a word has as many large pieces of ink as letters, each piece is a
letter, and the cuts go between them. Tesseract's own cuts are more than 0.3 letters off in a third of such words, and
the font loop, which moves cuts to where the letters fit their average shapes, left 3 to 6 in a hundred so: in "Patri."
of a missal the "P" was cut in two and every letter after it had half of the next.

A piece is large when it stands across the middle of the line and is at least half as high as its letters: accents, dots,
marks and most dirt are not. Where letters touch or are broken the numbers differ, and nothing is said. Two such faults
can make up for each other, so the caller compares the widths with those that the letters have elsewhere."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

MIN_PIECE_HEIGHT_SHARE = 0.5  # height of a letter's piece of ink, as a share of the line's usual letter
MIN_MARK_HEIGHT_SHARE = 0.1  # the same for a full stop's
MARKS_AFTER_WORDS = ".,:;"  # that stand low or in two parts, and by themselves after a word's last letter


def find_piece_cuts(ink: np.ndarray, letters: Sequence[str], middle_row: int, letter_height: float) -> list[int] | None:
    """The columns at which a word is cut, one more than it has letters, or None where its pieces of ink do not tell.

    ink: 1 where the word's rows and columns are inked; middle_row: the row half-way up the line's letters;
    letter_height: their usual height."""
    has_mark = letters[-1] in MARKS_AFTER_WORDS
    letter_count = len(letters) - has_mark
    if letter_count < 2 or not all(letter.isalnum() for letter in letters[:letter_count]):
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(ink), connectivity=8)
    left, top, width, height = stats[1:, :4].T
    is_letter = (top <= middle_row) & (top + height > middle_row) & (height >= MIN_PIECE_HEIGHT_SHARE * letter_height)
    if is_letter.sum() != letter_count:
        return None
    pieces = sorted(zip(left[is_letter].tolist(), (left + width)[is_letter].tolist()))
    if has_mark:
        is_mark = ~is_letter & (left >= pieces[-1][1]) & (height >= MIN_MARK_HEIGHT_SHARE * letter_height)
        if not is_mark.any():
            return None
        mark_left = int(left[is_mark].min())
        mark_right = int((left + width)[is_mark & (left == mark_left)].max())
        pieces.append((mark_left, int((left + width)[is_mark & (left < mark_right)].max())))
    column_ink = ink.sum(0, dtype=np.int64)
    cuts = [pieces[0][0], *(_find_gap(column_ink, right, next_left) for (_, right), (next_left, _)
                            in zip(pieces, pieces[1:])), pieces[-1][1]]
    return cuts if all(a < b for a, b in zip(cuts, cuts[1:])) else None


def _find_gap(column_ink: np.ndarray, right: int, next_left: int) -> int:
    """The column between two pieces: the middle of the paper, or that with the least ink where one reaches over the
    other."""
    if right <= next_left:
        return (right + next_left) // 2
    return next_left + int(np.argmin(column_ink[next_left:right]))
