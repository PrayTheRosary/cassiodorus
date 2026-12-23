"""Ink of a page that no letter of the first reading holds: where letters stand that only the second reader saw.

The first reader leaves out a letter that touches a drop cap or is worn, and its line's box ends there. Set into the
space between its neighbours' boxes, a word it lacked is squeezed ("supplíciter" into the width of an "s").
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Box, Page
from cassiodorus.shared.model.ink_claims import draw_rules, rule_edge, shown_by_images

APART = 0.35  # line heights between two letters of a word, at most...
WORDS_APART = 1.0  # ...and between two words of a line
LEAST_INK = 2  # ink pixels of a column that make it a letter's; a single one is dust
WIDEST = 1.8  # times the width that so many letters usually have, at most


class LooseInk:
    """A page's print, and that part of it which is not in the given boxes."""

    def __init__(self, ink: np.ndarray, held: list[Box]):
        self.ink, self.free = ink, ink.copy()
        for b in held:
            self.free[max(b.y, 0):max(b.bottom, 0), max(b.x, 0):max(b.right, 0)] = False

    def _runs(self, top: int, bottom: int, left: int, right: int) -> list[tuple[int, int]]:
        """The stretches of columns with ink there, from left to right."""
        left, right = max(left, 0), min(right, self.free.shape[1])
        if right <= left or bottom <= max(top, 0):
            return []
        inked = self.free[max(top, 0):bottom, left:right].sum(0) >= LEAST_INK
        edges = np.flatnonzero(np.diff(np.concatenate([[False], inked, [False]]).astype(np.int8)))
        return [(left + int(a), left + int(b)) for a, b in zip(edges[::2], edges[1::2])]

    def between(self, rows: Box, left: int, right: int) -> tuple[int, int] | None:
        """From where to where there is loose ink between two letters."""
        runs = self._runs(rows.y, rows.bottom, left, right)
        return (runs[0][0], runs[-1][1]) if runs else None

    def beside(self, rows: Box, edge: int, left: bool, width: float, height: float, words: bool
               ) -> tuple[int, int] | None:
        """The loose ink that goes on from a letter's edge, to its left or right, as far as letters of about this width
        would. height: the line's; words: whether there are spaces between them."""
        reach = round(WIDEST * width + APART * height)
        runs = self._runs(rows.y, rows.bottom, *((edge - reach, edge) if left else (edge, edge + reach)))
        near, end = WORDS_APART if words else APART, edge
        for a, b in reversed(runs) if left else runs:
            if (end - b if left else a - end) > near * height or (edge - a if left else b - edge) > reach:
                break
            end = a if left else b
        return None if end == edge else (end, edge) if left else (edge, end)


def loose_ink(page: Page, ink: np.ndarray, root: Path, line_height: float) -> LooseInk:
    """The page's ink that no letter, drop cap, image or rule holds. A block that is still unread holds none."""
    held = [g.box for r in page.regions for ln in r.lines for w in ln.words for g in w.glyphs]
    drawn = np.zeros(ink.shape, np.uint8)
    draw_rules(drawn, page.rules, rule_edge(line_height))
    read = replace(page, regions=[r for r in page.regions if r.type not in TEXT_REGIONS or r.fallback_image != ""])
    return LooseInk(ink & ~shown_by_images(read, root, ink.shape, False) & (drawn == 0),
                    held + [i.letter.box for i in page.initials])
