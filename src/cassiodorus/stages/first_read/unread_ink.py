"""Ink of a page that no letter of the first reading holds: where letters stand that only the second reader saw.

The first reader leaves out a letter that touches a drop cap or is worn, and its line's box ends there. Set into the
space between its neighbours' boxes, a word it lacked is squeezed ("supplíciter" into the width of an "s").
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Box, Page
from cassiodorus.shared.model.ink_claims import draw_rules, compute_rule_edge_px, find_area_shown_by_images

MAX_LETTER_GAP_LINE_HEIGHTS = 0.35  # line heights between two letters of a word, at most...
MAX_WORD_GAP_LINE_HEIGHTS = 1.0  # ...and between two words of a line
MIN_COLUMN_INK_PX = 2  # ink pixels of a column that make it a letter's; a single one is dust
MAX_LETTERS_WIDTH_RATIO = 1.8  # times the width that so many letters usually have, at most


class LooseInk:
    """A page's print, and that part of it which is not in the given boxes."""

    def __init__(self, ink: np.ndarray, held_boxes: list[Box]):
        self.ink, self.free = ink, ink.copy()
        for b in held_boxes:
            self.free[max(b.y, 0):max(b.bottom, 0), max(b.x, 0):max(b.right, 0)] = False

    def find_between(self, line_box: Box, left: int, right: int) -> tuple[int, int] | None:
        """From where to where there is loose ink between two letters."""
        runs = self._find_inked_runs(line_box.y, line_box.bottom, left, right)
        return (runs[0][0], runs[-1][1]) if runs else None

    def beside(self, line_box: Box, edge: int, is_leftward: bool, letters_width: float, line_height: float,
               has_spaces: bool ) -> tuple[int, int] | None:
        """The loose ink that goes on from a letter's edge, to its left or right, as far as letters of about this width
        would. line_height: the line's; has_spaces: whether there are spaces between them."""
        reach = round(MAX_LETTERS_WIDTH_RATIO * letters_width + MAX_LETTER_GAP_LINE_HEIGHTS * line_height)
        runs = self._find_inked_runs(line_box.y, line_box.bottom,
                                     *((edge - reach, edge) if is_leftward else (edge, edge + reach)))
        max_gap, end = MAX_WORD_GAP_LINE_HEIGHTS if has_spaces else MAX_LETTER_GAP_LINE_HEIGHTS, edge
        for run_left, run_right in reversed(runs) if is_leftward else runs:
            if ((end - run_right if is_leftward else run_left - end) > max_gap * line_height
                or (edge - run_left if is_leftward else run_right - edge) > reach):
                break
            end = run_left if is_leftward else run_right
        return None if end == edge else (end, edge) if is_leftward else (edge, end)

    def _find_inked_runs(self, top: int, bottom: int, left: int, right: int) -> list[tuple[int, int]]:
        """The stretches of columns with ink there, from left to right."""
        left, right = max(left, 0), min(right, self.free.shape[1])
        if right <= left or bottom <= max(top, 0):
            return []
        is_inked = self.free[max(top, 0):bottom, left:right].sum(0) >= MIN_COLUMN_INK_PX
        edges = np.flatnonzero(np.diff(np.concatenate([[False], is_inked, [False]]).astype(np.int8)))
        return [(left + int(a), left + int(b)) for a, b in zip(edges[::2], edges[1::2])]


def find_loose_ink(page: Page, ink: np.ndarray, root: Path, line_height: float) -> LooseInk:
    """The page's ink that no letter, drop cap, image or rule holds. A block that is still unread holds none."""
    held_boxes = [g.box for r in page.regions for ln in r.lines for w in ln.words for g in w.glyphs]
    rule_ink = np.zeros(ink.shape, np.uint8)
    draw_rules(rule_ink, page.rules, compute_rule_edge_px(line_height))
    read_page = replace(page, regions=[r for r in page.regions if r.type not in TEXT_REGIONS or r.fallback_image != ""])
    return LooseInk(ink & ~find_area_shown_by_images(read_page, root, ink.shape, False) & (rule_ink == 0),
                    held_boxes + [i.letter.box for i in page.initials])
