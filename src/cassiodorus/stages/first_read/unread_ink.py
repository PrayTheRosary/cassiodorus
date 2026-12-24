"""Ink of a page that no letter of the first reading holds: where letters stand that only the second reader saw.

The first reader leaves out a letter that touches a drop cap or is worn, and its line's box ends there. Set into the
space between its neighbours' boxes, a word it lacked is squeezed ("supplíciter" into the width of an "s").

Some of that ink passes for decoration: what lies among the leaves of a vine and was not read is part of the vine to
stage 3, and would be on the page twice, in its image and as text. Pieces of decoration that go on from a line, as tall
as its letters, are letters when the second reader reads some there; they are taken out of the image.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Box, Page, Region, Word
from cassiodorus.shared.model.ink_claims import draw_rules, compute_rule_edge_px, find_area_shown_by_images

MAX_LETTER_GAP_LINE_HEIGHTS = 0.35  # line heights between two letters of a word, at most...
MAX_WORD_GAP_LINE_HEIGHTS = 1.0  # ...and between two words of a line
MIN_COLUMN_INK_PX = 2  # ink pixels of a column that make it a letter's; a single one is dust
MAX_LETTERS_WIDTH_RATIO = 1.8  # times the width that so many letters usually have, at most
MAX_LETTER_HEIGHT_LINE_HEIGHTS = 1.3  # of a piece of decoration that may be a letter: times its line's height, or usual
MIN_LETTER_INK_SQUARE_LINE_HEIGHTS = 0.02  # ink of a full stop, at least, in squares of the usual line height
MIN_WORD_CONFIDENCE, MIN_LETTERS_OF_WORD = 0.8, 2  # of a word that the decoration in it belongs to
LAYER_EDGE_PX = 2  # pixels around ink that a layer shows with it
DECORATION_ID_SUFFIX = "-decoration"  # of the region with a page's decoration


class LooseInk:
    """A page's print, that part of it which is not in the given boxes, and that which its decoration holds."""

    def __init__(self, ink: np.ndarray, held_boxes: list[Box], decoration: np.ndarray | None = None,
                 usual_line_height: float = 0):
        self.ink, self.free = ink, ink.copy()
        for b in held_boxes:
            self.free[max(b.y, 0):max(b.bottom, 0), max(b.x, 0):max(b.right, 0)] = False
        self.usual_line_height = usual_line_height
        self.letters_in_decoration: set[int] = set()  # its pieces that are letters after all
        self._decoration_labels, self._decoration_stats = None, np.zeros((0, 5), int)
        if decoration is not None and decoration.any():
            _, self._decoration_labels, self._decoration_stats, _ = cv2.connectedComponentsWithStats(
                decoration.astype(np.uint8), connectivity=8)

    def find_between(self, line_box: Box, left: int, right: int) -> tuple[int, int] | None:
        """From where to where there is loose ink between two letters."""
        runs = self._find_inked_runs(line_box.y, line_box.bottom, left, right)
        return (runs[0][0], runs[-1][1]) if runs else None

    def beside(self, line_box: Box, edge: int, is_leftward: bool, letters_width: float, line_height: float,
               has_spaces: bool ) -> tuple[int, int] | None:
        """The loose ink that goes on from a letter's edge, to its left or right, as far as letters of about this width
        would. line_height: the line's; has_spaces: whether there are spaces between them."""
        reach = _measure_reach(letters_width, line_height)
        runs = self._find_inked_runs(line_box.y, line_box.bottom,
                                     *((edge - reach, edge) if is_leftward else (edge, edge + reach)))
        return _join_runs(runs, edge, is_leftward, reach, line_height, has_spaces)

    def find_decoration_beside(self, line_box: Box, edge: int, is_leftward: bool, letters_width: float,
                               line_height: float, has_spaces: bool, min_width: float,
                               limit: int | None = None) -> tuple[tuple[int, int], list[int]] | None:
        """The same in the page's decoration, of pieces that stand in the line like its letters, are at least so wide
        together and not beyond the limit to the right; and which pieces those are."""
        if self._decoration_labels is None:
            return None
        x, y, w, h = self._decoration_stats[:, :4].T
        reach = _measure_reach(letters_width, line_height)
        middle_y = y + h / 2
        is_letter = ((h <= MAX_LETTER_HEIGHT_LINE_HEIGHTS * max(line_box.h, self.usual_line_height))
                     & (middle_y >= line_box.y) & (middle_y <= line_box.bottom)
                     & (x >= edge - reach if is_leftward else x >= edge)
                     & (x + w <= edge if is_leftward else x + w <= edge + reach))
        if limit is not None:
            is_letter &= x + w <= limit
        is_letter[0] = False  # the paper
        is_letter[list(self.letters_in_decoration)] = False
        is_speck = self._decoration_stats[:, 4] < MIN_LETTER_INK_SQUARE_LINE_HEIGHTS * self.usual_line_height ** 2
        runs = _merge_runs(sorted((int(x[i]), int(x[i] + w[i])) for i in np.flatnonzero(is_letter & ~is_speck)))
        span = _join_runs(runs, edge, is_leftward, reach, line_height, has_spaces)
        if span is None or span[1] - span[0] < min_width:
            return None
        return span, np.flatnonzero(is_letter & (x >= span[0]) & (x + w <= span[1])).tolist()

    def claim_letters_of_words(self, words: list[Word]) -> None:
        """Takes the pieces of decoration that lie in a word for its letters: the first reader missed them, and the
        second one's letters have their places."""
        x, y, w, h = self._decoration_stats[:, :4].T
        for word in words:
            if word.confidence < MIN_WORD_CONFIDENCE or sum(c.isalpha() for c in word.text) < MIN_LETTERS_OF_WORD:
                continue
            box = word.box
            is_inside = ((x >= box.x - 1) & (y >= box.y - 1) & (x + w <= box.right + 1) & (y + h <= box.bottom + 1))
            is_inside[:1] = False  # the paper
            self.letters_in_decoration.update(np.flatnonzero(is_inside).tolist())

    def draw_decoration(self, piece_idxs: list[int]) -> np.ndarray:
        """Where on the page these pieces of its decoration have ink."""
        return np.isin(self._decoration_labels, piece_idxs) if piece_idxs else np.zeros(self.ink.shape, bool)

    def clear_letters_from(self, region: Region, root: Path) -> None:
        """Takes the letters found in the decoration out of its image."""
        if not self.letters_in_decoration:
            return
        path, box = str(root / region.fallback_image), region.box
        layer = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        labels = self._decoration_labels[box.y:box.bottom, box.x:box.right]
        is_letter = np.isin(labels, list(self.letters_in_decoration))
        kernel = np.ones((2 * LAYER_EDGE_PX + 1, 2 * LAYER_EDGE_PX + 1), np.uint8)
        is_letter = (cv2.dilate(is_letter.astype(np.uint8), kernel) > 0) & ((labels == 0) | is_letter)
        layer[is_letter] = (255, 255, 255, 0)
        cv2.imwrite(path, layer)

    def _find_inked_runs(self, top: int, bottom: int, left: int, right: int) -> list[tuple[int, int]]:
        """The stretches of columns with ink there, from left to right."""
        left, right = max(left, 0), min(right, self.free.shape[1])
        if right <= left or bottom <= max(top, 0):
            return []
        is_inked = self.free[max(top, 0):bottom, left:right].sum(0) >= MIN_COLUMN_INK_PX
        edges = np.flatnonzero(np.diff(np.concatenate([[False], is_inked, [False]]).astype(np.int8)))
        return [(left + int(a), left + int(b)) for a, b in zip(edges[::2], edges[1::2])]


def find_loose_ink(page: Page, ink: np.ndarray, root: Path, line_height: float) -> LooseInk:
    """The page's ink that no letter, drop cap, image or rule holds, and that of its decoration. A block that is still
    unread holds none."""
    held_boxes = [g.box for r in page.regions for ln in r.lines for w in ln.words for g in w.glyphs]
    rule_ink = np.zeros(ink.shape, np.uint8)
    draw_rules(rule_ink, page.rules, compute_rule_edge_px(line_height))
    read_page = replace(page, regions=[r for r in page.regions if r.type not in TEXT_REGIONS or r.fallback_image != ""])
    decoration_page = replace(page, regions=[r for r in page.regions if is_decoration(r)])
    return LooseInk(ink & ~find_area_shown_by_images(read_page, root, ink.shape, False) & (rule_ink == 0),
                    held_boxes + [i.letter.box for i in page.initials],
                    ink & find_area_shown_by_images(decoration_page, root, ink.shape, True), line_height)


def is_decoration(region: Region) -> bool:
    """Whether a region is the image of its page's decoration."""
    return region.id.endswith(DECORATION_ID_SUFFIX) and bool(region.fallback_image)


def _measure_reach(letters_width: float, line_height: float) -> int:
    """How far from a line's edge letters of this width together may go on."""
    return round(MAX_LETTERS_WIDTH_RATIO * letters_width + MAX_LETTER_GAP_LINE_HEIGHTS * line_height)


def _join_runs(runs: list[tuple[int, int]], edge: int, is_leftward: bool, reach: int, line_height: float,
               has_spaces: bool) -> tuple[int, int] | None:
    """The stretch from a line's edge over the runs of ink that go on from it without a wide gap, as far as reach."""
    max_gap, end = MAX_WORD_GAP_LINE_HEIGHTS if has_spaces else MAX_LETTER_GAP_LINE_HEIGHTS, edge
    for run_left, run_right in reversed(runs) if is_leftward else runs:
        if ((end - run_right if is_leftward else run_left - end) > max_gap * line_height
                or (edge - run_left if is_leftward else run_right - edge) > reach):
            break
        end = run_left if is_leftward else run_right
    return None if end == edge else (end, edge) if is_leftward else (edge, end)


def _merge_runs(runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Runs, from left to right, joined where they overlap: an accent and its letter."""
    merged: list[tuple[int, int]] = []
    for left, right in runs:
        if merged and left <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(right, merged[-1][1])
        else:
            merged.append((left, right))
    return merged
