"""Ornamental dividers between two parts of a text: a line with a small ornament in its middle.

They are lower than a line of text, so their height does not set them apart, and Tesseract reads them as words of a few
letters ("3E", "Ea EA", "Lop"). Their shape does: both ends are thin strokes, level with each other and unbroken, that
make up a good part of the whole, and between them stands something taller. No word begins and ends so.

All sizes are in units of the page's text line height.
"""

from __future__ import annotations

import cv2
import numpy as np

from cassiodorus.shared.model import Box, find_enclosing_box

MAX_DIVIDER_HEIGHT_LINE_HEIGHTS = 1.2  # a taller one is found as any ornament is, by its size
MAX_ARM_THICKNESS_LINE_HEIGHTS, MIN_MAX_ARM_THICKNESS_PX = 0.2, 3  # its ends, the arms, are at most this thick...
MIN_ARM_LENGTH_LINE_HEIGHTS = 0.8  # ...each at least this long...
MIN_ARMS_SHARE = 0.4  # ...both together at least this share of its width...
MIN_ARM_INK_SHARE = 0.8  # ...with ink in this share of their columns...
MAX_ARM_RISE_LINE_HEIGHTS = 0.15  # ...and one at most this much higher than the other
MAX_PIECE_GAP_LINE_HEIGHTS = 0.4  # line heights between two pieces of one whose thin strokes are broken...
MAX_PIECE_RISE_LINE_HEIGHTS = 0.3  # ...and between their middles, up or down
MIN_CERTAIN_CONFIDENCE = 0.9  # a word read with this confidence is text ("— 12 —")


def find_dividers(ink: np.ndarray, words: list[tuple[Box, str, float]], line_height: float) -> list[Box]:
    """The dividers on a page. ink: true where the page has some; words: every word read there, as (box, text,
    confidence)."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.view(np.uint8), connectivity=8)
    certain_text = np.zeros(ink.shape, bool)
    for box, text, confidence in words:
        if confidence >= MIN_CERTAIN_CONFIDENCE and any(c.isalnum() for c in text):
            certain_text[max(box.y, 0):box.bottom, max(box.x, 0):box.right] = True
    x, y, w, h = stats[:, :4].T
    is_free = (h <= MAX_DIVIDER_HEIGHT_LINE_HEIGHTS * line_height) & ~certain_text[y + h // 2, x + w // 2]
    is_free[0] = False  # the paper
    dividers = []
    for piece_idx in np.flatnonzero(is_free & (w >= MIN_ARM_LENGTH_LINE_HEIGHTS * line_height)):
        if is_free[piece_idx]:
            row = _gather_row(piece_idx, stats, is_free, line_height)
            is_free[row] = False
            box = find_enclosing_box([Box(*map(int, stats[i, :4])) for i in row])
            if _is_divider(np.isin(labels[box.y:box.bottom, box.x:box.right], row), line_height):
                dividers.append(box)
    return dividers


def _gather_row(piece_idx: int, stats: np.ndarray, is_free: np.ndarray, line_height: float) -> np.ndarray:
    """The pieces of ink that follow each other at one height from this one on, to both sides."""
    x, y, w, h = stats[:, :4].T
    middle = y + h / 2
    is_level = is_free & (np.abs(middle - middle[piece_idx]) <= MAX_PIECE_RISE_LINE_HEIGHTS * line_height)
    max_gap = MAX_PIECE_GAP_LINE_HEIGHTS * line_height
    left, right = x[piece_idx], x[piece_idx] + w[piece_idx]
    while True:
        is_in_row = is_level & (x <= right + max_gap) & (x + w >= left - max_gap)
        new_left, new_right = x[is_in_row].min(), (x + w)[is_in_row].max()
        if (new_left, new_right) == (left, right):
            return np.flatnonzero(is_in_row)
        left, right = new_left, new_right


def _is_divider(ink: np.ndarray, line_height: float) -> bool:
    """Whether a row of ink, cut to its edges, is thin at both ends and taller between them."""
    height, width = ink.shape
    if height > MAX_DIVIDER_HEIGHT_LINE_HEIGHTS * line_height:
        return False
    has_ink = ink.any(axis=0)
    top, bottom = ink.argmax(axis=0), height - ink[::-1].argmax(axis=0)
    max_thickness = max(MAX_ARM_THICKNESS_LINE_HEIGHTS * line_height, MIN_MAX_ARM_THICKNESS_PX)
    thick_columns = np.flatnonzero(has_ink & (bottom - top > max_thickness))
    if not len(thick_columns):
        return False  # a rule, or a dash
    arms = slice(0, thick_columns[0]), slice(thick_columns[-1] + 1, width)
    lengths = [arm.stop - arm.start for arm in arms]
    if min(lengths) < MIN_ARM_LENGTH_LINE_HEIGHTS * line_height or sum(lengths) < MIN_ARMS_SHARE * width:
        return False
    middles = [float(np.median((top + bottom)[arm][has_ink[arm]])) / 2 for arm in arms]
    return (min(has_ink[arm].mean() for arm in arms) >= MIN_ARM_INK_SHARE
            and abs(middles[0] - middles[1]) <= MAX_ARM_RISE_LINE_HEIGHTS * line_height)
