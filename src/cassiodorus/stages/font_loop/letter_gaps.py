"""Letters that do not touch: two letters of a font that would run into each other are kerned apart.

The spacing of a font is measured on its book's pages, where ink has spread and cuts between letters are uncertain, so
some pairs come out touching. In type they do not, unless they are cast as one piece, and then the font has a ligature
for them. In nine published text fonts that set a Latin text, 99% of the pairs stand at least 20 to 58 units (thousandths
of the em) apart, by the font, and next to none as near as MIN_LETTER_GAP_UPM.
"""

from __future__ import annotations

import cv2
import numpy as np

from .average_shapes import ALTERNATE_SUFFIX, _Shape
from .font_file import _get_left_bearing, _get_right_bearing, _Spacing
from .letter_evening import _flatten_contour

MIN_LETTER_GAP_UPM = 15
ROW_HEIGHT_UPM = 5  # letters are compared row by row...
CORNER_REACH_ROWS = 1  # ...and with this many rows above and below, since corners can meet between two


def separate_letters(shapes: dict[str, _Shape], spacing: _Spacing) -> int:
    """Kern each pair of a font's letters that would stand nearer than MIN_LETTER_GAP_UPM just as far apart as that; how
    many pairs that was. Signs keep their places: a stop or a quotation mark may stand under or over a letter."""
    labels = [label for label, shape in shapes.items() if shape.contours and label.removesuffix(ALTERNATE_SUFFIX).isalpha()]
    if not labels:
        return 0
    lefts, rights = _measure_row_edges([shapes[label] for label in labels])
    widths = np.array([shapes[label].x_max - shapes[label].x_min for label in labels])
    left_bearings = np.array([_get_left_bearing(spacing, label) for label in labels])
    right_bearings = np.array([_get_right_bearing(spacing, label) for label in labels])
    separated_count = 0
    for first_idx, first in enumerate(labels):
        # from the first letter's right edge in each row to the second's left edge, were they set without kerning
        free_widths = widths[first_idx] - rights[first_idx] + right_bearings[first_idx] + left_bearings[:, None] + lefts
        for second_idx, gap in enumerate(free_widths.min(axis=1)):
            pair = first, labels[second_idx]
            missing_gap = MIN_LETTER_GAP_UPM - gap - spacing.kerning.get(pair, 0)
            if missing_gap > 0:
                spacing.kerning[pair] = spacing.kerning.get(pair, 0) + int(np.ceil(missing_gap))
                separated_count += 1
    return separated_count


def _measure_row_edges(shapes: list[_Shape]) -> tuple[np.ndarray, np.ndarray]:
    """Each letter's left and right edge in each row of the font, from its leftmost ink; infinite where it has none, so
    that rows with one letter only count for nothing."""
    outlines = [[_flatten_contour(contour) for contour in shape.contours] for shape in shapes]
    bottom = min(points[:, 1].min() for outline in outlines for points in outline)
    top = max(points[:, 1].max() for outline in outlines for points in outline)
    row_count = int((top - bottom) / ROW_HEIGHT_UPM) + 2
    lefts, rights = np.full((len(shapes), row_count), np.inf), np.full((len(shapes), row_count), -np.inf)
    for shape_idx, (shape, outline) in enumerate(zip(shapes, outlines)):
        for points in outline:
            steps = np.diff(points, axis=0)
            counts = np.maximum(np.ceil(np.abs(steps[:, 1]) / ROW_HEIGHT_UPM * 2).astype(int), 1)
            starts = np.repeat(np.arange(len(steps)), counts)
            shares = np.concatenate([np.arange(count) / count for count in counts])
            dense = points[starts] + steps[starts] * shares[:, None]
            rows = ((dense[:, 1] - bottom) / ROW_HEIGHT_UPM).astype(int)
            np.minimum.at(lefts[shape_idx], rows, dense[:, 0] - shape.x_min)
            np.maximum.at(rights[shape_idx], rows, dense[:, 0] - shape.x_min)
    reach = np.ones((1, 2 * CORNER_REACH_ROWS + 1), np.uint8)
    return cv2.erode(lefts, reach), rights
