"""Outlines of averaged letter shapes, traced with potrace, in font units."""

from __future__ import annotations

import re
import subprocess

import cv2
import numpy as np
from fontTools.misc.bezierTools import calcCubicBounds

from .average_shapes import (
    CANVAS_EM_PX,
    CANVAS_XHEIGHT_PX,
    CUT_MARGIN_X_HEIGHTS,
    UNITS_PER_EM,
    _compute_baseline_row,
    _Shape,
)


MAX_OVERHANG_X_HEIGHTS = 0.4  # x-heights a glyph may reach past its cut before it is taken to have caught a neighbour
# canvas pixels: what is left of a neighbour's stroke inside the cut is narrower (agreement.RIM)
MIN_PIECE_WIDTH_PX = 20
# times the canvas a letter is traced at: potrace's outline would show the canvas's pixels as steps
TRACING_ENLARGEMENT = 4
POTRACE_COMMAND = ("potrace", "--svg", "--turdsize", str(4 * TRACING_ENLARGEMENT ** 2), "--alphamax", "1.0",
                   "--opttolerance", "0.2", "-o", "-", "-")


def _trace_outline(shape: _Shape) -> None:
    """Outline of the shape in font units, origin at the canvas centre column on the baseline."""
    bitmap = _enlarge_glyph_bitmap(shape)
    if not bitmap.any():
        return
    height, width = bitmap.shape
    pbm = f"P4\n{width} {height}\n".encode() + np.packbits(bitmap, axis=1).tobytes()
    svg = subprocess.run(POTRACE_COMMAND, input=pbm, capture_output=True, check=True).stdout.decode()
    units_per_pixel = UNITS_PER_EM / CANVAS_EM_PX / TRACING_ENLARGEMENT  # font units per pixel of the bitmap
    # the baseline in potrace's coordinates (y up from the bottom)
    baseline_y = height - _compute_baseline_row() * TRACING_ENLARGEMENT

    def to_font_units(point: tuple[float, float]) -> tuple[float, float]:
        return ((point[0] / 10 - width / 2) * units_per_pixel, (point[1] / 10 - baseline_y) * units_per_pixel)

    shape.contours = [[(c[0], *[to_font_units(pt) for pt in c[1:]]) for c in contour]
                      for contour in _parse_svg_paths(svg)]
    shape.x_min, shape.x_max = _measure_x_extent(shape.contours)


def _enlarge_glyph_bitmap(shape: _Shape) -> np.ndarray:
    """The shape's bitmap at TRACING_ENLARGEMENT times the canvas, its edge as fine as the mean's grays tell."""
    bitmap = _extract_glyph_bitmap(shape)
    if not bitmap.any():
        return bitmap
    size = bitmap.shape[1] * TRACING_ENLARGEMENT, bitmap.shape[0] * TRACING_ENLARGEMENT
    is_dark = cv2.resize(shape.mean, size, interpolation=cv2.INTER_CUBIC) >= shape.level
    is_near_glyph = cv2.resize(cv2.dilate(bitmap, np.ones((3, 3), np.uint8)), size, interpolation=cv2.INTER_NEAREST) > 0
    return (is_dark & is_near_glyph).astype(np.uint8)


def _extract_glyph_bitmap(shape: _Shape) -> np.ndarray:
    """The mean cut at its level. The glyph is the ink component that covers most of the mean cut, weighted
    by the share of its ink inside the cut, whatever its width (an "F" whose arm reaches past the cut), with every
    piece whose centre lies over it or inside the cut (accents, dots, the halves of ";" or "%"). Ink beside it is a
    neighbour that often stands there ("u" after "q"); a piece cut by the canvas's top or bottom edge is from the
    line above or below, and a sliver cut off where the prints no longer agree is from the letter beside."""
    ink = (shape.mean >= shape.level).astype(np.uint8)
    neighbor_ink = np.zeros_like(ink)  # ink that is a neighbour's, and the pixels around it
    if shape.own_area is not None:
        neighbor_ink = cv2.dilate(ink * ~shape.own_area, np.ones((3, 3), np.uint8))
        ink *= shape.own_area
    piece_count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if piece_count <= 1:
        return ink
    cut_left, cut_right = int(max(shape.cut[0], 0)), int(min(shape.cut[1], ink.shape[1] - 1)) + 1
    ink_inside = [int((labels[:, cut_left:cut_right] == i).sum()) for i in range(piece_count)]
    # most ink inside the cut, weighted by the share of its own ink that is: a neighbour reaching into a
    # wide cut (the letter before a hyphen) can have more ink there than a small glyph, never as large a share
    main_idx = 1 + int(np.argmax([ink_inside[i] * ink_inside[i] / max(stats[i, cv2.CC_STAT_AREA], 1)
                                  for i in range(1, piece_count)]))
    if ink_inside[main_idx] == 0:
        return np.zeros_like(ink)
    margin = shape.margin * CANVAS_XHEIGHT_PX
    left = min(stats[main_idx, cv2.CC_STAT_LEFT], shape.cut[0]) - margin
    right = max(stats[main_idx, cv2.CC_STAT_LEFT] + stats[main_idx, cv2.CC_STAT_WIDTH], shape.cut[1]) + margin
    sliver_idxs = {i for i in np.unique(labels[neighbor_ink > 0]).tolist()
                   if stats[i, cv2.CC_STAT_WIDTH] < MIN_PIECE_WIDTH_PX}
    is_kept = np.zeros(piece_count, bool)
    is_kept[main_idx] = True
    for piece_idx in range(1, piece_count):
        top, bottom = stats[piece_idx, cv2.CC_STAT_TOP], stats[piece_idx, cv2.CC_STAT_TOP] + stats[piece_idx,
                                                                                                   cv2.CC_STAT_HEIGHT]
        is_from_next_line = top == 0 or bottom == ink.shape[0]  # the canvas edge cuts it: the line above or below
        is_kept[piece_idx] |= (
            left <= centroids[piece_idx][0] <= right and not is_from_next_line and piece_idx not in sliver_idxs
        )
    bitmap = is_kept[labels].astype(np.uint8)
    ink_columns = np.where(bitmap.any(axis=0))[0]
    overhang = (max(shape.cut[0] - ink_columns[0], ink_columns[-1] + 1 - shape.cut[1]) / CANVAS_XHEIGHT_PX
                if ink_columns.size else 0.0)
    if shape.clip or overhang > MAX_OVERHANG_X_HEIGHTS:  # the main piece runs on into a neighbour
        bitmap[:, :max(int(shape.cut[0] - margin), 0)] = 0
        bitmap[:, int(shape.cut[1] + margin) + 1:] = 0
    return bitmap


def _parse_svg_paths(svg: str) -> list[list[tuple]]:
    """potrace's SVG paths as contours of ("M"|"L"|"C", points...) in potrace's own coordinates
    (y up, tenths of a pixel)."""
    contours: list[list[tuple]] = []
    for path_data in re.findall(r'<path d="([^"]+)"', svg):
        tokens = re.findall(r"[MmLlCcZz]|-?\d+(?:\.\d+)?", path_data)
        x = y = 0.0
        start = (0.0, 0.0)
        command = ""
        token_idx = 0
        contour: list[tuple] = []
        while token_idx < len(tokens):
            token = tokens[token_idx]
            if token.isalpha():
                command = token
                token_idx += 1
                if command in "Zz":
                    if contour:
                        contours.append(contour)
                    contour = []
                    x, y = start
                continue
            if command in "Mm":
                nx, ny = float(tokens[token_idx]), float(tokens[token_idx + 1])
                x, y = (nx, ny) if command == "M" else (x + nx, y + ny)
                start = (x, y)
                contour = [("M", (x, y))]
                command = "L" if command == "M" else "l"  # further pairs after a move are lines
                token_idx += 2
            elif command in "Ll":
                nx, ny = float(tokens[token_idx]), float(tokens[token_idx + 1])
                x, y = (nx, ny) if command == "L" else (x + nx, y + ny)
                contour.append(("L", (x, y)))
                token_idx += 2
            elif command in "Cc":
                numbers = [float(v) for v in tokens[token_idx:token_idx + 6]]
                if command == "c":
                    points = [(x + numbers[0], y + numbers[1]), (x + numbers[2], y + numbers[3]),
                              (x + numbers[4], y + numbers[5])]
                else:
                    points = [(numbers[0], numbers[1]), (numbers[2], numbers[3]), (numbers[4], numbers[5])]
                contour.append(("C", *points))
                x, y = points[2]
                token_idx += 6
            else:
                token_idx += 1
        if contour:
            contours.append(contour)
    return contours


def _measure_x_extent(contours: list[list[tuple]]) -> tuple[float, float]:
    """Leftmost and rightmost ink of the outline: of the curves themselves, not their control points."""
    xs: list[float] = []
    for contour in contours:
        current_point = contour[0][1]
        for command in contour:
            if command[0] == "C":
                x0, _, x1, _ = calcCubicBounds(current_point, *command[1:])
                xs += [x0, x1]
            else:
                xs.append(command[1][0])
            current_point = command[-1]
    return (min(xs), max(xs)) if xs else (0.0, 0.0)
