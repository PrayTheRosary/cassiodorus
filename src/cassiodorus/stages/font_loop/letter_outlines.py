"""Outlines of averaged letter shapes, traced with potrace, in font units."""

from __future__ import annotations

import re
import subprocess

import cv2
import numpy as np
from fontTools.misc.bezierTools import calcCubicBounds

from .average_shapes import CANVAS_EM, CANVAS_XH, CUT_MARGIN, UPM, _baseline_row, _Shape


MAX_OVERHANG = 0.4  # x-heights a glyph may reach past its cut before it is taken to have caught a neighbour
SLIVER = 20  # canvas pixels: what is left of a neighbour's stroke inside the cut is narrower (agreement.RIM)
ENLARGED = 4  # times the canvas a letter is traced at: potrace's outline would show the canvas's pixels as steps
POTRACE = ("potrace", "--svg", "--turdsize", str(4 * ENLARGED ** 2), "--alphamax", "1.0", "--opttolerance", "0.2",
           "-o", "-", "-")


def _glyph_bitmap(shape: _Shape) -> np.ndarray:
    """The mean cut at its level. The glyph is the ink component that covers most of the mean cut, weighted
    by the share of its ink inside the cut, whatever its width (an "F" whose arm reaches past the cut), with every
    piece whose centre lies over it or inside the cut (accents, dots, the halves of ";" or "%"). Ink beside it is a
    neighbour that often stands there ("u" after "q"); a piece cut by the canvas's top or bottom edge is from the
    line above or below, and a sliver cut off where the prints no longer agree is from the letter beside."""
    ink = (shape.mean >= shape.level).astype(np.uint8)
    beyond = np.zeros_like(ink)  # ink that is a neighbour's, and the pixels around it
    if shape.own is not None:
        beyond = cv2.dilate(ink * ~shape.own, np.ones((3, 3), np.uint8))
        ink *= shape.own
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return ink
    lo, hi = int(max(shape.cut[0], 0)), int(min(shape.cut[1], ink.shape[1] - 1)) + 1
    inside = [int((labels[:, lo:hi] == i).sum()) for i in range(n)]
    # most ink inside the cut, weighted by the share of its own ink that is: a neighbour reaching into a
    # wide cut (the letter before a hyphen) can have more ink there than a small glyph, never as large a share
    main = 1 + int(np.argmax([inside[i] * inside[i] / max(stats[i, cv2.CC_STAT_AREA], 1) for i in range(1, n)]))
    if inside[main] == 0:
        return np.zeros_like(ink)
    margin = shape.margin * CANVAS_XH
    left = min(stats[main, cv2.CC_STAT_LEFT], shape.cut[0]) - margin
    right = max(stats[main, cv2.CC_STAT_LEFT] + stats[main, cv2.CC_STAT_WIDTH], shape.cut[1]) + margin
    cut_off = {i for i in np.unique(labels[beyond > 0]).tolist() if stats[i, cv2.CC_STAT_WIDTH] < SLIVER}
    keep = np.zeros(n, bool)
    keep[main] = True
    for i in range(1, n):
        top, bottom = stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
        from_next_line = top == 0 or bottom == ink.shape[0]  # the canvas edge cuts it: the line above or below
        keep[i] |= left <= centroids[i][0] <= right and not from_next_line and i not in cut_off
    out = keep[labels].astype(np.uint8)
    cols = np.where(out.any(axis=0))[0]
    overhang = max(shape.cut[0] - cols[0], cols[-1] + 1 - shape.cut[1]) / CANVAS_XH if cols.size else 0.0
    if shape.clip or overhang > MAX_OVERHANG:  # the main piece runs on into a neighbour
        out[:, :max(int(shape.cut[0] - margin), 0)] = 0
        out[:, int(shape.cut[1] + margin) + 1:] = 0
    return out


def _enlarged(shape: _Shape) -> np.ndarray:
    """The shape's bitmap at ENLARGED times the canvas, its edge as fine as the mean's grays tell."""
    kept = _glyph_bitmap(shape)
    if not kept.any():
        return kept
    size = kept.shape[1] * ENLARGED, kept.shape[0] * ENLARGED
    fine = cv2.resize(shape.mean, size, interpolation=cv2.INTER_CUBIC) >= shape.level
    near = cv2.resize(cv2.dilate(kept, np.ones((3, 3), np.uint8)), size, interpolation=cv2.INTER_NEAREST) > 0
    return (fine & near).astype(np.uint8)


def _parse_svg_paths(svg: str) -> list[list[tuple]]:
    """potrace's SVG paths as contours of ("M"|"L"|"C", points...) in potrace's own coordinates
    (y up, tenths of a pixel)."""
    contours: list[list[tuple]] = []
    for d in re.findall(r'<path d="([^"]+)"', svg):
        tokens = re.findall(r"[MmLlCcZz]|-?\d+(?:\.\d+)?", d)
        x = y = 0.0
        start = (0.0, 0.0)
        cmd = ""
        i = 0
        current: list[tuple] = []
        while i < len(tokens):
            t = tokens[i]
            if t.isalpha():
                cmd = t
                i += 1
                if cmd in "Zz":
                    if current:
                        contours.append(current)
                    current = []
                    x, y = start
                continue
            if cmd in "Mm":
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                x, y = (nx, ny) if cmd == "M" else (x + nx, y + ny)
                start = (x, y)
                current = [("M", (x, y))]
                cmd = "L" if cmd == "M" else "l"  # further pairs after a move are lines
                i += 2
            elif cmd in "Ll":
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                x, y = (nx, ny) if cmd == "L" else (x + nx, y + ny)
                current.append(("L", (x, y)))
                i += 2
            elif cmd in "Cc":
                vals = [float(v) for v in tokens[i:i + 6]]
                if cmd == "c":
                    pts = [(x + vals[0], y + vals[1]), (x + vals[2], y + vals[3]), (x + vals[4], y + vals[5])]
                else:
                    pts = [(vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5])]
                current.append(("C", *pts))
                x, y = pts[2]
                i += 6
            else:
                i += 1
        if current:
            contours.append(current)
    return contours


def _x_extent(contours: list[list[tuple]]) -> tuple[float, float]:
    """Leftmost and rightmost ink of the outline: of the curves themselves, not their control points."""
    xs: list[float] = []
    for contour in contours:
        here = contour[0][1]
        for c in contour:
            if c[0] == "C":
                x0, _, x1, _ = calcCubicBounds(here, *c[1:])
                xs += [x0, x1]
            else:
                xs.append(c[1][0])
            here = c[-1]
    return (min(xs), max(xs)) if xs else (0.0, 0.0)


def _trace(shape: _Shape) -> None:
    """Outline of the shape in font units, origin at the canvas centre column on the baseline."""
    bitmap = _enlarged(shape)
    if not bitmap.any():
        return
    height, width = bitmap.shape
    pbm = f"P4\n{width} {height}\n".encode() + np.packbits(bitmap, axis=1).tobytes()
    svg = subprocess.run(POTRACE, input=pbm, capture_output=True, check=True).stdout.decode()
    k = UPM / CANVAS_EM / ENLARGED  # font units per pixel of the bitmap
    base_native = height - _baseline_row() * ENLARGED  # the baseline in potrace's coordinates (y up from the bottom)

    def unit(pt: tuple[float, float]) -> tuple[float, float]:
        return ((pt[0] / 10 - width / 2) * k, (pt[1] / 10 - base_native) * k)

    shape.contours = [[(c[0], *[unit(pt) for pt in c[1:]]) for c in contour]
                      for contour in _parse_svg_paths(svg)]
    shape.x_min, shape.x_max = _x_extent(shape.contours)
