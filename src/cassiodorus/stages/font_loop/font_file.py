"""Spacing measured from the scan, and the OpenType file written from traced shapes."""

from __future__ import annotations

import re
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen

from cassiodorus.shared.model import to_alternate_character
from .average_shapes import ALTERNATE_SUFFIX, UNITS_PER_EM, XHEIGHT_EM, _is_alternate, _Print, _Shape


MIN_KERNING_UPM = 12  # font units
MIN_KERNED_PAIR_PRINTS = 4  # prints of a pair needed before it is kerned
MAX_KERNING_X_HEIGHTS = 0.3  # x-heights: letters that stand farther than this from the font's spacing were cut wrongly
MIN_KERNING_TO_ERROR_RATIO = 3.0  # times its own uncertainty by which a pair's kerning must differ from none
BEARING_PRIOR_PRINTS = 1.0  # prints of a letter that a usual side bearing counts for
GAP_DOUBT_X_HEIGHTS_BY_ROUND = 0.5, 0.2, 0.1, 0.1  # x-heights off the fit at which a gap counts a quarter, by round


SYMMETRIC_LETTERS = frozenset("ilmnouvwxzHIMNOTUVWXYAo0")


@dataclass
class _Spacing:
    lsb: dict[str, float]
    rsb: dict[str, float]
    space: float
    kerning: dict[tuple[str, str], float]


def _measure_spacing(words: list[list[_Print]], shapes: dict[str, _Shape]) -> _Spacing:
    """Side bearings, space and kerning from the gaps between neighbouring prints, in font units."""
    labels = sorted(label for label, s in shapes.items() if s.contours)
    idx_by_label = {label: i for i, label in enumerate(labels)}
    letter_gaps, word_gaps = [(array("q"), array("q"), array("d"))
                              for _ in range(2)]  # gaps in words, and from word to word
    previous: tuple[_Print, tuple[float, float] | None] | None = None
    for word in words:
        for letter_idx, print_ in enumerate(word):
            edges = _find_ink_edges(print_, shapes)
            if previous is not None and edges and previous[1] and (letter_idx or previous[0].line is print_.line):
                previous_print = previous[0]
                for column, value in zip(letter_gaps if letter_idx else word_gaps, (
                        idx_by_label[previous_print.key], idx_by_label[print_.key],
                        (edges[0] - previous[1][1]) * XHEIGHT_EM * UNITS_PER_EM / previous_print.xh)):
                    column.append(value)
            previous = print_, edges
    if not labels:
        return _Spacing({}, {}, 0.25 * UNITS_PER_EM, {})
    first, second, gaps = (np.array(column) for column in letter_gaps)
    left_bearings, right_bearings = _solve_robust_bearings(first, second, gaps, labels)
    kerning = _measure_pair_kerning(first, second, gaps - right_bearings[first] - left_bearings[second], labels)
    left, right, spaces = (np.array(column) for column in word_gaps)
    space = (float(np.median(spaces - right_bearings[left] - left_bearings[right]))
             if len(spaces) else 0.25 * UNITS_PER_EM)
    return _Spacing(dict(zip(labels, left_bearings.tolist())), dict(zip(labels, right_bearings.tolist())), space,
                    kerning)


def _solve_robust_bearings(first: np.ndarray, second: np.ndarray, gaps: np.ndarray, labels: list[str]
                           ) -> tuple[np.ndarray, np.ndarray]:
    """The side bearings that most gaps agree on: letters cut in the wrong place leave gaps half a letter off, and a
    few of those would spoil the bearings of a letter that is seldom printed."""
    weights = None
    for doubt in GAP_DOUBT_X_HEIGHTS_BY_ROUND:
        left, right = _solve_bearings(first, second, gaps, labels, weights)
        deviations = (gaps - right[first] - left[second]) / (doubt * XHEIGHT_EM * UNITS_PER_EM)
        weights = 1.0 / (1.0 + deviations ** 2) ** 2
    return _solve_bearings(first, second, gaps, labels, weights)


def _solve_bearings(first: np.ndarray, second: np.ndarray, gaps: np.ndarray, labels: list[str],
                    weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Left and right side bearings by label: least squares over the gaps, each the right bearing of `first`
    plus the left bearing of `second`. Summed into a table of labels by labels: a book has millions of gaps."""
    label_count = len(labels)
    table, sums = np.zeros((2 * label_count, 2 * label_count)), np.zeros(2 * label_count)
    weights = np.ones(len(gaps)) if weights is None else weights
    pair_weights = np.bincount(first * label_count + second, weights=weights,
                               minlength=label_count * label_count).reshape(label_count, label_count)
    table[label_count:, :label_count], table[:label_count, label_count:] = pair_weights, pair_weights.T
    table[np.diag_indices(2 * label_count)] = np.concatenate((pair_weights.sum(0), pair_weights.sum(1)))
    sums[:label_count] = np.bincount(second, weights=weights * gaps, minlength=label_count)
    sums[label_count:] = np.bincount(first, weights=weights * gaps, minlength=label_count)
    # weak priors: symmetric letters have equal bearings; every bearing stays near a tenth of the x-height
    for i, label in enumerate(labels):
        if label[0] in SYMMETRIC_LETTERS and len(label) in (1, 1 + len(ALTERNATE_SUFFIX)):
            table[np.ix_((i, label_count + i), (i, label_count + i))] += 9.0 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    table[np.diag_indices(2 * label_count)] += BEARING_PRIOR_PRINTS
    sums += BEARING_PRIOR_PRINTS * 0.1 * XHEIGHT_EM * UNITS_PER_EM
    solution = np.linalg.solve(table, sums)
    return solution[:label_count], solution[label_count:]


def _measure_pair_kerning(first: np.ndarray, second: np.ndarray, leftover_gaps: np.ndarray, labels: list[str]
                          ) -> dict[tuple[str, str], float]:
    """The median of what the bearings leave of each letter pair's gap, where it is large, but no larger than type is
    kerned, and seen often and evenly enough."""
    pair_codes = first * len(labels) + second
    order = np.argsort(pair_codes, kind="stable")
    pairs, starts = np.unique(pair_codes[order], return_index=True)
    kerning = {}
    for code, group in zip(pairs, np.split(leftover_gaps[order], starts[1:])):
        median = float(np.median(group))
        if (len(group) < MIN_KERNED_PAIR_PRINTS
            or not MIN_KERNING_UPM <= abs(median) <= MAX_KERNING_X_HEIGHTS * XHEIGHT_EM * UNITS_PER_EM):
            continue
        spread = 1.48 * float(np.median(np.abs(group - median)))
        if abs(median) >= MIN_KERNING_TO_ERROR_RATIO * 1.25 * spread / len(group) ** 0.5:
            kerning[labels[code // len(labels)], labels[code % len(labels)]] = round(median)
    return kerning


def _write_font(path: Path, family: str, style_name: str, shapes: dict[str, _Shape], spacing: _Spacing) -> int:
    """The OpenType file; returns how many glyphs it holds (with .notdef and space)."""
    traced_shapes = {label: s for label, s in shapes.items() if s.contours}
    traced_shapes = {label: s
                     # a ligature needs its letters; an alternate, its letter's code point
                     for label, s in traced_shapes.items()
                     if len(label) == 1 or (to_alternate_character(label[0])
                                            if _is_alternate(label) else all(ch in traced_shapes for ch in label))}
    glyph_names = {label: _build_glyph_name(label) for label in traced_shapes}
    glyph_order = [".notdef", "space", *sorted(glyph_names.values())]
    charstrings, metrics = {}, {}

    pen = T2CharStringPen(UNITS_PER_EM // 2, None)
    for x0, y0, x1, y1 in ((50, 0, 450, 700), (100, 50, 400, 650)):  # .notdef: a box
        pen.moveTo((x0, y0))
        pen.lineTo((x1, y0) if (x0, y0) == (50, 0) else (x0, y1))
        pen.lineTo((x1, y1))
        pen.lineTo((x0, y1) if (x0, y0) == (50, 0) else (x1, y0))
        pen.closePath()
    charstrings[".notdef"] = pen.getCharString()
    metrics[".notdef"] = (UNITS_PER_EM // 2, 50)
    space_width = max(int(round(spacing.space)), 50)
    pen = T2CharStringPen(space_width, None)
    charstrings["space"] = pen.getCharString()
    metrics["space"] = (space_width, 0)

    y_min, y_max = 0.0, XHEIGHT_EM * UNITS_PER_EM
    for label, shape in traced_shapes.items():
        left_bearing = _get_left_bearing(spacing, label)
        right_bearing = _get_right_bearing(spacing, label)
        dx = left_bearing - shape.x_min  # move the outline so its leftmost ink sits at the left bearing
        advance = max(int(round(left_bearing + (shape.x_max - shape.x_min) + right_bearing)), 1)
        pen = T2CharStringPen(advance, None)
        for contour in shape.contours:
            for command in contour:
                points = [(round(x + dx), round(y)) for x, y in command[1:]]
                y_min = min(y_min, *(p[1] for p in points))
                y_max = max(y_max, *(p[1] for p in points))
                if command[0] == "M":
                    pen.moveTo(points[0])
                elif command[0] == "L":
                    pen.lineTo(points[0])
                else:
                    pen.curveTo(*points)
            pen.closePath()
        charstrings[glyph_names[label]] = pen.getCharString()
        metrics[glyph_names[label]] = (advance, int(round(shape.x_min + dx)))

    font_builder = FontBuilder(UNITS_PER_EM, isTTF=False)
    font_builder.setupGlyphOrder(glyph_order)
    font_builder.setupCharacterMap({0x20: "space", **{ord(label): name for label, name in glyph_names.items()
                                                      if len(label) == 1},
                                    **{ord(to_alternate_character(label[0])): name
                                       for label, name in glyph_names.items() if _is_alternate(label)}})
    postscript_name = re.sub(r"[^A-Za-z0-9-]", "", f"{family}-{style_name}")[:63] or "Cassiodorus-Regular"
    font_builder.setupCFF(postscript_name, {"FullName": f"{family} {style_name}"}, charstrings, {})
    font_builder.setupHorizontalMetrics(metrics)
    ascent, descent = int(round(max(y_max, 0.7 * UNITS_PER_EM))), int(round(min(y_min, -0.2 * UNITS_PER_EM)))
    font_builder.setupHorizontalHeader(ascent=ascent, descent=descent)
    font_builder.setupNameTable({"familyName": family, "styleName": style_name, "fullName": f"{family} {style_name}",
                                 "psName": postscript_name, "uniqueFontIdentifier": f"Cassiodorus: {postscript_name}",
                                 "version": "Version 1.000"})
    capital = shapes.get("H") or shapes.get("I") or shapes.get("E")
    cap_height = int(round(0.68 * UNITS_PER_EM))
    if capital is not None and capital.contours:
        cap_height = int(round(max(pt[1] for contour in capital.contours for c in contour for pt in c[1:])))
    font_builder.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, sTypoLineGap=0, usWinAscent=ascent,
                          usWinDescent=-descent, sxHeight=int(XHEIGHT_EM * UNITS_PER_EM), sCapHeight=cap_height)
    font_builder.setupPost()
    _add_features(font_builder, {(glyph_names[a], glyph_names[b]): v for (a, b), v in spacing.kerning.items()
                                 if a in glyph_names and b in glyph_names},
                  {tuple(glyph_names[ch] for ch in label): name for label, name in glyph_names.items()
                   if len(label) > 1 and not _is_alternate(label)})
    path.parent.mkdir(parents=True, exist_ok=True)
    font_builder.save(str(path))
    return len(glyph_order)


def _build_glyph_name(label: str) -> str:
    if _is_alternate(label):
        return _build_glyph_name(label[0]) + ALTERNATE_SUFFIX
    if len(label) == 1:
        code_point = ord(label)
        return f"uni{code_point:04X}" if code_point <= 0xFFFF else f"u{code_point:05X}"
    return "_".join(f"uni{ord(ch):04X}" for ch in label)


def _add_features(font_builder: FontBuilder, kerning: dict[tuple[str, str], float],
                  ligatures: dict[tuple[str, ...], str]) -> None:
    """The kern feature, and the liga feature joining letters into the book's ligatures (longest first)."""
    if not kerning and not ligatures:
        return
    feature_lines = ["languagesystem DFLT dflt;", "languagesystem latn dflt;"]
    if ligatures:
        feature_lines.append("feature liga {")
        feature_lines += [f"    sub {' '.join(parts)} by {name};"
                          for parts, name in sorted(ligatures.items(), key=lambda kv: (-len(kv[0]), kv[0]))]
        feature_lines.append("} liga;")
    if kerning:
        feature_lines.append("feature kern {")
        feature_lines += [f"    pos {a} {b} {int(v)};" for (a, b), v in sorted(kerning.items())]
        feature_lines.append("} kern;")
    font_builder.addOpenTypeFeatures("\n".join(feature_lines))


def _find_ink_edges(print_: _Print, shapes: dict[str, _Shape]) -> tuple[float, float] | None:
    """The print's left and right ink edges in page pixels, from its cluster's traced shape."""
    shape = shapes.get(print_.key)
    if shape is None or not shape.contours:
        return None
    return print_.to_page_x(shape.to_canvas_u(shape.x_min)), print_.to_page_x(shape.to_canvas_u(shape.x_max))


def _get_left_bearing(spacing: _Spacing, label: str) -> float:
    """The glyph's left side bearing in font units: measured, else a small default."""
    return spacing.lsb.get(label, 0.08 * XHEIGHT_EM * UNITS_PER_EM)


def _get_right_bearing(spacing: _Spacing, label: str) -> float:
    return spacing.rsb.get(label, 0.08 * XHEIGHT_EM * UNITS_PER_EM)
