"""Spacing measured from the scan, and the OpenType file written from traced shapes."""

from __future__ import annotations

import re
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen

from cassiodorus.shared.model import alternate
from .average_shapes import ALT, UPM, XHEIGHT_EM, _is_alt, _Print, _Shape


KERN_MIN = 12  # font units
KERN_PAIRS = 4  # prints of a pair needed before it is kerned
KERN_MOST = 0.3  # x-heights: letters that stand farther than this from the font's spacing were cut wrongly
KERN_SURE = 3.0  # times its own uncertainty by which a pair's kerning must differ from none
PRIOR = 1.0  # prints of a letter that a usual side bearing counts for
DOUBT = 0.5, 0.2, 0.1, 0.1  # x-heights off the fit at which a gap counts a quarter, by round


def _glyph_name(label: str) -> str:
    if _is_alt(label):
        return _glyph_name(label[0]) + ALT
    if len(label) == 1:
        cp = ord(label)
        return f"uni{cp:04X}" if cp <= 0xFFFF else f"u{cp:05X}"
    return "_".join(f"uni{ord(ch):04X}" for ch in label)


@dataclass
class _Spacing:
    lsb: dict[str, float]
    rsb: dict[str, float]
    space: float
    kerning: dict[tuple[str, str], float]


SYMMETRIC = frozenset("ilmnouvwxzHIMNOTUVWXYAo0")


def _edges(p: _Print, shapes: dict[str, _Shape]) -> tuple[float, float] | None:
    """The print's left and right ink edges in page pixels, from its cluster's traced shape."""
    s = shapes.get(p.key)
    if s is None or not s.contours:
        return None
    return p.page_x(s.canvas_u(s.x_min)), p.page_x(s.canvas_u(s.x_max))


def _bearings(first: np.ndarray, second: np.ndarray, gaps: np.ndarray, labels: list[str],
              weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Left and right side bearings by label: least squares over the gaps, each the right bearing of `first`
    plus the left bearing of `second`. Summed into a table of labels by labels: a book has millions of gaps."""
    n = len(labels)
    table, sums = np.zeros((2 * n, 2 * n)), np.zeros(2 * n)
    weights = np.ones(len(gaps)) if weights is None else weights
    together = np.bincount(first * n + second, weights=weights, minlength=n * n).reshape(n, n)
    table[n:, :n], table[:n, n:] = together, together.T
    table[np.diag_indices(2 * n)] = np.concatenate((together.sum(0), together.sum(1)))
    sums[:n] = np.bincount(second, weights=weights * gaps, minlength=n)
    sums[n:] = np.bincount(first, weights=weights * gaps, minlength=n)
    # weak priors: symmetric letters have equal bearings; every bearing stays near a tenth of the x-height
    for i, label in enumerate(labels):
        if label[0] in SYMMETRIC and len(label) in (1, 1 + len(ALT)):
            table[np.ix_((i, n + i), (i, n + i))] += 9.0 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    table[np.diag_indices(2 * n)] += PRIOR
    sums += PRIOR * 0.1 * XHEIGHT_EM * UPM
    solution = np.linalg.solve(table, sums)
    return solution[:n], solution[n:]


def _settled_bearings(first: np.ndarray, second: np.ndarray, gaps: np.ndarray, labels: list[str]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """The side bearings that most gaps agree on: letters cut in the wrong place leave gaps half a letter off, and a
    few of those would spoil the bearings of a letter that is seldom printed."""
    weights = None
    for doubt in DOUBT:
        left, right = _bearings(first, second, gaps, labels, weights)
        off = (gaps - right[first] - left[second]) / (doubt * XHEIGHT_EM * UPM)
        weights = 1.0 / (1.0 + off ** 2) ** 2
    return _bearings(first, second, gaps, labels, weights)


def _pair_kerning(first: np.ndarray, second: np.ndarray, off: np.ndarray, labels: list[str]
                  ) -> dict[tuple[str, str], float]:
    """The median of what the bearings leave of each letter pair's gap, where it is large, but no larger than type is
    kerned, and seen often and evenly enough."""
    codes = first * len(labels) + second
    order = np.argsort(codes, kind="stable")
    pairs, starts = np.unique(codes[order], return_index=True)
    kerning = {}
    for code, group in zip(pairs, np.split(off[order], starts[1:])):
        middle = float(np.median(group))
        if len(group) < KERN_PAIRS or not KERN_MIN <= abs(middle) <= KERN_MOST * XHEIGHT_EM * UPM:
            continue
        spread = 1.48 * float(np.median(np.abs(group - middle)))
        if abs(middle) >= KERN_SURE * 1.25 * spread / len(group) ** 0.5:
            kerning[labels[code // len(labels)], labels[code % len(labels)]] = round(middle)
    return kerning


def _spacing(words: list[list[_Print]], shapes: dict[str, _Shape]) -> _Spacing:
    """Side bearings, space and kerning from the gaps between neighbouring prints, in font units."""
    labels = sorted(label for label, s in shapes.items() if s.contours)
    index = {label: i for i, label in enumerate(labels)}
    inside, between = [(array("q"), array("q"), array("d")) for _ in range(2)]  # gaps in words, and from word to word
    before: tuple[_Print, tuple[float, float] | None] | None = None
    for word in words:
        for i, p in enumerate(word):
            edges = _edges(p, shapes)
            if before is not None and edges and before[1] and (i or before[0].line is p.line):
                last = before[0]
                for column, value in zip(inside if i else between, (
                        index[last.key], index[p.key], (edges[0] - before[1][1]) * XHEIGHT_EM * UPM / last.xh)):
                    column.append(value)
            before = p, edges
    if not labels:
        return _Spacing({}, {}, 0.25 * UPM, {})
    first, second, gaps = (np.array(column) for column in inside)
    lsb, rsb = _settled_bearings(first, second, gaps, labels)
    kerning = _pair_kerning(first, second, gaps - rsb[first] - lsb[second], labels)
    left, right, spaces = (np.array(column) for column in between)
    space = float(np.median(spaces - rsb[left] - lsb[right])) if len(spaces) else 0.25 * UPM
    return _Spacing(dict(zip(labels, lsb.tolist())), dict(zip(labels, rsb.tolist())), space, kerning)


def _add_features(fb: FontBuilder, kerning: dict[tuple[str, str], float],
                  ligatures: dict[tuple[str, ...], str]) -> None:
    """The kern feature, and the liga feature joining letters into the book's ligatures (longest first)."""
    if not kerning and not ligatures:
        return
    lines = ["languagesystem DFLT dflt;", "languagesystem latn dflt;"]
    if ligatures:
        lines.append("feature liga {")
        lines += [f"    sub {' '.join(parts)} by {name};"
                  for parts, name in sorted(ligatures.items(), key=lambda kv: (-len(kv[0]), kv[0]))]
        lines.append("} liga;")
    if kerning:
        lines.append("feature kern {")
        lines += [f"    pos {a} {b} {int(v)};" for (a, b), v in sorted(kerning.items())]
        lines.append("} kern;")
    fb.addOpenTypeFeatures("\n".join(lines))


def _left_bearing(spacing: _Spacing, label: str) -> float:
    """The glyph's left side bearing in font units: measured, else a small default."""
    return spacing.lsb.get(label, 0.08 * XHEIGHT_EM * UPM)


def _write_font(path: Path, family: str, style_name: str, shapes: dict[str, _Shape], spacing: _Spacing) -> int:
    """The OpenType file; returns how many glyphs it holds (with .notdef and space)."""
    traced = {label: s for label, s in shapes.items() if s.contours}
    traced = {label: s for label, s in traced.items()  # a ligature needs its letters; an alternate, its letter's code point
              if len(label) == 1 or (alternate(label[0]) if _is_alt(label) else all(ch in traced for ch in label))}
    names = {label: _glyph_name(label) for label in traced}
    order = [".notdef", "space", *sorted(names.values())]
    charstrings, metrics = {}, {}

    pen = T2CharStringPen(UPM // 2, None)
    for x0, y0, x1, y1 in ((50, 0, 450, 700), (100, 50, 400, 650)):  # .notdef: a box
        pen.moveTo((x0, y0))
        pen.lineTo((x1, y0) if (x0, y0) == (50, 0) else (x0, y1))
        pen.lineTo((x1, y1))
        pen.lineTo((x0, y1) if (x0, y0) == (50, 0) else (x1, y0))
        pen.closePath()
    charstrings[".notdef"] = pen.getCharString()
    metrics[".notdef"] = (UPM // 2, 50)
    space = max(int(round(spacing.space)), 50)
    pen = T2CharStringPen(space, None)
    charstrings["space"] = pen.getCharString()
    metrics["space"] = (space, 0)

    y_min, y_max = 0.0, XHEIGHT_EM * UPM
    for label, shape in traced.items():
        lsb = _left_bearing(spacing, label)
        rsb = spacing.rsb.get(label, 0.08 * XHEIGHT_EM * UPM)
        dx = lsb - shape.x_min  # move the outline so its leftmost ink sits at the left bearing
        advance = max(int(round(lsb + (shape.x_max - shape.x_min) + rsb)), 1)
        pen = T2CharStringPen(advance, None)
        for contour in shape.contours:
            for c in contour:
                pts = [(round(x + dx), round(y)) for x, y in c[1:]]
                y_min = min(y_min, *(p[1] for p in pts))
                y_max = max(y_max, *(p[1] for p in pts))
                if c[0] == "M":
                    pen.moveTo(pts[0])
                elif c[0] == "L":
                    pen.lineTo(pts[0])
                else:
                    pen.curveTo(*pts)
            pen.closePath()
        charstrings[names[label]] = pen.getCharString()
        metrics[names[label]] = (advance, int(round(shape.x_min + dx)))

    fb = FontBuilder(UPM, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({0x20: "space", **{ord(label): name for label, name in names.items() if len(label) == 1},
                          **{ord(alternate(label[0])): name for label, name in names.items() if _is_alt(label)}})
    ps_name = re.sub(r"[^A-Za-z0-9-]", "", f"{family}-{style_name}")[:63] or "Cassiodorus-Regular"
    fb.setupCFF(ps_name, {"FullName": f"{family} {style_name}"}, charstrings, {})
    fb.setupHorizontalMetrics(metrics)
    ascent, descent = int(round(max(y_max, 0.7 * UPM))), int(round(min(y_min, -0.2 * UPM)))
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable({"familyName": family, "styleName": style_name, "fullName": f"{family} {style_name}",
                       "psName": ps_name, "uniqueFontIdentifier": f"Cassiodorus: {ps_name}",
                       "version": "Version 1.000"})
    cap = shapes.get("H") or shapes.get("I") or shapes.get("E")
    cap_height = int(round(0.68 * UPM))
    if cap is not None and cap.contours:
        cap_height = int(round(max(pt[1] for contour in cap.contours for c in contour for pt in c[1:])))
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, sTypoLineGap=0, usWinAscent=ascent,
                usWinDescent=-descent, sxHeight=int(XHEIGHT_EM * UPM), sCapHeight=cap_height)
    fb.setupPost()
    _add_features(fb, {(names[a], names[b]): v for (a, b), v in spacing.kerning.items() if a in names and b in names},
                  {tuple(names[ch] for ch in label): name for label, name in names.items()
                   if len(label) > 1 and not _is_alt(label)})
    path.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(path))
    return len(order)
