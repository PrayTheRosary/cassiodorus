"""Printed rules measured: where a straight stroke runs, and how thick it is, so that it can be drawn as a line.

ornaments.py finds the long strokes of a page. Here each is followed along its length: at every step the stroke is a
run of ink across it. A plain rule's runs lie on a straight line and are equally thick; two sets of them side by side
are a double rule, which makes two. A stroke that is anything else (wavy, swelling towards its middle, a chain of small
ornaments, a leaf's edge) is not measured and stays an image of its print.

Short breaks, where the scan or the type is worn, are mended by drawing the whole line. A wide one parts two rules, such
as those under two headings of a table with a third between them.

A straight stroke may still be no rule: one inside a picture is part of the drawing, and an upright one beside the text
that nothing answers is the shadow of the gutter or a leaf's edge. Both stay in the image too.
"""

from __future__ import annotations

import numpy as np

from cassiodorus.shared.model import Box, Rule
from .ornaments import rule_thickness

STRAIGHT = 0.06, 1.5  # a rule's middle stays within this many line heights, or pixels, of a straight line...
BOW = 0.002  # ...or this share of its length, which scans bend rules by...
EVEN = 0.35, 1.5  # ...and its thickness within this share, or these pixels, of its usual one...
MOST = 0.85  # ...in this share of the steps that show it alone...
TOUCHED = 0.25  # ...while in at most this share it is thicker, where something touches it
SOLID = 0.7  # share of its length that shows ink
LEVEL = 0.75  # a rule whose ends are out of level by less than this many times its thickness is level
STROKES = 3  # most strokes side by side in one rule...
PARTED = 0.3  # ...and the share of its length where they stand apart, for they run together where ink filled the gap
MIN_STEPS = 20
WORN = 1.0  # line heights of a break after which a worn rule may go on...
GOES_ON = 0.4  # ...with a piece this long, which the strokes of letters are not
BREAK = 1.5  # line heights of a break that parts two rules
MEET = 1.0  # line heights between the end of a side of a frame and what it meets there
LEAN = 0.012  # an upright stroke beside the text that leans by more than this is no rule: the page stands straight
FRAMED = 0.8  # share of the page's lines of text inside a frame, which a drawing with words in it does not have...
FILLED = 0.1  # ...and the share of its area that they cover
ANSWER = 0.6  # share of an upright rule's length beside which its counterpart on the text's other side runs


def _runs(ink: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The runs of ink down each column that hold a pixel of `own`: column, first row and the row after the last."""
    padded = np.zeros((ink.shape[0] + 2, ink.shape[1]), np.int8)
    padded[1:-1] = ink
    steps = np.diff(padded, axis=0).T  # a row per column
    columns, starts = np.nonzero(steps == 1)
    _, ends = np.nonzero(steps == -1)
    above = np.zeros((own.shape[0] + 1, own.shape[1]), np.int32)
    np.cumsum(own, axis=0, out=above[1:])
    held = above[ends, columns] > above[starts, columns]
    return columns[held], starts[held], ends[held]


def _line(at: np.ndarray, middle: np.ndarray, near: float) -> tuple[float, float]:
    """The straight line (start, slope) most of the points lie on."""
    k = max(len(at) // 3, 1)
    slope = (np.median(middle[-k:]) - np.median(middle[:k])) / max(np.median(at[-k:]) - np.median(at[:k]), 1.0)
    start = float(np.median(middle - slope * at))
    for _ in range(3):
        close = np.abs(middle - start - slope * at) <= 2 * near
        if np.count_nonzero(close) < MIN_STEPS:
            break
        slope, start = np.polyfit(at[close], middle[close], 1)
    return float(start), float(slope)


def _crossed_end(ink: np.ndarray, own: np.ndarray, end: int, step: int, start: float, slope: float,
                 usual: float) -> int:
    """How far the stroke goes on from its end inside what it meets there, such as the corner of a frame."""
    x = end + step
    while 0 <= x < ink.shape[1] and own[:, x].any():
        row = start + slope * (x + 0.5)
        if not ink[max(round(row - usual / 2), 0):round(row + usual / 2), x].all():
            break
        x += step
    return x - step


def _worn_end(ink: np.ndarray, end: int, step: int, start: float, slope: float, usual: float, near: float,
              gap: float) -> int:
    """How far the stroke goes on from its end, a column, in the direction of `step`, past breaks up to `gap` wide."""
    last, found, whole, x = end, 0, 0, end + step
    while 0 <= x < ink.shape[1] and abs(x - last) <= gap:
        row = start + slope * (x + 0.5)
        top, bottom = max(round(row - usual / 2 - near), 0), min(round(row + usual / 2 + near) + 1, ink.shape[0])
        here = np.flatnonzero(ink[top:bottom, x]) if bottom > top else []
        if len(here) and here[-1] - here[0] + 1 <= usual + max(EVEN[0] * usual, EVEN[1]):
            found, whole = found + 1, whole + 1
            if found >= SOLID * abs(x - end) and (whole >= GOES_ON / WORN * gap or last == x - step):
                last = x
        else:
            whole = 0
        x += step
    return last


def _stroke(at: np.ndarray, first: np.ndarray, last: np.ndarray, line_height: float, least: float, ink: np.ndarray,
            own: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """(from, its row, to, its row, thickness) of one plain stroke along the columns; None when it is not one, or shows
    in fewer than `least` of them."""
    if len(at) < max(MIN_STEPS, least):
        return None
    middle, thick = (first + last) / 2, last - first
    near = max(STRAIGHT[0] * line_height, STRAIGHT[1], BOW * (at[-1] - at[0]))
    usual = float(np.median(thick))
    spread = max(EVEN[0] * usual, EVEN[1])
    alone = thick <= usual + spread
    if np.mean(alone) < 1 - TOUCHED:
        return None
    start, slope = _line(at[alone], middle[alone], near)
    straight = np.abs(middle - start - slope * at) <= near
    if np.mean((straight & (thick >= usual - spread))[alone]) < MOST:
        return None
    straight &= alone
    x0, x1 = int(at[straight].min()), int(at[straight].max())
    x0 = _crossed_end(ink, own, x0, -1, start, slope, usual)
    x1 = _crossed_end(ink, own, x1, 1, start, slope, usual)
    x0 = float(_worn_end(ink, x0, -1, start, slope, usual, near, WORN * line_height))
    x1 = float(_worn_end(ink, x1, 1, start, slope, usual, near, WORN * line_height) + 1)
    y0, y1 = start + slope * x0, start + slope * x1
    if abs(y1 - y0) < LEVEL * max(usual, 2.0):
        y0 = y1 = (y0 + y1) / 2
    return x0, y0, x1, y1, usual


def _unbroken(stroke: tuple[float, float, float, float, float], ink: np.ndarray,
              line_height: float) -> list[tuple[float, float, float, float, float]]:
    """The stroke in parts, where wide breaks part it."""
    x0, y0, x1, y1, thickness = stroke
    at = np.arange(int(x0), int(x1))
    rows = y0 + (y1 - y0) * (at + 0.5 - x0) / max(x1 - x0, 1.0)
    reach = max(round(thickness / 2 + STRAIGHT[1]), 1)
    shown = np.zeros(len(at), bool)
    for d in range(-reach, reach + 1):
        shown |= ink[np.clip(np.floor(rows + d).astype(int), 0, ink.shape[0] - 1), at]
    edges = np.flatnonzero(np.diff(np.concatenate(([False], shown, [False])).astype(np.int8)))
    parts: list[list[int]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        if parts and a - parts[-1][1] < BREAK * line_height:
            parts[-1][1] = int(b)
        else:
            parts.append([int(a), int(b)])
    if len(parts) < 2:
        return [stroke]
    slope = (y1 - y0) / max(x1 - x0, 1.0)
    return [(x0 + a, y0 + slope * a, x0 + b, y0 + slope * b, thickness) for a, b in parts if b - a >= MIN_STEPS]


def _level(ink: np.ndarray, own: np.ndarray, line_height: float,
           length: int) -> list[tuple[float, float, float, float, float]]:
    """The strokes of a level rule that was found this long; none when it is not a plain one."""
    columns, starts, ends = _runs(ink, own)
    thin = ends - starts <= rule_thickness(line_height, length)  # thicker: something the rule touches or crosses
    crossed = len(np.unique(columns[~thin]))  # where another rule or a letter touches it, it cannot be measured
    columns, starts, ends = columns[thin], starts[thin], ends[thin]
    length -= crossed
    if not len(columns):
        return []
    order = np.lexsort((starts, columns))
    columns, starts, ends = columns[order], starts[order], ends[order]
    _, firsts, counts = np.unique(columns, return_index=True, return_counts=True)
    for strokes in range(STROKES, 0, -1):
        found = []
        for n in range(strokes):
            rows = firsts[counts == strokes] + n
            least = (SOLID if strokes == 1 else PARTED) * length
            stroke = _stroke(columns[rows], starts[rows], ends[rows], line_height, least, ink, own)
            if stroke is None:
                break
            found.append(stroke)
        else:
            return [part for stroke in found for part in _unbroken(stroke, ink > 0, line_height)]
    return []


def measured(ink: np.ndarray, own: np.ndarray, box: Box, line_height: float) -> list[Rule]:
    """A long stroke as drawn lines, two for a double rule; none when it is not a plain straight one.

    ink: the page's ink (bool); own: the stroke's own pixels in `box`, as found (bool); box: where it is."""
    m = max(2, round(rule_thickness(line_height, max(box.w, box.h))))
    upright = box.h > box.w
    if upright:
        x, y, right, bottom = max(box.x - m, 0), 0, box.right + m, ink.shape[0]
    else:
        x, y, right, bottom = 0, max(box.y - m, 0), ink.shape[1], box.bottom + m
    crop = ink[y:bottom, x:right].astype(np.uint8)
    mine = np.zeros(crop.shape, np.uint8)
    mine[box.y - y:box.bottom - y, box.x - x:box.right - x] = own
    if upright:
        return [Rule(x + a, y + p, x + b, y + q, thickness)
                for p, a, q, b, thickness in _level(crop.T, mine.T, line_height, box.h)]
    return [Rule(x + p, y + a, x + q, y + b, thickness)
            for p, a, q, b, thickness in _level(crop, mine, line_height, box.w)]


def _meets(rule: Rule, boxes: list[Box], reach: float) -> bool:
    """Whether an upright rule has something at one of its ends."""
    return any(b.x - reach <= x <= b.right + reach and b.y - reach <= y <= b.bottom + reach
               for x, y in ((rule.x0, rule.y0), (rule.x1, rule.y1)) for b in boxes)


def _leans(rule: Rule) -> bool:
    return abs(rule.x1 - rule.x0) > LEAN * rule.length


def _is_shadow(rule: Rule, strokes: list[Rule], ornaments: list[Box], lines: list[Box], line_height: float) -> bool:
    """Whether an upright stroke is the gutter's shadow or a leaf's edge: it stands to one side of all lines of text,
    leans, or meets no other rule or ornament and has no counterpart on the other side."""
    if not rule.upright or not lines:
        return False
    x = (rule.x0 + rule.x1) / 2
    left, right = min(b.x for b in lines), max(b.right for b in lines)
    if left < x < right:
        return False
    if _leans(rule):
        return True
    others = [r.box for r in strokes if not r.upright]
    if _meets(rule, others + ornaments, MEET * line_height):
        return False
    return not any(r.upright and not _leans(r) and (r.x0 + r.x1 > 2 * right if x <= left else r.x0 + r.x1 < 2 * left)
                   and min(r.y1, rule.y1) - max(r.y0, rule.y0) >= ANSWER * rule.length for r in strokes)


def _runs_around(ornament: Box, lines: list[Box]) -> bool:
    """Whether an ornament is a frame around the page's text."""
    within = [b for b in lines if ornament.x <= b.x and ornament.y <= b.y and ornament.right >= b.right
              and ornament.bottom >= b.bottom]
    return (len(within) >= max(FRAMED * len(lines), 1)
            and sum(b.w * b.h for b in within) >= FILLED * ornament.w * ornament.h)


def printed_rules(ink: np.ndarray, boxes: list[Box], own: list[np.ndarray], ornaments: list[Box], lines: list[Box],
                  line_height: float) -> tuple[list[Rule], list[int]]:
    """The rules among a page's long strokes, and which strokes they are.

    ink: the page's ink (bool); boxes, own: each stroke's place and its pixels there; ornaments: ornaments and pictures,
    whose strokes are their own, but for those inside a frame; lines: the lines of text."""
    found = [measured(ink, pixels, box, line_height) for pixels, box in zip(own, boxes)]
    strokes = [r for rules in found for r in rules]
    solid = [o for o in ornaments if not _runs_around(o, lines)]
    out, taken = [], []
    for i, rules in enumerate(found):
        b = boxes[i]
        inside = any(o.x <= b.x and o.y <= b.y and o.right >= b.right and o.bottom >= b.bottom for o in solid)
        if rules and not inside and not any(_is_shadow(r, strokes, ornaments, lines, line_height) for r in rules):
            out += rules
            taken.append(i)
    return out, taken
