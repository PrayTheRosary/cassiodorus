"""Tables found on a page: where their rows and columns run.

A table is found by its print, in two ways:

- **ruled**: upright strokes that stand side by side, closer than columns of text do, with level rules across them;
- **by its numbers**: three or more rows with two or more numbers each, whose print leaves the same upright strips
  empty.

Its columns run between the upright strokes and the empty strips. Its body has a row for every row of print; what stands
over the body is its head, whose cells may hold several lines, stand over several columns, or be printed sideways.

All sizes are in line heights of the page's text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.model import Box, Line, enclosing

STROKE = 1.5  # an upright stroke of a table is at least this long...
STROKE_WIDTH = 0.3  # ...and at most this wide, a double one together...
STROKE_LEAN = 0.015  # ...besides this share of its length, by which it may lean
STROKE_BREAK = 0.45  # breaks between its pieces, one a row, are this long at most
SOLID = 0.78  # ...and it shows ink over this share of its length: the stems of figures under each other do not
SAME = 0.45  # strokes this near each other from side to side are one line, or a double one
DOUBLE = 0.25  # the two strokes of a double line are this far apart at most
COLUMN = 0.2  # share of the page's width: columns wider than this are a page's, not a table's
STROKES = 2  # upright lines a ruled table has at least, one of them...
BESIDE = 0.5  # ...beside another for this share of the shorter one's length
WHOLE = 0.5  # share of the table's height that such a line runs over
NUMBERS = 2  # numbers in a row of a table without rules...
ROWS = 3  # ...and such rows
FIGURES = 0.6  # share of the words after its first column that are numbers, dashes or ditto marks
EDGE = 0.25  # the entries of a column begin, end or have their middles this near each other, by the median...
ALIGNED = 0.6  # ...in this share of the columns after the first
WORDS = 2.5  # words in a cell after the first column, on average, at most
FILLED = 0.5  # share of the cells after the first column that hold print; of such columns, in a table with rules
CROSSED = 0.04  # words that reach over from one column into the next, for each row and pair of columns, at most
STACK = 0.6  # numbers under each other in this share of the rows are a column
STRIP = 0.3  # empty strips between columns are this wide at least
ROW = 0.35  # print whose middle is this near a row's is in it
PITCH = 2.2  # rows of a table without rules follow each other at this distance at most
TALL = 1.4  # print this tall and narrow is a brace, which says nothing of rows and columns
LETTER = 0.4  # a row has print this tall, or a dash this wide
LEADER = 0.22, 0.3  # a leader's dot is this large at most, and stands this far from all else
HEAD_ROWS = 4  # rows of a head over a table without rules...
HEAD_FREE = 0.4  # ...each leaving this share of the strips between columns empty
OUTER = 2.0  # ...reaching this far over the table's sides at most...
APART = 0.8  # space between the entries of a head's row, which running text does not have...
UNDER = 1.2  # ...or one entry alone is the first line of the one this near below it
TALLER = 1.25  # a first row this many times as tall as the others has print of the head in it
CLOSE = 0.6  # rows nearer than this many times the usual distance are one: a figure set between two rows
NAMED = 0.8  # rows with an entry in the first column, where one without it is not the body's first
TRIM = 1.3  # a row at either end leaves a table when there are this many times the columns without it
RANGES = 0.8  # ranges, "6 — 6.5", stand in this share of the rows of a column that is parted at their dashes
SIGN = 1.3  # a column of signs alone (+, a dash, a brace) is at most this wide


@dataclass
class Grid:
    box: Box
    columns: list[tuple[int, int]]  # from, to
    rows: list[tuple[int, int]]  # the body's: from, to
    head: int  # where the body begins; the box's top when there is no head
    strokes: list[Box] = field(default_factory=list)  # upright lines
    ruled: bool = False


def _pieces(ink: np.ndarray) -> np.ndarray:
    """x, y, width, height and ink of every piece."""
    return cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:]


def upright_strokes(ink: np.ndarray, size: float) -> list[Box]:
    """Upright lines, those broken at every row too."""
    piece = max(3, round(0.6 * size)) | 1
    gap = max(3, round(STROKE_BREAK * size)) | 1
    long = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((piece, 1), np.uint8))
    long = cv2.morphologyEx(long, cv2.MORPH_CLOSE, np.ones((gap, 3), np.uint8))
    long = cv2.morphologyEx(long, cv2.MORPH_OPEN, np.ones((max(3, round(STROKE * size)) | 1, 1), np.uint8))
    found = [Box(int(x), int(y), int(w), int(h)) for x, y, w, h, _ in _pieces(long)
             if w <= STROKE_WIDTH * size + STROKE_LEAN * h and h >= STROKE * size]
    return [b for b in found if np.mean(ink[b.y:b.bottom, b.x:b.right].any(axis=1)) >= SOLID]


def _lines(strokes: list[Box], size: float) -> list[list[Box]]:
    """Strokes gathered into upright lines, from left to right."""
    out: list[list[Box]] = []
    for s in sorted(strokes, key=lambda b: b.x + b.w / 2):
        x = s.x + s.w / 2
        if out and x - np.mean([b.x + b.w / 2 for b in out[-1]]) <= SAME * size:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def _side_by_side(a: Box, b: Box) -> bool:
    return min(a.bottom, b.bottom) - max(a.y, b.y) >= BESIDE * min(a.h, b.h)


def _without_stems(line: list[Box], size: float) -> list[Box]:
    """A line's strokes without those too far beside a longer one for a double rule: the stems of figures under each
    other."""
    return [s for s in line if not any(o.h > s.h and _side_by_side(s, o)
                                       and max(o.x - s.right, s.x - o.right) > DOUBLE * size for o in line)]


def _ruled_areas(strokes: list[Box], rules: list[Box], width: int, size: float) -> list[tuple[Box, list[Box]]]:
    """Groups of upright strokes standing side by side as a table's do, each with the level rules that meet it."""
    left = sorted(strokes, key=lambda b: b.x)
    groups: list[list[Box]] = []
    for s in left:
        near = [g for g in groups if any(
            (_side_by_side(s, o) and SAME * size < s.x - o.x <= COLUMN * width)
            or (abs(s.x - o.x) <= SAME * size and max(s.y, o.y) - min(s.bottom, o.bottom) <= 2.5 * size) for o in g)]
        joined = [s] + [o for g in near for o in g]
        groups = [g for g in groups if not any(g is n for n in near)] + [joined]
    out = []
    for g in groups:
        if len(_lines(g, size)) < STROKES:
            continue
        box = enclosing(g)
        near = Box(box.x - round(size), box.y - round(size), box.w + 2 * round(size), box.h + 2 * round(size))
        across = [r for r in rules if r.w > r.h and near.y <= r.y <= near.bottom
                  and min(r.right, near.right) - max(r.x, near.x) >= 0.5 * box.w]
        if across:
            out.append((enclosing([box, *across]), g))
    return out


def print_in(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box],
             size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The area's print without its rules: the piece that each of its pixels belongs to (0: none), and for every piece
    x, y, w, h and ink on the page; whether it is an entry's; whether it is a leader's dot."""
    crop = ink[area.y:area.bottom, area.x:area.right].astype(np.uint8).copy()
    m = max(1, round(0.06 * size))
    for b in strokes + rules:
        crop[max(b.y - m - area.y, 0):max(b.bottom + m - area.y, 0),
             max(b.x - m - area.x, 0):max(b.right + m - area.x, 0)] = 0
    _, labels, p, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    p = p.astype(np.int64)
    p[:, 0] += area.x
    p[:, 1] += area.y
    p[0] = 0  # the paper
    keep = (p[:, 4] >= 0.004 * size ** 2) & ((p[:, 3] <= TALL * size) | (p[:, 2] > 0.6 * size))
    dots = keep & (p[:, 2:4].max(axis=1) <= LEADER[0] * size)
    others = p[keep & ~dots]
    for i in np.flatnonzero(dots):
        x, y, w, h, _ = p[i]
        gap = np.maximum(others[:, 0] - (x + w), x - (others[:, 0] + others[:, 2]))
        beside = (others[:, 1] < y + h) & (others[:, 1] + others[:, 3] > y + h / 2) & (gap <= LEADER[1] * size)
        under = (others[:, 1] >= y + h) & (others[:, 1] < y + h + LEADER[1] * size) & (gap <= 0)  # the dot of an i
        keep[i] = bool((beside | under).any())
    return labels, p, keep, dots & ~keep


def _printed(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box], size: float) -> np.ndarray:
    """The pieces of the area's entries: x, y, w, h and ink on the page."""
    _, pieces, entry, _ = print_in(ink, area, strokes, rules, size)
    return pieces[entry]


def _strips(pieces: np.ndarray, x0: int, x1: int, least: float) -> list[tuple[int, int]]:
    """Upright strips that no piece touches."""
    used = np.zeros(x1 - x0 + 2, np.int32)
    np.add.at(used, np.clip(pieces[:, 0] - x0, 0, x1 - x0) + 1, 1)
    np.add.at(used, np.clip(pieces[:, 0] + pieces[:, 2] - x0, 0, x1 - x0) + 1, -1)
    free = np.concatenate(([False], np.cumsum(used)[1:-1] == 0, [False]))
    edges = np.flatnonzero(np.diff(free.astype(np.int8)))
    return [(int(a) + x0, int(b) + x0) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]


def _rows(pieces: np.ndarray, columns: list[tuple[int, int]], size: float) -> list[tuple[int, int]]:
    """Rows of print, by what each column holds between blank lines; from, to."""
    runs = []
    for a, b in columns:
        x = pieces[:, 0] + pieces[:, 2] / 2
        own = pieces[(x >= a) & (x < b)]
        if not len(own):
            continue
        top = int(own[:, 1].min())
        used = np.zeros(int((own[:, 1] + own[:, 3]).max()) - top + 2, np.int32)
        np.add.at(used, own[:, 1] - top, 1)
        np.add.at(used, own[:, 1] + own[:, 3] - top, -1)
        busy = np.concatenate(([False], np.cumsum(used) > 0, [False]))
        edges = np.flatnonzero(np.diff(busy.astype(np.int8)))
        runs += [(int(p) + top, int(q) + top) for p, q in zip(edges[::2], edges[1::2])]
    single = sorted((r for r in runs if 0.12 * size <= r[1] - r[0] <= 1.25 * size), key=sum)
    rows: list[list[tuple[int, int]]] = []
    for r in single:
        if rows and sum(r) / 2 - np.mean([sum(o) / 2 for o in rows[-1]]) <= ROW * size:
            rows[-1].append(r)
        else:
            rows.append([r])
    out = [(min(r[0] for r in g), max(r[1] for r in g)) for g in rows]
    y = pieces[:, 1] + pieces[:, 3] / 2
    letters = (pieces[:, 3] >= LETTER * size) | (pieces[:, 2] >= LETTER * size)
    x = pieces[:, 0] + pieces[:, 2] / 2

    def holds(r: tuple[int, int]) -> bool:
        own = (y >= r[0]) & (y < r[1])
        return bool((own & letters & (pieces[:, 3] >= LETTER * size)).any()
                    or sum((own & letters & (x >= a) & (x < b)).any() for a, b in columns) > 1)

    out = [r for r in out if holds(r)]
    if len(out) < 2:
        return out
    # rows that touch in every column they stand in, as in a column of text: shared out by the usual distance
    # (by the fullest column: a number beside a brace stands between two rows of the others)
    y = pieces[:, 1] + pieces[:, 3] / 2
    held = [[sum(r) / 2 for r in out if (letters & (x >= a) & (x < b) & (y >= r[0]) & (y < r[1])).any()]
            for a, b in columns]
    pitch = float(np.median(np.diff(max([h for h in held if len(h) > 1] or [[sum(r) / 2 for r in out]], key=len))))
    for a, b in (r for r in runs if r[1] - r[0] > 1.25 * size):
        middles = [sum(r) / 2 for r in out if a <= sum(r) / 2 <= b]
        count = round((b - a) / pitch)
        for n in range(count):
            y = a + (n + 0.5) * (b - a) / max(count, 1)
            if all(abs(y - m) > 0.6 * pitch for m in middles):
                out.append((round(y - 0.4 * pitch), round(y + 0.4 * pitch)))
    merged: list[tuple[int, int]] = []
    for r in sorted(out, key=sum):
        if merged and sum(r) / 2 - sum(merged[-1]) / 2 < CLOSE * pitch:
            merged[-1] = min(merged[-1][0], r[0]), max(merged[-1][1], r[1])
        else:
            merged.append(r)
    return merged


def _are_aligned(pieces: np.ndarray, columns: list[tuple[int, int]], rows: list[tuple[int, int]], size: float) -> bool:
    """Whether most columns after the first, two at least, have several entries that stand under each other."""
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    aligned = 0
    for a, b in columns[1:]:
        ends = []
        for top, bottom in rows:
            own = pieces[(x >= a) & (x < b) & (y >= top) & (y < bottom)]
            if len(own):
                ends.append((own[:, 0].min(), (own[:, 0] + own[:, 2]).max()))
        if len(ends) < ROWS:
            continue
        e = np.array(ends, float)
        e = np.column_stack((e, e.mean(axis=1)))
        aligned += np.median(np.abs(e - np.median(e, axis=0)), axis=0).min() <= EDGE * size
    return aligned >= max(2, ALIGNED * (len(columns) - 1))


def _is_number(text: str) -> bool:
    digits = sum(c.isdigit() for c in text)
    return digits > 0 and digits >= 0.5 * sum(c.isalnum() for c in text)


def _number_rows(lines: list[Line], size: float) -> list[list[list[Line]]]:
    """Runs of rows, each the lines in it, with several numbers each, following each other closely."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda ln: ln.box.y + ln.box.h / 2):
        y = ln.box.y + ln.box.h / 2
        if rows and y - np.mean([o.box.y + o.box.h / 2 for o in rows[-1]]) <= ROW * size:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    runs, last = [], None
    for row in rows:
        words = [w for ln in row for w in ln.words]
        if sum(_is_number(w.text) for w in words) < NUMBERS:
            continue
        y = np.mean([ln.box.y + ln.box.h / 2 for ln in row])
        if last is not None and y - last <= PITCH * size:
            runs[-1].append(row)
        else:
            runs.append([row])
        last = y
    return [run for run in runs if len(run) >= ROWS]


def _columns(bounds: list[tuple[int, int]], box: Box) -> list[tuple[int, int]]:
    """What lies between separators (from, to)."""
    out, x = [], box.x
    for a, b in sorted(bounds):
        if a > x:
            out.append((x, a))
        x = max(x, b)
    if box.right > x:
        out.append((x, box.right))
    return out


def _are_cells(lines: list[Line], grid: Grid) -> bool:
    """Whether a ruled table's cells after its first column hold a few words each, and most columns some: framed notices
    hold running text, or have their ornaments beside it."""
    words = [w for ln in lines for w in ln.words if grid.columns[0][1] < w.box.x + w.box.w / 2 < grid.box.right
             and grid.head < w.box.y + w.box.h / 2 < grid.box.bottom]
    filled = sum(any(a <= w.box.x + w.box.w / 2 < b for w in words) for a, b in grid.columns[1:])
    return (len(words) <= WORDS * len(grid.rows) * (len(grid.columns) - 1)
            and filled >= FILLED * (len(grid.columns) - 1))


def _ruled_grid(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box], size: float) -> Grid | None:
    lines = [_without_stems(g, size) for g in _lines(strokes, size)]
    lines = [g for g in lines if sum(b.h for b in g) >= WHOLE * area.h]
    middles = [np.mean([b.x + b.w / 2 for b in g]) for g in lines]
    if len(lines) < STROKES or min(np.diff(middles)) > COLUMN * ink.shape[1]:
        return None
    strokes = [b for g in lines for b in g]  # the others may be the stems of figures under each other
    pieces = _printed(ink, area, strokes, rules, size)
    lines = [enclosing(g) for g in lines]
    columns = _columns([(b.x, b.right) for b in lines], area)
    x = pieces[:, 0] + pieces[:, 2] / 2
    columns = [c for c in columns if ((x >= c[0]) & (x < c[1])).any()]
    full = sorted(r.y + r.h / 2 for r in rules if r.w > r.h and r.w >= 0.8 * area.w
                  and area.y - size <= r.y <= area.bottom + size)
    tops = [y for y in full if y > area.y + size]
    head = round(tops[0]) if tops and tops[0] < area.y + 0.6 * area.h else area.y
    body = pieces[pieces[:, 1] + pieces[:, 3] / 2 > head]
    rows = _rows(body, columns, size)
    if len(columns) < 3 or len(rows) < 2 or not _are_aligned(body, columns, rows, size):
        return None
    return Grid(area, columns, rows, head, strokes, True)


def _are_figures(run: list[list[Line]], columns: list[tuple[int, int]]) -> bool:
    """Whether what stands after the first column is mostly numbers, and signs that stand for them, a few to a cell."""
    words = [w for row in run for ln in row for w in ln.words if w.box.x + w.box.w / 2 > columns[0][1]]
    figures = sum(_is_number(w.text) or not any(c.isalpha() for c in w.text) for w in words)
    return figures >= FIGURES * max(len(words), 1) and len(words) <= WORDS * len(run) * (len(columns) - 1)


def _with_dashes(columns: list[tuple[int, int]], pieces: np.ndarray, size: float) -> list[tuple[int, int]]:
    """The columns, those whose entries nearly all begin with a dash joined to the one before: "6" and "— 6.5" are a
    range. (A long number may reach over the cut, and its last figure stand before the dash.)"""
    out = columns[:1]
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    for a, b in columns[1:]:
        own = pieces[(x >= a) & (x < b)]
        middles = y[(x >= a) & (x < b)]
        rows: dict[int, np.ndarray] = {}
        for n in np.argsort(own[:, 0]):
            if not any(abs(middles[n] - m) <= 0.6 * size for m in rows):
                rows[int(middles[n])] = own[n]
        dashes = sum(p[3] <= 0.25 * size and p[2] >= LETTER * size for p in rows.values())
        filled = sum(((x >= out[-1][0]) & (x < out[-1][1]) & (abs(y - m) <= 0.6 * size)).any() for m in rows)
        if len(rows) >= ROWS and dashes >= RANGES * len(rows) and filled >= 0.9 * len(rows) and len(out) > 1:
            out[-1] = out[-1][0], b
        else:
            out.append((a, b))
    return out


def _with_one_label(columns: list[tuple[int, int]], run: list[list[Line]]) -> list[tuple[int, int]]:
    """The columns, those of words before the first one of numbers made one."""
    words = [w for row in run for ln in row for w in ln.words if any(c.isalnum() for c in w.text)]
    count = 0
    for a, b in columns:
        own = [_is_number(w.text) for w in words if a <= w.box.x + w.box.w / 2 < b]
        if own and np.mean(own) >= 0.5:
            break
        count += 1
    return columns if not 1 < count < len(columns) else [(columns[0][0], columns[count - 1][1]), *columns[count:]]


def _run_strips(pieces: np.ndarray, run: list[list[Line]], area: Box, size: float) -> list[tuple[int, int]]:
    """The strips between the columns of a run of rows."""
    middles = pieces[:, 1] + pieces[:, 3] / 2
    own = np.zeros(len(pieces), bool)
    for ln in (ln for row in run for ln in row):
        own |= abs(middles - (ln.box.y + ln.box.h / 2)) <= 0.6 * size
    if not own.any():
        return []
    left, right = pieces[own][:, 0].min(), (pieces[own][:, 0] + pieces[own][:, 2]).max()
    return [s for s in _strips(pieces[own], area.x, area.right, STRIP * size) if s[0] > left and s[1] < right]


def _entries_of(pieces: np.ndarray, column: tuple[int, int], size: float) -> list[tuple[float, int, int, int]]:
    """(middle, left, right, height of the tallest piece) of a column's entries, one a row."""
    out: list[list[float]] = []
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    for n in sorted(np.flatnonzero((x >= column[0]) & (x < column[1])), key=lambda n: y[n]):
        p = pieces[n]
        if out and y[n] - out[-1][0] <= 0.6 * size:
            e = out[-1]
            out[-1] = [e[0], min(e[1], p[0]), max(e[2], p[0] + p[2]), max(e[3], p[3])]
        else:
            out.append([y[n], p[0], p[0] + p[2], p[3]])
    return [(e[0], int(e[1]), int(e[2]), int(e[3])) for e in out]


def _without_signs(columns: list[tuple[int, int]], pieces: np.ndarray, size: float) -> list[tuple[int, int]]:
    """The columns, those of signs alone joined to the next one: a sign belongs to the number after it. They are narrow
    and stand in fewer rows than the numbers."""
    out: list[tuple[int, int]] = []
    start = None
    entries = [_entries_of(pieces, c, size) for c in columns]
    for n, (a, b) in enumerate(columns):
        a = a if start is None else start
        start = None
        own = entries[n]
        after = entries[n + 1] if n + 1 < len(columns) else []
        narrow = all(e[2] - e[1] <= SIGN * size for e in own)
        if n and own and narrow and len(own) <= 0.5 * len(after) and all(
                any(abs(e[0] - f[0]) <= 0.6 * size and f[1] - e[2] <= SIGN * size for f in after) for e in own):
            start = a
            continue
        out.append((a, b))
    return out


def _crossing(lines: list[Line], cuts: list[int], size: float) -> int:
    """How often a word reaches over from one column into the next. Numbers may, with the sign before them."""
    slack = 0.2 * size
    words = [w for ln in lines for w in ln.words if any(c.isalnum() for c in w.text) and not _is_number(w.text)]
    return sum(w.box.x + slack < cut < w.box.right - slack for w in words for cut in cuts)


def _by_numbers(columns: list[tuple[int, int]], run: list[list[Line]], size: float) -> list[tuple[int, int]]:
    """The columns, set anew where they part the numbers wrongly. Numbers under each other are a column, and one begins
    where they do; a sign before one, or a long first entry, may close the strip between two columns."""
    stacks: list[list[tuple[int, Box]]] = []
    for n, row in enumerate(run):
        for w in (w for ln in row for w in ln.words if _is_number(w.text)):
            for s in stacks:
                a, b = min(o.x for _, o in s), max(o.right for _, o in s)
                if min(b, w.box.right) - max(a, w.box.x) >= 0.5 * min(b - a, w.box.w):
                    s.append((n, w.box))
                    break
            else:
                stacks.append([(n, w.box)])
    full = [(min(b.x for _, b in s), max(b.right for _, b in s)) for s in stacks
            if len({n for n, _ in s}) >= max(2, STACK * len(run))]
    full.sort()
    if len(full) < 2 or any(b[0] - a[1] < STRIP * size for a, b in zip(full, full[1:])):
        return columns
    words = [(n, w.box.x + w.box.w / 2) for n, row in enumerate(run) for ln in row for w in ln.words
             if any(c.isalnum() for c in w.text)]
    inside = [[f for f in full if a <= (f[0] + f[1]) / 2 < b] for a, b in columns]
    first = bool(inside[0]) and any(columns[0][0] <= x < inside[0][0][0] for _, x in words)
    if not first and all(len(i) <= 1 for i in inside):
        return columns
    cuts = [round(f[0] - 0.15 * size) for f in (full if first else full[1:])]
    edges = [columns[0][0], *cuts, columns[-1][1]]
    for cut in (b for _, b in columns[:-1]):  # one that parts entries of several rows on both its sides stays
        left, right = max(e for e in edges if e <= cut), min(e for e in edges if e >= cut)
        if left < right and all(len({n for n, x in words if a <= x < b}) >= ROWS
                                for a, b in ((left, cut), (cut, right))):
            edges = sorted([*edges, cut])
    crossed = _crossing([ln for row in run for ln in row], edges[1:-1], size)
    return list(zip(edges, edges[1:])) if crossed <= CROSSED * len(run) * (len(edges) - 2) else columns


def _entries(boxes: list[Box], size: float) -> int:
    """How many groups of words stand apart in a row."""
    b = sorted(boxes, key=lambda b: b.x)
    return 1 + sum(q.x - p.right >= APART * size for p, q in zip(b, b[1:]))


def _head(lines: list[Line], columns: list[tuple[int, int]], area: Box, size: float) -> tuple[Box, int]:
    """The area with the head over a table without rules, and where its body begins: rows just above that leave most
    strips between its columns empty; and before them a row that only the first column has."""
    rows: list[list[Line]] = []
    middle = area.y + 0.3 * size + 0.5 * size
    above = [ln for ln in lines if ln.words and ln.box.y + ln.box.h / 2 < area.y + 0.15 * size]
    for ln in sorted(above, key=lambda ln: -ln.box.y - ln.box.h / 2):
        y = ln.box.y + ln.box.h / 2
        if rows and np.mean([o.box.y + o.box.h / 2 for o in rows[-1]]) - y <= ROW * size:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    top = body = area.y
    left, right = area.x, area.right
    highest = min((ln.box.y + ln.box.h / 2 for ln in lines if ln.words), default=0)
    cuts = [b for _, b in columns[:-1]]
    for row in rows[:HEAD_ROWS + 1]:
        y = np.mean([ln.box.y + ln.box.h / 2 for ln in row])
        boxes = [w.box for ln in row for w in ln.words if any(c.isalnum() for c in w.text)]
        if not boxes or middle - y > PITCH * size:
            break
        crossed = sum(any(b.x + 0.2 * size < c < b.right - 0.2 * size for b in boxes) for c in cuts)
        near = sum(any(0 <= b.x - a.right <= 0.45 * size and a.x < c < b.right for a in boxes for b in boxes)
                   for c in cuts)
        label = max(b.right for b in boxes) <= columns[0][1] + 0.3 * size
        if y <= highest + 0.5 * size and _entries(boxes, size) < 3 and any(_is_number(w.text) for ln in row for w in (
                ln.words[0], ln.words[-1])):
            break  # the page's running title and number
        if label and body == top:
            top = body = min(b.y for b in boxes)
        elif (not label and max(crossed, near) <= (1 - HEAD_FREE) * len(cuts)
              and min(b.x for b in boxes) >= area.x - OUTER * size
              and max(b.right for b in boxes) <= area.right + OUTER * size
              and (_entries(boxes, size) > 1 or (top < body and middle - y <= UNDER * size))):
            top = min(b.y for b in boxes)
            left, right = min(left, *(b.x for b in boxes)), max(right, *(b.right for b in boxes))
        else:
            break
        middle = y
    if top < area.y:
        top = max(top - round(0.15 * size), 0)
    return Box(left, top, right - left, area.bottom - top), body


def _of_the_head(rows: list[tuple[int, int]], pieces: np.ndarray, first: tuple[int, int], size: float) -> bool:
    """Whether the first row is the last one of the head above: it has nothing in the first column, as nearly all others
    have ("2.5 cm." is a heading with a number)."""
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    own = y[(x >= first[0]) & (x < first[1]) & (pieces[:, 3] >= LETTER * size)]
    named = [bool(((own >= a) & (own < b)).any()) for a, b in rows]
    return len(rows) > ROWS and not named[0] and sum(named) >= NAMED * (len(rows) - 1)


def _plain_grid(ink: np.ndarray, lines: list[Line], run: list[list[Line]], rules: list[Box],
                size: float) -> Grid | None:
    m = round(0.3 * size)

    def around(rows: list[list[Line]]) -> Box:
        b = enclosing([ln.box for row in rows for ln in row])
        return Box(max(b.x - m, 0), max(b.y - m, 0), b.w + 2 * m, b.h + 2 * m)

    area = around(run)
    pieces = _printed(ink, area, [], rules, size)
    strips = _run_strips(pieces, run, area, size)
    while len(run) > ROWS:  # a line of the text above or below may hold numbers too
        fewer = max((run[1:], run[:-1]), key=lambda r: len(_run_strips(pieces, r, area, size)))
        found = _run_strips(pieces, fewer, area, size)
        if len(found) + 1 < TRIM * (len(strips) + 1):
            break
        run, strips = fewer, found
    area = around(run)
    pieces = pieces[(pieces[:, 1] + pieces[:, 3] / 2 > area.y) & (pieces[:, 1] + pieces[:, 3] / 2 < area.bottom)]
    columns = _columns([((a + b) // 2, (a + b) // 2) for a, b in strips], area)
    columns = _with_one_label(_with_dashes(_without_signs(columns, pieces, size), pieces, size), run)
    columns = _by_numbers(columns, run, size)
    if len(columns) < 3 or not _are_figures(run, columns):
        return None
    rows = _rows(pieces, columns, size)
    if len(rows) < ROWS or not _are_aligned(pieces, columns, rows, size):
        return None
    entries = [len(_entries_of(pieces, c, size)) for c in columns[1:]]
    if sum(entries) < FILLED * len(rows) * (len(columns) - 1) or min(entries) < ROWS:
        return None
    own = [ln for ln in lines if area.y < ln.box.y + ln.box.h / 2 < area.bottom
           and area.x < ln.box.x + ln.box.w / 2 < area.right]
    if _crossing(own, [b for _, b in columns[:-1]], size) > CROSSED * len(rows) * (len(columns) - 1):
        return None
    usual = float(np.median([b - a for a, b in rows]))
    if rows[0][1] - rows[0][0] > TALLER * usual:  # it took in the feet of the head's last row
        rows[0] = round(rows[0][1] - usual), rows[0][1]
        area = Box(area.x, rows[0][0], area.w, area.bottom - rows[0][0])
    box, body = _head(lines, columns, area, size)
    if body < area.y:  # a first row that only the first column has
        rows = [(body, min(body + rows[0][1] - rows[0][0], rows[0][0])), *rows]
    elif box.y < body - 0.5 * size and _of_the_head(rows, pieces, columns[0], size):
        body = (rows[0][1] + rows[1][0]) // 2
        rows = rows[1:]
    rows = [r for r in rows if r[1] - r[0] >= 0.5 * np.median([b - a for a, b in rows])]
    columns[0], columns[-1] = (box.x, columns[0][1]), (columns[-1][0], box.right)
    return Grid(box, columns, rows, body if box.y < body - 0.5 * size else box.y)


def find_tables(ink: np.ndarray, lines: list[Line], rules: list[Box], pictures: list[Box], size: float) -> list[Grid]:
    """The page's tables, from its ink (bool), its lines as read, and the boxes of its rules and pictures."""
    def inside(b: Box, others: list[Box]) -> bool:
        return any(o.x <= b.x + b.w / 2 < o.right and o.y <= b.y + b.h / 2 < o.bottom for o in others)

    edge = 0.02 * ink.shape[1]
    strokes = [s for s in upright_strokes(ink, size)
               if not inside(s, pictures) and s.x > edge and s.right < ink.shape[1] - edge]
    out = []
    for area, group in _ruled_areas(strokes, rules, ink.shape[1], size):
        grid = _ruled_grid(ink, area, group, rules, size)
        if grid is not None and _are_cells(lines, grid):
            out.append(grid)
    taken = [g.box for g in out]
    for run in _number_rows([ln for ln in lines if ln.words and not inside(ln.box, taken + pictures)], size):
        if (grid := _plain_grid(ink, lines, run, rules, size)) is not None:
            out.append(grid)
    return out
