"""Captions printed beside other text, which Tesseract reads straight across.

Text that runs around a picture goes on beside its caption, and two pictures side by side have theirs next to each
other. A line read across both mixes them, and types of two sizes in one line are misread as well. A white strip runs
down between them, with a picture over the caption. Each side is then read by itself (tesseract_reader.py)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from cassiodorus.shared.model import Box, Line, RegionType, Word, enclosing

STRIP = 0.4  # line heights the white strip is wide at least, beside text that runs around a picture...
STRIP_BETWEEN = 0.8  # ...and between two captions, where nothing but the pictures speaks for it
LINES, LINES_BETWEEN = 2, 3  # lines read across the strip at least, in each case...
LETTERS = 2  # ...with this many letters on each side, in words read with confidence: a picture's strokes and
WELL_READ = 0.6  # shading are read as dashes and letters too, and a line across two texts is often misread
OVER = 4.0  # line heights over the caption that are looked at for its picture...
PICTURE_INK = 0.005  # ...which has at least this share of ink there...
PICTURE_WORDS = 0.3  # ...of which at most this share was read as words (its lettering, or strokes taken for some)
WIDTH = 5.0  # line heights a caption is wide at least: beside a picture a column of numbers is narrower
ALONG = 2  # lines beside the picture at least that begin or end at the strip...
AT_STRIP = 1.0  # ...within this many line heights...
SAME_EDGE = 0.3  # ...and this near to where they do, those beside the caption begin or end too...
KEPT = 0.6  # ...or this share of them: a paragraph's first and last lines do not
STEP = 0.25  # line heights by which the strip is followed down the page...
NARROWS = 0.6  # ...until it is suddenly no wider than this share of what it was: a space in the text below it...
BLANK = 0.9  # ...or until nothing is printed on either side for this many line heights
ROW = 0.3, 1.4  # line heights of a row of print: over the caption's first one there is paper, or its picture

Block = tuple[Box, RegionType, list[Line]]


@dataclass(frozen=True)
class Beside:
    """Two texts side by side, and which of them are captions."""

    left: Box
    right: Box
    captions: tuple[bool, bool]


def _middle(box: Box) -> float:
    return box.y + box.h / 2


def _well_read(line: Line) -> list[Word]:
    return [w for w in line.words if w.confidence >= WELL_READ]


def _widest_blank(taken: np.ndarray) -> tuple[int, int]:
    """Start and end of the longest run of columns without ink."""
    edges = np.flatnonzero(np.diff(np.concatenate(([1], taken.astype(np.int8), [1]))))
    if not len(edges):
        return 0, 0
    starts, ends = edges[::2], edges[1::2]
    n = int(np.argmax(ends - starts))
    return int(starts[n]), int(ends[n])


def _strip(ink: np.ndarray, x0: int, x1: int, line: Box, size: float) -> tuple[int, int, int]:
    """The white strip that runs down from this line between columns x0 and x1: its sides, and the row it ends at."""
    taken = np.zeros(x1 - x0, bool)
    a, b, y, step = 0, x1 - x0, line.y, max(int(STEP * size), 1)
    printed = line.bottom  # the last row with print beside the strip
    while y < ink.shape[0]:
        more = taken | ink[y:y + step, x0:x1].any(axis=0)
        start, end = _widest_blank(more)
        if end - start < STRIP * size or y >= line.y + size and end - start < NARROWS * (b - a):
            break
        rows = np.flatnonzero(ink[y:y + step, line.x:line.right].any(axis=1))
        if len(rows) and y + rows[0] - printed >= BLANK * size:
            y = printed
            break
        printed = y + int(rows[-1]) + 1 if len(rows) else printed
        taken, a, b, y = more, start, end, y + step
    return x0 + a, x0 + b, min(y, ink.shape[0])


def _first_row(ink: np.ndarray, x0: int, x1: int, line: Box, size: float) -> int:
    """The top of the text that this line belongs to, between columns x0 and x1: up from the line, over rows of print
    and the paper between them, to a wider gap or to print that is taller than a line, a picture."""
    rows = np.count_nonzero(ink[:line.bottom, x0:x1], axis=1) > 1
    y = int(_middle(line))
    while y > 0 and rows[y - 1]:
        y -= 1
    while True:
        end = y
        while end > 0 and not rows[end - 1]:
            end -= 1
        start = end
        while start > 0 and rows[start - 1]:
            start -= 1
        if end == 0 or y - end >= BLANK * size or not ROW[0] * size <= end - start <= ROW[1] * size:
            return y
        y = start


def _reads_across(line: Line, x: float, sure: bool = True) -> bool:
    """Whether the line has words with letters on both sides of column x: words read with confidence, if sure."""
    counts = [0, 0]
    for w in _well_read(line) if sure else line.words:
        counts[w.box.x + w.box.w / 2 >= x] += sum(c.isalpha() for c in w.text)
    return min(counts) >= LETTERS


def _edge(line: Line, x: float, left: bool) -> int | None:
    """Where the line's text left of column x ends, or right of it begins: by its words read with confidence, since a
    picture's shading beside it is read as stray letters."""
    boxes = [w.box for w in _well_read(line) if (w.box.x + w.box.w / 2 < x) == left]
    if not boxes:
        return None
    return max(b.right for b in boxes) if left else min(b.x for b in boxes)


def _under_picture(ink: np.ndarray, lines: list[Line], x0: int, x1: int, top: int, size: float) -> bool:
    """Whether a picture stands over row top between these columns: ink there that is not text."""
    y0 = max(int(top - OVER * size), 0)
    if x1 - x0 < WIDTH * size or top - y0 < OVER * size / 2:
        return False
    area = ink[y0:top, x0:x1]
    total = np.count_nonzero(area)
    if total < PICTURE_INK * area.size:
        return False
    unread = area.copy()
    # a word as tall as the whole area is the picture itself, read as a letter
    boxes = [w.box for line in lines for w in _well_read(line) if w.box.h < OVER * size]
    for box in (b for b in boxes if b.bottom > y0 and b.y < top):
        unread[max(box.y - y0, 0):max(box.bottom - y0, 0), max(box.x - x0, 0):max(box.right - x0, 0)] = 0
    return bool(total - np.count_nonzero(unread) <= PICTURE_WORDS * total)


def _runs_along(lines: list[Line], across: list[Line], a: int, b: int, top: int, size: float, left: bool) -> bool:
    """Whether the text on this side of the strip, right of it or left, keeps beside the caption the edge that it has
    beside the picture. Text that goes on under a picture in full width has a space there only by chance."""
    middle = (a + b) / 2
    near = [ln for ln in lines if top - OVER * size <= _middle(ln.box) < top and not _reads_across(ln, middle)]
    edges = [x for ln in near if (x := _edge(ln, middle, left)) is not None]
    edges = [x for x in edges if (a - x if left else x - b) <= AT_STRIP * size]
    if len(edges) < ALONG:
        return False
    beside = [_edge(ln, middle, left) for ln in across]
    same = [x is not None and abs(x - float(np.median(edges))) <= SAME_EDGE * size for x in beside]
    return sum(same) >= KEPT * len(beside)


def _at(ink: np.ndarray, lines: list[Line], first: int, x0: int, x1: int, size: float) -> Beside | None:
    """The two texts beside the strip that begins between two words of a line, if one of them is a caption."""
    a, b, end = _strip(ink, x0, x1, lines[first].box, size)
    if b - a < STRIP * size:
        return None
    middle = (a + b) / 2
    # two texts read as one line are often misread: only the first line has to be read well
    across = [ln for ln in lines[first:] if _middle(ln.box) < end and _reads_across(ln, middle, ln is lines[first])]
    if len(across) < LINES or across[0] is not lines[first]:
        return None
    left, right = min(ln.box.x for ln in across), max(ln.box.right for ln in across)
    tops = [_first_row(ink, x, y, across[0].box, size) for x, y in ((left, a), (b, right))]
    over = tuple(_under_picture(ink, lines, x, y, top, size) for x, y, top in ((left, a, tops[0]), (b, right, tops[1])))
    if all(over):
        found = b - a >= STRIP_BETWEEN * size and len(across) >= LINES_BETWEEN
    else:
        found = any(over) and _runs_along(lines, across, a, b, tops[over.index(True)], size, left=over[1])
    if not found:
        return None
    top = min(t for t, caption in zip(tops, over) if caption)
    held = [ln.box for ln in lines if top <= _middle(ln.box) < end and ln.box.right > left and ln.box.x < right]
    if not all(over):  # the text beside the caption begins with a line of its own, a little higher or lower
        top = min([top, *(box.y for box in held)])
    bottom, cut = min(max(box.bottom for box in held), end), int(middle)
    return Beside(Box(left, top, cut - left, bottom - top), Box(cut, top, right - cut, bottom - top), over)


def captions_beside(ink: np.ndarray, blocks: list[Block], size: float | None) -> list[Beside]:
    """Where a caption and what is printed beside it were read as one text (ink: 1 for ink), from the top down."""
    lines = sorted((ln for _, _, found in blocks for ln in found if ln.words), key=lambda ln: _middle(ln.box))
    out: list[Beside] = []
    for i, line in enumerate(lines if size else []):
        if out and _middle(line.box) < out[-1].left.bottom:
            continue
        boxes = sorted((w.box for w in line.words), key=lambda b: b.x)
        gaps = [(q.x - p.right, p.right, q.x) for p, q in zip(boxes, boxes[1:]) if q.x - p.right >= STRIP * size]
        found = next((f for _, x0, x1 in sorted(gaps, reverse=True) if (f := _at(ink, lines, i, x0, x1, size))), None)
        if found:
            out.append(found)
    return out


def with_captions(blocks: list[Block], beside: list[tuple[Beside, list[Line], list[Line]]]) -> list[Block]:
    """The blocks with each side of the strips as it was read alone: a caption makes a block of its own after the text
    beside it, and that text goes back where it was."""
    for found, *sides in beside:
        area = found.left.union(found.right)
        out, at = [], None
        for box, rtype, lines in blocks:
            above = [ln for ln in lines if _middle(ln.box) < area.y]
            below = [ln for ln in lines if _middle(ln.box) >= area.bottom]
            if len(above) + len(below) == len(lines):
                out.append((box, rtype, lines))
                continue
            text = [ln for side, caption in zip(sides, found.captions) if not caption for ln in side]
            if at is None and (above or below or text):
                out.append((box, rtype, [*above, *text, *below]))
            elif above or below:
                out.append((box, rtype, [*above, *below]))
            at = len(out) if at is None else at
        captions = [(enclosing([ln.box for ln in side]), RegionType.CAPTION, side)
                    for side, caption in zip(sides, found.captions) if caption and side]
        at = len(out) if at is None else at
        blocks = [*out[:at], *captions, *out[at:]]
    return [(enclosing([ln.box for ln in lines]) if lines else box, rtype, lines) for box, rtype, lines in blocks]
