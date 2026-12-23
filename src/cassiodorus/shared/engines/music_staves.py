"""Staves of music, found on the page before it is read.

Tesseract reads notes as letters ("I E E"), and their stems and bars hide a printed rule between two columns, so that
every line mixes both. Four or more thin level lines at even distances with notes on them are a staff: they are taken
off the page that is read (tesseract_reader.py), and stage 3 keeps them as an image (first_read/page_decoration.py). The lines of a
table lie farther apart and its print does not touch them; a frame has nothing between its lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cassiodorus.shared.model import Box

PIECE = 1 / 40  # share of the page's width an unbroken piece of a staff's line has at least
BROKEN = 1 / 100  # ...and of a gap in it, at most: less than there is between the staves of two columns
LENGTH = 0.12  # share of the page's width a staff is at least as long as
LINES, MOST_LINES = 4, 6  # lines of a staff, at least and at most
FAINT = 0.35  # share of its length on which a worn line has ink, at least
SPACING = 0.0045, 0.014  # shares of the page's height that they lie apart
EVEN = 0.2  # share by which the distances in a staff differ, at most
THICK = 0.15  # thickness of its lines, at most, as a share of their distance
TOGETHER = 0.8  # share of the longest line's length that each line of a staff has beside it
LEAST_NOTES = 2  # notes on a staff
NOTE_WIDTH = 0.6, 4.0  # distances that a note, or notes that touch, are wide
CROWDED = 0.6  # share of a staff's length that notes take, at most
ASIDE = 0.35  # distances from it at which there is less ink...
CLEARER = 1.4  # ...by this factor
GOES_ON = 0.4  # share of its lines with ink, over one distance, for a staff to go on to that side
OUTSIDE = 1.6  # distances above and below the staff that a note may stand
NOTE = 1.5, 0.55  # ...it is at most so many distances wide and high, and fills that share of its box
STANDS = 0.2  # ...and ink that goes on so far up or down from a line stands on it
NECK = 0.25  # distances that a clef's stem, or two, are wide, which touch a drop cap below...
CAP = 0.5  # ...that has at least so many square distances of ink
ENDS = 0.6  # distances that a clef or the last sign goes beyond the lines


@dataclass(frozen=True, eq=False)
class Staff:
    """A staff with its notes: where it stands, its ink there (uint8, 1 for ink), and how many lines it has."""

    box: Box
    ink: np.ndarray
    lines: int


@dataclass(frozen=True)
class _Level:
    """A thin level line: its columns, and its middle and thickness at each of them."""

    x0: int
    x1: int
    middle: np.ndarray
    thickness: float

    def at(self, x: float) -> float:
        return float(self.middle[min(max(int(x) - self.x0, 0), len(self.middle) - 1)])


def _level_lines(ink: np.ndarray) -> list[_Level]:
    """The page's thin level lines of a staff's length, from top to bottom."""
    height, width = ink.shape
    piece = max(int(PIECE * width), 9)
    near = cv2.dilate(ink, np.ones((3, 1), np.uint8))  # a line may lean or bend a little
    runs = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((1, piece), np.uint8))
    runs = cv2.morphologyEx(runs, cv2.MORPH_CLOSE, np.ones((1, max(int(BROKEN * width), 3)), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    out = []
    for i, (x, y, w, h, _) in enumerate(stats[1:count].tolist(), 1):
        if w < LENGTH * width or h > SPACING[1] * height + 0.02 * w:
            continue
        own = labels[y:y + h, x:x + w] == i
        first, last = own.argmax(axis=0), h - 1 - own[::-1].argmax(axis=0)
        thickness = max(float(np.median(last - first + 1)) - 2, 1.0)
        thin = last - first + 1 <= thickness + 4  # elsewhere a note lies on it
        if thickness > THICK * SPACING[1] * height or thin.mean() < 0.3:
            continue
        columns = np.arange(w)
        middle = np.interp(columns, columns[thin], (first + last)[thin] / 2) + y
        out.append(_Level(x, x + w, middle, thickness))
    return sorted(out, key=lambda ln: ln.at((ln.x0 + ln.x1) / 2))


def _together(a: _Level, b: _Level) -> bool:
    """Whether two lines run beside each other over most of their length."""
    return min(a.x1, b.x1) - max(a.x0, b.x0) >= TOGETHER * max(a.x1 - a.x0, b.x1 - b.x0)


def _faint_line(ink: np.ndarray, beside: _Level, off: float, near: float) -> _Level | None:
    """A worn line of a staff that runs along another so far from it, give or take: where the most ink is, if that is a
    line's and not a row of text."""
    columns = np.arange(beside.x0, beside.x1)

    def share(shift: float) -> float:
        rows = np.rint(beside.middle + off + shift).astype(int)
        if rows.min() < 1 or rows.max() >= len(ink) - 1:
            return 0.0
        return float((ink[rows, columns] | ink[rows - 1, columns] | ink[rows + 1, columns]).mean())

    most, shift = max((share(shift), shift) for shift in np.arange(-near, near + 0.5, 1.0))
    aside = abs(off) * ASIDE
    if most < FAINT or most < CLEARER * max(share(shift - aside), share(shift + aside)):
        return None
    return _Level(beside.x0, beside.x1, beside.middle + off + shift, beside.thickness)


def _staff_of(line: _Level, distance: float, lines: list[_Level], ink: np.ndarray) -> list[_Level]:
    """The staff a line belongs to, from top to bottom: with those that go on at this distance above and below it, worn
    ones too."""
    x = (line.x0 + line.x1) / 2
    staff = [line]
    for step in (1, -1):
        while len(staff) < MOST_LINES:
            last = staff[-1] if step == 1 else staff[0]
            due = last.at(x) + step * distance
            there = [ln for ln in lines if _together(last, ln) and abs(ln.at(x) - due) <= EVEN * distance]
            more = there[0] if there else _faint_line(ink, last, step * distance, EVEN * distance)
            if more is None:
                break
            staff = [*staff, more] if step == 1 else [more, *staff]
    return staff


def _lengthened(staff: list[_Level], ink: np.ndarray, distance: float) -> list[_Level]:
    """The staff as far to both sides as its lines go on, worn as they may be; the next column's staff begins beyond a
    gap."""
    x0, x1, width = max(ln.x0 for ln in staff), min(ln.x1 for ln in staff), ink.shape[1]
    columns, whole = np.arange(x0, x1), np.arange(width)
    rows = []
    for line in staff:
        own = line.middle[columns - line.x0]
        slope = float(np.polyfit(columns, own, 1)[0]) if len(columns) > 1 else 0.0
        rows.append(np.concatenate([own[0] + slope * (whole[:x0] - x0), own, own[-1] + slope * (whole[x1:] - x1 + 1)]))
    seen = np.zeros(width)
    for middle in rows:
        at = np.clip(np.rint(middle).astype(int), 2, len(ink) - 3)
        seen += np.max([ink[at + k, whole] for k in range(-2, 3)], axis=0)
    window = max(int(distance), 5)
    share = np.convolve(seen / len(staff), np.ones(window) / window, "full")  # at i: of the window that ends there
    while x0 > 0 and share[x0 - 1] >= GOES_ON:
        x0 -= 1
    while x1 < width and share[min(x1 + window - 1, len(share) - 1)] >= GOES_ON:
        x1 += 1
    inked = np.flatnonzero(seen[x0:x1] >= 2)
    if len(inked):
        x0, x1 = x0 + int(inked[0]), x0 + int(inked[-1]) + 1
    return [_Level(x0, x1, middle[x0:x1], ln.thickness) for middle, ln in zip(rows, staff)]


def _has_notes(ink: np.ndarray, staff: list[_Level], distance: float) -> bool:
    """Whether notes stand on a staff: here and there, over a note's width, ink fills a third of the space between two
    lines, beside one of them."""
    x0, x1 = max(ln.x0 for ln in staff), min(ln.x1 for ln in staff)
    columns = np.arange(x0, x1)
    full = np.zeros(len(columns), bool)
    for above, below in zip(staff, staff[1:]):
        a = above.middle[columns - above.x0]
        for half in ((0.15, 0.24, 0.33), (0.67, 0.76, 0.85)):
            rows = np.rint(a[None] + np.array(half)[:, None] * (below.middle[columns - below.x0] - a)[None])
            full |= ink[np.clip(rows, 0, len(ink) - 1).astype(int), columns].all(axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], full, [False]]).astype(np.int8)))
    widths = (edges[1::2] - edges[::2]) / distance
    notes = np.count_nonzero((widths >= NOTE_WIDTH[0]) & (widths <= NOTE_WIDTH[1]))
    return notes >= LEAST_NOTES and full.mean() <= CROWDED


def _above_neck(piece: np.ndarray, lowest: int, distance: float) -> int | None:
    """The row at which a piece of ink that hangs from a staff goes over into a drop cap below, by a thin stem; None
    when it does not. lowest: the last row that may be the staff's."""
    across = piece.sum(axis=1)
    below = np.cumsum(across[::-1])[::-1]
    necks = np.flatnonzero((across <= NECK * distance) & (below >= CAP * distance ** 2))
    necks = necks[(necks > 0) & (necks <= lowest)]
    return int(necks[-1]) + 1 if len(necks) else None


def _own_ink(ink: np.ndarray, staff: list[_Level], distance: float) -> np.ndarray:
    """The ink of a staff (page-sized, uint8, 1 for ink): its lines, what stands on them, and notes just outside."""
    out = np.zeros_like(ink)
    x0 = max(int(min(ln.x0 for ln in staff) - ENDS * distance), 0)
    x1 = min(int(max(ln.x1 for ln in staff) + ENDS * distance), ink.shape[1])
    top = min(float(ln.middle.min()) for ln in staff)
    bottom = max(float(ln.middle.max()) for ln in staff)
    reach = OUTSIDE * distance
    y0, y1 = max(int(top - 2 * reach), 0), min(int(bottom + 2 * reach) + 1, ink.shape[0])
    area = ink[y0:y1, x0:x1]
    lines = np.zeros_like(area)
    for line in staff:
        columns = np.arange(max(line.x0, x0), min(line.x1, x1))
        middle, half = line.middle[columns - line.x0] - y0, line.thickness / 2 + 1
        for row in range(int(middle.min() - half), int(middle.max() + half) + 2):
            if 0 <= row < len(lines):
                lines[row, columns - x0] |= np.abs(row - middle) <= half
    tall = max(round(max(ln.thickness for ln in staff) + STANDS * distance), 2) + 1
    lines &= 1 - cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((tall, 1), np.uint8))  # not what stands on them
    rest = area & (1 - lines)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(rest, connectivity=8)
    x, y, w, h, n = stats.T
    y = y + y0
    middles = (staff[0].at((x0 + x1) / 2), staff[-1].at((x0 + x1) / 2))
    centre = centres[:, 1] + y0
    inside = (centre >= middles[0] - distance / 2) & (centre <= middles[1] + distance / 2)
    held = (y >= top - reach) & (y + h <= bottom + reach)
    solid = (w <= NOTE[0] * distance) & (h <= NOTE[0] * distance) & (n >= NOTE[1] * w * h) & (h >= distance / 2)
    beside = (centre >= top - reach) & (centre <= bottom + reach) & solid
    own = held & (inside | beside)
    own[0] = False
    kept = own[labels].astype(np.uint8)
    for i in np.flatnonzero((y >= top - reach) & (y < bottom) & (y + h > bottom + reach) & (w >= distance / 2)):
        if i == 0:
            continue
        piece = (labels[y[i] - y0:y[i] - y0 + h[i], x[i]:x[i] + w[i]] == i).astype(np.uint8)
        cut = _above_neck(piece, int(bottom + distance / 2 - y[i]), distance)
        if cut is not None:
            kept[y[i] - y0:y[i] - y0 + cut, x[i]:x[i] + w[i]] |= piece[:cut]
    out[y0:y1, x0:x1] = area & (lines | kept)
    return out


def _held_by(staff: list[_Level], lines: list[_Level], distance: float) -> set[int]:
    """The level lines within a staff, by id(): its own, in pieces, and what lies between them."""
    top, bottom = staff[0], staff[-1]
    out = set(map(id, staff))
    for line in lines:
        x = (line.x0 + line.x1) / 2
        if top.x0 <= x < top.x1 and top.at(x) - distance / 2 <= line.at(x) <= bottom.at(x) + distance / 2:
            out.add(id(line))
    return out


def find_staves(ink: np.ndarray) -> list[Staff]:
    """The staves of a page (ink: uint8, 1 for ink), from top to bottom."""
    lines, found = _level_lines(ink), []
    near, far = SPACING[0] * len(ink), SPACING[1] * len(ink)
    used: set[int] = set()

    def grow(line: _Level, distance: float) -> bool:
        if line.thickness > max(THICK * distance, 2):
            return False
        staff = _staff_of(line, distance, [ln for ln in lines if id(ln) not in used], ink)
        if len(staff) < LINES or not _has_notes(ink, staff, distance):
            return False
        staff = _lengthened(staff, ink, distance)
        used.update(_held_by(staff, lines, distance))
        found.append((staff, distance))
        return True

    for n, first in enumerate(lines):
        for second in lines[n + 1:]:
            if id(first) in used:
                break
            x = (max(first.x0, second.x0) + min(first.x1, second.x1)) / 2
            distance = second.at(x) - first.at(x)
            if distance > far + 0.02 * ink.shape[1]:
                break
            if id(second) not in used and near <= distance <= far and _together(first, second):
                grow(first, distance)
    if found:  # a staff of which one line alone is whole
        usual = float(np.median([distance for _, distance in found]))
        for line in lines:
            if id(line) not in used:
                grow(line, usual)
    out = []
    for staff, distance in found:
        own = _own_ink(ink, staff, distance)
        x, y, w, h = cv2.boundingRect(own)
        out.append(Staff(Box(x, y, w, h), own[y:y + h, x:x + w].copy(), len(staff)))
    return sorted(out, key=lambda staff: staff.box.y)


def without_staves(image: np.ndarray, staves: list[Staff], paper: float, margin: int = 0) -> np.ndarray:
    """A page image with paper where its staves are, and so far around their ink."""
    if not staves:
        return image
    mask = np.zeros(image.shape, np.uint8)
    for staff in staves:
        mask[staff.box.y:staff.box.bottom, staff.box.x:staff.box.right] |= staff.ink
    if margin:
        mask = cv2.dilate(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return np.where(mask > 0, np.asarray(paper, image.dtype), image)
