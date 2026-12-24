"""Staves of music, found on the page before it is read.

Tesseract reads notes as letters ("I E E"), and their stems and bars hide a printed rule between two columns, so that
every line mixes both. Four or more thin level lines at even distances with notes on them are a staff: they are taken
off the page that is read (tesseract_reader.py), and stage 4 keeps them as an image
(special_blocks/page_decoration.py). The lines of a table lie farther apart and its print does not touch them; a frame
has nothing between its lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cassiodorus.shared.model import Box

MIN_LINE_PIECE_SHARE = 1 / 40  # share of the page's width an unbroken piece of a staff's line has at least
MAX_LINE_GAP_SHARE = 1 / 100  # ...and of a gap in it, at most: less than there is between the staves of two columns
MIN_STAFF_LENGTH_SHARE = 0.12  # share of the page's width a staff is at least as long as
MIN_STAFF_LINES, MAX_STAFF_LINES = 4, 6  # lines of a staff, at least and at most
MIN_FAINT_LINE_INK_SHARE = 0.35  # share of its length on which a worn line has ink, at least
MIN_MAX_LINE_SPACING_SHARE = 0.0045, 0.014  # shares of the page's height that they lie apart
MAX_SPACING_DEVIATION_SHARE = 0.2  # share by which the distances in a staff differ, at most
MAX_LINE_THICKNESS_RATIO = 0.15  # thickness of its lines, at most, as a share of their distance
MIN_COMMON_LENGTH_SHARE = 0.8  # share of the longest line's length that each line of a staff has beside it
MIN_NOTES = 2  # notes on a staff
MIN_MAX_NOTE_WIDTH_SPACINGS = 0.6, 4.0  # distances that a note, or notes that touch, are wide
MAX_NOTES_LENGTH_SHARE = 0.6  # share of a staff's length that notes take, at most
CONTRAST_OFFSET_SPACINGS = 0.35  # distances from it at which there is less ink...
MIN_INK_CONTRAST_RATIO = 1.4  # ...by this factor
MIN_CONTINUED_LINES_SHARE = 0.4  # share of its lines with ink, over one distance, for a staff to go on to that side
MAX_NOTE_OFFSET_SPACINGS = 1.6  # distances above and below the staff that a note may stand
# ...it is at most so many distances wide and high, and fills that share of its box
NOTE_SIZE_AND_FILL_LIMITS = 1.5, 0.55
MIN_STANDING_INK_SPACINGS = 0.2  # ...and ink that goes on so far up or down from a line stands on it
MAX_NECK_WIDTH_SPACINGS = 0.25  # distances that a clef's stem, or two, are wide, which touch a drop cap below...
MIN_DROP_CAP_INK_SQUARE_SPACINGS = 0.5  # ...that has at least so many square distances of ink
MAX_CLEF_OVERHANG_SPACINGS = 0.6  # distances that a clef or the last sign goes beyond the lines


@dataclass(frozen=True, eq=False)
class Staff:
    """A staff with its notes: where it stands, its ink there (uint8, 1 for ink), and how many lines it has."""

    box: Box
    ink: np.ndarray
    lines: int


def remove_staves(image: np.ndarray, staves: list[Staff], paper: float, margin: int = 0) -> np.ndarray:
    """A page image with paper where its staves are, and so far around their ink."""
    if not staves:
        return image
    mask = np.zeros(image.shape, np.uint8)
    for staff in staves:
        mask[staff.box.y:staff.box.bottom, staff.box.x:staff.box.right] |= staff.ink
    if margin:
        mask = cv2.dilate(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return np.where(mask > 0, np.asarray(paper, image.dtype), image)


def find_staves(ink: np.ndarray) -> list[Staff]:
    """The staves of a page (ink: uint8, 1 for ink), from top to bottom."""
    lines, found_staves = _find_level_lines(ink), []
    min_distance, max_distance = MIN_MAX_LINE_SPACING_SHARE[0] * len(ink), MIN_MAX_LINE_SPACING_SHARE[1] * len(ink)
    used_ids: set[int] = set()

    def add_staff(line: _LevelLine, distance: float) -> bool:
        if line.thickness > max(MAX_LINE_THICKNESS_RATIO * distance, 2):
            return False
        staff = _collect_staff(line, distance, [ln for ln in lines if id(ln) not in used_ids], ink)
        if len(staff) < MIN_STAFF_LINES or not _has_notes(ink, staff, distance):
            return False
        staff = _lengthen_staff(staff, ink, distance)
        used_ids.update(_find_held_line_ids(staff, lines, distance))
        found_staves.append((staff, distance))
        return True

    for line_idx, first in enumerate(lines):
        for second in lines[line_idx + 1:]:
            if id(first) in used_ids:
                break
            x = (max(first.x0, second.x0) + min(first.x1, second.x1)) / 2
            distance = second.at(x) - first.at(x)
            if distance > max_distance + 0.02 * ink.shape[1]:
                break
            if id(second) not in used_ids and min_distance <= distance <= max_distance and _is_alongside(first, second):
                add_staff(first, distance)
    if found_staves:  # a staff of which one line alone is whole
        usual_distance = float(np.median([distance for _, distance in found_staves]))
        for line in lines:
            if id(line) not in used_ids:
                add_staff(line, usual_distance)
    staves = []
    for staff, distance in found_staves:
        staff_ink = _extract_staff_ink(ink, staff, distance)
        x, y, w, h = cv2.boundingRect(staff_ink)
        staves.append(Staff(Box(x, y, w, h), staff_ink[y:y + h, x:x + w].copy(), len(staff)))
    return sorted(staves, key=lambda staff: staff.box.y)


@dataclass(frozen=True)
class _LevelLine:
    """A thin level line: its columns, and its middle and thickness at each of them."""

    x0: int
    x1: int
    middle: np.ndarray
    thickness: float

    def at(self, x: float) -> float:
        return float(self.middle[min(max(int(x) - self.x0, 0), len(self.middle) - 1)])


def _find_level_lines(ink: np.ndarray) -> list[_LevelLine]:
    """The page's thin level lines of a staff's length, from top to bottom."""
    height, width = ink.shape
    piece = max(int(MIN_LINE_PIECE_SHARE * width), 9)
    thickened = cv2.dilate(ink, np.ones((3, 1), np.uint8))  # a line may lean or bend a little
    runs = cv2.morphologyEx(thickened, cv2.MORPH_OPEN, np.ones((1, piece), np.uint8))
    runs = cv2.morphologyEx(runs, cv2.MORPH_CLOSE, np.ones((1, max(int(MAX_LINE_GAP_SHARE * width), 3)), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    lines = []
    for label, (x, y, w, h, _) in enumerate(stats[1:count].tolist(), 1):
        if w < MIN_STAFF_LENGTH_SHARE * width or h > MIN_MAX_LINE_SPACING_SHARE[1] * height + 0.02 * w:
            continue
        line_ink = labels[y:y + h, x:x + w] == label
        first, last = line_ink.argmax(axis=0), h - 1 - line_ink[::-1].argmax(axis=0)
        thickness = max(float(np.median(last - first + 1)) - 2, 1.0)
        is_thin = last - first + 1 <= thickness + 4  # elsewhere a note lies on it
        if thickness > MAX_LINE_THICKNESS_RATIO * MIN_MAX_LINE_SPACING_SHARE[1] * height or is_thin.mean() < 0.3:
            continue
        columns = np.arange(w)
        middle = np.interp(columns, columns[is_thin], (first + last)[is_thin] / 2) + y
        lines.append(_LevelLine(x, x + w, middle, thickness))
    return sorted(lines, key=lambda ln: ln.at((ln.x0 + ln.x1) / 2))


def _collect_staff(line: _LevelLine, distance: float, lines: list[_LevelLine], ink: np.ndarray) -> list[_LevelLine]:
    """The staff a line belongs to, from top to bottom: with those that go on at this distance above and below it, worn
    ones too."""
    x = (line.x0 + line.x1) / 2
    staff = [line]
    for step in (1, -1):
        while len(staff) < MAX_STAFF_LINES:
            last_line = staff[-1] if step == 1 else staff[0]
            expected_row = last_line.at(x) + step * distance
            candidates = [ln for ln in lines if _is_alongside(last_line, ln)
                          and abs(ln.at(x) - expected_row) <= MAX_SPACING_DEVIATION_SHARE * distance]
            next_line = (candidates[0] if candidates else _find_faint_line(ink, last_line, step * distance,
                                                                           MAX_SPACING_DEVIATION_SHARE * distance))
            if next_line is None:
                break
            staff = [*staff, next_line] if step == 1 else [next_line, *staff]
    return staff


def _find_faint_line(ink: np.ndarray, neighbor: _LevelLine, offset: float, tolerance: float) -> _LevelLine | None:
    """A worn line of a staff that runs along another so far from it, give or take: where the most ink is, if that is a
    line's and not a row of text."""
    columns = np.arange(neighbor.x0, neighbor.x1)

    def measure_ink_share(shift: float) -> float:
        rows = np.rint(neighbor.middle + offset + shift).astype(int)
        if rows.min() < 1 or rows.max() >= len(ink) - 1:
            return 0.0
        return float((ink[rows, columns] | ink[rows - 1, columns] | ink[rows + 1, columns]).mean())

    most_ink, shift = max((measure_ink_share(shift), shift) for shift in np.arange(-tolerance, tolerance + 0.5, 1.0))
    aside_offset = abs(offset) * CONTRAST_OFFSET_SPACINGS
    if (most_ink < MIN_FAINT_LINE_INK_SHARE
        or most_ink < MIN_INK_CONTRAST_RATIO * max(measure_ink_share(shift - aside_offset),
                                                   measure_ink_share(shift + aside_offset))):
        return None
    return _LevelLine(neighbor.x0, neighbor.x1, neighbor.middle + offset + shift, neighbor.thickness)


def _has_notes(ink: np.ndarray, staff: list[_LevelLine], distance: float) -> bool:
    """Whether notes stand on a staff: here and there, over a note's width, ink fills a third of the space between two
    lines, beside one of them."""
    x0, x1 = max(ln.x0 for ln in staff), min(ln.x1 for ln in staff)
    columns = np.arange(x0, x1)
    is_filled = np.zeros(len(columns), bool)
    for above, below in zip(staff, staff[1:]):
        above_middle = above.middle[columns - above.x0]
        for fractions in ((0.15, 0.24, 0.33), (0.67, 0.76, 0.85)):
            rows = np.rint(above_middle[None] + np.array(fractions)[:,
                                                                    None] * (below.middle[columns - below.x0]
                                                                             - above_middle)[None])
            is_filled |= ink[np.clip(rows, 0, len(ink) - 1).astype(int), columns].all(axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], is_filled, [False]]).astype(np.int8)))
    note_widths = (edges[1::2] - edges[::2]) / distance
    note_count = np.count_nonzero((note_widths >= MIN_MAX_NOTE_WIDTH_SPACINGS[0])
                                  & (note_widths <= MIN_MAX_NOTE_WIDTH_SPACINGS[1]))
    return note_count >= MIN_NOTES and is_filled.mean() <= MAX_NOTES_LENGTH_SHARE


def _lengthen_staff(staff: list[_LevelLine], ink: np.ndarray, distance: float) -> list[_LevelLine]:
    """The staff as far to both sides as its lines go on, worn as they may be; the next column's staff begins beyond a
    gap."""
    x0, x1, width = max(ln.x0 for ln in staff), min(ln.x1 for ln in staff), ink.shape[1]
    columns, all_columns = np.arange(x0, x1), np.arange(width)
    middles = []
    for line in staff:
        own_middle = line.middle[columns - line.x0]
        slope = float(np.polyfit(columns, own_middle, 1)[0]) if len(columns) > 1 else 0.0
        middles.append(np.concatenate([own_middle[0] + slope * (all_columns[:x0] - x0), own_middle,
                                       own_middle[-1] + slope * (all_columns[x1:] - x1 + 1)]))
    inked_lines = np.zeros(width)
    for middle in middles:
        line_rows = np.clip(np.rint(middle).astype(int), 2, len(ink) - 3)
        inked_lines += np.max([ink[line_rows + k, all_columns] for k in range(-2, 3)], axis=0)
    window = max(int(distance), 5)
    window_shares = np.convolve(inked_lines / len(staff), np.ones(window) / window,
                                "full")  # at i: of the window that ends there
    while x0 > 0 and window_shares[x0 - 1] >= MIN_CONTINUED_LINES_SHARE:
        x0 -= 1
    while x1 < width and window_shares[min(x1 + window - 1, len(window_shares) - 1)] >= MIN_CONTINUED_LINES_SHARE:
        x1 += 1
    inked_columns = np.flatnonzero(inked_lines[x0:x1] >= 2)
    if len(inked_columns):
        x0, x1 = x0 + int(inked_columns[0]), x0 + int(inked_columns[-1]) + 1
    return [_LevelLine(x0, x1, middle[x0:x1], ln.thickness) for middle, ln in zip(middles, staff)]


def _find_held_line_ids(staff: list[_LevelLine], lines: list[_LevelLine], distance: float) -> set[int]:
    """The level lines within a staff, by id(): its own, in pieces, and what lies between them."""
    top, bottom = staff[0], staff[-1]
    held_ids = set(map(id, staff))
    for line in lines:
        x = (line.x0 + line.x1) / 2
        if top.x0 <= x < top.x1 and top.at(x) - distance / 2 <= line.at(x) <= bottom.at(x) + distance / 2:
            held_ids.add(id(line))
    return held_ids


def _extract_staff_ink(ink: np.ndarray, staff: list[_LevelLine], distance: float) -> np.ndarray:
    """The ink of a staff (page-sized, uint8, 1 for ink): its lines, what stands on them, and notes just outside."""
    staff_ink = np.zeros_like(ink)
    x0 = max(int(min(ln.x0 for ln in staff) - MAX_CLEF_OVERHANG_SPACINGS * distance), 0)
    x1 = min(int(max(ln.x1 for ln in staff) + MAX_CLEF_OVERHANG_SPACINGS * distance), ink.shape[1])
    top = min(float(ln.middle.min()) for ln in staff)
    bottom = max(float(ln.middle.max()) for ln in staff)
    reach = MAX_NOTE_OFFSET_SPACINGS * distance
    y0, y1 = max(int(top - 2 * reach), 0), min(int(bottom + 2 * reach) + 1, ink.shape[0])
    area = ink[y0:y1, x0:x1]
    line_ink = np.zeros_like(area)
    for line in staff:
        columns = np.arange(max(line.x0, x0), min(line.x1, x1))
        middle, half_thickness = line.middle[columns - line.x0] - y0, line.thickness / 2 + 1
        for row in range(int(middle.min() - half_thickness), int(middle.max() + half_thickness) + 2):
            if 0 <= row < len(line_ink):
                line_ink[row, columns - x0] |= np.abs(row - middle) <= half_thickness
    min_stem_height = max(round(max(ln.thickness for ln in staff) + MIN_STANDING_INK_SPACINGS * distance), 2) + 1
    line_ink &= 1 - cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((min_stem_height, 1),
                                                                   np.uint8))  # not what stands on them
    other_ink = area & (1 - line_ink)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(other_ink, connectivity=8)
    x, y, w, h, ink_counts = stats.T
    y = y + y0
    outer_middles = (staff[0].at((x0 + x1) / 2), staff[-1].at((x0 + x1) / 2))
    center_y = centroids[:, 1] + y0
    is_inside = (center_y >= outer_middles[0] - distance / 2) & (center_y <= outer_middles[1] + distance / 2)
    is_held = (y >= top - reach) & (y + h <= bottom + reach)
    is_solid = (w <= NOTE_SIZE_AND_FILL_LIMITS[0] * distance) & (h <= NOTE_SIZE_AND_FILL_LIMITS[0]
                                                                 * distance) & (ink_counts
                                                                                >= NOTE_SIZE_AND_FILL_LIMITS[1] * w
                                                                                * h) & (h >= distance / 2)
    is_beside = (center_y >= top - reach) & (center_y <= bottom + reach) & is_solid
    is_own = is_held & (is_inside | is_beside)
    is_own[0] = False
    kept_ink = is_own[labels].astype(np.uint8)
    for label in np.flatnonzero((y >= top - reach) & (y < bottom) & (y + h > bottom + reach) & (w >= distance / 2)):
        if label == 0:
            continue
        piece = (labels[y[label] - y0:y[label] - y0 + h[label], x[label]:x[label] + w[label]] == label).astype(np.uint8)
        neck_row = _find_neck_row(piece, int(bottom + distance / 2 - y[label]), distance)
        if neck_row is not None:
            kept_ink[y[label] - y0:y[label] - y0 + neck_row, x[label]:x[label] + w[label]] |= piece[:neck_row]
    staff_ink[y0:y1, x0:x1] = area & (line_ink | kept_ink)
    return staff_ink


def _find_neck_row(piece: np.ndarray, lowest: int, distance: float) -> int | None:
    """The row at which a piece of ink that hangs from a staff goes over into a drop cap below, by a thin stem; None
    when it does not. lowest: the last row that may be the staff's."""
    row_ink = piece.sum(axis=1)
    ink_below = np.cumsum(row_ink[::-1])[::-1]
    neck_rows = np.flatnonzero((row_ink <= MAX_NECK_WIDTH_SPACINGS * distance)
                               & (ink_below >= MIN_DROP_CAP_INK_SQUARE_SPACINGS * distance ** 2))
    neck_rows = neck_rows[(neck_rows > 0) & (neck_rows <= lowest)]
    return int(neck_rows[-1]) + 1 if len(neck_rows) else None


def _is_alongside(a: _LevelLine, b: _LevelLine) -> bool:
    """Whether two lines run beside each other over most of their length."""
    return min(a.x1, b.x1) - max(a.x0, b.x0) >= MIN_COMMON_LENGTH_SHARE * max(a.x1 - a.x0, b.x1 - b.x0)
