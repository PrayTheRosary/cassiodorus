"""Columns with a printed rule between them, found on the page before it is read.

Tesseract often reads straight across such a rule, so that every line mixes two columns. A long thin
vertical stroke with text on both sides is sure evidence of columns: the page is divided there, and each
part is read by itself (tesseract_reader.py), cut along the rule however it leans. A rule across all columns ends
them: a newspaper's serial story runs on under it. Rules close together, or a short one, belong to a table,
which stays whole: its rows are read across. Columns with only white space between them are left to Tesseract."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from cassiodorus.shared.model import Box

STROKE = 1 / 40  # share of the page's height an unbroken piece of a rule has at least
RULE_HEIGHT = 0.12  # share of the page's height a rule has at least, or its longest piece when it is worn...
COLUMN_HEIGHT = 0.25  # ...and the columns it parts
RULE_WIDTH = 0.012  # share of the page's width a rule is at most as wide as...
LEAN = 0.012  # ...and what its lean adds to that, as a share of its height
BESIDE = 0.12  # share of the page's width looked at on each side of a rule for text
TEXT_INK = 0.03, 0.45  # share of its area text covers (0.37 in one bold newspaper): less is margin, more a shadow
TEXT_LINES = 0.45  # how much the ink of its rows varies from line to gap, as a share of its mean (dev: beside
# rules between columns 0.55 or more, beside the straight edge of a picture 0.28 or less)
COLUMN_WIDTH = 0.2  # share of the page's width a column has at least; narrower ones are a table's
TABLE = 0.7  # share of a rule's height beside which others stand closer than a column is wide, in a table;
# columns that hold tables have some beside their rule too...
TABLE_INSIDE = 0.3  # ...but a rule within a column is a table's own unless it stands alone
LEVEL = 0.7  # rules that share this much of the shorter one's height stand side by side
CLEAR = 3  # pixels left between a rule and the text looked at beside it
SAME_RULE = 0.012  # share of the page's width within which two pieces belong to one rule
GUTTER = 0.005  # share of the page's width, on each side of a rule, in which print that crosses it is looked for
CROSSED = 0.3  # share of a line's rows with ink on both sides of a rule at which the line crosses it
ROWS = 1 / 80  # share of the page's height taken for a line there
ACROSS_RUN = 0.06  # share of the page's width an unbroken piece of a printed line across a rule has at least
ACROSS = 0.9  # share of the columns' width a rule across them has at least
SECTION = 0.05  # share of the page's height columns above or below such a rule have at least
FOOT_LINE = 0.15  # share of a column's width a line over its footnotes has at least
FOOT_TYPE = 0.94  # height of the letters under it, as a share of those above, at most
FOOT_LETTERS = 15  # letters on each side of it to tell by
BLANK = 1 / 400  # share of the page's height of a blank band at which a part may end


@dataclass(frozen=True, eq=False)
class Rule:
    """A printed vertical rule: where it was found, the line it follows, and its breadth."""

    box: Box
    slope: float  # pixels to the right per row down
    start: float  # its middle at row 0 of the page
    half: float  # half its breadth, with a little paper
    beside: float  # share of its height beside which others stand closer than a column is wide
    bend: np.ndarray | None = None  # how far it stands from the straight line at each row of the page

    def middle(self, rows: np.ndarray) -> np.ndarray:
        straight = self.start + self.slope * rows
        return straight if self.bend is None else straight + self.bend[rows]


@dataclass(frozen=True)
class Part:
    """A part of the page to read by itself: a box, without what lies beyond the rules on its sides."""

    box: Box
    after: tuple[Rule, ...] = ()  # rules it stands to the right of
    before: tuple[Rule, ...] = ()  # rules it stands to the left of
    feet: tuple[int, ...] = ()  # rows of the page with a printed line over smaller type: its footnotes may begin there

    def cut(self, image: np.ndarray, paper: float) -> np.ndarray:
        """The part of a page image, with paper beyond its rules."""
        out = image[self.box.y:self.box.bottom, self.box.x:self.box.right].copy()
        y, x = np.arange(self.box.y, self.box.bottom)[:, None], np.arange(self.box.x, self.box.right)[None]
        for rule in self.after:
            out[x < rule.middle(y) + rule.half] = paper
        for rule in self.before:
            out[x > rule.middle(y) - rule.half] = paper
        return out


def _is_text(area: np.ndarray, width: int, line: int) -> bool:
    """Whether an area beside a rule, `width` wide on an ordinary page, holds lines of text; `line`: rows to a line."""
    if area.shape[1] < 0.8 * width or not TEXT_INK[0] < area.mean() < TEXT_INK[1]:
        return False
    rows = area.mean(axis=1)
    usual = np.convolve(rows, np.ones(2 * line + 1) / (2 * line + 1), "same")
    return float(np.abs(rows - usual).mean()) >= TEXT_LINES * float(rows.mean())


def _strokes(ink: np.ndarray, piece: int) -> np.ndarray:
    """The upright strokes of a page at least `piece` pixels long, and those in line with each other joined."""
    wide = cv2.dilate(ink, np.ones((1, 3), np.uint8))  # a rule may lean a little
    strokes = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((piece, 1), np.uint8))
    strokes = cv2.dilate(strokes, np.ones((1, 5), np.uint8))
    return cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((2 * piece, 1), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _line_of(stroke: np.ndarray, box: Box, beside: float) -> Rule:
    """The rule a stroke (its pixels, within box) shows."""
    rows = np.flatnonzero(stroke.any(axis=1))
    first, last = stroke[rows].argmax(axis=1), stroke.shape[1] - 1 - stroke[rows, ::-1].argmax(axis=1)
    middle = (first + last) / 2
    slope, start = np.polyfit(rows, middle, 1) if len(rows) > 1 else (0.0, middle[0])
    off = float(np.percentile(np.abs(middle - slope * rows - start), 95))  # it may bend
    return Rule(box, float(slope), float(start + box.x - slope * box.y), float(np.median(last - first + 1)) / 2 + off,
                beside)


def _beside(stroke: Box, others: list[Box], width: int) -> float:
    """Share of an upright stroke's height beside which others, worn ones in pieces, stand closer than a column is
    wide."""
    beside = np.zeros(stroke.h, bool)
    for b in others:
        if SAME_RULE * width < abs(b.x + b.w / 2 - stroke.x - stroke.w / 2) < COLUMN_WIDTH * width:
            beside[max(b.y - stroke.y, 0):max(b.bottom - stroke.y, 0)] = True
    return float(beside.mean())


def find_rules(ink: np.ndarray, strokes: np.ndarray) -> list[Rule]:
    """The rules between columns of text among a page's upright strokes (ink: uint8, 1 for ink)."""
    height, width = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    beside, line, found = int(BESIDE * width), max(int(ROWS * height), 5), []
    upright = {i: Box(x, y, w, h) for i, (x, y, w, h, _) in enumerate(stats[1:count].tolist(), 1)
               if w <= max(RULE_WIDTH * width, 12) + LEAN * h}
    for i, box in upright.items():
        if box.h < RULE_HEIGHT * height or (others := _beside(box, list(upright.values()), width)) >= TABLE:
            continue
        x, y, w, h = box.x, box.y, box.w, box.h
        left = ink[y:y + h, max(x - beside, 0):max(x - CLEAR, 0)]
        right = ink[y:y + h, x + w + CLEAR:x + w + beside]
        if _is_text(left, beside - CLEAR, line) and _is_text(right, beside - CLEAR, line):
            found.append(_line_of(labels[y:y + h, x:x + w] == i, box, others))
    return found


def _level_lines(ink: np.ndarray) -> np.ndarray:
    """The ink of printed lines that run from left to right on both sides of where they are looked at."""
    long = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN,
                            np.ones((1, max(int(ACROSS_RUN * ink.shape[1]), 15)), np.uint8))
    side = max(int(GUTTER * ink.shape[1]), 4) * 2 + 1
    return cv2.erode(long, np.ones((1, side), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _follow(strokes: np.ndarray, rule: Rule) -> Rule:
    """The rule with its bends: old type and old paper are seldom straight, and letters stand close by."""
    height, width = strokes.shape
    rows, away = np.arange(height), np.arange(-int(SAME_RULE * width), int(SAME_RULE * width) + 1)
    columns = np.rint(rule.middle(rows)).astype(int)[:, None] + away[None]
    near = strokes[rows[:, None], np.clip(columns, 0, width - 1)] > 0
    seen = np.flatnonzero(near.any(axis=1))
    if not seen.size:
        return rule
    breadth = near[seen].sum(axis=1)
    off = (near[seen] * away).sum(axis=1) / breadth
    window = max(int(height * STROKE), 15)
    of = seen // window
    centres = np.unique(of)
    bend = np.interp(rows, (centres + 0.5) * window, [float(np.median(off[of == i])) for i in centres])
    rest = float(np.percentile(np.abs(off - bend[seen]), 90))
    return replace(rule, bend=bend, half=float(np.median(breadth)) / 2 + rest)


def _reach(ink: np.ndarray, rule: Rule) -> Rule:
    """The rule as far up and down as no line of print and no printed line crosses it: over its worn parts, and
    where it stops short of the columns' ends."""
    height, width = ink.shape
    side, line = max(int(GUTTER * width), 4), max(int(ROWS * height), 5)
    rows, away = np.arange(height)[:, None], np.ceil(rule.half) + np.arange(1, side + 1)[None]
    middle = rule.middle(rows)
    shares = []
    for columns in (middle - away, middle + away):
        columns = np.clip(np.rint(columns).astype(int), 0, width - 1)
        shares.append(np.convolve(ink[rows, columns].any(axis=1), np.ones(line) / line, "same"))
    x = np.clip(np.rint(middle).astype(int), 0, width - 1)
    crossed = np.flatnonzero((shares[0] > CROSSED) & (shares[1] > CROSSED) | (_level_lines(ink)[rows, x] > 0)[:, 0])
    above, below = crossed[crossed < rule.box.y], crossed[crossed >= rule.box.bottom]
    top = int(above[-1]) + 1 if above.size else 0
    bottom = int(below[0]) if below.size else height
    return replace(rule, box=Box(rule.box.x, top, rule.box.w, bottom - top))


def column_rules(ink: np.ndarray) -> list[Rule]:
    """The rules between columns, each whole: its longest piece, reaching to the columns' ends."""
    out: list[Rule] = []
    near = SAME_RULE * ink.shape[1]
    strokes = _strokes(ink, max(int(ink.shape[0] * STROKE), 15))
    for piece in sorted(find_rules(ink, strokes), key=lambda r: -r.box.h):
        y = piece.box.y + piece.box.h // 2
        if not any(abs(piece.middle(y) - r.middle(y)) <= near and r.box.y < y < r.box.bottom for r in out):
            out.append(_reach(ink, _follow(strokes, piece)))
    return [r for r in out if r.box.h >= COLUMN_HEIGHT * ink.shape[0]]


def _rules_across(ink: np.ndarray, area: Box) -> list[int]:
    """The rows at which a rule runs across all of the area's print, over the gaps where the columns' rules meet it."""
    band = ink[area.y:area.bottom, area.x:area.right].T.copy()  # turned: a rule across is upright
    printed = np.cumsum(band.sum(axis=1, dtype=np.int64))
    if not band.size or not printed[-1]:
        return []
    breadth = np.searchsorted(printed, 0.99 * printed[-1]) - np.searchsorted(printed, 0.01 * printed[-1])
    count, _, stats, _ = cv2.connectedComponentsWithStats(_strokes(band, max(int(area.w * STROKE), 15)), connectivity=8)
    return sorted(area.y + x + w // 2 for x, _, w, h, _ in stats[1:count].tolist()
                  if h >= ACROSS * breadth and w <= max(RULE_WIDTH * ink.shape[1], 12) + LEAN * h)


def _blank_row(ink: np.ndarray, area: Box, y: int) -> int:
    """The row nearest to y where a blank band crosses the area: a part ends between lines. y itself when there is
    none within a line of it: the next one may lie past the columns' first line."""
    height = ink.shape[0]
    band, reach = max(int(height * BLANK), 2), int(height * ROWS)
    if y - area.y <= band or area.bottom - y <= band:
        return area.y if y - area.y <= band else area.bottom
    for at in sorted(range(max(y - reach, area.y + band), min(y + reach, area.bottom - band) + 1),
                     key=lambda row: abs(row - y)):
        if not ink[at - band:at + band, area.x:area.right].any():
            return at
    return y


def _columns(part: Part, rules: list[Rule], top: int, bottom: int) -> list[Part]:
    """The columns that the rules, from left to right, make of the part between two rows."""
    rows = np.arange(top, bottom)
    out = []
    for left, right in zip([None, *rules], [*rules, None]):
        x0 = max(int((left.middle(rows) + left.half).min()), part.box.x) if left else part.box.x
        x1 = min(int(np.ceil((right.middle(rows) - right.half).max())) + 1, part.box.right) if right else part.box.right
        out.append(Part(Box(x0, top, x1 - x0, bottom - top), part.after + ((left,) if left else ()),
                        part.before + ((right,) if right else ())))
    return out


def _divide(ink: np.ndarray, part: Part, rules: list[Rule]) -> list[Part]:
    """The part's own parts in reading order: what stands above its tallest rule, the columns, what stands below."""
    area = part.box
    inside = [r for r in rules if r.box.x > area.x and r.box.right < area.right
              and area.y <= r.box.y and r.box.bottom <= area.bottom]
    if not inside:
        return [part]
    tallest = max(inside, key=lambda r: r.box.h)
    y0, y1 = tallest.box.y, tallest.box.bottom
    level = sorted((r for r in inside if min(r.box.bottom, y1) - max(r.box.y, y0) >= LEVEL * r.box.h
                    and r.box.h >= LEVEL * tallest.box.h), key=lambda r: r.box.x)
    top = _blank_row(ink, area, max(r.box.y for r in level))
    bottom = _blank_row(ink, area, min(r.box.bottom for r in level))
    if min(c.box.w for c in _columns(part, level, top, bottom)) < COLUMN_WIDTH * ink.shape[1]:
        return [part]
    ends = [top]  # of the sections that rules across the columns make
    for y in _rules_across(ink, Box(area.x, top, area.w, bottom - top)):
        if min(y - ends[-1], bottom - y) >= SECTION * ink.shape[0]:
            ends.append(y)
    ends.append(bottom)
    rest = [r for r in inside if r not in level]
    out = _divide(ink, replace(part, box=Box(area.x, area.y, area.w, top - area.y)), rest) if top > area.y else []
    for y0, y1 in zip(ends, ends[1:]):
        for column in _columns(part, level, y0, y1):
            out += _divide(ink, column, [r for r in rest if r.beside < TABLE_INSIDE])
    if bottom < area.bottom:
        out += _divide(ink, replace(part, box=Box(area.x, bottom, area.w, area.bottom - bottom)), rest)
    return out


def _letter_heights(ink: np.ndarray) -> np.ndarray | None:
    """How high small and tall letters of a column's print are; None when there are too few."""
    if not ink.size:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    width, w, h = ink.shape[1], stats[1:, 2], stats[1:, 3]
    letters = h[(h >= 6) & (h <= 0.15 * width) & (w <= 0.2 * width)]
    return np.percentile(letters, (40, 75)) if len(letters) >= FOOT_LETTERS else None


def _with_feet(column: Part, area: np.ndarray, page_width: int) -> Part:
    """The column (area: its ink) with the rows where footnotes may begin."""
    width = area.shape[1]
    long = cv2.morphologyEx(cv2.dilate(area, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN,
                            np.ones((1, max(int(FOOT_LINE * width), 15)), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(long, connectivity=8)
    rows = set()
    for _, y, _, h, _ in stats[1:count].tolist():
        above, below = _letter_heights(area[max(y - width // 2, 0):max(y - 2, 0)]), _letter_heights(area[y + h + 2:])
        if h <= max(RULE_WIDTH * page_width, 12) and above is not None and below is not None \
                and (below / above).min() <= FOOT_TYPE:
            rows.add(column.box.y + y)
    return replace(column, feet=tuple(sorted(rows)))


def page_parts(ink: np.ndarray) -> list[Part]:
    """The parts of the page (uint8, 1 for ink) to read one after the other: the whole page, unless rules
    part its columns. Parts without print are left out."""
    height, width = ink.shape
    parts = _divide(ink, Part(Box(0, 0, width, height)), column_rules(ink))
    if len(parts) == 1:
        return parts
    printed = [(p, area) for p in parts if (area := p.cut(ink, 0)).any()]
    return [_with_feet(p, area, width) if p.after or p.before else p for p, area in printed]
