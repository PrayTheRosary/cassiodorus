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

MIN_RULE_PIECE_SHARE = 1 / 40  # share of the page's height an unbroken piece of a rule has at least
MIN_RULE_HEIGHT_SHARE = 0.12  # share of the page's height a rule has at least, or its longest piece when it is worn...
MIN_COLUMN_HEIGHT_SHARE = 0.25  # ...and the columns it parts
MAX_RULE_WIDTH_SHARE = 0.012  # share of the page's width a rule is at most as wide as...
MAX_LEAN_RATIO = 0.012  # ...and what its lean adds to that, as a share of its height
SIDE_AREA_WIDTH_SHARE = 0.12  # share of the page's width looked at on each side of a rule for text
# share of its area text covers (0.37 in one bold newspaper): less is margin, more a shadow
MIN_MAX_TEXT_INK_SHARE = 0.03, 0.45
# how much the ink of its rows varies from line to gap, as a share of its mean (dev: beside rules between columns 0.55
# or more, beside the straight edge of a picture 0.28 or less)
MIN_ROW_INK_VARIATION_SHARE = 0.45
MIN_COLUMN_WIDTH_SHARE = 0.2  # share of the page's width a column has at least; narrower ones are a table's
# share of a rule's height beside which others stand closer than a column is wide, in a table;
MIN_TABLE_CROWDED_SHARE = 0.7
# columns that hold tables have some beside their rule too...
MAX_INNER_RULE_CROWDED_SHARE = 0.3  # ...but a rule within a column is a table's own unless it stands alone
MIN_COMMON_HEIGHT_SHARE = 0.7  # rules that share this much of the shorter one's height stand side by side
RULE_CLEARANCE_PX = 3  # pixels left between a rule and the text looked at beside it
MAX_SAME_RULE_DISTANCE_SHARE = 0.012  # share of the page's width within which two pieces belong to one rule
# share of the page's width, on each side of a rule, in which print that crosses it is looked for
CROSSING_SEARCH_WIDTH_SHARE = 0.005
MIN_CROSSED_ROWS_SHARE = 0.3  # share of a line's rows with ink on both sides of a rule at which the line crosses it
TITLE_SEARCH_WIDTH_SHARE = 0.15  # share of the page's width on each side of a rule looked at for a title's letters
MIN_TITLE_LETTER_RATIO = 1.8  # times the height of the columns' tall letters that a title's are at least...
MIN_MAX_TITLE_LETTER_ASPECT_RATIO = 0.2, 2.0  # ...with a width in this range, as a share of their height
MAX_TITLE_GAP_HEIGHTS = 2.5  # ...at most so many of their own heights apart
MAX_TITLE_STEP_HEIGHTS = 0.15  # ...and heads or feet within this share of it on one level (a J goes below the line)
# ...or a title's letters are as high as the columns' small ones, and this share of the space between the columns apart
MAX_NEAR_TITLE_GAP_SHARE = 0.6
MIN_TELLING_COLUMN_GAP_HEIGHTS = 1.5  # ...where that space is as many tall letters wide: else a word space is as near
USUAL_COLUMN_GAP_PERCENTILE = 25  # of the space between the columns, line by line: a paragraph's last line is short
LINE_HEIGHT_SHARE = 1 / 80  # share of the page's height taken for a line there
# share of the page's width an unbroken piece of a printed line across a rule has at least
MIN_LEVEL_LINE_PIECE_SHARE = 0.06
MIN_RULE_ACROSS_WIDTH_SHARE = 0.9  # share of the columns' width a rule across them has at least
MIN_SECTION_HEIGHT_SHARE = 0.05  # share of the page's height columns above or below such a rule have at least
MIN_FOOTNOTE_RULE_WIDTH_SHARE = 0.15  # share of a column's width a line over its footnotes has at least
MAX_FOOTNOTE_TYPE_RATIO = 0.94  # height of the letters under it, as a share of those above, at most
MIN_LETTERS_TO_COMPARE = 15  # letters on each side of it to tell by
MIN_BLANK_BAND_SHARE = 1 / 400  # share of the page's height of a blank band at which a part may end
MIN_FRAME_LINE_ROWS_SHARE = 0.9  # share of the rows looked at there in which a line of the page's frame has ink


@dataclass(frozen=True, eq=False)
class Rule:
    """A printed vertical rule: where it was found, the line it follows, and its breadth."""

    box: Box
    slope: float  # pixels to the right per row down
    start: float  # its middle at row 0 of the page
    half_breadth: float  # half its breadth, with a little paper
    beside: float  # share of its height beside which others stand closer than a column is wide
    bend: np.ndarray | None = None  # how far it stands from the straight line at each row of the page

    def middle(self, rows: np.ndarray) -> np.ndarray:
        straight = self.start + self.slope * rows
        return straight if self.bend is None else straight + self.bend[rows]


@dataclass(frozen=True)
class PagePart:
    """A part of the page to read by itself: a box, without what lies beyond the rules on its sides."""

    box: Box
    after: tuple[Rule, ...] = ()  # rules it stands to the right of
    before: tuple[Rule, ...] = ()  # rules it stands to the left of
    footnote_rows: tuple[int,
                         # rows of the page with a printed line over smaller type: its footnotes may begin there
                         ...] = ()

    def cut(self, image: np.ndarray, paper: float) -> np.ndarray:
        """The part of a page image, with paper beyond its rules."""
        part_image = image[self.box.y:self.box.bottom, self.box.x:self.box.right].copy()
        y, x = np.arange(self.box.y, self.box.bottom)[:, None], np.arange(self.box.x, self.box.right)[None]
        for rule in self.after:
            part_image[x < rule.middle(y) + rule.half_breadth] = paper
        for rule in self.before:
            part_image[x > rule.middle(y) - rule.half_breadth] = paper
        return part_image


def split_page_into_parts(ink: np.ndarray) -> list[PagePart]:
    """The parts of the page (uint8, 1 for ink) to read one after the other: the whole page, unless rules
    part its columns. Parts without print are left out."""
    height, width = ink.shape
    parts = _divide_part(ink, PagePart(Box(0, 0, width, height)), find_column_rules(ink))
    if len(parts) == 1:
        return parts
    printed = [(p, area) for p in parts if (area := p.cut(ink, 0)).any()]
    return [_add_footnote_rows(p, area, width) if p.after or p.before else p for p, area in printed]


def find_column_rules(ink: np.ndarray) -> list[Rule]:
    """The rules between columns, each whole: its longest piece, reaching to the columns' ends. A title across the
    columns parts a rule in two."""
    rules: list[Rule] = []
    title_rows = np.zeros(ink.shape[0], bool)
    max_distance = MAX_SAME_RULE_DISTANCE_SHARE * ink.shape[1]
    strokes = _find_upright_strokes(ink, max(int(ink.shape[0] * MIN_RULE_PIECE_SHARE), 15))
    for stroke_rule in sorted(find_rules(ink, strokes), key=lambda r: -r.box.h):
        y = stroke_rule.box.y + stroke_rule.box.h // 2
        if any(_measure_distance(stroke_rule, r, y) <= max_distance and r.box.y < y < r.box.bottom for r in rules):
            continue
        rule = _trace_bends(strokes, stroke_rule)
        rows = _find_title_rows(ink, rule)
        title_rows |= rows
        rules += [_extend_rule(ink, piece, rows) for piece in _split_at_titles(rule, rows)
                  if piece.box.h >= MIN_SECTION_HEIGHT_SHARE * ink.shape[0]]

    def is_one_rule(a: Rule, b: Rule) -> bool:
        upper, lower = sorted((a, b), key=lambda r: r.box.y)
        return a is b or (bool(title_rows[upper.box.bottom:lower.box.y].any())
                          and _measure_distance(a, b, b.box.y + b.box.h // 2) <= max_distance)

    return [r for r in rules
            if sum(other.box.h for other in rules if is_one_rule(r, other)) >= MIN_COLUMN_HEIGHT_SHARE * ink.shape[0]]


def find_rules(ink: np.ndarray, strokes: np.ndarray) -> list[Rule]:
    """The rules between columns of text among a page's upright strokes (ink: uint8, 1 for ink)."""
    height, width = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    side_width, line_height, rules = int(SIDE_AREA_WIDTH_SHARE * width), max(int(LINE_HEIGHT_SHARE * height), 5), []
    max_breadth = max(MAX_RULE_WIDTH_SHARE * width, 12)
    upright_boxes = {}
    for i, (x, y, w, h, _) in enumerate(stats[1:count].tolist(), 1):
        box = Box(x, y, w, h)
        if w > max_breadth + MAX_LEAN_RATIO * h and h >= MIN_RULE_HEIGHT_SHARE * height:
            box = _find_narrow_part(labels[y:y + h, x:x + w] == i, box, max_breadth)
        if box.w <= max_breadth + MAX_LEAN_RATIO * box.h:
            upright_boxes[i] = box
    for label, box in upright_boxes.items():
        if (box.h < MIN_RULE_HEIGHT_SHARE * height
            or (crowded_share := _measure_crowded_share(box, list(upright_boxes.values()),
                                                        width)) >= MIN_TABLE_CROWDED_SHARE):
            continue
        x, y, w, h = box.x, box.y, box.w, box.h
        left_ink = ink[y:y + h, max(x - side_width, 0):max(x - RULE_CLEARANCE_PX, 0)]
        right_ink = ink[y:y + h, x + w + RULE_CLEARANCE_PX:x + w + side_width]
        if (_is_text(left_ink, side_width - RULE_CLEARANCE_PX, line_height)
            and _is_text(right_ink, side_width - RULE_CLEARANCE_PX, line_height)):
            rules.append(_fit_rule(labels[y:y + h, x:x + w] == label, box, crowded_share))
    return rules


def _divide_part(ink: np.ndarray, part: PagePart, rules: list[Rule]) -> list[PagePart]:
    """The part's own parts in reading order: what stands above its tallest rule, the columns, what stands below."""
    area = part.box
    inner_rules = [r for r in rules if r.box.x > area.x and r.box.right < area.right
                   and area.y <= r.box.y and r.box.bottom <= area.bottom]
    if not inner_rules:
        return [part]
    tallest = max(inner_rules, key=lambda r: r.box.h)
    y0, y1 = tallest.box.y, tallest.box.bottom
    side_by_side = sorted((r for r in inner_rules if min(r.box.bottom, y1) - max(r.box.y,
                                                                                 y0) >= MIN_COMMON_HEIGHT_SHARE
                           * r.box.h and r.box.h >= MIN_COMMON_HEIGHT_SHARE * tallest.box.h), key=lambda r: r.box.x)
    top = _find_blank_row(ink, area, max(r.box.y for r in side_by_side))
    bottom = _find_blank_row(ink, area, min(r.box.bottom for r in side_by_side))
    if min(c.box.w for c in _split_columns(part, side_by_side, top, bottom)) < MIN_COLUMN_WIDTH_SHARE * ink.shape[1]:
        return [part]
    section_ends = [top]  # of the sections that rules across the columns make
    for y in _find_rules_across(ink, Box(area.x, top, area.w, bottom - top)):
        if min(y - section_ends[-1], bottom - y) >= MIN_SECTION_HEIGHT_SHARE * ink.shape[0]:
            section_ends.append(y)
    section_ends.append(bottom)
    other_rules = [r for r in inner_rules if r not in side_by_side]
    parts = (_divide_part(ink, replace(part, box=Box(area.x, area.y, area.w, top - area.y)), other_rules)
             if top > area.y else [])
    for y0, y1 in zip(section_ends, section_ends[1:]):
        for column in _split_columns(part, side_by_side, y0, y1):
            parts += _divide_part(ink, column, [r for r in other_rules if r.beside < MAX_INNER_RULE_CROWDED_SHARE])
    if bottom < area.bottom:
        parts += _divide_part(ink, replace(part, box=Box(area.x, bottom, area.w, area.bottom - bottom)), other_rules)
    return parts


def _find_blank_row(ink: np.ndarray, area: Box, y: int) -> int:
    """The row nearest to y where a blank band crosses the area: a part ends between lines. y itself when there is
    none within a line of it: the next one may lie past the columns' first line. Upright lines that run through, like
    those of a frame around the page, do not count."""
    height = ink.shape[0]
    band, reach = max(int(height * MIN_BLANK_BAND_SHARE), 2), int(height * LINE_HEIGHT_SHARE)
    if y - area.y <= band or area.bottom - y <= band:
        return area.y if y - area.y <= band else area.bottom
    first_row, last_row = max(y - reach, area.y + band), min(y + reach, area.bottom - band)
    nearby_ink = ink[first_row - band:last_row + band, area.x:area.right]
    broad_ink = cv2.dilate(nearby_ink, np.ones((1, 2 * RULE_CLEARANCE_PX + 1), np.uint8))  # a line may lean a little
    is_frame_line = broad_ink.mean(axis=0) >= MIN_FRAME_LINE_ROWS_SHARE
    is_inked = nearby_ink[:, ~is_frame_line].any(axis=1)
    for blank_row in sorted(range(first_row, last_row + 1), key=lambda row: abs(row - y)):
        if not is_inked[blank_row - first_row:blank_row - first_row + 2 * band].any():
            return blank_row
    return y


def _split_columns(part: PagePart, rules: list[Rule], top: int, bottom: int) -> list[PagePart]:
    """The columns that the rules, from left to right, make of the part between two rows."""
    rows = np.arange(top, bottom)
    columns = []
    for left, right in zip([None, *rules], [*rules, None]):
        x0 = max(int((left.middle(rows) + left.half_breadth).min()), part.box.x) if left else part.box.x
        x1 = (min(int(np.ceil((right.middle(rows) - right.half_breadth).max())) + 1, part.box.right)
              if right else part.box.right)
        columns.append(PagePart(Box(x0, top, x1 - x0, bottom - top), part.after + ((left,) if left else ()),
                                part.before + ((right,) if right else ())))
    return columns


def _find_rules_across(ink: np.ndarray, area: Box) -> list[int]:
    """The rows at which a rule runs across all of the area's print, over the gaps where the columns' rules meet it."""
    band = ink[area.y:area.bottom, area.x:area.right].T.copy()  # turned: a rule across is upright
    cumulative_ink = np.cumsum(band.sum(axis=1, dtype=np.int64))
    if not band.size or not cumulative_ink[-1]:
        return []
    print_breadth = np.searchsorted(cumulative_ink, 0.99 * cumulative_ink[-1]) - np.searchsorted(
        cumulative_ink, 0.01 * cumulative_ink[-1]
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(_find_upright_strokes(band,
                                                                                max(int(area.w * MIN_RULE_PIECE_SHARE),
                                                                                    15)), connectivity=8)
    return sorted(area.y + x + w // 2 for x, _, w, h, _ in stats[1:count].tolist()
                  if h >= MIN_RULE_ACROSS_WIDTH_SHARE * print_breadth and w <= max(MAX_RULE_WIDTH_SHARE * ink.shape[1],
                                                                                   12) + MAX_LEAN_RATIO * h)


def _find_upright_strokes(ink: np.ndarray, min_length: int) -> np.ndarray:
    """The upright strokes of a page at least `min_length` pixels long, and those in line with each other joined."""
    wide = cv2.dilate(ink, np.ones((1, 3), np.uint8))  # a rule may lean a little
    strokes = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((min_length, 1), np.uint8))
    strokes = cv2.dilate(strokes, np.ones((1, 5), np.uint8))
    return cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((2 * min_length, 1), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _measure_crowded_share(stroke: Box, others: list[Box], page_width: int) -> float:
    """Share of an upright stroke's height beside which others, worn ones in pieces, stand closer than a column is
    wide."""
    is_crowded = np.zeros(stroke.h, bool)
    for other in others:
        if MAX_SAME_RULE_DISTANCE_SHARE * page_width < abs(other.x + other.w / 2 - stroke.x - stroke.w
                                                           / 2) < MIN_COLUMN_WIDTH_SHARE * page_width:
            is_crowded[max(other.y - stroke.y, 0):max(other.bottom - stroke.y, 0)] = True
    return float(is_crowded.mean())


def _is_text(area: np.ndarray, width: int, line_height: int) -> bool:
    """Whether an area beside a rule, `width` wide on an ordinary page, holds lines of text; `line_height`: rows to a
    line."""
    if area.shape[1] < 0.8 * width or not MIN_MAX_TEXT_INK_SHARE[0] < area.mean() < MIN_MAX_TEXT_INK_SHARE[1]:
        return False
    row_ink = area.mean(axis=1)
    usual_ink = np.convolve(row_ink, np.ones(2 * line_height + 1) / (2 * line_height + 1), "same")
    return float(np.abs(row_ink - usual_ink).mean()) >= MIN_ROW_INK_VARIATION_SHARE * float(row_ink.mean())


def _find_narrow_part(stroke: np.ndarray, box: Box, max_breadth: float) -> Box:
    """The longest part of a stroke (its pixels, within box) that is as narrow as a rule: a rule may run on into the
    letters of a title above it, and through them into an engraving."""
    first, last = stroke.argmax(axis=1), stroke.shape[1] - 1 - stroke[:, ::-1].argmax(axis=1)
    is_narrow = np.pad(stroke.any(axis=1) & (last - first < max_breadth), 1)
    starts, ends = np.flatnonzero(np.diff(is_narrow.astype(np.int8))).reshape(-1, 2).T
    if not len(starts):
        return box
    top, bottom = max(zip(starts.tolist(), ends.tolist()), key=lambda rows: rows[1] - rows[0])
    left, right = int(first[top:bottom].min()), int(last[top:bottom].max()) + 1
    return Box(box.x + left, box.y + top, right - left, bottom - top)


def _fit_rule(stroke: np.ndarray, box: Box, crowded_share: float) -> Rule:
    """The rule a stroke (its pixels, within box) shows."""
    rows = np.flatnonzero(stroke.any(axis=1))
    first, last = stroke[rows].argmax(axis=1), stroke.shape[1] - 1 - stroke[rows, ::-1].argmax(axis=1)
    middle = (first + last) / 2
    slope, start = np.polyfit(rows, middle, 1) if len(rows) > 1 else (0.0, middle[0])
    deviation = float(np.percentile(np.abs(middle - slope * rows - start), 95))  # it may bend
    return Rule(box, float(slope), float(start + box.x - slope * box.y),
                float(np.median(last - first + 1)) / 2 + deviation,
                crowded_share)


def _split_at_titles(rule: Rule, title_rows: np.ndarray) -> list[Rule]:
    """The pieces of a rule above, between and below the titles that cross it: a stroke of a title's letter right over
    the rule looks like a part of it."""
    free_rows = rule.box.y + np.flatnonzero(~title_rows[rule.box.y:rule.box.bottom])
    if len(free_rows) == rule.box.h:
        return [rule]
    return [replace(rule, box=Box(rule.box.x, int(rows[0]), rule.box.w, len(rows)))
            for rows in np.split(free_rows, np.flatnonzero(np.diff(free_rows) > 1) + 1) if len(rows)]


def _extend_rule(ink: np.ndarray, rule: Rule, title_rows: np.ndarray) -> Rule:
    """The rule as far up and down as no line of print, no title and no printed line crosses it: over its worn parts,
    and where it stops short of the columns' ends."""
    height, width = ink.shape
    side_width, line_height = max(int(CROSSING_SEARCH_WIDTH_SHARE * width), 4), max(int(LINE_HEIGHT_SHARE * height), 5)
    rows, offsets = np.arange(height)[:, None], np.ceil(rule.half_breadth) + np.arange(1, side_width + 1)[None]
    middle = rule.middle(rows)
    inked_shares = []
    for columns in (middle - offsets, middle + offsets):
        columns = np.clip(np.rint(columns).astype(int), 0, width - 1)
        inked_shares.append(np.convolve(ink[rows, columns].any(axis=1), np.ones(line_height) / line_height, "same"))
    x = np.clip(np.rint(middle).astype(int), 0, width - 1)
    is_in_print = (inked_shares[0] > MIN_CROSSED_ROWS_SHARE) & (inked_shares[1] > MIN_CROSSED_ROWS_SHARE)
    is_in_level_line = _find_level_lines(ink)[rows, x][:, 0] > 0
    crossed_rows = np.flatnonzero(is_in_print | is_in_level_line | title_rows)
    above, below = crossed_rows[crossed_rows < rule.box.y], crossed_rows[crossed_rows >= rule.box.bottom]
    top = int(above[-1]) + 1 if above.size else 0
    bottom = int(below[0]) if below.size else height
    return replace(rule, box=Box(rule.box.x, top, rule.box.w, bottom - top))


def _measure_distance(a: Rule, b: Rule, y: int) -> float:
    """How far apart two rules, or the lines they follow, are at a row of the page."""
    return abs(a.middle(y) - b.middle(y))


def _find_title_rows(ink: np.ndarray, rule: Rule) -> np.ndarray:
    """Which rows of the page hold a title that runs on across a rule's line. A title is set so wide that the line may
    pass between two of its letters. So two are looked for with the line somewhere across them, that are level with each
    other, have no rule between them, and are far taller than the columns' letters or much nearer than the columns."""
    height, width = ink.shape
    is_title = np.zeros(height, bool)
    middle = float(rule.middle(np.array([rule.box.y + rule.box.h // 2]))[0])
    rule_reach = MAX_SAME_RULE_DISTANCE_SHARE * width
    x0, x1 = (int(middle + side * TITLE_SEARCH_WIDTH_SHARE * width) for side in (-1, 1))
    x0 = max(x0, 0)
    letter_heights = _measure_letter_heights(ink[rule.box.y:rule.box.bottom, x0:x1])
    if letter_heights is None:
        return is_title
    column_gap = _measure_column_gap(ink, rule, x0, x1)
    is_telling_gap = column_gap >= MIN_TELLING_COLUMN_GAP_HEIGHTS * letter_heights[1]
    max_near_gap = MAX_NEAR_TITLE_GAP_SHARE * column_gap if is_telling_gap else 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink[:, x0:x1], connectivity=8)
    letters = [Box(x + x0, y, w, h) for x, y, w, h, _ in stats[1:].tolist()
               if h >= letter_heights[0]
               and MIN_MAX_TITLE_LETTER_ASPECT_RATIO[0] * h <= w <= MIN_MAX_TITLE_LETTER_ASPECT_RATIO[1] * h]

    def is_near(left: Box, right: Box) -> bool:
        is_large = min(left.h, right.h) >= MIN_TITLE_LETTER_RATIO * letter_heights[1]
        gap = right.x - left.right
        return gap < max_near_gap or is_large and gap <= MAX_TITLE_GAP_HEIGHTS * left.h

    def has_rule_between(left: Box, right: Box) -> bool:
        """Ink in the gap where the rule would stand; farther off it is another letter."""
        gap = ink[left.y:left.bottom, max(left.right, int(middle - rule_reach)):min(right.x, int(middle + rule_reach))]
        return gap.any(axis=1).mean() > MIN_CROSSED_ROWS_SHARE if gap.size else False

    for left in letters:
        for right in letters:
            if (left.x < middle < right.right and left.right <= right.x and is_near(left, right)
                    and min(abs(left.y - right.y), abs(left.bottom - right.bottom)) <= MAX_TITLE_STEP_HEIGHTS * left.h
                    and not has_rule_between(left, right)):
                is_title[min(left.y, right.y):max(left.bottom, right.bottom)] = True
    return is_title


def _measure_column_gap(ink: np.ndarray, rule: Rule, x0: int, x1: int) -> float:
    """The usual space between the columns' lines on both sides of a rule, in pixels; 0 where there are none."""
    line_height = max(int(LINE_HEIGHT_SHARE * ink.shape[0]), 5)
    gaps = []
    for top in range(rule.box.y, rule.box.bottom - line_height, line_height):
        inked_columns = x0 + np.flatnonzero(ink[top:top + line_height, x0:x1].any(axis=0))
        middle, clearance = float(rule.middle(np.array([top]))[0]), rule.half_breadth + RULE_CLEARANCE_PX
        left = inked_columns[inked_columns < middle - clearance]
        right = inked_columns[inked_columns > middle + clearance]
        if left.size and right.size:
            gaps.append(int(right[0] - left[-1]))
    return float(np.percentile(gaps, USUAL_COLUMN_GAP_PERCENTILE)) if gaps else 0.0


def _trace_bends(strokes: np.ndarray, rule: Rule) -> Rule:
    """The rule with its bends: old type and old paper are seldom straight, and letters stand close by."""
    height, width = strokes.shape
    rows = np.arange(height)
    offsets = np.arange(-int(MAX_SAME_RULE_DISTANCE_SHARE * width), int(MAX_SAME_RULE_DISTANCE_SHARE * width) + 1)
    columns = np.rint(rule.middle(rows)).astype(int)[:, None] + offsets[None]
    has_stroke = strokes[rows[:, None], np.clip(columns, 0, width - 1)] > 0
    seen_rows = np.flatnonzero(has_stroke.any(axis=1))
    if not seen_rows.size:
        return rule
    breadth = has_stroke[seen_rows].sum(axis=1)
    stroke_offsets = (has_stroke[seen_rows] * offsets).sum(axis=1) / breadth
    window = max(int(height * MIN_RULE_PIECE_SHARE), 15)
    window_of_row = seen_rows // window
    windows = np.unique(window_of_row)
    bend = np.interp(rows, (windows + 0.5) * window, [float(np.median(stroke_offsets[window_of_row == i]))
                                                      for i in windows])
    residual = float(np.percentile(np.abs(stroke_offsets - bend[seen_rows]), 90))
    return replace(rule, bend=bend, half_breadth=float(np.median(breadth)) / 2 + residual)


def _add_footnote_rows(column: PagePart, column_ink: np.ndarray, page_width: int) -> PagePart:
    """The column (column_ink: its ink) with the rows where footnotes may begin."""
    width = column_ink.shape[1]
    long_runs = cv2.morphologyEx(cv2.dilate(column_ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN,
                                 np.ones((1, max(int(MIN_FOOTNOTE_RULE_WIDTH_SHARE * width), 15)), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(long_runs, connectivity=8)
    footnote_rows = set()
    for _, y, _, h, _ in stats[1:count].tolist():
        heights_above = _measure_letter_heights(column_ink[max(y - width // 2, 0) : max(y - 2, 0)])
        heights_below = _measure_letter_heights(column_ink[y + h + 2 :])
        if h <= max(MAX_RULE_WIDTH_SHARE * page_width, 12) and heights_above is not None and heights_below is not None \
                and (heights_below / heights_above).min() <= MAX_FOOTNOTE_TYPE_RATIO:
            footnote_rows.add(column.box.y + y)
    return replace(column, footnote_rows=tuple(sorted(footnote_rows)))


def _measure_letter_heights(ink: np.ndarray) -> np.ndarray | None:
    """How high small and tall letters of a column's print are; None when there are too few."""
    if not ink.size:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    width, w, h = ink.shape[1], stats[1:, 2], stats[1:, 3]
    letters = h[(h >= 6) & (h <= 0.15 * width) & (w <= 0.2 * width)]
    return np.percentile(letters, (40, 75)) if len(letters) >= MIN_LETTERS_TO_COMPARE else None


def _find_level_lines(ink: np.ndarray) -> np.ndarray:
    """The ink of printed lines that run from left to right on both sides of where they are looked at."""
    long_runs = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN,
                                 np.ones((1, max(int(MIN_LEVEL_LINE_PIECE_SHARE * ink.shape[1]), 15)), np.uint8))
    kernel_width = max(int(CROSSING_SEARCH_WIDTH_SHARE * ink.shape[1]), 4) * 2 + 1
    return cv2.erode(long_runs, np.ones((1, kernel_width), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
