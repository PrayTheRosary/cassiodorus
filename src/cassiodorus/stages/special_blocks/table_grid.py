"""Tables found on a page: where their rows and columns run.

A table is found by its print, in two ways:

- **ruled**: upright strokes that stand side by side, closer than columns of text do, with level rules across them;
- **by its numbers**: three or more rows with two or more numbers each, or with a number among several entries, whose
  print leaves the same upright strips empty. When its other columns hold words, more space than words have between them
  must part them. A list whose lines end in a number (a table of contents) has two columns, and stays text.

Where the page has columns of text, or a rule between columns with entries of their own, a table without rules stands
in one of them.

Its columns run between the upright strokes and the empty strips. Its body has a row for every row of print; what stands
over the body is its head, whose cells may hold several lines, stand over several columns, or be printed sideways.

All sizes are in line heights of the page's text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.engines.ruled_columns import find_column_rules
from cassiodorus.shared.model import Box, Line, Word, find_enclosing_box
from .stacked_rows import find_stacked_rows

MIN_STROKE_LENGTH_LINE_HEIGHTS = 1.5  # an upright stroke of a table is at least this long...
MAX_STROKE_WIDTH_LINE_HEIGHTS = 0.3  # ...and at most this wide, a double one together...
MAX_STROKE_LEAN_RATIO = 0.015  # ...besides this share of its length, by which it may lean
MAX_STROKE_BREAK_LINE_HEIGHTS = 0.45  # breaks between its pieces, one a row, are this long at most
# ...and it shows ink over this share of its length: the stems of figures under each other do not
MIN_STROKE_INK_SHARE = 0.78
MAX_STROKE_OFFSET_LINE_HEIGHTS = 0.45  # strokes this near each other from side to side are one line, or a double one
MAX_DOUBLE_STROKE_GAP_LINE_HEIGHTS = 0.25  # the two strokes of a double line are this far apart at most
MAX_TABLE_COLUMN_WIDTH_SHARE = 0.2  # share of the page's width: columns wider than this are a page's, not a table's
MIN_UPRIGHT_LINES = 2  # upright lines a ruled table has at least, one of them...
MIN_SIDE_BY_SIDE_SHARE = 0.5  # ...beside another for this share of the shorter one's length
MIN_UPRIGHT_LINE_HEIGHT_SHARE = 0.5  # share of the table's height that such a line runs over
MIN_NUMBERS_IN_ROW = 2  # numbers in a row of a table without rules...
MIN_TABLE_ROWS = 3  # ...and such rows
MIN_LETTERS_OF_ENTRY = 3  # letters of a word, in a column that has entries of its own beside a rule
MIN_FIGURE_SHARE = 0.6  # share of the words after its first column that are numbers, dashes or ditto marks
# the entries of a column begin, end or have their middles this near each other, by the median...
MAX_ALIGNMENT_OFFSET_LINE_HEIGHTS = 0.25
MIN_ALIGNED_COLUMN_SHARE = 0.6  # ...in this share of the columns after the first
MAX_WORDS_PER_CELL = 2.5  # words in a cell after the first column, on average, at most
# share of the cells after the first column that hold print; of such columns, in a table with rules
MIN_FILLED_CELL_SHARE = 0.5
MIN_CROSSINGS_TO_JOIN_COLUMNS = 2  # words that reach over between two columns make them one
# words that reach over from one column into the next, for each row and pair of columns, at most
MAX_CROSSINGS_PER_ROW_AND_CUT = 0.04
MIN_NUMBER_COLUMN_ROW_SHARE = 0.6  # numbers under each other in this share of the rows are a column
MIN_STRIP_WIDTH_LINE_HEIGHTS = 0.3  # empty strips between columns are this wide at least
MAX_ROW_OFFSET_LINE_HEIGHTS = 0.35  # print whose middle is this near a row's is in it
MAX_LABEL_ROWS = 2  # rows of the first column alone between two others, at most
MIN_FIGURES_IN_COLUMN_SHARE = 0.9  # share of figures in a column of them, beside others of words
MAX_DOT_SIZE_LINE_HEIGHTS = 0.35  # a leader's dot is at most this large
MIN_WIDE_GAP_LINE_HEIGHTS = 1.2  # usual space between at least two of a table's columns
MAX_LABEL_NUMBERS_PER_ROW = 1.5  # numbers a row has in the first column, on average, at most
MIN_COLUMN_GAP_LINE_HEIGHTS = 0.6  # least space between the columns of a table of words
NUMBERING_PATTERN = re.compile(r"[(§\s.]*(\d{1,3}|[a-zA-Z]|[IVXLC]+)\s?[.)]+|§+[.\s]*\d+[.\s]*")
LEADER_CHARACTERS = ".·•…"  # what the dots of leaders are read as
MAX_ROW_PITCH_LINE_HEIGHTS = 2.2  # rows of a table without rules follow each other at this distance at most
MIN_BRACE_HEIGHT_LINE_HEIGHTS = 1.4  # print this tall and narrow is a brace, which says nothing of rows and columns
MIN_LETTER_SIZE_LINE_HEIGHTS = 0.4  # a row has print this tall, or a dash this wide
# a leader's dot is this large at most, and stands this far from all else
LEADER_DOT_SIZE_AND_GAP_LINE_HEIGHTS = 0.22, 0.3
MAX_HEAD_ROWS = 4  # rows of a head over a table without rules...
MIN_HEAD_EMPTY_STRIP_SHARE = 0.4  # ...each leaving this share of the strips between columns empty
MAX_HEAD_OVERHANG_LINE_HEIGHTS = 2.0  # ...reaching this far over the table's sides at most...
MIN_ENTRY_GAP_LINE_HEIGHTS = 0.8  # space between the entries of a head's row, which running text does not have...
MAX_HEAD_LINE_PITCH_LINE_HEIGHTS = 1.2  # ...or one entry alone is the first line of the one this near below it
MAX_FIRST_ROW_HEIGHT_RATIO = 1.25  # a first row this many times as tall as the others has print of the head in it
MIN_ROW_PITCH_RATIO = 0.6  # rows nearer than this many times the usual distance are one: a figure set between two rows
# from row to row, where they touch
MAX_TOUCHING_ROW_PITCH_LINE_HEIGHTS, USUAL_TOUCHING_ROW_PITCH_LINE_HEIGHTS = 1.8, 1.2
MAX_LETTER_GAP_RATIO = 0.35  # letters of a word stand this near each other, by their height...
MIN_SHARED_LETTER_HEIGHT = 0.5  # ...and beside each other over this share of the smaller one's height
MIN_LETTERS_ON_LINE_SHARE = 0.9  # one height is in this share of the letters of a line of large type
MIN_LABELED_ROW_SHARE = 0.8  # rows with an entry in the first column, where one without it is not the body's first
# a row at either end leaves a table when there are this many times the columns without it
MIN_COLUMN_RATIO_TO_TRIM = 1.3
MAX_STROKE_IN_WORDS_SHARE = 0.5  # share of a stroke that stands in words, of whose letters it is made then
MIN_FRAME_SIDE_SHARE = 0.8  # share of the height of the page's text that the side of a frame around it runs along
MIN_COLUMN_WIDTH_LINE_HEIGHTS = 0.9  # a column is at least this wide...
MIN_COLUMN_WIDTH_LETTER_HEIGHTS = 1.3  # ...or this many times its table's usual letter height, where that is less
# a rule whose box is wider than this leans or bends, and has letters in it too: it is followed in bands so high...
MAX_STRAIGHT_RULE_WIDTH_LINE_HEIGHTS, RULE_BAND_HEIGHT_LINE_HEIGHTS = 0.2, 2.0
MIN_RULE_BAND_INK_SHARE = 0.6  # ...by the columns of which it fills this share; a broken one goes with its whole box
MIN_DRAWING_SIZE_LINE_HEIGHTS = 2.5  # a shape this wide and high is a drawing's
# a line of running text: share of the page's width, words,
MIN_PROSE_LINE_WIDTH_SHARE, MIN_PROSE_LINE_WORDS, MIN_PROSE_LETTER_SHARE = 0.2, 4, 0.8
# share of letters in it
MIN_SIDE_BY_SIDE_PROSE_LINES = 6  # such lines beside others make columns of the page...
MAX_PROSE_CROSSING_SHARE = 0.03  # ...where at most this share of them runs across
# ranges, "6 — 6.5", stand in this share of the rows of a column that is parted at their dashes
MIN_RANGE_ROW_SHARE = 0.8
MAX_SIGN_WIDTH_OR_GAP_LINE_HEIGHTS = 1.3  # a column of signs alone (+, a dash, a brace) is at most this wide


@dataclass
class Grid:
    box: Box
    columns: list[tuple[int, int]]  # from, to
    rows: list[tuple[int, int]]  # the body's: from, to
    head: int  # where the body begins; the box's top when there is no head
    strokes: list[Box] = field(default_factory=list)  # upright lines
    is_ruled: bool = False


def find_tables(ink: np.ndarray, lines: list[Line], rules: list[Box], pictures: list[Box],
                line_height: float) -> list[Grid]:
    """The page's tables, from its ink (bool), its lines as read, and the boxes of its rules and pictures."""
    def is_inside(b: Box, others: list[Box]) -> bool:
        return any(o.x <= b.x + b.w / 2 < o.right and o.y <= b.y + b.h / 2 < o.bottom for o in others)

    margin = 0.02 * ink.shape[1]
    strokes = [s for s in find_upright_strokes(ink, line_height)
               if not is_inside(s, pictures) and s.x > margin and s.right < ink.shape[1] - margin]
    strokes = _drop_frame_sides(drop_letter_stems(strokes, lines), lines)
    page_columns = _find_page_columns(lines, ink.shape[1], line_height)
    cuts = [b for _, b in page_columns[:-1]]
    strokes = [s for s in strokes if not any(abs(s.x + s.w / 2 - cut) <= line_height
                                             for cut in cuts)]  # the columns' dividers
    crossing_rules = [r for r in rules if any(r.x + line_height < cut < r.right - line_height for cut in cuts)]
    grids, drawings = [], []
    for left, right in page_columns:
        for area, group in _find_ruled_areas([s for s in strokes if left <= s.x < right],
                                             [r for r in rules if left <= r.x + r.w / 2 < right], ink.shape[1],
                                             line_height):
            if _is_drawing(ink, area, group, rules, line_height):
                drawings.append(area)
                continue
            grid = _build_ruled_grid(ink, area, group, rules, line_height)
            if grid is not None and _has_table_cells(lines, grid):
                grids.append(grid)
    if crossing_rules:  # a table over the page's columns, and those beside it
        wide_grids = []
        for area, group in _find_ruled_areas(strokes, crossing_rules, ink.shape[1], line_height):
            if _is_drawing(ink, area, group, rules, line_height):
                continue
            grid = _build_ruled_grid(ink, area, group, rules, line_height)
            if grid is not None and _has_table_cells(lines, grid):
                wide_grids.append(grid)
        if any(g.box.x < cut < g.box.right for g in wide_grids for cut in cuts):
            grids = [g for g in grids if not any(_has_overlap(g.box, o.box) for o in wide_grids)] + wide_grids
    taken_boxes = [g.box for g in grids] + drawings
    for left, right in page_columns:
        column_lines = [ln for ln in lines if ln.words and left <= ln.box.x + ln.box.w / 2 < right
                        and not any(ln.box.x + line_height < cut < ln.box.right - line_height for cut in cuts)]
        free_lines = [ln for ln in column_lines if not is_inside(ln.box, taken_boxes + pictures)]
        if not _find_number_row_runs(free_lines, line_height):
            continue
        free_ids = {id(ln) for ln in free_lines}
        for part in _part_at_column_rules(column_lines, ink):
            for run in _find_number_row_runs([ln for ln in part if id(ln) in free_ids], line_height):
                if (grid := _build_plain_grid(ink, part, run, rules, line_height)) is not None:
                    grids.append(grid)
    return grids


def assign_rows(pieces: np.ndarray, rows: list[tuple[int, int]], line_height: float) -> np.ndarray:
    """The number of the row that each piece of print of one column belongs to, -1 for one far from all rows. Rows may
    overlap where a table is set unevenly; all letters of a word go to one of them, and dots and accents to that of the
    letter beside them."""
    if not len(pieces):
        return np.zeros(0, int)
    tops, bottoms = np.array(rows, float).T

    def find_nearest_row(middle: float) -> int:
        distances = np.maximum(np.maximum(tops - middle, middle - bottoms), 0)
        row_idx = int(np.argmin(distances + 1e-3 * abs(middle - (tops + bottoms) / 2)))
        return row_idx if distances[row_idx] <= MAX_ROW_OFFSET_LINE_HEIGHTS * line_height else -1

    middles = pieces[:, 1] + pieces[:, 3] / 2
    row_idxs = np.array([find_nearest_row(middle) for middle in middles], int)
    letter_idxs = np.flatnonzero(pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height)
    if not len(letter_idxs):
        return row_idxs
    letters = pieces[letter_idxs]
    for word in _group_letters_by_word(letters):
        row_idxs[letter_idxs[word]] = find_nearest_row(float(np.median(middles[letter_idxs[word]])))
    for idx in np.setdiff1d(np.arange(len(pieces)), letter_idxs):
        x, y, w, h = pieces[idx, :4]
        gaps_x = np.maximum(np.maximum(letters[:, 0] - x - w, x - letters[:, 0] - letters[:, 2]), 0)
        gaps_y = np.maximum(np.maximum(letters[:, 1] - y - h, y - letters[:, 1] - letters[:, 3]), 0)
        distances = np.hypot(gaps_x, gaps_y)
        if distances.min() <= MAX_LETTER_GAP_RATIO * line_height:
            row_idxs[idx] = row_idxs[letter_idxs[int(np.argmin(distances))]]
    return row_idxs


def find_upright_strokes(ink: np.ndarray, line_height: float) -> list[Box]:
    """Upright lines, those broken at every row too."""
    piece_height = max(3, round(0.6 * line_height)) | 1
    break_height = max(3, round(MAX_STROKE_BREAK_LINE_HEIGHTS * line_height)) | 1
    stroke_ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((piece_height, 1), np.uint8))
    stroke_ink = cv2.morphologyEx(stroke_ink, cv2.MORPH_CLOSE, np.ones((break_height, 3), np.uint8))
    stroke_ink = cv2.morphologyEx(stroke_ink, cv2.MORPH_OPEN,
                                  np.ones((max(3, round(MIN_STROKE_LENGTH_LINE_HEIGHTS * line_height)) | 1, 1),
                                          np.uint8))
    strokes = [Box(int(x), int(y), int(w), int(h)) for x, y, w, h, _ in _measure_pieces(stroke_ink)
               if w <= MAX_STROKE_WIDTH_LINE_HEIGHTS * line_height + MAX_STROKE_LEAN_RATIO * h
               and h >= MIN_STROKE_LENGTH_LINE_HEIGHTS * line_height]
    return [b for b in strokes if np.mean(ink[b.y:b.bottom, b.x:b.right].any(axis=1)) >= MIN_STROKE_INK_SHARE]


def drop_letter_stems(strokes: list[Box], lines: list[Line]) -> list[Box]:
    """The strokes without the stems of letters: of large ones in a heading, or of those that stand under each other in
    lines set close ("Maji" in a column of dates). Words as they were read hold most of them."""
    word_boxes = np.array([(w.box.x, w.box.y, w.box.right, w.box.bottom) for ln in lines for w in ln.words
                           if any(c.isalnum() for c in w.text)]).reshape(-1, 4)

    def measure_height_in_words(stroke: Box) -> int:
        middle = stroke.x + stroke.w / 2
        crossed_words = word_boxes[(word_boxes[:, 0] < middle) & (word_boxes[:, 2] > middle)]
        return int(np.maximum(np.minimum(crossed_words[:, 3], stroke.bottom) - np.maximum(crossed_words[:, 1],
                                                                                          stroke.y), 0).sum())

    return [s for s in strokes if s.w > s.h or measure_height_in_words(s) < MAX_STROKE_IN_WORDS_SHARE * s.h]


def extract_print(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box],
                  line_height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The area's print without its rules: the piece that each of its pixels belongs to (0: none), and for every piece
    x, y, w, h and ink on the page; whether it is an entry's; whether it is a leader's dot."""
    crop = ink[area.y:area.bottom, area.x:area.right].astype(np.uint8).copy()
    margin = max(1, round(0.06 * line_height))
    for rule in strokes + rules:
        is_upright = rule.h > rule.w
        x, y, w, h = rule.x - area.x, rule.y - area.y, rule.w, rule.h
        _erase_rule(crop if is_upright else crop.T, Box(x, y, w, h) if is_upright else Box(y, x, h, w), margin,
                    line_height)
    _, labels, pieces, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    pieces = pieces.astype(np.int64)
    pieces[:, 0] += area.x
    pieces[:, 1] += area.y
    pieces[0] = 0  # the paper
    is_entry = (pieces[:, 4] >= 0.004 * line_height ** 2) & ((pieces[:, 3] <= MIN_BRACE_HEIGHT_LINE_HEIGHTS
                                                              * line_height) | (pieces[:, 2] > 0.6 * line_height))
    is_dot = is_entry & (pieces[:, 2:4].max(axis=1) <= LEADER_DOT_SIZE_AND_GAP_LINE_HEIGHTS[0] * line_height)
    others = pieces[is_entry & ~is_dot]
    for dot_idx in np.flatnonzero(is_dot):
        x, y, w, h, _ = pieces[dot_idx]
        gap = np.maximum(others[:, 0] - (x + w), x - (others[:, 0] + others[:, 2]))
        beside = (others[:, 1] < y + h) & (others[:, 1] + others[:, 3] > y + h
                                           / 2) & (gap <= LEADER_DOT_SIZE_AND_GAP_LINE_HEIGHTS[1] * line_height)
        under = (others[:, 1] >= y + h) & (others[:, 1] < y + h + LEADER_DOT_SIZE_AND_GAP_LINE_HEIGHTS[1]
                                           * line_height) & (gap <= 0)  # the dot of an i
        is_entry[dot_idx] = bool((beside | under).any())
    return labels, pieces, is_entry, is_dot & ~is_entry


def _drop_frame_sides(strokes: list[Box], lines: list[Line]) -> list[Box]:
    """The strokes without the sides of a frame around the page: all of the page's text is on one side of them, and
    they run along nearly all of it."""
    word_boxes = [w.box for ln in lines for w in ln.words if any(c.isalnum() for c in w.text)]
    if not word_boxes:
        return strokes
    text_box = find_enclosing_box(word_boxes)
    left, right = (np.quantile([getattr(b, side) for b in word_boxes], q) for side, q in (("x", 0.02), ("right", 0.98)))

    def is_side(outer: list[Box]) -> bool:
        return sum(max(min(s.bottom, text_box.bottom) - max(s.y, text_box.y), 0)
                   for s in outer) >= MIN_FRAME_SIDE_SHARE * text_box.h

    frame_sides = [group for group in ([s for s in strokes if s.right <= left], [s for s in strokes if s.x >= right])
                   if is_side(group)]
    return [s for s in strokes if not any(s is o for group in frame_sides for o in group)]


def _find_page_columns(lines: list[Line], page_width: int, line_height: float) -> list[tuple[int, int]]:
    """The page's columns of running text, from, to; the whole width when it has one. A table stands in one of them."""
    prose_boxes = [ln.box for ln in lines if ln.box.w >= MIN_PROSE_LINE_WIDTH_SHARE * page_width
                   and len(ln.words) >= MIN_PROSE_LINE_WORDS
                   and sum(c.isalpha() for c in ln.text) >= MIN_PROSE_LETTER_SHARE * sum(not c.isspace()
                                                                                         for c in ln.text)]
    coverage_steps = np.zeros(page_width + 2, np.int32)  # how many of the lines run over each x
    for end in prose_boxes:
        coverage_steps[max(end.x, 0)] += 1
        coverage_steps[min(max(end.right, 0), page_width)] -= 1
    is_free = np.cumsum(coverage_steps) <= MAX_PROSE_CROSSING_SHARE * len(prose_boxes)
    edges = np.flatnonzero(np.diff(np.concatenate(([False], is_free, [False])).astype(np.int8)))
    cuts = []
    for start, end in zip(edges[::2], edges[1::2]):
        cut = int(start + end) // 2
        left, right = ([o for o in prose_boxes if (o.x + o.w / 2 < cut) == side] for side in (True, False))
        beside_count = sum(any(min(o.bottom, r.bottom) - max(o.y, r.y) > 0.3 * line_height for r in right)
                           for o in left)
        if beside_count >= MIN_SIDE_BY_SIDE_PROSE_LINES:
            cuts.append(cut)
    return list(zip([0, *cuts], [*cuts, page_width]))


def _find_ruled_areas(strokes: list[Box], rules: list[Box], page_width: int,
                      line_height: float) -> list[tuple[Box, list[Box]]]:
    """Groups of upright strokes standing side by side as a table's do, each with the level rules that meet it. Two
    beside each other, with a wide column between them, are two tables, such as two months of a calendar, even where a
    rule runs over both: the column belongs to the first."""
    left = sorted(strokes, key=lambda b: b.x)
    groups: list[list[Box]] = []
    for stroke in left:
        near = [g for g in groups if any(
            (_are_side_by_side(stroke, o)
             and MAX_STROKE_OFFSET_LINE_HEIGHTS * line_height < stroke.x - o.x <= MAX_TABLE_COLUMN_WIDTH_SHARE
             * page_width)
            or (abs(stroke.x - o.x) <= MAX_STROKE_OFFSET_LINE_HEIGHTS * line_height
                and max(stroke.y, o.y) - min(stroke.bottom, o.bottom) <= 2.5 * line_height) for o in g)]
        joined = [stroke] + [o for g in near for o in g]
        groups = [g for g in groups if not any(g is n for n in near)] + [joined]
    areas = []
    groups = [g for g in groups if len(_group_upright_lines(g, line_height)) >= MIN_UPRIGHT_LINES]
    boxes = [find_enclosing_box(g) for g in groups]
    extents = [find_enclosing_box([s for line in _find_whole_lines(g, box, line_height) for s in line] or [box])
               for g, box in zip(groups, boxes)]  # strokes of letters may stand beside them
    for group, box, extent in zip(groups, boxes, extents):
        near = Box(box.x - round(line_height), box.y - round(line_height), box.w + 2 * round(line_height),
                   box.h + 2 * round(line_height))
        level_rules = [r for r in rules if r.w > r.h and near.y <= r.y <= near.bottom
                       and min(r.right, near.right) - max(r.x, near.x) >= 0.5 * box.w]
        if level_rules:
            area = find_enclosing_box([box, *level_rules])
            beside = [o for o in extents if o is not extent and _are_side_by_side(o, extent)]
            left = extent.x if any(o.right <= extent.x for o in beside) else area.x
            right = min([o.x for o in beside if o.x >= extent.right], default=area.right)
            areas.append((Box(left, area.y, right - left, area.h), group))
    return areas


def _build_ruled_grid(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box],
                      line_height: float) -> Grid | None:
    lines = _find_whole_lines(strokes, area, line_height)
    middles = [np.mean([b.x + b.w / 2 for b in g]) for g in lines]
    if len(lines) < MIN_UPRIGHT_LINES or min(np.diff(middles)) > MAX_TABLE_COLUMN_WIDTH_SHARE * ink.shape[1]:
        return None
    strokes = [b for g in lines for b in g]
    pieces = _find_entry_pieces(ink, area, strokes, rules, line_height)
    lines = [find_enclosing_box(g) for g in lines]
    columns = _find_columns_between([(b.x, b.right) for b in lines], area)
    x = pieces[:, 0] + pieces[:, 2] / 2
    columns = [c for c in columns if ((x >= c[0]) & (x < c[1])).any()]
    full_width_ys = sorted(r.y + r.h / 2 for r in rules if r.w > r.h and r.w >= 0.8 * area.w
                           and area.y - line_height <= r.y <= area.bottom + line_height)
    inner_ys = [y for y in full_width_ys if y > area.y + line_height]
    body_top = round(inner_ys[0]) if inner_ys and inner_ys[0] < area.y + 0.6 * area.h else area.y
    body_pieces = pieces[pieces[:, 1] + pieces[:, 3] / 2 > body_top]
    columns = _drop_slivers(columns, body_pieces, line_height)
    if columns is None:
        return None
    rows = _find_rows(body_pieces, columns, line_height, ink)
    if len(columns) < 3 or len(rows) < 2 or not _are_aligned(body_pieces, columns, rows, line_height):
        return None
    return Grid(area, columns, rows, body_top, strokes, True)


def _find_whole_lines(strokes: list[Box], area: Box, line_height: float) -> list[list[Box]]:
    """The strokes of each upright line that runs over much of the area; the others may be the stems of figures under
    each other, or parts of a drawing."""
    lines = [_drop_figure_stems(g, line_height) for g in _group_upright_lines(strokes, line_height)]
    return [g for g in lines if sum(b.h for b in g) >= MIN_UPRIGHT_LINE_HEIGHT_SHARE * area.h]


def _group_upright_lines(strokes: list[Box], line_height: float) -> list[list[Box]]:
    """Strokes gathered into upright lines, from left to right."""
    upright_lines: list[list[Box]] = []
    for stroke in sorted(strokes, key=lambda b: b.x + b.w / 2):
        x = stroke.x + stroke.w / 2
        if (upright_lines and x - np.mean([b.x + b.w / 2 for b in upright_lines[-1]]) <= MAX_STROKE_OFFSET_LINE_HEIGHTS
            * line_height):
            upright_lines[-1].append(stroke)
        else:
            upright_lines.append([stroke])
    return upright_lines


def _drop_slivers(columns: list[tuple[int, int]], pieces: np.ndarray,
                  line_height: float) -> list[tuple[int, int]] | None:
    """The columns, without those that are only the space between two rules. None when one so narrow holds print: that
    is a notice's frame, or letters taken for rules."""
    x, kept = pieces[:, 0] + pieces[:, 2] / 2, []
    is_letter = pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height
    min_width = MIN_COLUMN_WIDTH_LINE_HEIGHTS * line_height
    if is_letter.any():  # a table may be set smaller than the page's text
        min_width = min(min_width, MIN_COLUMN_WIDTH_LETTER_HEIGHTS * float(np.median(pieces[is_letter, 3])))
    for left, right in columns:
        if right - left >= min_width:
            kept.append((left, right))
        elif ((x >= left) & (x < right) & is_letter).any():
            return None
    return kept


def _has_table_cells(lines: list[Line], grid: Grid) -> bool:
    """Whether a ruled table's cells after its first column hold a few words each, and most columns some: framed notices
    hold running text, or have their ornaments beside it."""
    words = [w for ln in lines for w in ln.words if grid.columns[0][1] < w.box.x + w.box.w / 2 < grid.box.right
             and grid.head < w.box.y + w.box.h / 2 < grid.box.bottom]
    filled_columns = sum(any(a <= w.box.x + w.box.w / 2 < b for w in words) for a, b in grid.columns[1:])
    return (len(words) <= MAX_WORDS_PER_CELL * len(grid.rows) * (len(grid.columns) - 1)
            and filled_columns >= MIN_FILLED_CELL_SHARE * (len(grid.columns) - 1))


def _part_at_column_rules(lines: list[Line], ink: np.ndarray) -> list[list[Line]]:
    """The lines in groups that a table without printed lines may stand in: those on each side of a rule between columns
    are apart when each has words and numbers of its own, as in an index. (The columns of prose do not tell: an index
    has none. A table's own rule parts its labels from its figures.)"""
    def has_words_and_numbers(group: list[Line]) -> bool:
        number_lines = sum(any(_is_number(w.text) for w in ln.words) for ln in group)
        word_lines = sum(any(sum(map(str.isalpha, w.text)) >= MIN_LETTERS_OF_ENTRY for w in ln.words) for ln in group)
        return min(number_lines, word_lines) >= MIN_TABLE_ROWS

    parts = [lines]
    for rule in find_column_rules(ink.astype(np.uint8)):
        def find_side(line: Line) -> int:
            """0 for a line above or below the rule or over it, else 1 or 2."""
            y = line.box.y + line.box.h // 2
            if not rule.box.y <= y < rule.box.bottom:
                return 0
            x = float(rule.middle(np.array([min(y, ink.shape[0] - 1)]))[0])
            return 1 if line.box.right <= x + rule.half_breadth else 2 if line.box.x >= x - rule.half_breadth else 0

        for part in list(parts):
            beyond, left, right = ([ln for ln in part if find_side(ln) == side] for side in (0, 1, 2))
            if has_words_and_numbers(left) and has_words_and_numbers(right):
                parts.remove(part)
                parts += [group for group in (left, right, beyond) if group]
    return parts


def _find_number_row_runs(lines: list[Line], line_height: float) -> list[list[list[Line]]]:
    """Runs of rows, each the lines in it, that follow each other closely: with several numbers each, or with a number
    among several entries. Up to two rows between them may belong to the first column alone, the first lines of a long
    entry there. The number of an item in a list ("2. The other breeds ... 110") is none."""
    def collect_words(row: list[Line]) -> list[Word]:
        words = sorted((w for ln in row for w in ln.words), key=lambda w: w.box.x)
        has_item_number = (len(words) > 1 and NUMBERING_PATTERN.fullmatch(words[0].text)
                           and not _is_number(words[1].text))
        return words[1:] if has_item_number else words

    def is_full(row: list[Line]) -> bool:
        return sum(_is_number(w.text) for w in collect_words(row)) >= MIN_NUMBERS_IN_ROW

    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda ln: ln.box.y + ln.box.h / 2):
        y = line.box.y + line.box.h / 2
        if rows and y - np.mean([o.box.y + o.box.h / 2 for o in rows[-1]]) <= MAX_ROW_OFFSET_LINE_HEIGHTS * line_height:
            rows[-1].append(line)
        else:
            rows.append([line])
    runs: list[list[list[Line]]] = []
    number_row_counts: list[int] = []  # how many of a run's rows have numbers
    label_rows: list[list[Line]] = []  # rows since the run's last one that may be labels
    last_y = second_entry_x = None  # where the run's last row is; where its second entry begins
    for row in rows:
        words = collect_words(row)
        entries = _split_into_entries(words, line_height)
        y = np.mean([ln.box.y + ln.box.h / 2 for ln in row])
        if (not is_full(row) and not (len(entries) > MIN_NUMBERS_IN_ROW and any(_is_number(w.text) for g in entries[1:]
                                                                                for w in g))):
            if (
                last_y is not None
                and len(label_rows) < MAX_LABEL_ROWS
                and y - last_y <= MAX_ROW_PITCH_LINE_HEIGHTS * line_height
                and len(entries) == 1
                and (entries[0][-1].box.right <= second_entry_x)
            ):
                label_rows.append(row)
                last_y = y
            else:
                last_y = None
            continue
        if last_y is not None and y - last_y <= MAX_ROW_PITCH_LINE_HEIGHTS * line_height:
            runs[-1] += [*label_rows, row]
            number_row_counts[-1] += 1
        else:
            runs.append([row])
            number_row_counts.append(1)
        number_lefts = [w.box.x for w in words if _is_number(w.text)]
        second_entry_x = entries[1][0].box.x if len(entries) > 1 else max(number_lefts, default=row[0].box.x)
        last_y, label_rows = y, []
    trimmed_runs = []
    for run in (run for run, count in zip(runs, number_row_counts) if count >= MIN_TABLE_ROWS):
        full_rows = [n for n, row in enumerate(run) if is_full(row)]
        # where most rows have several numbers, one above them with a single one is a head with a speck read as one
        trimmed_runs.append(run[full_rows[0]:] if len(full_rows) >= max(MIN_TABLE_ROWS, 0.5 * len(run)) else run)
    return trimmed_runs


def _split_into_entries(words: list[Word], line_height: float) -> list[list[Word]]:
    """A row's words, parted where they stand apart; the dots of leaders do not count."""
    entries: list[list[Word]] = []
    for word in sorted((w for w in words if any(c not in LEADER_CHARACTERS for c in w.text)), key=lambda w: w.box.x):
        if entries and word.box.x - max(o.box.right for o in entries[-1]) < MIN_ENTRY_GAP_LINE_HEIGHTS * line_height:
            entries[-1].append(word)
        else:
            entries.append([word])
    return entries


def _build_plain_grid(ink: np.ndarray, lines: list[Line], run: list[list[Line]], rules: list[Box],
                      line_height: float) -> Grid | None:
    margin = round(0.3 * line_height)

    def enclose_rows(rows: list[list[Line]]) -> Box:
        box = find_enclosing_box([ln.box for row in rows for ln in row])
        return Box(max(box.x - margin, 0), max(box.y - margin, 0), box.w + 2 * margin, box.h + 2 * margin)

    area = enclose_rows(run)
    pieces = _find_entry_pieces(ink, area, [], rules, line_height)
    strips = _find_run_strips(pieces, run, area, line_height)
    while len(run) > MIN_TABLE_ROWS:  # a line of the text above or below may hold numbers too
        fewer_rows = max((run[1:], run[:-1]), key=lambda r: len(_find_run_strips(pieces, r, area, line_height)))
        fewer_strips = _find_run_strips(pieces, fewer_rows, area, line_height)
        if len(fewer_strips) + 1 < MIN_COLUMN_RATIO_TO_TRIM * (len(strips) + 1):
            break
        run, strips = fewer_rows, fewer_strips
    area = enclose_rows(run)
    pieces = pieces[(pieces[:, 1] + pieces[:, 3] / 2 > area.y) & (pieces[:, 1] + pieces[:, 3] / 2 < area.bottom)]
    columns = _find_columns_between([((a + b) // 2, (a + b) // 2) for a, b in strips], area)
    columns = _join_numbering_column(_join_leader_columns(columns, run, pieces, line_height), run)
    columns = _join_dash_columns(_join_sign_columns(columns, pieces, line_height), pieces, line_height)
    columns = _join_label_columns(columns, run, pieces, line_height)
    columns = _recut_by_numbers(columns, run, line_height)
    columns = _join_sparse_columns(_join_crossed_columns(columns, [ln for row in run for ln in row], line_height),
                                   pieces, line_height)
    is_mostly_figures, has_figure_column = _check_figure_columns(run, columns)
    if has_figure_column and not is_mostly_figures:
        columns = _join_crowded_columns(columns, pieces, line_height)
    if len(columns) < 3 or not (is_mostly_figures or has_figure_column):
        return None
    label_numbers = sum(_is_number(w.text) for row in run for ln in row for w in ln.words
                        if w.box.x + w.box.w / 2 < columns[0][1])
    if label_numbers > MAX_LABEL_NUMBERS_PER_ROW * len(run) or not _has_wide_gap(columns, pieces,
                                                                                 # titles and dates, or text
                                                                                 line_height):
        return None
    rows = _find_rows(pieces, columns, line_height, ink)
    if len(rows) < MIN_TABLE_ROWS or not _are_aligned(pieces, columns, rows, line_height):
        return None
    entry_counts = [len(_find_column_entries(pieces, c, line_height)) for c in columns[1:]]
    if sum(entry_counts) < MIN_FILLED_CELL_SHARE * len(rows) * (len(columns) - 1) or min(entry_counts) < MIN_TABLE_ROWS:
        return None
    area_lines = [ln for ln in lines if area.y < ln.box.y + ln.box.h / 2 < area.bottom
                  and area.x < ln.box.x + ln.box.w / 2 < area.right]
    if _count_crossings(area_lines, [b for _, b in columns[:-1]],
                        line_height) > MAX_CROSSINGS_PER_ROW_AND_CUT * len(rows) * (len(columns) - 1):
        return None
    usual_height = float(np.median([b - a for a, b in rows]))
    # it took in the feet of the head's last row
    if rows[0][1] - rows[0][0] > MAX_FIRST_ROW_HEIGHT_RATIO * usual_height:
        rows[0] = round(rows[0][1] - usual_height), rows[0][1]
        area = Box(area.x, rows[0][0], area.w, area.bottom - rows[0][0])
    box, body_top = _find_head(lines, columns, area, line_height)
    if body_top < area.y:  # a first row that only the first column has
        rows = [(body_top, min(body_top + rows[0][1] - rows[0][0], rows[0][0])), *rows]
    elif box.y < body_top - 0.5 * line_height and _is_first_row_in_head(rows, pieces, columns[0], line_height):
        body_top = (rows[0][1] + rows[1][0]) // 2
        rows = rows[1:]
    rows = [r for r in rows if r[1] - r[0] >= 0.5 * np.median([b - a for a, b in rows])]
    columns[0], columns[-1] = (box.x, columns[0][1]), (columns[-1][0], box.right)
    return Grid(box, columns, rows, body_top if box.y < body_top - 0.5 * line_height else box.y)


def _find_run_strips(pieces: np.ndarray, run: list[list[Line]], area: Box, line_height: float) -> list[tuple[int, int]]:
    """The strips between the columns of a run of rows."""
    middles = pieces[:, 1] + pieces[:, 3] / 2
    is_in_run = np.zeros(len(pieces), bool)
    for line in (ln for row in run for ln in row):
        is_in_run |= abs(middles - (line.box.y + line.box.h / 2)) <= 0.6 * line_height
    if not is_in_run.any():
        return []
    left, right = pieces[is_in_run][:, 0].min(), (pieces[is_in_run][:, 0] + pieces[is_in_run][:, 2]).max()
    return [s for s in _find_empty_strips(pieces[is_in_run], area.x, area.right,
                                          MIN_STRIP_WIDTH_LINE_HEIGHTS * line_height) if s[0] > left and s[1] < right]


def _find_empty_strips(pieces: np.ndarray, x0: int, x1: int, min_width: float) -> list[tuple[int, int]]:
    """Upright strips that no piece touches."""
    coverage_steps = np.zeros(x1 - x0 + 2, np.int32)
    np.add.at(coverage_steps, np.clip(pieces[:, 0] - x0, 0, x1 - x0) + 1, 1)
    np.add.at(coverage_steps, np.clip(pieces[:, 0] + pieces[:, 2] - x0, 0, x1 - x0) + 1, -1)
    is_free = np.concatenate(([False], np.cumsum(coverage_steps)[1:-1] == 0, [False]))
    edges = np.flatnonzero(np.diff(is_free.astype(np.int8)))
    return [(int(a) + x0, int(b) + x0) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_width]


def _find_columns_between(separators: list[tuple[int, int]], box: Box) -> list[tuple[int, int]]:
    """What lies between separators (from, to)."""
    columns, x = [], box.x
    for start, end in sorted(separators):
        if start > x:
            columns.append((x, start))
        x = max(x, end)
    if box.right > x:
        columns.append((x, box.right))
    return columns


def _join_numbering_column(columns: list[tuple[int, int]], run: list[list[Line]]) -> list[tuple[int, int]]:
    """The columns, a first one that only numbers the entries ("1.", "a)", "§. 97.") joined to the second."""
    labels = [" ".join(w.text for ln in row for w in ln.words if w.box.x + w.box.w / 2 < columns[0][1]) for row in run]
    labels = [text for text in labels if text]
    if len(columns) < 2 or not labels or sum(bool(NUMBERING_PATTERN.fullmatch(t)) for t in labels) < 0.5 * len(labels):
        return columns
    return [(columns[0][0], columns[1][1]), *columns[2:]]


def _join_leader_columns(columns: list[tuple[int, int]], run: list[list[Line]], pieces: np.ndarray,
                         line_height: float) -> list[tuple[int, int]]:
    """The columns, those of nothing but the dots of leaders joined to the one before."""
    words = [w for row in run for ln in row for w in ln.words if any(c not in LEADER_CHARACTERS for c in w.text)]
    x, joined = pieces[:, 0] + pieces[:, 2] / 2, columns[:1]
    for left, right in columns[1:]:
        has_only_dots = not (pieces[(x >= left) & (x < right)][:, 2:4] > MAX_DOT_SIZE_LINE_HEIGHTS * line_height).any()
        if has_only_dots and not any(left <= w.box.x + w.box.w / 2 < right for w in words):
            joined[-1] = joined[-1][0], right
        else:
            joined.append((left, right))
    return joined


def _join_dash_columns(columns: list[tuple[int, int]], pieces: np.ndarray, line_height: float) -> list[tuple[int, int]]:
    """The columns, those whose entries nearly all begin with a dash joined to the one before: "6" and "— 6.5" are a
    range. (A long number may reach over the cut, and its last figure stand before the dash.)"""
    joined = columns[:1]
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    for left, right in columns[1:]:
        column_pieces = pieces[(x >= left) & (x < right)]
        middles = y[(x >= left) & (x < right)]
        first_pieces: dict[int, np.ndarray] = {}
        for piece_idx in np.argsort(column_pieces[:, 0]):
            if not any(abs(middles[piece_idx] - m) <= 0.6 * line_height for m in first_pieces):
                first_pieces[int(middles[piece_idx])] = column_pieces[piece_idx]
        dash_count = sum(p[3] <= 0.25 * line_height and p[2] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height
                         for p in first_pieces.values())
        filled_count = sum(((x >= joined[-1][0]) & (x < joined[-1][1]) & (abs(y - m) <= 0.6 * line_height)).any()
                           for m in first_pieces)
        if (len(first_pieces) >= MIN_TABLE_ROWS and dash_count >= MIN_RANGE_ROW_SHARE * len(first_pieces)
            and filled_count >= 0.9 * len(first_pieces) and len(joined) > 1):
            joined[-1] = joined[-1][0], right
        else:
            joined.append((left, right))
    return joined


def _join_sign_columns(columns: list[tuple[int, int]], pieces: np.ndarray, line_height: float) -> list[tuple[int, int]]:
    """The columns, those of signs alone joined to the next one: a sign belongs to the number after it. They are narrow
    and stand in fewer rows than the numbers."""
    joined: list[tuple[int, int]] = []
    sign_left = None
    entries = [_find_column_entries(pieces, c, line_height) for c in columns]
    for column_idx, (left, right) in enumerate(columns):
        left = left if sign_left is None else sign_left
        sign_left = None
        column_entries = entries[column_idx]
        next_entries = entries[column_idx + 1] if column_idx + 1 < len(columns) else []
        is_narrow = all(e[2] - e[1] <= MAX_SIGN_WIDTH_OR_GAP_LINE_HEIGHTS * line_height for e in column_entries)
        if column_idx and column_entries and is_narrow and len(column_entries) <= 0.5 * len(next_entries) and all(
                any(abs(e[0] - f[0]) <= 0.6 * line_height
                    and f[1] - e[2] <= MAX_SIGN_WIDTH_OR_GAP_LINE_HEIGHTS * line_height for f in next_entries)
                    for e in column_entries):
            sign_left = left
            continue
        joined.append((left, right))
    return joined


def _join_label_columns(columns: list[tuple[int, int]], run: list[list[Line]], pieces: np.ndarray,
                        line_height: float) -> list[tuple[int, int]]:
    """The columns, those of words before the first one of numbers made one where they are not columns of their own."""
    words = [w for row in run for ln in row for w in ln.words if any(c.isalnum() for c in w.text)]
    label_count = 0
    for left, right in columns:
        number_flags = [_is_number(w.text) for w in words if left <= w.box.x + w.box.w / 2 < right]
        if number_flags and np.mean(number_flags) >= 0.5:
            break
        label_count += 1
    if not 1 < label_count < len(columns):
        return columns
    joined = columns[:1]
    for column in columns[1:label_count]:
        if _is_separate_column(pieces, joined[-1], column, line_height):
            joined.append(column)
        else:
            joined[-1] = joined[-1][0], column[1]
    return [*joined, *columns[label_count:]]


def _is_separate_column(pieces: np.ndarray, previous: tuple[int, int], column: tuple[int, int],
                        line_height: float) -> bool:
    """Whether a column's entries stand clear of the column before, and most, but for ditto marks, begin under each
    other."""
    previous_entries, entries = (_find_column_entries(pieces, c, line_height) for c in (previous, column))
    if (not previous_entries or len(entries) < MIN_TABLE_ROWS
        or min(e[1] for e in entries) - max(e[2] for e in previous_entries) < MIN_ENTRY_GAP_LINE_HEIGHTS * line_height):
        return False
    starts = np.array([e[1] for e in entries if e[3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height], float)
    if len(starts) < MIN_TABLE_ROWS:
        return False
    return bool(np.mean(np.abs(starts - np.median(starts)) <= MAX_ALIGNMENT_OFFSET_LINE_HEIGHTS * line_height) >= 0.5)


def _recut_by_numbers(columns: list[tuple[int, int]], run: list[list[Line]],
                      line_height: float) -> list[tuple[int, int]]:
    """The columns, set anew where they part the numbers wrongly. Numbers under each other are a column, and one begins
    where they do; a sign before one, or a long first entry, may close the strip between two columns."""
    stacks: list[list[tuple[int, Box]]] = []
    for row_idx, row in enumerate(run):
        for word in (w for ln in row for w in ln.words if _is_number(w.text)):
            for stack in stacks:
                stack_left, stack_right = min(o.x for _, o in stack), max(o.right for _, o in stack)
                if min(stack_right, word.box.right) - max(stack_left, word.box.x) >= 0.5 * min(stack_right - stack_left,
                                                                                               word.box.w):
                    stack.append((row_idx, word.box))
                    break
            else:
                stacks.append([(row_idx, word.box)])
    number_columns = [(min(b.x for _, b in s), max(b.right for _, b in s)) for s in stacks
                      if len({n for n, _ in s}) >= max(2, MIN_NUMBER_COLUMN_ROW_SHARE * len(run))]
    number_columns.sort()
    if (len(number_columns) < 2 or any(b[0] - a[1] < MIN_STRIP_WIDTH_LINE_HEIGHTS * line_height
                                       for a, b in zip(number_columns, number_columns[1:]))):
        return columns
    words = [(n, w.box.x + w.box.w / 2) for n, row in enumerate(run) for ln in row for w in ln.words
             if any(c.isalnum() for c in w.text)]
    inside = [[f for f in number_columns if a <= (f[0] + f[1]) / 2 < b] for a, b in columns]
    has_label_before = bool(inside[0]) and any(columns[0][0] <= x < inside[0][0][0] for _, x in words)
    if not has_label_before and all(len(i) <= 1 for i in inside):
        return columns
    cuts = [round(f[0] - 0.15 * line_height) for f in (number_columns if has_label_before else number_columns[1:])]
    edges = [columns[0][0], *cuts, columns[-1][1]]
    for cut in (b for _, b in columns[:-1]):  # one that parts entries of several rows on both its sides stays
        left, right = max(e for e in edges if e <= cut), min(e for e in edges if e >= cut)
        if left < right and all(len({n for n, x in words if a <= x < b}) >= MIN_TABLE_ROWS
                                for a, b in ((left, cut), (cut, right))):
            edges = sorted([*edges, cut])
    crossing_count = _count_crossings([ln for row in run for ln in row], edges[1:-1], line_height)
    return (list(zip(edges, edges[1:])) if crossing_count <= MAX_CROSSINGS_PER_ROW_AND_CUT * len(run) * (len(edges) - 2)
            else columns)


def _join_sparse_columns(columns: list[tuple[int, int]], pieces: np.ndarray,
                         line_height: float) -> list[tuple[int, int]]:
    """The columns, those with few entries, close to a neighbour's, joined to it: "bis", say, in the first row, with
    nothing under it, or the first words of a line that sticks out to the left."""
    joined = list(columns)
    column_idx = 0
    while column_idx < len(joined) and len(joined) > 2:
        entries = _find_column_entries(pieces, joined[column_idx], line_height)
        if len(entries) >= MIN_TABLE_ROWS:
            column_idx += 1
            continue
        if not entries and column_idx:
            joined[column_idx - 1:column_idx + 1] = [(joined[column_idx - 1][0], joined[column_idx][1])]
            continue
        left, right = (_find_column_entries(pieces, joined[m], line_height) if 0 <= m < len(joined) else []
                       for m in (column_idx - 1, column_idx + 1))
        gaps = [min(e[1] for e in entries) - max(e[2] for e in left) if left and entries else np.inf,
                min(e[1] for e in right) - max(e[2] for e in entries) if right and entries else np.inf]
        if column_idx and min(gaps) >= MIN_ENTRY_GAP_LINE_HEIGHTS * line_height:  # remarks, say, on a few of the rows
            column_idx += 1
        elif column_idx and gaps[0] <= gaps[1]:
            joined[column_idx - 1:column_idx + 1] = [(joined[column_idx - 1][0], joined[column_idx][1])]
        else:
            joined[column_idx:column_idx + 2] = [(joined[column_idx][0], joined[column_idx + 1][1])]
    return joined


def _join_crossed_columns(columns: list[tuple[int, int]], lines: list[Line],
                          line_height: float) -> list[tuple[int, int]]:
    """The columns, joined where words reach from one into the next in several rows."""
    joined = columns[:1]
    for left, right in columns[1:]:
        if _count_crossings(lines, [joined[-1][1]], line_height) >= MIN_CROSSINGS_TO_JOIN_COLUMNS:
            joined[-1] = joined[-1][0], right
        else:
            joined.append((left, right))
    return joined


def _check_figure_columns(run: list[list[Line]], columns: list[tuple[int, int]]) -> tuple[bool, bool]:
    """Whether what stands after the first column is mostly numbers, and signs that stand for them, a few to a cell;
    and whether at least one column is, the others holding a few words to a cell."""
    column_words = [[w.text for row in run for ln in row for w in ln.words if a <= w.box.x + w.box.w / 2 < b
                     and any(c not in LEADER_CHARACTERS for c in w.text)] for a, b in columns[1:]]
    word_count, figure_counts = sum(map(len, column_words)), [sum(map(_is_figure, own)) for own in column_words]
    if word_count > MAX_WORDS_PER_CELL * len(run) * len(column_words):
        return False, False
    return sum(figure_counts) >= MIN_FIGURE_SHARE * max(word_count, 1), any(
        any(map(_is_number, own)) and n >= max(MIN_FIGURES_IN_COLUMN_SHARE * len(own), MIN_TABLE_ROWS)
        for own, n in zip(column_words, figure_counts))


def _join_crowded_columns(columns: list[tuple[int, int]], pieces: np.ndarray,
                          line_height: float) -> list[tuple[int, int]]:
    """The columns, joined where no more space than words have between them parts two: a unit after its number, or the
    words of a text that happen to stand under each other."""
    joined = columns[:1]
    for column in columns[1:]:
        left, right = (_find_column_entries(pieces, c, line_height) for c in (joined[-1], column))
        if (left and right and min(e[1] for e in right) - max(e[2]
                                                              for e in left) >= MIN_COLUMN_GAP_LINE_HEIGHTS
            * line_height):
            joined.append(column)
        else:
            joined[-1] = joined[-1][0], column[1]
    return joined


def _has_wide_gap(columns: list[tuple[int, int]], pieces: np.ndarray, line_height: float) -> bool:
    """Whether the entries of two neighbouring columns usually stand well apart: a few lines of text whose words happen
    to stand under each other have only word spaces."""
    entries = [_find_column_entries(pieces, c, line_height) for c in columns]
    for left, right in zip(entries, entries[1:]):
        gaps = [f[1] - e[2] for e in left for f in right if abs(e[0] - f[0]) <= 0.6 * line_height]
        if gaps and np.median(gaps) >= MIN_WIDE_GAP_LINE_HEIGHTS * line_height:
            return True
    return False


def _find_column_entries(pieces: np.ndarray, column: tuple[int, int],
                         line_height: float) -> list[tuple[float, int, int, int]]:
    """(middle, left, right, height of the tallest piece) of a column's entries, one a row."""
    entries: list[list[float]] = []
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    for piece_idx in sorted(np.flatnonzero((x >= column[0]) & (x < column[1])), key=lambda n: y[n]):
        piece = pieces[piece_idx]
        if entries and y[piece_idx] - entries[-1][0] <= 0.6 * line_height:
            entry = entries[-1]
            entries[-1] = [entry[0], min(entry[1], piece[0]), max(entry[2], piece[0] + piece[2]),
                           max(entry[3], piece[3])]
        else:
            entries.append([y[piece_idx], piece[0], piece[0] + piece[2], piece[3]])
    return [(e[0], int(e[1]), int(e[2]), int(e[3])) for e in entries]


def _find_rows(pieces: np.ndarray, columns: list[tuple[int, int]], line_height: float,
               ink: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Rows of print, by what each column holds between blank lines; from, to. ink: the page's, which tells apart lines
    that touch."""
    runs, touching_runs = [], []
    for column_idx, (start, end) in enumerate(columns):
        x = pieces[:, 0] + pieces[:, 2] / 2
        column_pieces = pieces[(x >= start) & (x < end)]
        if not len(column_pieces):
            continue
        top = int(column_pieces[:, 1].min())
        coverage_steps = np.zeros(int((column_pieces[:, 1] + column_pieces[:, 3]).max()) - top + 2, np.int32)
        np.add.at(coverage_steps, column_pieces[:, 1] - top, 1)
        np.add.at(coverage_steps, column_pieces[:, 1] + column_pieces[:, 3] - top, -1)
        is_inked = np.concatenate(([False], np.cumsum(coverage_steps) > 0, [False]))
        edges = np.flatnonzero(np.diff(is_inked.astype(np.int8)))
        column_runs = [(int(p) + top, int(q) + top) for p, q in zip(edges[::2], edges[1::2])]
        for run in column_runs:
            if run[1] - run[0] <= 1.25 * line_height or _is_line_of_large_type(column_pieces, *run, line_height):
                runs.append(run)
            else:
                touching_runs.append((run, column_idx, column_pieces))
    single_rows = sorted((r for r in runs if r[1] - r[0] >= 0.12 * line_height), key=sum)
    single_rows = [r for r in single_rows if not _holds_two_rows(r, single_rows, line_height)]
    row_runs: list[list[tuple[int, int]]] = []
    for span in single_rows:
        if (row_runs and sum(span) / 2 - np.mean([sum(o) / 2 for o in row_runs[-1]]) <= MAX_ROW_OFFSET_LINE_HEIGHTS
            * line_height):
            row_runs[-1].append(span)
        else:
            row_runs.append([span])
    rows = [(min(r[0] for r in g), max(r[1] for r in g)) for g in row_runs]
    y = pieces[:, 1] + pieces[:, 3] / 2
    is_letter = (pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height) | (pieces[:, 2]
                                                                                >= MIN_LETTER_SIZE_LINE_HEIGHTS
                                                                                * line_height)
    x = pieces[:, 0] + pieces[:, 2] / 2

    def has_letters(row: tuple[int, int]) -> bool:
        is_in_row = (y >= row[0]) & (y < row[1])
        return bool((is_in_row & is_letter & (pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height)).any()
                    or sum((is_in_row & is_letter & (x >= a) & (x < b)).any() for a, b in columns) > 1)

    rows = [r for r in rows if has_letters(r)]
    if len(rows) < 2:
        return rows
    # rows that touch in every column they stand in, as in a column of text: where the ink shows them, or else shared
    # out by the usual distance (by the fullest column: a number beside a brace stands between two rows of the others)
    y = pieces[:, 1] + pieces[:, 3] / 2
    column_middles = [[sum(r) / 2 for r in rows if (is_letter & (x >= a) & (x < b) & (y >= r[0]) & (y < r[1])).any()]
                      for a, b in columns]
    pitch = float(np.median(np.diff(max([h for h in column_middles if len(h) > 1] or [[sum(r) / 2 for r in rows]],
                                        key=len))))
    if touching_runs and pitch > MAX_TOUCHING_ROW_PITCH_LINE_HEIGHTS * line_height:
        # entries of two lines beside numbers of one: their lines stand as near each other as lines do
        pitch /= round(pitch / (USUAL_TOUCHING_ROW_PITCH_LINE_HEIGHTS * line_height))
    lines_by_run = [_find_touching_lines(ink, column_pieces, start, end, line_height)
                    for (start, end), _, column_pieces in touching_runs]
    if line_distances := [sum(lower) / 2 - sum(upper) / 2 for lines in lines_by_run
                          for upper, lower in zip(lines, lines[1:])]:
        pitch = min(pitch, float(np.median(line_distances)))
    text_lines: list[tuple[tuple[int, int], int]] = []  # and their columns
    for ((start, end), column_idx, _), lines_in_ink in zip(touching_runs, lines_by_run):
        if lines_in_ink:
            text_lines += [(line, column_idx) for line in lines_in_ink
                           if not _holds_two_rows(line, single_rows, line_height)]
            continue
        middles = [sum(r) / 2 for r in rows if start <= sum(r) / 2 <= end]
        row_count = round((end - start) / pitch)
        for row_idx in range(row_count):
            y = start + (row_idx + 0.5) * (end - start) / max(row_count, 1)
            if all(abs(y - m) > 0.6 * pitch for m in middles):
                rows.append((round(y - 0.4 * pitch), round(y + 0.4 * pitch)))
    merged: list[tuple[int, int]] = []
    line_columns: list[int | None] = []  # the column whose line of text each merged row has
    spans = [(span, None) for span in rows] + text_lines
    for span, column_idx in sorted(spans, key=lambda s: sum(s[0])):
        if (merged and sum(span) / 2 - sum(merged[-1]) / 2 < MIN_ROW_PITCH_RATIO * pitch
            and (column_idx is None or line_columns[-1] != column_idx)):  # two lines of a column are two rows
            merged[-1] = min(merged[-1][0], span[0]), max(merged[-1][1], span[1])
            line_columns[-1] = line_columns[-1] if column_idx is None else column_idx
        else:
            merged.append(span)
            line_columns.append(column_idx)
    return _add_missed_rows(merged, pieces, columns, pitch, line_height)


def _add_missed_rows(rows: list[tuple[int, int]], pieces: np.ndarray, columns: list[tuple[int, int]], pitch: float,
                     line_height: float) -> list[tuple[int, int]]:
    """The rows with those that stand in one column only and that no row holds: the end of a feast's name, set lower
    than its beginning."""
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    is_letter = pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height
    missed_rows: list[tuple[int, int]] = []
    for start, end in columns:
        letters = pieces[is_letter & (x >= start) & (x < end)]
        for letter_idxs in _group_letters_by_word(letters):
            word = letters[letter_idxs]
            top, bottom = int(word[:, 1].min()), int((word[:, 1] + word[:, 3]).max())
            middle = float(np.median(word[:, 1] + word[:, 3] / 2))
            if (len(word) >= MIN_LETTERS_OF_ENTRY and not any(a <= middle < b for a, b in rows)
                and all(abs(middle - sum(row) / 2) >= MIN_ROW_PITCH_RATIO * pitch for row in rows + missed_rows)):
                missed_rows.append((top, bottom))
    return sorted(rows + missed_rows, key=sum)


def _group_letters_by_word(letters: np.ndarray) -> list[list[int]]:
    """The numbers of the letters (x, y, w, h, ...) of each word: those close beside each other."""
    group_idxs = np.arange(len(letters))
    x, y, w, h = letters[:, :4].T.astype(float)
    for idx in np.argsort(x):
        shared_height = np.minimum(y + h, y[idx] + h[idx]) - np.maximum(y, y[idx])
        is_next = ((x > x[idx]) & (x - x[idx] - w[idx] <= MAX_LETTER_GAP_RATIO * h[idx])
                   & (shared_height >= MIN_SHARED_LETTER_HEIGHT * np.minimum(h, h[idx])))
        for joined_idx in {int(i) for i in group_idxs[is_next]}:
            group_idxs[group_idxs == joined_idx] = group_idxs[idx]
    return [np.flatnonzero(group_idxs == i).tolist() for i in np.unique(group_idxs)]


def _is_line_of_large_type(column_pieces: np.ndarray, start: int, end: int, line_height: float) -> bool:
    """Whether the print of a column between these rows of pixels is one line of large letters, such as a month's name:
    some height is in nearly all of its letters. The letters of two lines that touch have none in common."""
    letters = column_pieces[(column_pieces[:, 1] >= start) & (column_pieces[:, 1] < end)
                            & (column_pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height)]
    if len(letters) < MIN_LETTERS_OF_ENTRY:
        return False
    middle = np.median(letters[:, 1] + letters[:, 3] / 2)
    is_crossed = (letters[:, 1] <= middle) & (middle < letters[:, 1] + letters[:, 3])
    return is_crossed.mean() >= MIN_LETTERS_ON_LINE_SHARE


def _holds_two_rows(run: tuple[int, int], runs: list[tuple[int, int]], line_height: float) -> bool:
    """Whether other columns show two rows, one above the other, where this run of print stands: small type whose lines
    touch is no taller than a line of the page's text."""
    held_runs = [r for r in runs if r[1] - r[0] >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height
                 and run[0] <= sum(r) / 2 < run[1] and r[1] - r[0] < run[1] - run[0]]
    return bool(held_runs) and max(r[0] for r in held_runs) >= min(r[1] for r in held_runs)


def _find_touching_lines(ink: np.ndarray | None, column_pieces: np.ndarray, start: int, end: int,
                         line_height: float) -> list[tuple[int, int]]:
    """The lines of text in a column between these rows of pixels, whose letters touch; none if the ink shows no two."""
    if ink is None:
        return []
    run_pieces = column_pieces[(column_pieces[:, 1] >= start) & (column_pieces[:, 1] < end)]
    left, right = int(run_pieces[:, 0].min()), int((run_pieces[:, 0] + run_pieces[:, 2]).max())
    is_print = np.zeros((end - start, right - left), bool)  # and no rule
    for x, y, w, h in run_pieces[:, :4]:
        is_print[y - start:y - start + h, x - left:x - left + w] = True
    lines = find_stacked_rows(ink[start:end, left:right] & is_print, line_height)
    return [(top + start, bottom + start) for top, bottom in lines] if len(lines) > 1 else []


def _are_aligned(pieces: np.ndarray, columns: list[tuple[int, int]], rows: list[tuple[int, int]],
                 line_height: float) -> bool:
    """Whether most columns after the first, two at least, have several entries that stand under each other. Ditto marks
    may stand elsewhere, under the middle of a word, say."""
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    aligned_count = 0
    for left, right in columns[1:]:
        entry_spans, sign_spans = [], []
        for top, bottom in rows:
            cell_pieces = pieces[(x >= left) & (x < right) & (y >= top) & (y < bottom)]
            if len(cell_pieces):
                (entry_spans
                 if cell_pieces[:, 3].max() >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height else sign_spans).append(
                    (cell_pieces[:, 0].min(), (cell_pieces[:, 0] + cell_pieces[:, 2]).max()))
        if len(entry_spans) < MIN_TABLE_ROWS:
            entry_spans += sign_spans
        if len(entry_spans) < MIN_TABLE_ROWS:
            continue
        positions = np.array(entry_spans, float)
        positions = np.column_stack((positions, positions.mean(axis=1)))
        aligned_count += np.median(np.abs(positions - np.median(positions, axis=0)),
                                   axis=0).min() <= MAX_ALIGNMENT_OFFSET_LINE_HEIGHTS * line_height
    return aligned_count >= max(2, MIN_ALIGNED_COLUMN_SHARE * (len(columns) - 1))


def _find_head(lines: list[Line], columns: list[tuple[int, int]], area: Box, line_height: float) -> tuple[Box, int]:
    """The area with the head over a table without rules, and where its body begins: rows just above that leave most
    strips between its columns empty; and before them a row that only the first column has."""
    rows: list[list[Line]] = []
    last_y = area.y + 0.3 * line_height + 0.5 * line_height
    above = [ln for ln in lines if ln.words and ln.box.y + ln.box.h / 2 < area.y + 0.15 * line_height]
    for line in sorted(above, key=lambda ln: -ln.box.y - ln.box.h / 2):
        y = line.box.y + line.box.h / 2
        if rows and np.mean([o.box.y + o.box.h / 2 for o in rows[-1]]) - y <= MAX_ROW_OFFSET_LINE_HEIGHTS * line_height:
            rows[-1].append(line)
        else:
            rows.append([line])
    top = body_top = area.y
    left, right = area.x, area.right
    highest = min((ln.box.y + ln.box.h / 2 for ln in lines if ln.words), default=0)
    cuts = [b for _, b in columns[:-1]]
    for row in rows[:MAX_HEAD_ROWS + 1]:
        y = np.mean([ln.box.y + ln.box.h / 2 for ln in row])
        word_boxes = [w.box for ln in row for w in ln.words if any(c.isalnum() for c in w.text)]
        if not word_boxes or last_y - y > MAX_ROW_PITCH_LINE_HEIGHTS * line_height:
            break
        crossed_count = sum(any(b.x + 0.2 * line_height < c < b.right - 0.2 * line_height for b in word_boxes)
                            for c in cuts)
        bridged_count = sum(any(0 <= b.x - a.right <= 0.45 * line_height and a.x < c < b.right for a in word_boxes
                                for b in word_boxes)
                            for c in cuts)
        is_label = max(b.right for b in word_boxes) <= columns[0][1] + 0.3 * line_height
        if y <= highest + 0.5 * line_height and _count_entries(word_boxes, line_height) < 3 and any(_is_number(w.text)
                                                                                                    for ln in row
                                                                                                    for w in (
                ln.words[0], ln.words[-1])):
            break  # the page's running title and number
        if is_label and body_top == top:
            top = body_top = min(b.y for b in word_boxes)
        elif (not is_label and max(crossed_count, bridged_count) <= (1 - MIN_HEAD_EMPTY_STRIP_SHARE) * len(cuts)
              and min(b.x for b in word_boxes) >= area.x - MAX_HEAD_OVERHANG_LINE_HEIGHTS * line_height
              and max(b.right for b in word_boxes) <= area.right + MAX_HEAD_OVERHANG_LINE_HEIGHTS * line_height
              and (_count_entries(word_boxes, line_height) > 1
                   or (top < body_top and last_y - y <= MAX_HEAD_LINE_PITCH_LINE_HEIGHTS * line_height))):
            top = min(b.y for b in word_boxes)
            left, right = min(left, *(b.x for b in word_boxes)), max(right, *(b.right for b in word_boxes))
        else:
            break
        last_y = y
    if top < area.y:
        top = max(top - round(0.15 * line_height), 0)
    return Box(left, top, right - left, area.bottom - top), body_top


def _measure_pieces(ink: np.ndarray) -> np.ndarray:
    """x, y, width, height and ink of every piece."""
    return cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:]


def _is_drawing(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box], line_height: float) -> bool:
    """Whether the area holds a shape too large for a letter, a chart's or a plan's, whose lines look like a table's; or
    several letters as high, those of an advertisement in its frame."""
    _, pieces, _, _ = extract_print(ink, area, [b for g in _find_whole_lines(strokes, area, line_height) for b in g],
                                    rules, line_height)
    return _has_drawn_shapes(pieces, line_height)


def _has_drawn_shapes(pieces: np.ndarray, line_height: float) -> bool:
    w, h = pieces[:, 2], pieces[:, 3]
    return bool((np.minimum(w, h) >= MIN_DRAWING_SIZE_LINE_HEIGHTS * line_height).any()
                or np.count_nonzero((h >= MIN_DRAWING_SIZE_LINE_HEIGHTS * line_height)
                                    & (w >= MIN_LETTER_SIZE_LINE_HEIGHTS * line_height)) >= MIN_TABLE_ROWS)


def _drop_figure_stems(line: list[Box], line_height: float) -> list[Box]:
    """A line's strokes without those too far beside a longer one for a double rule: the stems of figures under each
    other."""
    return [s for s in line if not any(o.h > s.h and _are_side_by_side(s, o)
                                       and max(o.x - s.right,
                                               s.x - o.right) > MAX_DOUBLE_STROKE_GAP_LINE_HEIGHTS * line_height
                                       for o in line)]


def _are_side_by_side(a: Box, b: Box) -> bool:
    return min(a.bottom, b.bottom) - max(a.y, b.y) >= MIN_SIDE_BY_SIDE_SHARE * min(a.h, b.h)


def _has_overlap(a: Box, b: Box) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


def _erase_rule(ink: np.ndarray, rule: Box, margin: int, line_height: float) -> None:
    """An upright rule taken out of the ink, with so many pixels beside it. One that leans or bends has letters in its
    box: it is followed from band to band, by the columns that it fills there."""
    band_height = max(round(RULE_BAND_HEIGHT_LINE_HEIGHTS * line_height), 1)
    left, right = max(rule.x, 0), max(rule.right, 0)
    top, bottom = max(rule.y - margin, 0), max(rule.bottom + margin, 0)
    if rule.w <= MAX_STRAIGHT_RULE_WIDTH_LINE_HEIGHTS * line_height or rule.h < 2 * band_height:
        ink[top:bottom, max(left - margin, 0):right + margin] = 0
        return
    for band_top in range(top, bottom, band_height):
        band = ink[band_top:min(band_top + band_height, bottom), left:right]
        filled_columns = np.flatnonzero(band.mean(axis=0) >= MIN_RULE_BAND_INK_SHARE) if band.size else []
        start, end = (left + filled_columns[0], left + filled_columns[-1] + 1) if len(filled_columns) else (left, right)
        ink[band_top:min(band_top + band_height, bottom), max(start - margin, 0):end + margin] = 0


def _find_entry_pieces(ink: np.ndarray, area: Box, strokes: list[Box], rules: list[Box],
                       line_height: float) -> np.ndarray:
    """The pieces of the area's entries: x, y, w, h and ink on the page."""
    _, pieces, is_entry, _ = extract_print(ink, area, strokes, rules, line_height)
    return pieces[is_entry]


def _count_crossings(lines: list[Line], cuts: list[int], line_height: float) -> int:
    """How often a word reaches over from one column into the next. Numbers may, with the sign before them."""
    slack = 0.2 * line_height
    words = [w for ln in lines for w in ln.words if any(c.isalnum() for c in w.text) and not _is_number(w.text)]
    return sum(w.box.x + slack < cut < w.box.right - slack for w in words for cut in cuts)


def _is_figure(text: str) -> bool:
    """Whether the word is a number or a sign that stands for one, such as a dash or a ditto mark."""
    return _is_number(text) or not any(c.isalpha() for c in text)


def _count_entries(boxes: list[Box], line_height: float) -> int:
    """How many groups of words stand apart in a row."""
    ordered = sorted(boxes, key=lambda b: b.x)
    return 1 + sum(q.x - p.right >= MIN_ENTRY_GAP_LINE_HEIGHTS * line_height for p, q in zip(ordered, ordered[1:]))


def _is_number(text: str) -> bool:
    digits = sum(c.isdigit() for c in text)
    return digits > 0 and digits >= 0.5 * sum(c.isalnum() for c in text)


def _is_first_row_in_head(rows: list[tuple[int, int]], pieces: np.ndarray, first_column: tuple[int, int],
                          line_height: float) -> bool:
    """Whether the first row is the last one of the head above: it has nothing in the first column, as nearly all others
    have ("2.5 cm." is a heading with a number)."""
    x, y = pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 1] + pieces[:, 3] / 2
    label_ys = y[(x >= first_column[0]) & (x < first_column[1]) & (pieces[:, 3] >= MIN_LETTER_SIZE_LINE_HEIGHTS
                                                                   * line_height)]
    has_label = [bool(((label_ys >= a) & (label_ys < b)).any()) for a, b in rows]
    return len(rows) > MIN_TABLE_ROWS and not has_label[0] and sum(has_label) >= MIN_LABELED_ROW_SHARE * (len(rows) - 1)
