"""Tables whose level rules are clear but whose upright ones are broken or missing: calendars, tables of feasts.

table_grid.py finds a table by its upright rules or by its rows of numbers. A breviary's Easter tables have upright
rules of which the scan kept a third, and its calendar has columns of names besides those of numbers, side by side for
two months. What they share is their outline: a level rule, a head a few lines high, a second rule, and a body down to a
third one of the same length. Their columns are parted by strips that hardly a row prints on, whether a rule stands in
them or not; running text between such rules leaves one strip or two.

All sizes are in line heights of the page's text.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import replace

import numpy as np

from cassiodorus.shared.model import Box, Line
from .table_grid import (
    MAX_STROKE_LEAN_RATIO,
    Grid,
    _are_aligned,
    _find_columns_between,
    _find_empty_strips,
    _find_rows,
    _has_drawn_shapes,
    _has_table_cells,
    extract_print,
)

MIN_RULE_WIDTH_SHARE = 0.35  # share of the page's width that the rules above and below a table run over
MIN_HEAD_RULE_WIDTH_SHARE = 0.3  # share of the table's width that is left at least of the rule under its head
MIN_RULE_LENGTH_RATIO = 10.0  # times as long as thick
MAX_RULE_END_OFFSET_LINE_HEIGHTS = 2.0  # rules of one table begin and end this near each other
MIN_MAX_HEAD_LINE_HEIGHTS = 0.8, 5.0  # height of a table's head
MIN_BODY_LINE_HEIGHTS = 6.0
MIN_LEVEL_RULED_COLUMNS = 4  # fewer may be columns of the page
MIN_LEVEL_RULED_ROWS = 5
MIN_COLUMN_STRIP_LINE_HEIGHTS = 0.25  # width of the strips between columns
MIN_BARE_STRIP_LINE_HEIGHTS = 0.6  # ...and of one with no upright rule in it: a day and its month are nearer
MAX_STRIP_CROSSING_ROW_SHARE = 0.03  # share of the rows, or one, whose print stands in such a strip: a wide entry
MIN_COLUMN_FILL_SHARE = 0.1  # share of the rows that print between two strips stands in if it is a column of its own
MAX_RULE_PIECE_WIDTH_LINE_HEIGHTS = 0.16  # a piece of a broken upright rule is at most this wide...
MIN_RULE_PIECE_ASPECT_RATIO = 2.5  # ...and this many times as high, or a crumb of one:
MAX_RULE_CRUMB_HEIGHT_LINE_HEIGHTS = 0.3
MIN_LONG_RULE_PIECE_LINE_HEIGHTS = 1.5  # a piece this high, and narrow, is a rule's whatever its shape
MAX_LONG_RULE_PIECE_WIDTH_LINE_HEIGHTS = 0.35
# where an upright and a level rule cross: as wide or high as this, and with so little ink for each unit of both
MIN_RULE_CROSSING_SIZE_LINE_HEIGHTS, MAX_RULE_CROSSING_STROKE_LINE_HEIGHTS = 1.1, 0.12
MAX_LEVEL_PIECE_HEIGHT_LINE_HEIGHTS, MIN_LEVEL_PIECE_WIDTH_LINE_HEIGHTS = 0.15, 1.2  # what is left of a level rule
MIN_RULE_IN_STRIP_SHARE = 0.1  # share of the height that pieces of an upright rule cover in a strip that has one...
MIN_UPRIGHT_RULE_SHARE = 0.25  # ...and from which on it is drawn
MIN_LETTER_HEIGHT_LINE_HEIGHTS = 0.4
MIN_DRAWING_INK_SHARE = 0.03  # share of its box that a drawing's shape inks at least: rules that hang together ink less
MIN_WIDEST_COLUMN_RATIO = 2.0  # times that columns differ in width in two tables side by side...
MAX_REPEATED_WIDTH_DIFFERENCE = 0.25  # ...whose columns repeat: share by which a width differs, or...
MAX_REPEATED_WIDTH_OFFSET_LINE_HEIGHTS = 0.7  # ...this much
MIN_REPEATED_COLUMNS = 3  # columns that each of the two has...
MIN_REPEATED_COLUMNS_WITHOUT_RULE = 4  # ...and where the rule between two columns of one was not found
MIN_TITLE_LINES_SHARE = 0.3  # share of the lines after a rule that run across the columns if they are no more rows
MIN_REPLACED_AREA_SHARE = 0.8  # share of the tables found otherwise that one in their place covers at least


def add_level_ruled_tables(grids: list[Grid], ink: np.ndarray, lines: list[Line], rules: list[Box],
                           line_height: float) -> list[Grid]:
    """`grids` and the page's tables between level rules. Of two ways to see one table, the one that found
    upright rules is taken, or the one with more columns: the others find parts of these."""
    for outline in reversed(_find_outlines(ink.shape[1], rules, line_height)):  # a page's frame comes before its table
        grid = _build_level_ruled_grid(ink, outline, rules, line_height)
        if grid is None or not _has_table_cells(lines, grid):
            continue
        inner = [g for g in grids if _measure_overlap(g.box, grid.box) > 0]
        covered_area = sum(_measure_overlap(g.box, grid.box) for g in inner)
        is_only_ruled = bool(grid.strokes) and not any(g.strokes for g in inner)
        if ((is_only_ruled or len(grid.columns) > _count_columns_side_by_side(inner))
            and covered_area >= MIN_REPLACED_AREA_SHARE * sum(g.box.w * g.box.h for g in inner)):
            grids = [g for g in grids if g not in inner] + _split_side_by_side(ink, grid, rules, line_height)
    # upright rules alone may show two months as one table
    grids = [half for grid in grids for half in _split_side_by_side(ink, grid, rules, line_height)]
    return [_take_head_under_rule(g, lines, rules, line_height) for g in grids]


def _find_outlines(page_width: int, rules: list[Box], line_height: float) -> list[list[Box]]:
    """For each possible table the level rules above its head, under it and, from there on, those across the table's
    whole width."""
    level_rules = sorted((r for r in rules if r.w > MIN_RULE_LENGTH_RATIO * r.h), key=lambda r: r.y)
    max_offset = MAX_RULE_END_OFFSET_LINE_HEIGHTS * line_height
    outlines = []
    for top_rule in (r for r in level_rules if r.w >= MIN_RULE_WIDTH_SHARE * page_width):
        below = [r for r in level_rules if r.y > top_rule.bottom and r.x > top_rule.x - max_offset
                 and r.right < top_rule.right + max_offset]
        head_rule = next((r for r in below if r.w >= MIN_HEAD_RULE_WIDTH_SHARE * top_rule.w
                          and MIN_MAX_HEAD_LINE_HEIGHTS[0] * line_height < r.y - top_rule.bottom), None)
        if head_rule is None or head_rule.y - top_rule.bottom > MIN_MAX_HEAD_LINE_HEIGHTS[1] * line_height:
            continue
        frame_rules = [r for r in level_rules if r.y > head_rule.bottom + line_height
                       and abs(r.x - top_rule.x) < max_offset and abs(r.right - top_rule.right) < max_offset]
        if frame_rules:
            outlines.append([top_rule, head_rule, *frame_rules])
    return outlines


def _build_level_ruled_grid(ink: np.ndarray, outline: list[Box], rules: list[Box], line_height: float) -> Grid | None:
    """The table that begins at the outline's first rule; it goes on over a rule between two groups of rows as long as
    the strips between its columns do."""
    top_rule, head_rule, *lower_rules = outline
    pieces, strips, bottom = None, [], 0
    for lower_rule in lower_rules:
        area = Box(top_rule.x, head_rule.bottom + 1, top_rule.w, lower_rule.y - head_rule.bottom - 2)
        if area.h < MIN_BODY_LINE_HEIGHTS * line_height:
            continue
        longer_pieces = _find_entries(ink, area, rules, line_height)
        longer_strips = _find_column_strips(ink, longer_pieces, area, rules, line_height)
        if (len(longer_strips) < max(len(strips), MIN_LEVEL_RULED_COLUMNS - 1)
            or strips and _runs_across(longer_pieces[longer_pieces[:, 1] > bottom], strips, line_height)):
            break
        pieces, strips, bottom = longer_pieces, longer_strips, lower_rule.y - 1
    if pieces is None or _has_drawn_shapes(_drop_rule_webs(pieces), line_height):
        return None
    box = Box(top_rule.x, top_rule.bottom + 1, top_rule.w, bottom - top_rule.bottom - 1)
    upright_rules = [_find_broken_rule(ink, box, strip, rules, line_height, MIN_UPRIGHT_RULE_SHARE) for strip in strips]
    cuts = [round(rule.x + rule.w / 2) if rule else _find_widest_gap(pieces, strip)
            for rule, strip in zip(upright_rules, strips)]
    columns = _find_columns_between([(cut, cut) for cut in cuts], box)
    rows = _find_rows(pieces, columns, line_height, ink)
    if len(rows) < MIN_LEVEL_RULED_ROWS or not _are_aligned(pieces, columns, rows, line_height):
        return None
    return Grid(box, columns, rows, round(head_rule.y + head_rule.h / 2), [r for r in upright_rules if r], True)


def _split_side_by_side(ink: np.ndarray, grid: Grid, rules: list[Box], line_height: float) -> list[Grid]:
    """Two tables where the columns come twice, as in a calendar with two months beside each other: their rows are not
    in line. A table whose columns are all about as wide is one. Where one rule was not found, two columns of the one
    are one of the other: that is parted at the same place."""
    found_widths = [end - start for start, end in grid.columns]
    if max(found_widths) < MIN_WIDEST_COLUMN_RATIO * min(found_widths):
        return [grid]
    is_rule_lacking = len(grid.columns) % 2 == 1
    all_columns = _part_unruled_column(grid.columns, line_height) if is_rule_lacking else grid.columns
    half = len(all_columns) // 2
    widths = np.array([end - start for start, end in all_columns], float)
    if (len(widths) % 2 or half < (MIN_REPEATED_COLUMNS_WITHOUT_RULE if is_rule_lacking else MIN_REPEATED_COLUMNS)
            or not _are_like_widths(widths[:half], widths[half:], line_height)):
        return [grid]
    halves = []
    for columns in (all_columns[:half], all_columns[half:]):
        left, right = columns[0][0], columns[-1][1]
        body = Box(left, grid.head + 1, right - left, grid.box.bottom - grid.head - 1)
        rows = _find_rows(_find_entries(ink, body, rules, line_height), columns, line_height, ink)
        if len(rows) < MIN_LEVEL_RULED_ROWS:
            return [grid]
        halves.append(Grid(Box(left, grid.box.y, right - left, grid.box.h), columns, rows, grid.head,
                           [r for r in grid.strokes if left < r.x + r.w / 2 <= right], True))
    return halves


def _part_unruled_column(columns: list[tuple[int, int]], line_height: float) -> list[tuple[int, int]]:
    """The columns of two like tables side by side, of which one lacks a rule, with that column parted as in the other;
    as they are where no column can be parted so."""
    half = (len(columns) + 1) // 2  # columns of a whole table; the one that lacks a rule has one less
    for column_idx, (start, end) in enumerate(columns):
        # the first of the same two columns in the other table
        twin_idx = column_idx + half - 1 if column_idx < half - 1 else column_idx - half
        if twin_idx < 0:
            continue
        twin_start, twin_middle, twin_end = columns[twin_idx][0], columns[twin_idx][1], columns[twin_idx + 1][1]
        middle = start + round((end - start) * (twin_middle - twin_start) / (twin_end - twin_start))
        parted = [*columns[:column_idx], (start, middle), (middle, end), *columns[column_idx + 1:]]
        widths = np.array([right - left for left, right in parted], float)
        if _are_like_widths(widths[:half], widths[half:], line_height):
            return parted
    return columns


def _are_like_widths(first: np.ndarray, second: np.ndarray, line_height: float) -> bool:
    """Whether each column of the one is about as wide as its counterpart in the other."""
    return bool((abs(first - second) <= np.maximum(MAX_REPEATED_WIDTH_DIFFERENCE * np.maximum(first, second),
                                                   MAX_REPEATED_WIDTH_OFFSET_LINE_HEIGHTS * line_height)).all())


def _take_head_under_rule(grid: Grid, lines: list[Line], rules: list[Box], line_height: float) -> Grid:
    """The table with the lines between its first row and a level rule above it as its head, when it was found without
    one."""
    if grid.head > grid.box.y:
        return grid
    margin = MAX_RULE_END_OFFSET_LINE_HEIGHTS * line_height
    above = [r for r in rules if r.w > MIN_RULE_LENGTH_RATIO * r.h and r.x < grid.box.x + margin
             and r.right > grid.box.right - margin and r.w < grid.box.w + 4 * margin
             and MIN_MAX_HEAD_LINE_HEIGHTS[0] * line_height < grid.box.y - r.bottom
             < MIN_MAX_HEAD_LINE_HEIGHTS[1] * line_height]
    if not above:
        return grid
    rule = max(above, key=lambda r: r.y)
    if not any(rule.bottom < ln.box.y + ln.box.h / 2 < grid.box.y for ln in lines):
        return grid
    left, right = min(rule.x, grid.box.x), max(rule.right, grid.box.right)
    box = Box(left, rule.bottom + 1, right - left, grid.box.bottom - rule.bottom - 1)
    columns = [(left, grid.columns[0][1]), *grid.columns[1:-1], (grid.columns[-1][0], right)]
    return replace(grid, box=box, columns=columns, head=grid.box.y)


def _find_entries(ink: np.ndarray, area: Box, rules: list[Box], line_height: float) -> np.ndarray:
    """The pieces of print in an area that are no part of an upright rule."""
    _, pieces, is_entry, _ = extract_print(ink, area, [], rules, line_height)
    is_level_rule = ((pieces[:, 3] < MAX_LEVEL_PIECE_HEIGHT_LINE_HEIGHTS * line_height)
                     & (pieces[:, 2] > MIN_LEVEL_PIECE_WIDTH_LINE_HEIGHTS * line_height))
    return pieces[is_entry & ~is_level_rule & ~_is_rule_piece(pieces, line_height)]


def _find_column_strips(ink: np.ndarray, pieces: np.ndarray, area: Box, rules: list[Box],
                        line_height: float) -> list[tuple[int, int]]:
    """The upright strips, between the first and the last print, that hardly a row has print in: wide ones, and those
    with an upright rule."""
    row_count = int(np.ceil(area.h / line_height))
    piece_rows = np.clip(((pieces[:, 1] + pieces[:, 3] / 2 - area.y) / line_height).astype(int), 0, row_count - 1)
    is_printed = np.zeros((row_count, area.w + 1), bool)
    for row, (x, _, w, _, _) in zip(piece_rows, pieces):
        is_printed[row, max(x - area.x, 0):x + w - area.x] = True
    printed_row_count = np.count_nonzero(is_printed.any(axis=1))
    is_free = is_printed.sum(axis=0) <= max(1, MAX_STRIP_CROSSING_ROW_SHARE * printed_row_count)
    edges = np.flatnonzero(np.diff(np.concatenate(([False], is_free, [False])).astype(np.int8)))
    strips: list[tuple[int, int]] = []
    is_letter = pieces[:, 3] >= MIN_LETTER_HEIGHT_LINE_HEIGHTS * line_height
    middles = pieces[:, 0] + pieces[:, 2] / 2
    for start, end in zip(edges[::2] + area.x, edges[1::2] + area.x):
        if end - start < MIN_COLUMN_STRIP_LINE_HEIGHTS * line_height:
            continue
        if strips and len(set(piece_rows[is_letter & (middles > strips[-1][1]) & (middles < start)])
                          ) < MIN_COLUMN_FILL_SHARE * printed_row_count:
            strips[-1] = strips[-1][0], int(end)  # crumbs of a rule between them, or an entry or two
        else:
            strips.append((int(start), int(end)))
    return [strip for strip in strips if strip[0] > area.x and strip[1] < area.right
            and (strip[1] - strip[0] >= MIN_BARE_STRIP_LINE_HEIGHTS * line_height
                 or _find_broken_rule(ink, area, strip, rules, line_height, MIN_RULE_IN_STRIP_SHARE) is not None)]


def _runs_across(pieces: np.ndarray, strips: list[tuple[int, int]], line_height: float) -> bool:
    """Whether what follows a table's last rule is a title over its columns: a third of its lines, or more, have print
    in several of the strips."""
    lines: dict[int, set[int]] = defaultdict(set)
    for x, y, w, h, _ in pieces:
        crossed = lines[round((y + h / 2) / line_height)]
        crossed.update(idx for idx, (start, end) in enumerate(strips) if x < end and x + w > start)
    crossing_count = sum(len(crossed) > 1 for crossed in lines.values())
    return crossing_count >= max(1, MIN_TITLE_LINES_SHARE * len(lines))


def _find_widest_gap(pieces: np.ndarray, strip: tuple[int, int]) -> int:
    """The middle of the widest part of a strip that no print stands in."""
    near = pieces[(pieces[:, 0] < strip[1]) & (pieces[:, 0] + pieces[:, 2] > strip[0])]
    gaps = _find_empty_strips(near, *strip, 1)
    return round(sum(max(gaps, key=lambda gap: gap[1] - gap[0])) / 2) if gaps else round(sum(strip) / 2)


def _find_broken_rule(ink: np.ndarray, box: Box, strip: tuple[int, int], rules: list[Box], line_height: float,
                      min_share: float) -> Box | None:
    """The upright rule in a strip between columns, whole, where the scan kept pieces of it over this share of the
    height."""
    pieces = extract_print(ink, Box(strip[0], box.y, strip[1] - strip[0], box.h), [], [r for r in rules if r.w > r.h],
                                 line_height)[1][1:]
    pieces = pieces[_is_rule_piece(pieces, line_height)]
    if pieces[:, 3].sum() < min_share * box.h:
        return None
    width = round(pieces[:, 4].sum() / pieces[:, 3].sum())  # its boxes are wider where it leans
    middle = statistics.median(np.repeat(pieces[:, 0] + pieces[:, 2] / 2, pieces[:, 3]).tolist())
    top, bottom = int(pieces[:, 1].min()), int((pieces[:, 1] + pieces[:, 3]).max())
    return Box(round(middle - width / 2), top, max(width, 1), bottom - top)


def _drop_rule_webs(pieces: np.ndarray) -> np.ndarray:
    """The pieces without rules that hang together with others."""
    return pieces[pieces[:, 4] >= MIN_DRAWING_INK_SHARE * pieces[:, 2] * pieces[:, 3]]


def _is_rule_piece(pieces: np.ndarray, line_height: float) -> np.ndarray:
    """Which pieces (x, y, w, h and ink) are what is left of an upright rule, with the ends of level ones across it."""
    width, height = pieces[:, 2] / line_height, pieces[:, 3] / line_height
    stroke_width = pieces[:, 4] / np.maximum(pieces[:, 2] + pieces[:, 3], 1) / line_height
    is_crossing = ((np.maximum(width, height) > MIN_RULE_CROSSING_SIZE_LINE_HEIGHTS)
                   & (stroke_width < MAX_RULE_CROSSING_STROKE_LINE_HEIGHTS))
    is_thin = (width <= MAX_RULE_PIECE_WIDTH_LINE_HEIGHTS) & ((height >= MIN_RULE_PIECE_ASPECT_RATIO * width)
                                                              | (height < MAX_RULE_CRUMB_HEIGHT_LINE_HEIGHTS))
    return is_thin | is_crossing | (height > MIN_LONG_RULE_PIECE_LINE_HEIGHTS) & (
        width < MAX_LONG_RULE_PIECE_WIDTH_LINE_HEIGHTS + MAX_STROKE_LEAN_RATIO * height)


def _count_columns_side_by_side(grids: list[Grid]) -> int:
    """The most columns that a level line crosses in these tables together."""
    return max((sum(len(other.columns) for other in grids if other.box.y <= grid.box.y + 1 < other.box.bottom)
                for grid in grids), default=0)


def _measure_overlap(a: Box, b: Box) -> int:
    """Pixels that both boxes cover."""
    return max(min(a.right, b.right) - max(a.x, b.x), 0) * max(min(a.bottom, b.bottom) - max(a.y, b.y), 0)
