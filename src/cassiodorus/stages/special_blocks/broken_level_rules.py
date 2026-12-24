"""Level rules between the rows of a table of which the scan kept crumbs.

A thin rule between two groups of rows comes out of a faint scan as dots and dashes in most columns, which look like a
row of their own, or stand in the row above or below, over or under all of its letters. They are taken out of the
table's rows, and the rule is measured by them to be drawn whole."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cassiodorus.shared.model import Box, Rule
from .table_grid import Grid, extract_print

MAX_CRUMB_HEIGHT_LINE_HEIGHTS = 0.4  # letters are higher
MAX_EDGE_CRUMB_HEIGHT_LINE_HEIGHTS = 0.25  # height of crumbs in a row of letters: a rule's, not a dash's or an accent's
MIN_CRUMBLED_COLUMNS = 3  # columns that hold crumbs alone in the row of a rule...
MIN_CRUMBLED_COLUMNS_RATIO = 2.0  # ...and times as many as hold a letter of the next row, cut off by its height...
MAX_DISTANCE_TO_ROW_PITCHES = 0.6  # ...which is then this near, in distances between rows: a row of dashes is not
MIN_DRAWN_RULE_SHARE = 0.15  # share of the table's width that crumbs cover if the rule is drawn
MIN_CRUMBLED_SPAN_SHARE = 0.7  # crumbs spread over this share of its width show a rule over all of it, others their own
MIN_RULE_THICKNESS_PX = 2


def part_broken_level_rules(grid: Grid, ink: np.ndarray, rules: list[Box],
                            line_height: float) -> tuple[Grid, list[Box], list[Rule]]:
    """The table without rows that are remains of level rules, each crumb of these, and the rules to draw."""
    if len(grid.rows) < 3:
        return grid, [], []
    _, pieces, is_entry, is_dot = extract_print(ink, grid.box, grid.strokes, rules, line_height)
    pieces = pieces[is_entry | is_dot]
    middles = [(top + bottom) / 2 for top, bottom in grid.rows]
    pitch = float(np.median(np.diff(middles)))
    rows, remains, broken_rules = [], [], []
    for row_idx, row in enumerate(grid.rows):
        crumbs = _find_crumbs(pieces, row, grid.columns, line_height,
                              min(abs(middle - middles[row_idx]) for middle_idx, middle in enumerate(middles)
                                  if middle_idx != row_idx) < MAX_DISTANCE_TO_ROW_PITCHES * pitch)
        if crumbs is None:
            # what the table's box cuts off is print of the lines above and below it
            is_whole = (pieces[:, 1] > grid.box.y) & (pieces[:, 1] + pieces[:, 3] < grid.box.bottom)
            letter_row, edge_crumbs = _part_from_edges(pieces[is_whole], row, grid.columns, line_height,
                                                       MIN_DRAWN_RULE_SHARE * grid.box.w)
            rows.append(letter_row)
            for crumbs in edge_crumbs:
                remains += [Box(*map(int, crumb[:4])) for crumb in crumbs]
                broken_rules.append(_measure_rule(crumbs, grid.box))
            continue
        remains += [Box(*map(int, crumb[:4])) for crumb in crumbs]
        if crumbs[:, 2].sum() >= MIN_DRAWN_RULE_SHARE * grid.box.w:
            broken_rules.append(_measure_rule(crumbs, grid.box))
    return replace(grid, rows=rows), remains, broken_rules


def _find_crumbs(pieces: np.ndarray, row: tuple[int, int], columns: list[tuple[int, int]], line_height: float,
                 is_near_another: bool) -> np.ndarray | None:
    """The crumbs in a row that is a rule's; None for one of the table's own."""
    middle_y = pieces[:, 1] + pieces[:, 3] / 2
    row_pieces = pieces[(middle_y >= row[0]) & (middle_y <= row[1])]
    is_crumb = row_pieces[:, 3] <= MAX_CRUMB_HEIGHT_LINE_HEIGHTS * line_height
    middle_x = row_pieces[:, 0] + row_pieces[:, 2] / 2
    column_ids = np.searchsorted([right for _, right in columns], middle_x, side="right")
    letter_columns = set(column_ids[~is_crumb].tolist())
    crumb_columns = set(column_ids[is_crumb].tolist()) - letter_columns
    if (len(crumb_columns) < MIN_CRUMBLED_COLUMNS
        or letter_columns and (not is_near_another
                               or len(crumb_columns) < MIN_CRUMBLED_COLUMNS_RATIO * len(letter_columns))):
        return None
    return row_pieces[is_crumb]


def _part_from_edges(pieces: np.ndarray, row: tuple[int, int], columns: list[tuple[int, int]], line_height: float,
                     min_width: float) -> tuple[tuple[int, int], list[np.ndarray]]:
    """The row without the rules at its edges, and the crumbs of each: thin ones that stand over all letters of their
    columns, or under them, and cover so much of the width together."""
    middle_y = pieces[:, 1] + pieces[:, 3] / 2
    row_pieces = pieces[(middle_y >= row[0]) & (middle_y <= row[1])]
    is_letter = row_pieces[:, 3] > MAX_CRUMB_HEIGHT_LINE_HEIGHTS * line_height
    if not is_letter.any():
        return row, []
    is_thin = row_pieces[:, 3] <= MAX_EDGE_CRUMB_HEIGHT_LINE_HEIGHTS * line_height
    tops, bottoms = row_pieces[:, 1], row_pieces[:, 1] + row_pieces[:, 3]
    middle_x = row_pieces[:, 0] + row_pieces[:, 2] / 2
    column_ids = np.searchsorted([right for _, right in columns], middle_x, side="right")
    letters_top = np.full(len(columns) + 1, np.median(tops[is_letter]))  # where a column has no letters in this row
    letters_bottom = np.full(len(columns) + 1, np.median(bottoms[is_letter]))
    for column_idx in np.unique(column_ids[is_letter]):
        letters_top[column_idx] = tops[is_letter & (column_ids == column_idx)].min()
        letters_bottom[column_idx] = bottoms[is_letter & (column_ids == column_idx)].max()
    top, bottom, edge_crumbs = *row, []
    for is_above in (True, False):
        is_crumb = is_thin & (bottoms <= letters_top[column_ids] if is_above else tops >= letters_bottom[column_ids])
        if (row_pieces[is_crumb, 2].sum() < min_width
                or len(np.unique(column_ids[is_crumb])) < MIN_CRUMBLED_COLUMNS):
            continue
        edge_crumbs.append(row_pieces[is_crumb])
        if is_above:
            top = int(tops[~is_crumb].min())
        else:
            bottom = int(bottoms[~is_crumb].max())
    return (top, bottom), edge_crumbs


def _measure_rule(crumbs: np.ndarray, area: Box) -> Rule:
    """The rule that runs through the crumbs, and leans as they do: over the table's width, or as far as they go."""
    x, y = crumbs[:, 0] + crumbs[:, 2] / 2, crumbs[:, 1] + crumbs[:, 3] / 2
    slope, y0 = np.polyfit(x - area.x, y, 1, w=np.sqrt(crumbs[:, 2]))
    thickness = max(float(np.average(crumbs[:, 4] / crumbs[:, 2], weights=crumbs[:, 2])), MIN_RULE_THICKNESS_PX)
    start, end = float(crumbs[:, 0].min()), float((crumbs[:, 0] + crumbs[:, 2]).max())
    if end - start >= MIN_CRUMBLED_SPAN_SHARE * area.w:
        start, end = float(area.x), float(area.right)
    return Rule(start, float(y0 + slope * (start - area.x)), end, float(y0 + slope * (end - area.x)), thickness)
