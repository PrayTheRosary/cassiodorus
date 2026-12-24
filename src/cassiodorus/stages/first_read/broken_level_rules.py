"""Level rules between the rows of a table of which the scan kept crumbs.

A thin rule between two groups of rows comes out of a faint scan as dots and dashes in most columns, which look like a
row of their own. They are taken out of the table's rows, and the rule is measured by them to be drawn whole."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from cassiodorus.shared.model import Box, Rule
from .table_grid import Grid, extract_print

MAX_CRUMB_HEIGHT_LINE_HEIGHTS = 0.4  # letters are higher
MIN_CRUMBLED_COLUMNS = 3  # columns that hold crumbs alone in the row of a rule...
MIN_CRUMBLED_COLUMNS_RATIO = 2.0  # ...and times as many as hold a letter of the next row, cut off by its height...
MAX_DISTANCE_TO_ROW_PITCHES = 0.6  # ...which is then this near, in distances between rows: a row of dashes is not
MIN_DRAWN_RULE_SHARE = 0.15  # share of the table's width that crumbs cover if the rule is drawn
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
            rows.append(row)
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


def _measure_rule(crumbs: np.ndarray, area: Box) -> Rule:
    """The rule over the table's width that runs through the crumbs, and leans as they do."""
    x, y = crumbs[:, 0] + crumbs[:, 2] / 2, crumbs[:, 1] + crumbs[:, 3] / 2
    slope, y0 = np.polyfit(x - area.x, y, 1, w=np.sqrt(crumbs[:, 2]))
    thickness = max(float(np.average(crumbs[:, 4] / crumbs[:, 2], weights=crumbs[:, 2])), MIN_RULE_THICKNESS_PX)
    return Rule(float(area.x), float(y0), float(area.right), float(y0 + slope * area.w), thickness)
