"""Level rules in a table of which the scan kept crumbs (first_read/broken_level_rules.py)."""

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Rule
from cassiodorus.stages.first_read.broken_level_rules import part_broken_level_rules
from cassiodorus.stages.first_read.table_grid import Grid

LINE_HEIGHT = 40
COLUMN_WIDTH = 100
COLUMN_COUNT = 6


class BrokenLevelRuleTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((500, COLUMN_COUNT * COLUMN_WIDTH), bool)
        self.rows: list[tuple[int, int]] = []

    def test_crumbs_between_two_groups_of_rows_are_a_rule(self):
        self._write_row(20, "xxxxxx")
        self._write_row(60, "xxxxxx")
        self._write_row(90, "--.-.-", lean=1)
        self._write_row(110, "xxxxxx")
        grid, remains, (rule,) = self._part()
        self.assertEqual([top for top, _ in grid.rows], [20, 60, 110])
        self.assertEqual((len(remains), remains[0]), (6, Box(20, 90, 30, 4)))  # a crumb each, not the band between
        self.assertEqual((rule.x0, rule.x1), (0, 600))
        self.assertAlmostEqual(rule.y1 - rule.y0, 6, delta=0.5)  # it leans as they do
        self.assertAlmostEqual(rule.y0, 91.7, delta=0.5)
        self.assertAlmostEqual(rule.thickness, 4, delta=0.1)

    def test_a_few_dots_are_dirt_and_no_rule(self):
        for top, marks in ((20, "xxxxxx"), (60, "xxxxxx"), (90, "..  ."), (110, "xxxxxx")):
            self._write_row(top, marks)
        grid, remains, rules = self._part()
        self.assertEqual((len(grid.rows), len(remains), rules), (3, 3, []))

    def test_a_row_with_a_name_and_dashes_stays(self):
        for top, marks in ((20, "xxxxxx"), (60, "x-----"), (100, "xxxxxx"), (140, "xxxxxx")):
            self._write_row(top, marks)
        self.assertEqual(self._part(), (Grid(Box(0, 0, 600, 500), self._columns(), self.rows, 0), [], []))

    def test_letters_cut_off_from_the_next_row_do_not_hide_a_rule(self):
        for top, marks in ((20, "xxxxxx"), (60, "xxxxxx"), (90, "x-----"), (110, " xxxxx"), (150, "xxxxxx")):
            self._write_row(top, marks)
        self.assertEqual(len(self._part()[0].rows), 4)
        self.rows, self.ink[:] = [], False
        for top, marks in ((20, "xxxxxx"), (60, "xxxxxx"), (90, "xxx---"), (110, "xxxxxx"), (150, "xxxxxx")):
            self._write_row(top, marks)
        self.assertEqual(len(self._part()[0].rows), 5)  # as many letters as dashes: a row

    def _part(self) -> tuple[Grid, list[Box], list[Rule]]:
        grid = Grid(Box(0, 0, COLUMN_COUNT * COLUMN_WIDTH, 500), self._columns(), self.rows, 0)
        return part_broken_level_rules(grid, self.ink, [], LINE_HEIGHT)

    def _columns(self) -> list[tuple[int, int]]:
        return [(n * COLUMN_WIDTH, (n + 1) * COLUMN_WIDTH) for n in range(COLUMN_COUNT)]

    def _write_row(self, top: int, marks: str, lean: int = 0) -> None:
        """A letter (x), a dash or a dot in each column; each column's `lean` px lower than the one before."""
        sizes = {"x": (20, 25), "-": (30, 4), ".": (5, 4)}
        for column_idx, mark in enumerate(marks):
            if mark in sizes:
                w, h = sizes[mark]
                x, y = column_idx * COLUMN_WIDTH + 20, top + column_idx * lean
                self.ink[y:y + h, x:x + w] = True
        self.rows.append((top, top + (25 if "x" in marks else 4 + lean * len(marks))))


if __name__ == "__main__":
    unittest.main()
