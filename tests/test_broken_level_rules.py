"""Level rules in a table of which the scan kept crumbs (special_blocks/broken_level_rules.py)."""

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Rule
from cassiodorus.stages.special_blocks.broken_level_rules import part_broken_level_rules
from cassiodorus.stages.special_blocks.table_grid import Grid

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

    def test_crumbs_that_stand_in_a_row_of_letters_are_taken_out_of_it(self):
        for letters_top, dashes_top in ((114, 100), (100, 135)):
            self.rows, self.ink[:] = [], False
            for top, marks in ((20, "xxxxxx"), (60, "xxxxxx"), (letters_top, "xx xxx"), (dashes_top, "------")):
                self._write_row(top, marks)
            self.rows[2:] = [(100, 139)]
            grid, remains, (rule,) = self._part()
            self.assertEqual(grid.rows, [(20, 45), (60, 85), (letters_top, letters_top + 25)])
            self.assertEqual((len(remains), rule.x0, rule.x1, rule.thickness), (6, 0, 600, 4))
            self.assertAlmostEqual(rule.y0, dashes_top + 2, delta=0.1)

    def test_a_rule_over_a_row_that_leans_with_it_is_found_whole(self):
        for top, marks, lean in ((20, "xxxxxx", 0), (60, "xxxxxx", 0), (100, "------", 4), (110, "xxxxxx", 4)):
            self._write_row(top, marks, lean)
        self.rows[2:] = [(100, 160)]
        _, remains, (rule,) = self._part()
        self.assertEqual(len(remains), 6)
        self.assertAlmostEqual(rule.y1 - rule.y0, 24, delta=0.5)

    def test_crumbs_in_neighbouring_columns_show_no_rule_beyond_them(self):
        for top, marks in ((20, "xxxxxx"), (60, "xxxxxx"), (100, "   ---"), (114, "xxxxxx")):
            self._write_row(top, marks)
        self.rows[2:] = [(100, 139)]
        rule, = self._part()[2]
        self.assertEqual((rule.x0, rule.x1), (320, 550))

    def test_dashes_dots_and_print_cut_off_are_no_rule_in_a_row(self):
        for marks, dashes_top, box_bottom in (("xx----", 110, 500), ("...   ", 92, 500), ("------", 126, 128)):
            self.rows, self.ink[:] = [], False
            for top, row_marks in ((20, "xxxxxx"), (60, "xxxxxx"), (100, "xx    " if marks[0] == "x" else "xxxxxx")):
                self._write_row(top, row_marks)
            self._write_row(dashes_top, marks.replace("x", " "))
            self.rows[2:] = [(90, 130)]
            grid, remains, rules = self._part(box_bottom)
            self.assertEqual((grid.rows, remains, rules), (self.rows, [], []), marks)

    def _part(self, box_bottom: int = 500) -> tuple[Grid, list[Box], list[Rule]]:
        grid = Grid(Box(0, 0, COLUMN_COUNT * COLUMN_WIDTH, box_bottom), self._columns(), self.rows, 0)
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
