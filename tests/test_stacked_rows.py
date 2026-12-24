"""Rows of print in one block (special_blocks/stacked_rows.py), and which of them the second reader is asked for."""

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Line, Region, RegionType, Word
from cassiodorus.stages.complete_read.isolated_unread import select_lines_to_ask
from cassiodorus.stages.special_blocks.stacked_rows import find_stacked_rows

LINE_HEIGHT = 48.0


def _draw_row(ink: np.ndarray, top: int, x_height: int = 24, tail_count: int = 4) -> None:
    """Letters of an x-height from the row `top`, their feet and heads denser than their middles; every so many have a
    head and a tail that reach towards the next rows."""
    for letter_idx, x in enumerate(range(20, ink.shape[1] - 20, x_height)):
        ink[top:top + x_height, x:x + x_height // 3] = True
        for y in (top, top + x_height - 4):
            ink[y:y + 4, x:x + x_height - 5] = True
        if letter_idx % tail_count == 0:
            ink[max(top - 13, 0):top + x_height + 13, x:x + 5] = True


class RowsTest(unittest.TestCase):
    def test_two_rows_with_tails_between_them(self):
        ink = np.zeros((110, 700), bool)
        _draw_row(ink, 16)
        _draw_row(ink, 65)
        rows = find_stacked_rows(ink, LINE_HEIGHT)
        self.assertEqual(len(rows), 2)
        self.assertTrue(40 <= rows[0][1] <= 65 and 40 <= rows[1][0] <= 65, rows)
        self.assertEqual((rows[0][0], rows[1][1]), (3, 102), "without the paper around them")

    def test_large_type_is_one_row(self):
        ink = np.zeros((130, 700), bool)
        _draw_row(ink, 15, x_height=95)
        self.assertEqual(len(find_stacked_rows(ink, LINE_HEIGHT)), 1)

    def test_dirt_is_no_row(self):
        ink = np.zeros((130, 700), bool)
        _draw_row(ink, 16)
        ink[100:104, 300:330] = True
        self.assertEqual(len(find_stacked_rows(ink, LINE_HEIGHT)), 1)

    def test_no_ink_no_row(self):
        self.assertEqual(find_stacked_rows(np.zeros((90, 100), bool), LINE_HEIGHT), [])


class AskedRowsTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((400, 900), bool)
        for top in (16, 65, 114):
            _draw_row(self.ink[100:250, 50:750], top)
        self.region = Region("r", RegionType.TEXT, Box(50, 100, 700, 150), [], 0, fallback_image="")

    def test_each_row_by_itself(self):
        rows = select_lines_to_ask(self.region, None, LINE_HEIGHT, self.ink, self.ink)
        self.assertEqual([row.id for row in rows], ["r-l0-row0", "r-l0-row1", "r-l0-row2"])
        self.assertTrue(all(row.box.x == 50 and row.box.w == 700 and 35 <= row.box.h <= 60 for row in rows))

    def test_a_row_that_another_block_holds_is_not_asked_for(self):
        free_ink = self.ink.copy()
        free_ink[150:200] = False
        rows = select_lines_to_ask(self.region, None, LINE_HEIGHT, self.ink, free_ink)
        self.assertEqual([row.id for row in rows], ["r-l0-row0", "r-l0-row2"])

    def test_the_first_readers_line_over_several_rows(self):
        line = Line("l1", self.region.box, [Word("nera", Box(60, 160, 90, 40), 0.3)])
        read = Region("r", RegionType.TEXT, self.region.box, [line], 0)
        rows = select_lines_to_ask(self.region, read, LINE_HEIGHT, self.ink, self.ink)
        self.assertEqual([(row.id, row.words) for row in rows], [(f"l1-row{i}", []) for i in range(3)])
        single = Line("l2", Box(50, 105, 700, 45), [Word("nera", Box(60, 105, 90, 40), 0.3)])
        read = Region("r", RegionType.TEXT, self.region.box, [single], 0)
        self.assertEqual(select_lines_to_ask(self.region, read, LINE_HEIGHT, self.ink, self.ink), [single])


if __name__ == "__main__":
    unittest.main()
