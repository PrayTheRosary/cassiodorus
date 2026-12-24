"""Tables between level rules, with their upright rules broken or gone (special_blocks/level_ruled_tables.py)."""

import unittest
from dataclasses import replace

import numpy as np

from cassiodorus.shared.model import Box, Line, Word
from cassiodorus.stages.special_blocks.level_ruled_tables import add_level_ruled_tables
from cassiodorus.stages.special_blocks.table_grid import Grid

LINE_HEIGHT = 40
LETTER_WIDTH, LETTER_GAP, LETTER_HEIGHT = 10, 4, 20


class Sheet:
    """A page of block letters."""

    def __init__(self) -> None:
        self.ink = np.zeros((1600, 1200), bool)
        self.rules: list[Box] = []
        self.lines: list[Line] = []

    def draw_level_rule(self, y: int, x0: int = 100, x1: int = 1100) -> None:
        self.ink[y:y + 4, x0:x1] = True
        self.rules.append(Box(x0, y, x1 - x0, 4))

    def draw_upright_pieces(self, x: int, y0: int, y1: int, share: float) -> None:
        """An upright rule of which this share is left, in pieces a row apart."""
        for y in range(y0, y1, LINE_HEIGHT):
            self.ink[y:y + round(share * LINE_HEIGHT), x:x + 3] = True

    def write(self, text: str, x: int, y: int) -> None:
        words, word_x = [], x
        for part in text.split():
            for letter_idx in range(len(part)):
                left = word_x + letter_idx * (LETTER_WIDTH + LETTER_GAP)
                self.ink[y:y + LETTER_HEIGHT, left:left + LETTER_WIDTH] = True
            width = len(part) * (LETTER_WIDTH + LETTER_GAP) - LETTER_GAP
            words.append(Word(part, Box(word_x, y, width, LETTER_HEIGHT)))
            word_x += width + 14
        self.lines.append(Line(f"l{len(self.lines)}", Box(x, y, words[-1].box.right - x, LETTER_HEIGHT), words))

    def write_rows(self, columns: dict[int, list[str]], y0: int, row_count: int) -> None:
        """At each x the texts in turn, a row each."""
        for row_idx in range(row_count):
            for x, texts in columns.items():
                if text := texts[row_idx % len(texts)]:
                    self.write(text, x, y0 + row_idx * LINE_HEIGHT)

    def find(self, grids: tuple[Grid, ...] = ()) -> list[Grid]:
        return add_level_ruled_tables(list(grids), self.ink, self.lines, self.rules, LINE_HEIGHT)


def _draw_feasts(row_count: int = 20) -> Sheet:
    """A head and five columns between rules; the upright rules after the first and the second column are broken."""
    sheet = Sheet()
    for y in (100, 180, 200 + row_count * LINE_HEIGHT):
        sheet.draw_level_rule(y)
    for x in (120, 300, 500, 700, 900):
        sheet.write("caput", x, 130)
    sheet.write_rows({120: ["16", "5", ""], 300: ["d", "c", "f"], 500: ["18", "19"], 700: ["4 Nov", "5", "6"],
                      900: ["22", "23"]}, 210, row_count)
    sheet.draw_upright_pieces(230, 104, 200 + row_count * LINE_HEIGHT, 0.5)
    sheet.draw_upright_pieces(400, 184, 200 + row_count * LINE_HEIGHT, 0.15)
    return sheet


class LevelRuledTableTest(unittest.TestCase):
    def test_a_table_with_broken_upright_rules(self):
        grid, = _draw_feasts().find()
        self.assertEqual((len(grid.columns), len(grid.rows)), (5, 20))
        self.assertEqual((grid.box.x, grid.box.y, grid.box.right, grid.head), (100, 105, 1100, 182))
        rule, = grid.strokes  # the one of which half is left, whole
        self.assertEqual((rule.x, rule.w), (230, 3))
        self.assertLess(rule.y, 160)
        self.assertGreater(rule.h, 800)
        self.assertEqual(grid.columns[0], (100, 232))

    def test_a_day_and_its_month_are_one_entry(self):
        """The space between "4" and "Nov" is empty in every row, but narrow, and no rule stands in it."""
        sheet = _draw_feasts()
        self.assertTrue(any(start < 700 and end > 760 for start, end in sheet.find()[0].columns))
        sheet.draw_upright_pieces(720, 184, 1000, 0.5)
        self.assertEqual(len(sheet.find()[0].columns), 6)

    def test_running_text_in_columns_is_no_table(self):
        sheet = Sheet()
        for y in (100, 180, 1100):
            sheet.draw_level_rule(y)
        sheet.write_rows({120: ["eorum adversus nos in"], 480: ["adversus eorum in nos"],
                          840: ["in nos eorum adversus"]}, 210, 20)
        self.assertEqual(sheet.find(), [])
        narrow = Sheet()
        for y in (100, 180, 1100):
            narrow.draw_level_rule(y)
        narrow.write_rows({x: ["eorum in no", "in eorum no"] for x in (110, 310, 510, 710, 910)}, 210, 20)
        self.assertEqual(narrow.find(), [])

    def test_an_entry_or_two_beside_a_column_are_no_column(self):
        sheet = _draw_feasts(30)
        sheet.write("xxv", 420, 610)
        sheet.write("xxv", 420, 650)
        self.assertEqual(len(sheet.find()[0].columns), 5)

    def test_rules_that_hang_together_are_no_picture(self):
        sheet = _draw_feasts()
        for y in (237, 877):
            sheet.ink[y:y + 3, 230:633] = True
        for x in (230, 630):
            sheet.ink[237:880, x:x + 3] = True
        self.assertEqual([len(g.columns) for g in sheet.find()], [5])

    def test_a_picture_is_no_table(self):
        sheet = _draw_feasts()
        sheet.ink[600:760, 620:680] = sheet.ink[600:760, 420:480] = True
        sheet.ink[400:560, 1000:1090] = True
        self.assertEqual(sheet.find(), [])

    def test_three_columns_may_be_the_pages(self):
        sheet = Sheet()
        for y in (100, 180, 1100):
            sheet.draw_level_rule(y)
        sheet.write_rows({120: ["Abel", "Noe"], 480: ["Agnes", "Anna"], 840: ["Joseph", "Lucas"]}, 210, 20)
        self.assertEqual(sheet.find(), [])

    def test_a_table_goes_on_over_a_rule_but_not_over_a_title(self):
        for title, row_count in ((None, 32), ("tabula paschalis nova reformata et correcta sanctorum", 20)):
            sheet = _draw_feasts()
            if title:
                sheet.write(title, 250, 1040)
                sheet.draw_level_rule(1100)
            else:
                sheet.write_rows({120: ["16"], 300: ["d"], 500: ["18"], 700: ["4"], 900: ["22"]}, 1020, 12)
                sheet.draw_level_rule(1520)
            grid, = sheet.find()
            self.assertEqual(len(grid.rows), row_count, title)

    def test_two_months_side_by_side_are_two_tables(self):
        sheet = Sheet()
        for y in (100, 180, 1120):
            sheet.draw_level_rule(y)
        for x, first_y in ((110, 210), (610, 226)):  # their rows are not in line
            sheet.write_rows({x: ["xv", "iv"], x + 70: ["g", "d"], x + 130: ["18", "19"],
                              x + 200: ["Cyrilli", "Benedicti", "Joseph"]}, first_y, 20)
            for rule_x in (x + 48, x + 108, x + 180):
                sheet.draw_upright_pieces(rule_x, 184, 1100, 0.6)
        sheet.draw_upright_pieces(590, 184, 1100, 0.6)
        first, second = sorted(sheet.find(), key=lambda g: g.box.x)
        self.assertEqual([(len(g.columns), len(g.rows)) for g in (first, second)], [(4, 20), (4, 20)])
        self.assertEqual(first.box.right, second.box.x)
        self.assertEqual([len(g.strokes) for g in (first, second)], [4, 3])

    def test_two_months_found_as_one_table_by_their_upright_rules_are_parted(self):
        edges = {x: [x, x + 48, x + 108, x + 180, x + 480] for x in (110, 590)}
        for second_y, missing_edge in ((226, None), (226, 218), (226, 698), (226, 638), (210, None), (210, 158)):
            sheet = Sheet()
            for x, first_y in ((110, 210), (590, second_y)):
                sheet.write_rows({x + 4: ["xv", "iv"], x + 62: ["g", "d"], x + 118: ["18", "19"],
                                  x + 200: ["Cyrilli", "Benedicti", "Joseph"]}, first_y, 20)
            xs = [x for x in sorted({*edges[110], *edges[590]}) if x != missing_edge]
            rows = [(210 + 40 * n, 236 + 40 * n) for n in range(20)]
            grid = Grid(Box(110, 100, 960, 930), list(zip(xs, xs[1:])), rows, 182, [Box(x, 100, 3, 930) for x in xs],
                        True)
            grids = sorted(sheet.find((grid,)), key=lambda g: g.box.x)
            self.assertEqual([(len(g.columns), len(g.rows)) for g in grids], [(4, 20), (4, 20)], missing_edge)
            for grid, x in zip(grids, (110, 590)):
                self.assertEqual([start for start, _ in grid.columns], edges[x][:4], missing_edge)

    def test_the_way_that_sees_more_columns_is_taken(self):
        sheet = _draw_feasts()
        whole = Box(100, 105, 1000, 890)

        def make(column_count: int, box: Box = whole) -> Grid:
            width = box.w // column_count
            return Grid(box, [(box.x + n * width, box.x + (n + 1) * width) for n in range(column_count)],
                        [(210 + 40 * n, 230 + 40 * n) for n in range(20)], 182)

        fine = replace(make(6), strokes=[Box(230, 105, 3, 890)])
        self.assertEqual(sheet.find((fine,)), [fine])
        self.assertEqual([len(g.columns) for g in sheet.find((make(6),))], [5])  # without the printed rule
        self.assertEqual([len(g.columns) for g in sheet.find((make(3, Box(100, 105, 1000, 390)),
                                                                   make(4, Box(100, 500, 1000, 480))))], [5])
        larger = make(6, Box(0, 0, 1200, 1500))  # of which this one would be a part
        self.assertEqual(sheet.find((larger,)), [larger])

    def test_a_table_found_without_its_head_takes_the_one_under_the_rule(self):
        sheet = _draw_feasts()
        del sheet.rules[1]  # not found: the rule under the head
        grid = Grid(Box(112, 200, 960, 800), [(112, 400), (400, 1072)], [(210, 230)], 200)
        found, = sheet.find((grid,))
        self.assertEqual((found.box.x, found.box.y, found.box.right, found.head), (100, 105, 1100, 200))
        self.assertEqual(found.columns, [(100, 400), (400, 1100)])
        sheet.lines = [line for line in sheet.lines if line.box.y > 200]
        self.assertEqual(sheet.find((grid,)), [grid])  # nothing is printed there


if __name__ == "__main__":
    unittest.main()
