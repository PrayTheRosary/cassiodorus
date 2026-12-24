"""Tables: their rows and columns found, their entries read one by one, set in LaTeX at the printed size."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.model import (Book, Box, Cell, Glyph, Ink, Line, Page, PageImages, Region, RegionType, Rule,
                                      Table, Word, build_book_from_dict, convert_book_to_dict, find_enclosing_box)
from cassiodorus.stages.emit.alto_xml import ALTO_NAMESPACE, convert_page_to_alto
from cassiodorus.stages.emit.table_csv import write_tables
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.special_blocks.page_decoration import find_decoration
from cassiodorus.stages.special_blocks.table_grid import (Grid, _add_missed_rows, _are_aligned, _check_figure_columns,
                                                      _drop_frame_sides, _drop_slivers, _find_number_row_runs,
                                                      _find_rows, _is_first_row_in_head, _join_crossed_columns,
                                                      _join_dash_columns, _join_sparse_columns, assign_rows,
                                                      drop_letter_stems, extract_print, find_tables)
from cassiodorus.stages.special_blocks.rule_measurement import find_printed_rules
from cassiodorus.stages.special_blocks.table_reading import (_cut_letters_between_rows, _drop_specks,
                                                         _drop_stops_before_number, _find_short_rules, _merge_hyphens,
                                                         _read_heading, _split_head, _TablePrint, _turn_back,
                                                         read_tables)
from cassiodorus.stages.structure.page_furniture import mark_furniture
from cassiodorus.stages.structure.reading_order import cut_apart, order_columns

SIZE = 40.0
XS = [100, 400, 540, 680, 820]  # the columns of the tables drawn here
LABELS = ["Wasser", "Fett", "Kali", "Natron", "Summe"]


def _write(image: np.ndarray, text: str, x: int, foot: int) -> Line:
    """Text drawn on the page, and the line a reader would make of it."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(image, text, (x, foot), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    words, at = [], x
    for word in text.split():
        width = cv2.getTextSize(word + " ", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
        words.append(Word(word, Box(at, foot - h - 2, width - 16, h + 6), 0.9))
        at += width
    return Line(f"l{x}-{foot}", Box(x, foot - h - 2, w, h + 6), words)


def _number(row: int, column: int) -> str:
    return f"{row + 1}{column}.{row}"


def _draw(ruled: bool, rows: int = 5, top: int = 300) -> tuple[np.ndarray, list[Line]]:
    """A page with a table in the middle of it: a head and rows of numbers."""
    image = np.full((1200, 1000), 255, np.uint8)
    lines = [_write(image, "running text of the page", 100, 80 + 50 * n) for n in range(3)]
    lines += [_write(image, "running text of the page", 100, 1000 + 50 * n) for n in range(3)]
    for c, name in enumerate(("Ochse", "Kalb", "Schaf")):
        lines.append(_write(image, name, XS[c + 1] + 20, top + 40))
    for r in range(rows):
        foot = top + 110 + 50 * r
        lines.append(_write(image, LABELS[r], 110, foot))
        lines += [_write(image, _number(r, c), XS[c] + 30, foot) for c in (1, 2, 3)]
    if ruled:
        bottom = top + 70 + 50 * rows
        for y in (top, top + 60, bottom):
            image[y:y + 4, XS[0]:XS[-1]] = 0
        for x in XS[1:-1]:
            image[top:bottom, x:x + 3] = 0
    return image, lines


def _rules(image: np.ndarray, lines: list[Line]) -> list[Rule]:
    found = find_decoration(image, SIZE, [], [])
    return find_printed_rules(image < 128, found.rules, found.strokes, [], [ln.box for ln in lines], SIZE)[0]


class _Reader:
    """Reads an entry by where it stands: what was drawn there."""

    def __init__(self, lines: list[Line]) -> None:
        self.lines, self.asked = lines, 0

    def read_entry(self, image, x, y, block=False):
        self.asked += 1
        area = Box(x, y, image.shape[1], image.shape[0])
        words = [w for ln in self.lines for w in ln.words if area.x <= w.box.x + w.box.w / 2 < area.right
                 and area.y <= w.box.y + w.box.h / 2 < area.bottom]
        words = [replace(w, glyphs=[Glyph(c, w.box, 0.9) for c in w.text]) for w in words]
        return [[Line("", area, words)] if words else []]


class GridTest(unittest.TestCase):
    def test_a_ruled_table(self):
        image, lines = _draw(ruled=True)
        grid, = find_tables(image < 128, lines, [r.box for r in _rules(image, lines)], [], SIZE)
        self.assertEqual((len(grid.columns), len(grid.rows), grid.is_ruled), (4, 5, True))
        self.assertTrue(355 <= grid.head <= 370, grid.head)
        for (a, b), (x0, x1) in zip(grid.columns, zip(XS, XS[1:])):
            self.assertTrue(abs(a - x0) <= 5 and abs(b - x1) <= 5, grid.columns)

    def test_a_table_without_rules(self):
        image, lines = _draw(ruled=False)
        grid, = find_tables(image < 128, lines, [], [], SIZE)
        self.assertEqual((len(grid.columns), len(grid.rows), grid.is_ruled), (4, 5, False))
        self.assertTrue(grid.box.y < 320 < grid.head < 390, grid)

    def test_running_text_is_none(self):
        image = np.full((1200, 1000), 255, np.uint8)
        lines = [_write(image, "In the year 1812 there were 14 of them", 100, 80 + 50 * n) for n in range(20)]
        self.assertEqual(find_tables(image < 128, lines, [], [], SIZE), [])

    def test_prices_at_the_end_of_lines_are_none(self):
        image, lines = np.full((1200, 1000), 255, np.uint8), []
        rows = [("born in 1813 and", "7.5", "April", "1876"), ("Novellen 1863", "4.1", "", "4.5"),
                ("Novellen 1864", "", "", "4.5"), ("Spanische 1865", "", "", "4.5"),
                ("Gedichte 1863", "2.8", "Ebda", "6.5")]
        for n, row in enumerate(rows):
            lines += [_write(image, text, x, 300 + 50 * n) for text, x in zip(row, (100, 480, 620, 820)) if text]
        self.assertEqual(find_tables(image < 128, lines, [], [], SIZE), [])  # one of the columns has two entries

    def test_a_number_beside_a_brace_makes_no_row(self):
        def print_(x: int, rows: list[float]) -> list[list[int]]:
            return [[x, round(100 + 50 * r), 60, 24] for r in rows]

        pieces = np.array(print_(100, list(range(6))) + print_(300, [0.5, 2.5, 4, 5]) + print_(500, list(range(6))))
        self.assertEqual(len(_find_rows(pieces, [(80, 250), (250, 450), (450, 600)], SIZE)), 6)

    def test_lines_that_touch_are_rows_beside_numbers_two_lines_apart(self):
        """A calendar's feasts take two lines each, whose letters touch, beside a day of one."""
        days = [(100, 50 + 94 * n, 30, 26, 300) for n in range(8)]
        feasts = [(200, 50 + 94 * n, 300, 73, 9000) for n in range(8)]
        rows = _find_rows(np.array(days + feasts), [(90, 150), (150, 600)], 39)
        self.assertEqual(len(rows), 16)
        spaced_feasts = [(200, y, 30, 26, 300) for _, y, *_ in days]
        self.assertEqual(len(_find_rows(np.array(days + spaced_feasts), [(90, 150), (150, 600)], 39)), 8)

    def test_lines_that_touch_are_parted_where_the_ink_shows_them(self):
        """A note of ten lines, set closer than the days above it; every line's tails reach the tops of the next."""
        ink = np.zeros((1000, 700), bool)
        days = [Box(100, 50 + 47 * n, 30, 26) for n in range(8)]
        for day in days:
            ink[day.y:day.bottom, day.x:day.right] = True
        note_tops = [450 + 42 * n for n in range(10)]
        for top in note_tops:
            for x in range(200, 600, 20):
                ink[top:top + 24, x:x + 14] = True
            ink[top + 24:top + 42, 206:210] = top != note_tops[-1]  # a tail
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink[:, 200:600].astype(np.uint8))
        note = [(x + 200, y, w, h, area) for x, y, w, h, area in stats[1:].tolist()]
        pieces = np.array([(d.x, d.y, d.w, d.h, 300) for d in days] + note)
        columns = [(90, 150), (150, 640)]
        ink[note_tops[4] + 29:note_tops[4] + 37, 212:700] = True  # a rule through the note is no piece, and no line
        rows = _find_rows(pieces, columns, 36, ink)
        self.assertEqual(len(rows), 18)
        for (top, bottom), note_top in zip(rows[8:], note_tops):
            self.assertLess(abs((top + bottom) / 2 - (note_top + 12)), 14)
        self.assertEqual(len(_find_rows(pieces, columns, 36)), 17)  # without the ink the days' distance decides

    def test_lines_that_do_not_touch_are_parted_where_others_do(self):
        """Entries of two lines beside a day each: the distance of the lines is that of those which touch."""
        ink = np.zeros((900, 700), bool)
        entry_tops = [100 + 70 * n for n in range(10)]
        for entry_idx, top in enumerate(entry_tops):
            ink[top:top + 26, 100:130] = True
            for line_top in (top, top + 35):
                for x in range(200, 600, 20):
                    ink[line_top:line_top + 26, x:x + 14] = True
            ink[top + 26:top + 35, 206:210] = entry_idx % 5 > 0  # tails touch the line below, but for two entries
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        rows = _find_rows(stats[1:], [(90, 150), (150, 640)], 40, ink)
        line_tops = [top + y for top in entry_tops for y in (0, 35)]
        self.assertEqual(len(rows), len(line_tops))
        self.assertLess(max(abs(top - line_top) for (top, _), line_top in zip(rows, line_tops)), 10)

    def test_a_column_of_small_letters_is_no_space_between_two_rules(self):
        def make_pieces(letter_height: int) -> np.ndarray:
            return np.array([(x, 100 + 40 * n, 16, letter_height, 200) for n in range(10) for x in (20, 107, 150, 180)])

        columns = [(0, 98), (100, 130), (132, 400)]
        self.assertEqual(_drop_slivers(columns, make_pieces(20), 36), columns)
        self.assertIsNone(_drop_slivers(columns, make_pieces(28), 36))  # wide enough for no letter of this table
        self.assertEqual(_drop_slivers([(0, 98), (100, 102), (104, 400)], make_pieces(20), 36), [(0, 98), (104, 400)])
        self.assertEqual(_drop_slivers(columns, make_pieces(20)[:0], 36), [(0, 98), (132, 400)])

    def test_small_lines_that_touch_in_one_column_are_rows_of_their_own(self):
        """A table of years in small type: 1879 and 1880 touch, and are no taller together than a line of the text."""
        tops = [100 + 26 * n for n in range(8)]
        years = [(100, y, 48, 17, 400) for y in tops[:3] + tops[5:]] + [(100, tops[3], 48, 43, 800)]
        days = [(x, y, 20, 18, 200) for x in (200, 300) for y in tops]
        rows = _find_rows(np.array(years + days), [(90, 180), (180, 280), (280, 400)], 36)
        self.assertEqual(rows, [(y, y + 18) for y in tops])
        # a tall letter beside a dot over its stem, and beside a figure, is no two rows
        entries = [(x, 100 + 50 * n + y, w, h, 100) for n in range(4)
                   for x, y, w, h in ((100, 0, 30, 40), (200, 2, 8, 8), (200, 16, 8, 24), (300, 14, 20, 20))]
        rows = _find_rows(np.array(entries), [(90, 180), (180, 280), (280, 400)], 36)
        self.assertEqual(rows, [(100 + 50 * n, 140 + 50 * n) for n in range(4)])

    def test_a_line_of_a_column_that_shows_no_gap_does_not_join_two_rows(self):
        ink = np.zeros((400, 500), bool)
        tops = [100 + 26 * n for n in range(8)]
        entries = [Box(x, y, 16, 18) for y in tops for x in (200, 220, 240, 300, 320, 340)]
        for entry in entries:
            ink[entry.y:entry.bottom, entry.x:entry.right] = True
        for top in tops[:7]:  # tails between all lines of one column, and all is black between the last two
            ink[top + 18:top + 26, 202:206 if top < tops[6] else 256] = True
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        rows = _find_rows(stats[1:], [(180, 280), (280, 400)], 24, ink)
        self.assertEqual(len(rows), 8)
        self.assertLessEqual(max(abs((a + b) / 2 - y - 9) for (a, b), y in zip(rows, tops)), 2)

    def test_a_line_of_large_type_is_one_row(self):
        """The name of a month over its days."""
        ink = np.zeros((500, 500), bool)
        days = [(200, 200 + 32 * n, 20, 26, 400) for n in range(6)]
        name = [(300, 100, 30, 39, 900), (335, 113, 20, 38, 500), (360, 113, 20, 26, 400), (385, 100, 12, 39, 400)]
        columns = [(180, 280), (280, 480)]
        for shift, row_count in ((0, 7), (30, 8)):  # the last two letters lower: two lines that touch
            print_ = [(x, y + shift * (n > 1), w, h, area) for n, (x, y, w, h, area) in enumerate(name)]
            self.assertEqual(len(_find_rows(np.array(print_ + days), columns, 36, ink)), row_count)
        braces = [(300, 100, 10, 66, 900), (335, 100, 10, 66, 900)]  # say nothing of lines
        self.assertEqual(len(_find_rows(np.array(braces + days), columns, 36, ink)), 8)

    def test_a_word_that_no_row_holds_is_one(self):
        """The end of a feast's name, set lower than its beginning."""
        rows, columns = [(100, 126), (160, 186)], [(180, 280), (280, 480)]
        name = [(300 + 22 * n, 100, 20, 26, 400) for n in range(4)]

        def add(letters: list[tuple[int, ...]], pitch: float = 40) -> list[tuple[int, int]]:
            return _add_missed_rows(rows, np.array(name + letters), columns, pitch, 36)

        end = [(400 + 22 * n, 130, 20, 26, 400) for n in range(3)]
        self.assertEqual(add(end), [(100, 126), (130, 156), (160, 186)])
        self.assertEqual(add(end, pitch=60), rows)  # too near the row above for rows so far apart
        self.assertEqual(add(end[:2]), rows)
        self.assertEqual(add([(x, y - 18, *rest) for x, y, *rest in end]), rows)  # its middle is in the first row
        self.assertEqual(add([(x, y, w, 12, area) for x, y, w, _, area in end]), rows)  # dots and strokes
        rows = [(60, 160), (190, 216)]  # a tall one takes in what is far from its middle
        self.assertEqual(add(end), rows)
        rows = [(100, 126), (160, 186)]
        other_end = [(200 + 22 * n, 131, 20, 26, 400) for n in range(3)]
        self.assertEqual(len(add(end + other_end)), 3)  # one row in two columns

    def test_letters_of_two_rows_that_touch_are_parted(self):
        """The tail of a "p" reaches the "l" under it."""
        def find_parts(rows: list[tuple[int, int]], piece: Box, tail: Box | None) -> list[tuple[int, int]]:
            ink = np.zeros((140, 400), bool)
            for x in range(20, 180, 20):
                ink[24:50, x:x + 14] = True
            ink[piece.y:piece.bottom, piece.x:piece.right] = True
            if tail is not None:
                ink[tail.y:tail.bottom, piece.x:piece.right] = False
                ink[tail.y:tail.bottom, tail.x:tail.right] = True
            grid = Grid(Box(0, 0, 400, 140), [(0, 400)], rows, 0, [], False)
            table_print = _TablePrint(*extract_print(ink, grid.box, [], [], 36), grid.box)
            _cut_letters_between_rows(table_print, grid, 36)
            self.assertEqual(len(table_print.pieces), len(table_print.is_entry))
            self.assertEqual(len(table_print.pieces), len(table_print.is_leader_dot))
            parts = [i for i in np.flatnonzero(table_print.is_entry) if table_print.pieces[i, 0] >= 300]
            for i in parts:
                x, y, w, h, count = table_print.pieces[i]
                self.assertEqual((table_print.mask(i).sum(), table_print.mask(i).shape), (count, (h, w)))
            return sorted((int(table_print.pieces[i, 1]), int(table_print.pieces[i, 3])) for i in parts)

        rows, tail = [(20, 50), (58, 88)], Box(304, 46, 4, 14)
        top, bottom = find_parts(rows, Box(300, 24, 24, 62), tail)
        self.assertEqual((top[0], sum(bottom)), (24, 86))
        self.assertTrue(46 <= sum(top) == bottom[0] <= 60, (top, bottom))
        three_rows = [*rows, (96, 126)]
        self.assertEqual(len(find_parts(three_rows, Box(300, 24, 24, 100), tail)), 2)  # no waist between the lower two
        for name, more_rows, piece, waist in (("no waist", rows, Box(300, 24, 24, 62), None),
                                              ("rows too near", [(20, 70), (30, 80)], Box(300, 24, 24, 62), tail),
                                              ("a tall letter", [(20, 40), (44, 64)], Box(300, 28, 24, 32),
                                               Box(304, 40, 4, 6)),
                                              ("one row", rows[:1], Box(300, 24, 24, 62), tail)):
            self.assertEqual(find_parts(more_rows, piece, waist), [(piece.y, piece.h)], name)

    def test_every_word_goes_to_one_row(self):
        rows = [(100, 140), (125, 165), (200, 230)]  # the first two overlap
        word = [(300, 112, 20, 26, 400), (322, 118, 20, 38, 500), (344, 112, 20, 26, 400)]  # a "p" hangs lower
        self.assertEqual(assign_rows(np.array(word), rows, 36).tolist(), [0, 0, 0])
        lower_word = [(x, y + 14, w, h, area) for x, y, w, h, area in word]  # in both rows, nearer to the second
        self.assertEqual(assign_rows(np.array(lower_word), rows, 36).tolist(), [1, 1, 1])
        next_word = [(x + 90, *rest) for x, *rest in lower_word]
        self.assertEqual(assign_rows(np.array(word + next_word), rows, 36).tolist(), [0, 0, 0, 1, 1, 1])
        dot, accent = (366, 134, 5, 5, 20), (305, 126, 8, 5, 30)
        self.assertEqual(assign_rows(np.array([*word, dot]), rows, 36).tolist(), [0, 0, 0, 0])
        self.assertEqual(assign_rows(np.array([*lower_word, accent]), rows, 36).tolist(), [1, 1, 1, 1])
        far, near = (300, 260, 20, 26, 400), (300, 222, 20, 26, 400)
        self.assertEqual(assign_rows(np.array([far, near]), rows, 36).tolist(), [-1, 2])
        self.assertEqual(assign_rows(np.zeros((0, 5), int), rows, 36).tolist(), [])

    def test_no_touching_line_is_lost_beside_numbers_set_far_apart(self):
        ink = np.zeros((900, 700), bool)
        # the first day stands just above a line, the next one between two
        days = [Box(100, 92 + 60 * n, 30, 26) for n in range(8)]
        note_tops = [100 + 30 * n for n in range(8)]
        for top in note_tops:
            for x in range(200, 600, 20):
                ink[top:top + 20, x:x + 14] = True
            ink[top + 20:top + 30, 206:210] = top != note_tops[-1]
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        pieces = np.array([(d.x, d.y, d.w, d.h, 300) for d in days] + stats[1:].tolist())
        rows = _find_rows(pieces, [(90, 150), (150, 640)], 36, ink)
        edges = [(sum(a) + sum(b)) / 4 for a, b in zip(rows, rows[1:])]  # between the middles of two rows
        self.assertEqual(len({sum(edge < top + 10 for edge in edges) for top in note_tops}), 8, rows)  # each its own

    def test_a_range_is_one_entry(self):
        rows = [[(100, 60, 24), (300, 40, 24), (400, 24, 4), (440, 40, 24)] for _ in range(9)]
        rows[2][2:2] = [(392, 10, 24)]  # the last figure of a long number, over the cut
        pieces = np.array([[x, 100 + 50 * n + (24 - h) // 2, w, h] for n, row in enumerate(rows) for x, w, h in row])
        self.assertEqual(_join_dash_columns([(80, 250), (250, 390), (390, 500)], pieces, SIZE), [(80, 250), (250, 500)])

    def test_a_first_row_without_a_name_is_the_heads(self):
        rows = [(100 + 50 * n, 124 + 50 * n) for n in range(6)]
        pieces = np.array([[100, a, 60, 24] for a, _ in rows[1:]] + [[300, a, 60, 24] for a, _ in rows])
        self.assertTrue(_is_first_row_in_head(rows, pieces, (80, 250), SIZE))
        self.assertFalse(_is_first_row_in_head(rows, np.vstack((pieces, [[100, 100, 60, 24]])), (80, 250), SIZE))

    def _find(self, rows: list[tuple[str, ...]], xs: tuple[int, ...], pitch: int = 50) -> list[tuple[int, int]]:
        """Columns and rows of the tables found where these entries stand; "" leaves a place empty."""
        image, lines = np.full((1200, 1000), 255, np.uint8), []
        for n, row in enumerate(rows):
            lines += [_write(image, text, x, 300 + pitch * n) for text, x in zip(row, xs) if text]
        return [(len(g.columns), len(g.rows)) for g in find_tables(image < 128, lines, [], [], SIZE)]

    def test_a_table_may_hold_words(self):
        rows = [("Crawfurd", "Javanen", "1549"), ("Keppel", "Dayaken", "1574"), ("Wilkes", "Tahitier", "1803"),
                ("Marchand", "Maduresen", "1786"), ("Batare", "Buginesen", "1800")]
        self.assertEqual(self._find(rows, (100, 400, 760)), [(3, 5)])
        # the words follow each other as in a text
        self.assertEqual(self._find([("Crawfurd", b, c) for _, b, c in rows], (100, 248, 760)), [])
        self.assertEqual(self._find([(a, b, "Mm.") for a, b, _ in rows], (100, 400, 760)), [])  # nothing but words
        # a unit close behind its number belongs to it
        self.assertEqual(self._find([(*row, "Mm.") for row in rows], (100, 400, 700, 790)), [(3, 5)])

    def test_a_long_first_entry_does_not_cut_a_table(self):
        rows = [("Wasser", "11.2", "12.3"), ("Fett", "21.2", "22.3"), ("Stoffe ohne", "", ""),
                ("Stickstoff", "31.2", "32.3"), ("Salze", "41.2", "42.3"), ("Summe", "51.2", "52.3")]
        self.assertEqual(self._find(rows, (100, 480, 760), 56), [(3, 6)])

    def test_contents_are_none(self):
        rows = [(f"{n + 1}.", text, f"{17 + 3 * n}") for n, text in enumerate(
            ("Sonnenlicht", "Wasser und Luft", "Niederschlag", "Der Boden", "Verbreitung"))]
        self.assertEqual(self._find(rows, (100, 190, 800)), [])
        self.assertEqual(self._find([(f"{n + 1}{n}7", *r[1:]) for n, r in enumerate(rows)], (100, 230, 800)), [(3, 5)])

    def test_the_numbers_of_a_contents_items_are_no_figures(self):
        image = np.full((1200, 1000), 255, np.uint8)
        rows = [[_write(image, f"{n + 1}.", 100, 300 + 50 * n), _write(image, name, 150, 300 + 50 * n),
                 _write(image, str(107 + n), 800, 300 + 50 * n)]
                for n, name in enumerate(("Hereford", "Devonrace", "Sussexrace", "Shorthorn"))]
        self.assertEqual(_find_number_row_runs([ln for row in rows for ln in row], SIZE), [])

    def test_notes_whose_words_stand_under_each_other_are_none(self):
        rows = [("Kaufbuch", "21", "1777", "176"), ("Kaufbuch", "22", "1787", "161"), ("Kaufbuch", "23", "1793", "288"),
                ("Kaufbuch", "24", "1798", "290")]
        self.assertEqual(self._find(rows, (100, 262, 318, 412)), [])
        self.assertEqual(self._find(rows, (100, 262, 418, 612)), [(4, 4)])

    def test_titles_with_dates_and_prices_are_none(self):
        rows = [("Rom 16 71 1858", "2.8", "3.4"), ("Rom 8 476 1865", "7.5", "4.4"), ("Rom 3 738 1863", "4.1", "4.5"),
                ("Rom 2 209 1895", "6.5", "1.5")]
        self.assertEqual(self._find(rows, (100, 560, 800)), [])
        self.assertEqual(self._find([("Rom ohne Zahlen", *r[1:]) for r in rows], (100, 560, 800)), [(3, 4)])

    def test_the_dots_of_leaders_are_no_columns(self):
        image, lines = np.full((1200, 1000), 255, np.uint8), []
        for n in range(5):
            lines += [_write(image, f"178{n}", 100, 300 + 50 * n), _write(image, f"{n + 1}2", 850, 300 + 50 * n)]
            for x in range(300, 800, 60):
                cv2.circle(image, (x, 296 + 50 * n), 6, 0, -1)
        self.assertEqual(find_tables(image < 128, lines, [], [], SIZE), [])

    def test_a_table_of_words_has_a_column_of_figures(self):
        columns = [(0, 100), (100, 200), (200, 300)]
        for last, found in (("1549", True), ("Mm.", False)):
            run = [[Line("l", Box(0, 0, 9, 9), [Word(t, Box(x, 100 + 50 * n, 60, 24), 0.9) for t, x in (
                ("Keppel", 10), ("Dayaken", 110), (last, 210))])] for n in range(3)]
            self.assertEqual(_check_figure_columns(run, columns), (False, found))

    def test_columns_that_words_run_through_are_one(self):
        lines = [Line(f"l{n}", Box(0, 0, 9, 9), [Word("Abteil", Box(60, 100 + 50 * n, 80, 24), 0.9)]) for n in range(2)]
        columns = [(0, 40), (40, 100), (100, 300)]
        self.assertEqual(_join_crossed_columns(columns, lines, SIZE), [(0, 40), (40, 300)])
        self.assertEqual(_join_crossed_columns(columns, lines[:1], SIZE), columns)  # one entry may be long

    def test_a_few_words_beside_a_column_belong_to_it(self):
        def pieces(x: int) -> np.ndarray:
            full = [(at, 100 + 50 * n, 40, 24, 500) for n in range(5) for at in (10, 380)]
            return np.array(full + [(x, 100, 40, 24, 500)])

        columns = [(0, 60), (60, 350), (350, 500)]
        self.assertEqual(_join_sparse_columns(columns, pieces(60), SIZE), [(0, 350), (350, 500)])
        self.assertEqual(_join_sparse_columns(columns, pieces(320), SIZE), [(0, 60), (60, 500)])
        self.assertEqual(_join_sparse_columns(columns, pieces(200), SIZE), columns)  # a remark of its own

    def test_a_head_with_a_speck_read_as_a_number_is_no_row(self):
        image = np.full((1200, 1000), 255, np.uint8)
        head = [_write(image, t, x, 300) for t, x in (("Pabst", 100), ("Hartmann", 350), ("9", 560), ("Dollond", 700))]
        rows = [[_write(image, t, x, 350 + 50 * n) for t, x in (("Prima", 100), ("8.5", 400), ("9.5", 700))]
                for n in range(4)]
        run, = _find_number_row_runs(head + [ln for row in rows for ln in row], SIZE)
        self.assertEqual(run, rows)

    def test_ditto_marks_stand_where_they_like(self):
        columns, rows = [(0, 100), (100, 300), (300, 400)], [(100 + 50 * n, 124 + 50 * n) for n in range(7)]
        pieces = [(x, y, 60, 24, 500) for y, _ in rows for x in (10, 310)]
        words = [(110, y, 60 + 20 * n, 24, 500) for n, (y, _) in enumerate(rows[:3])]
        dittos = [(150 + 25 * n, y + 14, 12, 8, 60) for n, (y, _) in enumerate(rows[3:])]
        self.assertTrue(_are_aligned(np.array(pieces + words + dittos), columns, rows, SIZE))
        self.assertFalse(_are_aligned(np.array(pieces + words + [(x, y - 14, w, 24, 60) for x, y, w, _, _ in dittos]),
                                      columns, rows, SIZE))

    def test_a_table_stays_in_its_column_of_the_page(self):
        image, lines = np.full((1600, 1700), 255, np.uint8), []
        for n in range(26):
            lines.append(_write(image, "the text runs on beside it here", 60, 100 + 50 * n))
            if not 8 <= n < 14:
                lines.append(_write(image, "the text of the other column too", 900, 100 + 50 * n))
        for r in range(6):
            lines += [_write(image, text, x, 500 + 50 * r) for text, x in (
                (LABELS[r % 5], 900), (_number(r, 1), 1150), (_number(r, 2), 1300), (_number(r, 3), 1450))]
        grid, = find_tables(image < 128, lines, [], [], SIZE)
        self.assertEqual((len(grid.columns), len(grid.rows)), (4, 6))
        self.assertGreater(grid.box.x, 800)

    def test_an_index_in_two_columns_is_no_table(self):
        """A rule parts them, and their lines, a name and a page number, stand on levels of their own."""
        def find(right_entries: tuple[str, ...]) -> list[Grid]:
            image = np.full((1200, 1000), 255, np.uint8)
            image[80:1130, 499:502] = 0
            lines = []
            for row in range(18):
                foot = 130 + 54 * row
                lines.append(_write(image, f"{LABELS[row % 5]} orbis", 40, foot))
                lines.append(_write(image, f"{100 + 7 * row}", 410, foot))
                lines += [_write(image, text.format(row + 210), x, foot + 3 * (row % 3))
                          for text, x in zip(right_entries, (530, 700, 890)) if text]
            return find_tables(image < 128, lines, [], [], SIZE)

        self.assertEqual(find(("Quem terra", "", "{}")), [])
        table, = find(("{}", "{}", "{}"))  # figures of the names on the left
        self.assertTrue(table.box.x < 100 and table.box.right > 900, table.box)

    def test_a_pages_frame_is_no_part_of_a_table(self):
        image, lines = _draw(True)
        sides = [Box(20, 40, 4, 1130), Box(970, 40, 4, 1130)]
        inner = [Box(x, 300, 3, 320) for x in XS[1:-1]]
        self.assertEqual(_drop_frame_sides(sides + inner, lines), inner)
        self.assertEqual(_drop_frame_sides([replace(s, h=300) for s in sides], lines),
                         [replace(s, h=300) for s in sides])
        for b in sides:
            image[b.y:b.bottom, b.x:b.right] = 0
        grids = find_tables(image < 128, lines, [r.box for r in _rules(image, lines)], [], SIZE)
        self.assertEqual([(g.is_ruled, len(g.columns), len(g.rows)) for g in grids], [(True, 4, 5)])

    def test_the_stems_of_letters_are_no_rules(self):
        lines = [Line(f"l{n}", Box(100, 100 + 40 * n, 90, 40), [Word("Maji", Box(100, 100 + 40 * n, 90, 40), 0.9)])
                 for n in range(3)]
        stem, rule, level = Box(150, 100, 3, 120), Box(200, 100, 3, 120), Box(100, 110, 90, 3)
        self.assertEqual(drop_letter_stems([stem, rule, level], lines), [rule, level])

    def test_two_tables_under_one_rule(self):
        image = np.full((1000, 1400), 255, np.uint8)
        lines = []
        for x in (100, 700):
            for n in range(12):
                foot = 200 + 50 * n
                lines += [_write(image, str(n + 1), x + 20, foot), _write(image, "vi", x + 120, foot)]
                lines += [_write(image, "Leonis Papae", x + 230, foot)] * (n % 3 == 0)
            for at in (100, 200):
                image[150:800, x + at:x + at + 3] = 0
        image[146:150, 100:1300] = image[800:804, 100:1300] = 0
        image[150:800, 690:700] = 0
        grids = find_tables(image < 128, lines, [r.box for r in _rules(image, lines)], [], SIZE)
        self.assertEqual([(g.is_ruled, len(g.rows)) for g in grids], [(True, 12)] * 2)
        self.assertLessEqual(grids[0].box.right, grids[1].box.x)

    def test_frames_and_drawings_are_none(self):
        image, lines = _draw(ruled=True)
        rules = [r.box for r in _rules(image, lines)]
        chart = image.copy()
        cv2.ellipse(chart, (470, 480), (55, 100), 0, 0, 360, 0, 3)
        self.assertEqual(find_tables(chart < 128, lines, rules, [], SIZE), [])
        frame = image.copy()
        frame[300:620, 372:375] = 0  # a second line close beside one of the table's, and print between the two
        frame[400:425, 383:391] = frame[500:525, 383:391] = 0
        self.assertFalse(any(g.is_ruled for g in find_tables(frame < 128, lines, rules, [], SIZE)))

    def test_a_picture_of_a_table_is_none(self):
        image, lines = _draw(ruled=True)
        self.assertEqual(find_tables(image < 128, lines, [r.box for r in _rules(image, lines)],
                                     [Box(50, 250, 850, 450)], SIZE), [])

    def test_specks_are_told_from_a_leaders_dots_by_the_tables_full_stops(self):
        for full_stop_count, kept_count in ((12, 3), (6, 5)):  # with too few of them nothing is dropped
            ink = np.zeros((700, 600), bool)
            for row_idx in range(full_stop_count):
                top = 20 + 50 * row_idx
                ink[top:top + 25, 20:40] = ink[top + 20:top + 25, 45:50] = True  # a letter and its full stop
            for x in (150, 200, 250):
                ink[40:45, x:x + 5] = True  # a leader
            ink[140:143, 300:303] = ink[230:233, 400:403] = True  # specks
            area = Box(0, 0, 600, 700)
            table_print = _TablePrint(*extract_print(ink, area, [], [], SIZE), area)
            self.assertEqual(np.count_nonzero(table_print.is_leader_dot), 5)
            _drop_specks(table_print, SIZE)
            self.assertEqual(np.count_nonzero(table_print.is_leader_dot), kept_count)
            self.assertEqual(np.count_nonzero(table_print.is_entry), 2 * full_stop_count)

    def test_letters_beside_a_rule_that_leans_stay_whole(self):
        for is_upright in (True, False):
            ink = np.zeros((1000, 200), np.uint8)
            cv2.line(ink, (88, 0), (104, 999), 1, 3)  # it leans by 16 pixels
            # letters beside it, inside its box; and one where the rule is broken
            letters = [Box(94, 30, 16, 20), Box(80, 940, 16, 20), Box(140, 500, 16, 20)]
            for b in letters:
                ink[b.y:b.bottom, b.x:b.right] = 1
            rule = Box(86, 0, 21, 1000)
            if not is_upright:
                ink, rule = ink.T, Box(0, 86, 1000, 21)
                letters = [Box(b.y, b.x, b.h, b.w) for b in letters]
            _, pieces, _, _ = extract_print(ink > 0, Box(0, 0, ink.shape[1], ink.shape[0]), [rule], [], SIZE)
            self.assertEqual(sorted(pieces[1:, :4].tolist()), sorted([b.x, b.y, b.w, b.h] for b in letters))

    def test_a_worn_rule_that_leans_leaves_no_crumbs(self):
        ink = np.zeros((1000, 200), np.uint8)
        cv2.line(ink, (88, 0), (104, 999), 1, 3)
        for y in range(0, 1000, 20):
            ink[y:y + 12] = 0
        _, pieces, _, _ = extract_print(ink > 0, Box(0, 0, 200, 1000), [Box(86, 0, 21, 1000)], [], SIZE)
        self.assertEqual(len(pieces), 1)

    def test_a_leaders_dots_are_told_from_full_stops(self):
        ink = np.zeros((200, 600), bool)
        ink[50:75, 20:40] = ink[69:75, 46:52] = True  # a letter and its full stop
        ink[69:75, 120:126] = ink[69:75, 180:186] = True  # a leader, close above the letters of the next line
        ink[85:110, 130:176] = True
        _, pieces, entry, leader = extract_print(ink, Box(0, 0, 600, 200), [], [], SIZE)
        self.assertEqual(sorted(pieces[leader, 0].tolist()), [120, 180])
        self.assertEqual(sorted(pieces[entry, 0].tolist()), [20, 46, 130])


class _LevelHeadingReader:
    """Reads "L. D." where a narrow letter stands before a wide one, and mostly signs in any other image."""

    def read_entry(self, image, x, y, block=False):
        _, _, stats, _ = cv2.connectedComponentsWithStats((image < 128).astype(np.uint8))
        first, second = sorted((Box(*map(int, piece[:4])) for piece in stats[1:]), key=lambda b: (b.x, b.y))
        is_level = first.w < second.w and second.x > first.right
        words = [Word(text, Box(x + b.x, y + b.y, b.w, b.h), confidence=confidence) for b, text, confidence in
                 zip((first, second), ("L.", "D.") if is_level else ("t—=", ":-—"), [0.9 if is_level else 0.8] * 2)]
        return [[Line("", find_enclosing_box([w.box for w in words]), words)]]


class ReadTest(unittest.TestCase):
    def test_what_is_read_from_a_turned_image_stands_where_it_was_printed(self):
        printed = np.zeros((60, 30), bool)
        printed[7:19, 4:23] = True
        for degrees in (90, 270):
            rows, columns = np.nonzero(np.rot90(printed, -degrees // 90))
            box = Box(int(columns.min()), int(rows.min()), int(np.ptp(columns)) + 1, int(np.ptp(rows)) + 1)
            line = _turn_back(Line("", box, [Word("a", box)]), degrees, printed.shape, 100, 200)
            self.assertEqual((line.box, line.words[0].box), (Box(104, 207, 19, 12),) * 2)

    def test_headings_printed_sideways_are_read_upwards_and_downwards(self):
        level = np.full((26, 70), 255, np.uint8)
        level[5:21, 6:18] = level[5:21, 36:60] = 0
        for degrees, first, second in ((90, Box(205, 352, 16, 12), Box(205, 310, 16, 24)),
                                       (270, Box(205, 306, 16, 12), Box(205, 336, 16, 24))):
            gray = np.full((500, 500), 255, np.uint8)
            gray[300:370, 200:226] = np.rot90(level, degrees // 90)
            area = Box(190, 290, 50, 90)
            table_print = _TablePrint(*extract_print(gray < 128, area, [], [], 30), area)
            line, = _read_heading(table_print, table_print.find_within(190, 240, 290, 380, table_print.is_entry), gray,
                                  _LevelHeadingReader(), 30)
            self.assertEqual((line.text, line.turned), ("L. D.", degrees))
            self.assertEqual([w.box for w in line.words], [first, second])

    def _read(self, ruled: bool, unsure: bool = False, has_touching_rows: bool = False) -> tuple[Page, int]:
        image, lines = _draw(ruled)
        if has_touching_rows:  # two letters after numbers under each other, and a tail between them
            x = XS[2] + 110
            image[438:460, x:x + 24] = image[488:510, x:x + 24] = image[460:488, x + 10:x + 14] = 0
        with tempfile.TemporaryDirectory() as tmp:
            cv2.imwrite(f"{tmp}/page.png", image)
            shown = [Region("r0", RegionType.TEXT, Box(100, 40, 750, 1100), [] if unsure else lines, 0, "Latin",
                            fallback_image="" if unsure else None)]
            page = Page(0, 1000, 1200, 300, PageImages("page.png", bilevel="page.png", gray="page.png"), regions=shown,
                        rules=_rules(image, lines) if ruled else [])
            return read_tables(page, SIZE, _Reader(lines), Path(tmp), lines if unsure else [])

    def test_every_entry_is_in_its_place(self):
        for ruled in (True, False):
            page, count = self._read(ruled)
            table, = (r for r in page.regions if r.table)
            self.assertEqual((count, table.type, table.table.head), (1, RegionType.TABLE, 1))
            text = {ln.id: ln.text for ln in table.lines}
            cells = {(c.row, c.column): text[c.line_ids[0]] for c in table.table.cells}
            for r in range(5):
                self.assertEqual([cells[r + 1, c] for c in range(4)], [LABELS[r], *(_number(r, c) for c in (1, 2, 3))])
            self.assertEqual([cells.get((0, c)) for c in range(4)], [None, "Ochse", "Kalb", "Schaf"])

    def test_rows_that_touch_have_words_of_their_own_height(self):
        page, _ = self._read(ruled=True, has_touching_rows=True)
        table, = (r for r in page.regions if r.table)
        self.assertLess(max(w.box.h for ln in table.lines for w in ln.words), 45)

    def test_a_stop_before_a_number_is_a_crumb(self):
        def drop(*texts: str) -> list[str]:
            return [w.text for w in _drop_stops_before_number([Word(text, Box(0, 0, 9, 9)) for text in texts])]

        self.assertEqual(drop(".", "28"), ["28"])
        self.assertEqual(drop(".", "..", "1", "Junii"), ["1", "Junii"])
        self.assertEqual(drop("28", "."), ["28", "."])
        self.assertEqual(drop(".", "Junii"), [".", "Junii"])
        self.assertEqual((drop("."), drop(".5")), (["."], [".5"]))

    def test_two_hyphens_are_a_dash(self):
        glyphs = [Glyph(c, Box(10 * i, 0, 8, 20), 0.9) for i, c in enumerate("9--10")]
        word = _merge_hyphens(Word("9--10", Box(0, 0, 48, 20), 0.9, glyphs=glyphs))
        self.assertEqual((word.text, word.glyphs[1].box), ("9—10", Box(10, 0, 18, 20)))

    def test_the_text_around_stays_in_order(self):
        page, _ = self._read(True)
        ordered = sorted(page.regions, key=lambda r: r.reading_order)
        self.assertEqual([len(r.lines) for r in ordered if r.table is None], [3, 3])
        self.assertIsNotNone(ordered[1].table)

    def test_a_table_kept_as_an_image_is_read(self):
        page, count = self._read(True, unsure=True)
        self.assertEqual((count, [r.table is not None for r in page.regions]), (1, [True]))

    def test_a_head_is_cut_where_its_rules_run(self):
        area = Box(0, 0, 400, 100)
        parts = _split_head(area, [Box(100, 0, 3, 100), Box(250, 50, 3, 50)], [Box(102, 49, 298, 3)], SIZE)
        self.assertEqual(sorted((b.x, b.y, b.w, b.h) for b in parts),
                         [(0, 0, 102, 100), (102, 0, 298, 50), (102, 50, 150, 50), (252, 50, 148, 50)])


    def test_an_upright_rule_in_a_head_ends_at_another_one(self):
        ink = np.zeros((600, 500), bool)
        ink[100:260, 100:103] = True  # from top to bottom
        ink[180:183, 103:400] = ink[180:260, 250:253] = True  # under a heading over two columns
        ink[140:215, 450:453] = True  # stems of large letters in two rows
        grid = Grid(Box(0, 100, 500, 400), [(0, 100), (103, 250), (253, 500)], [(260, 500)], 260, [], True)
        found = {(b.x, b.y, b.w, b.h) for b in _find_short_rules(ink, grid, [], SIZE)}
        self.assertEqual({b for b in found if b[1] < 260}, {(100, 100, 3, 160), (100, 180, 300, 3), (250, 180, 3, 80)})


def _table_page() -> Page:
    """Two columns and three rows, a heading over both, with rules."""
    def line(name: str, text: str, x: int, foot: int, w: int = 60) -> Line:
        return Line(name, Box(x, foot - 25, w, 25), [Word(text, Box(x, foot - 25, w, 25), 1.0)])

    lines = [line("h", "Title", 300, 135), line("a", "one", 210, 185), line("b", "1.5", 420, 185),
             line("c", "two", 210, 235), line("d", "2.5", 420, 235)]
    cells = [Cell(0, 0, ["h"], 1, 2), Cell(1, 0, ["a"]), Cell(1, 1, ["b"]), Cell(2, 0, ["c"]), Cell(2, 1, ["d"])]
    table = Region("t", RegionType.TABLE, Box(200, 100, 300, 150), lines, 0, "Latin",
                   table=Table([200, 400, 500], [100, 150, 200, 250], 1, cells))
    rules = [Rule(200, 100, 500, 100, 4), Rule(200, 150, 500, 150, 2), Rule(400, 150, 400, 250, 3),
             Rule(100, 600, 700, 600, 3)]
    return Page(0, 800, 1000, 100, PageImages(""), regions=[table], rules=rules)


def _red_ruled() -> Book:
    page = _table_page()
    page = replace(page, rules=[replace(r, ink="red") for r in page.rules[:3]] + page.rules[3:])
    return replace(_book(page), inks=[Ink("black", (0, 0, 0)), Ink("red", (192, 32, 32))])


def _book(page: Page) -> Book:
    return Book("t", "t", "", languages=["en"], pages=[page])


class SetTest(unittest.TestCase):
    def test_a_tabular_of_the_printed_size(self):
        tex = convert_book_to_latex(_book(_table_page()), Path("."))
        self.assertIn(r"\begin{tabular}{@{}E{144.00bp}U{-1.08bp}{2.16bp}E{72.00bp}@{}}", tex)
        self.assertIn(r"\multicolumn{2}{E{216.00bp}}", tex)
        self.assertEqual(tex.split(r"\begin{document}")[1].count(r"\celevel{"), 2)
        self.assertEqual(tex.count("\\Line("), 1)  # the rule elsewhere on the page is the page's

    @unittest.skipUnless(shutil.which("lualatex") and shutil.which("pdftoppm"), "lualatex or Poppler missing")
    def test_headings_printed_sideways_stand_in_their_place(self):
        page = _table_page()
        table, = page.regions
        upward = Line("u", Box(220, 102, 14, 46), [Word("I", Box(220, 140, 14, 8), 1.0),
                                                   Word("MMM", Box(220, 102, 14, 32), 1.0)], turned=90)
        downward = Line("d2", Box(450, 102, 14, 46), [Word("MMM", Box(450, 116, 14, 32), 1.0),
                                                      Word("I", Box(450, 102, 14, 8), 1.0)], turned=270)
        cells = [Cell(0, 0, ["u"]), Cell(0, 1, ["d2"]), *table.table.cells[1:]]
        page = replace(page, rules=[], regions=[replace(table, lines=[upward, downward, *table.lines[1:]],
                                                        table=replace(table.table, cells=cells))])
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "t.tex").write_text(convert_book_to_latex(_book(page), Path(".")), encoding="utf-8")
            run = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp,
                                 capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout[-2000:])
            subprocess.run(["pdftoppm", "-r", "400", "-gray", "-singlefile", "t.pdf", "t"], cwd=tmp, check=True)
            ink = cv2.imread(f"{tmp}/t.pgm", 0) < 128
        for x, is_upward in ((220, True), (450, False)):
            ys, xs = np.nonzero(ink[4 * 90:4 * 158, 4 * (x - 12):4 * (x + 26)])
            top, bottom = 90 + ys.min() / 4, 90 + ys.max() / 4
            self.assertTrue(abs(top - 102) <= 4 and abs(bottom - 148) <= 4, (x, top, bottom))
            self.assertTrue(abs(x - 12 + xs.min() / 4 - x) <= 4, (x, xs.min()))
            # the "I" that begins the line stands apart from the rest
            inked_rows = np.flatnonzero(np.bincount(ys))
            gap = int(np.argmax(np.diff(inked_rows)))
            self.assertEqual(gap > len(inked_rows) / 2, is_upward, (x, gap, len(inked_rows)))

    def test_colored_rules(self):
        tex = convert_book_to_latex(_red_ruled(), Path("."))
        self.assertIn(r"V{\color{red}}{-1.08bp}{2.16bp}", tex)
        self.assertEqual(tex.count(r"\celevelin{\color{red}}{0.00bp}{216.00bp}"), 2)

    def test_books_without_tables_load_nothing_for_them(self):
        page = _table_page()
        page = replace(page, regions=[replace(page.regions[0], table=None)])
        self.assertNotIn("newcolumntype", convert_book_to_latex(_book(page), Path(".")))

    @unittest.skipUnless(shutil.which("lualatex") and shutil.which("pdftoppm"), "lualatex or Poppler missing")
    def test_the_rules_stand_where_they_were_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "t.tex").write_text(convert_book_to_latex(_red_ruled(), Path(".")), encoding="utf-8")
            run = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp,
                                 capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout[-2000:])
            subprocess.run(["pdftoppm", "-r", "200", "-singlefile", "t.pdf", "t"], cwd=tmp, check=True)
            image = cv2.imread(f"{tmp}/t.ppm")
        ink = image.min(axis=2) < 128
        self.assertEqual(image[200, 700].tolist(), [32, 32, 192])  # blue, green, red
        rows = np.flatnonzero(ink[:400, 420:980].mean(axis=1) > 0.95) / 2  # the page's pixels
        self.assertTrue(abs(rows[rows < 120].mean() - 100) <= 1 and abs(rows[rows > 120].mean() - 150) <= 1, rows)
        columns = np.flatnonzero(ink[310:490, 700:900].mean(axis=0) > 0.95) / 2 + 350
        self.assertTrue(len(columns) and abs(columns.mean() - 400) <= 1, columns)

    def test_print_found_in_a_table_later_is_set(self):
        page = _table_page()
        late = Line("late", Box(300, 210, 50, 25), [Word("late", Box(300, 210, 50, 25), 1.0)])
        page.regions[0].lines.append(late)
        self.assertIn("late", convert_book_to_latex(_book(page), Path(".")))

    def test_alto_has_a_block_for_each_entry(self):
        root = convert_page_to_alto(_book(_table_page()), _table_page()).getroot()
        table, = root.iter(f"{{{ALTO_NAMESPACE}}}ComposedBlock")
        self.assertEqual((table.get("TYPE"), len(table)), ("table", 5))
        self.assertEqual(table[4].get("ID"), "t-row2-column1")

    def test_the_contents_as_data(self):
        page = _table_page()
        page.regions[0].lines[1].words.append(Word(".", Box(280, 180, 4, 4), 1.0))  # a leader's dot
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "p0007-table0.csv").write_text("of an earlier run")
            self.assertEqual(write_tables(_book(page), Path(tmp)), 1)
            self.assertEqual([f.name for f in Path(tmp).iterdir()], ["t.csv"])
            self.assertEqual(Path(tmp, "t.csv").read_text().split(), ["Title,", "one,1.5", "two,2.5"])

    def test_the_layout_is_saved(self):
        book = _book(_table_page())
        self.assertEqual(build_book_from_dict(convert_book_to_dict(book)), book)


class StructureTest(unittest.TestCase):
    def test_a_tables_figures_are_no_furniture(self):
        page = _table_page()
        lines = [replace(ln, box=Box(ln.box.x, ln.box.y - 90, ln.box.w, ln.box.h),
                         words=[replace(w, text="12") for w in ln.words]) for ln in page.regions[0].lines]
        page = replace(page, regions=[replace(page.regions[0], lines=lines)])
        self.assertEqual(mark_furniture(page), (page, 0))
        self.assertIs(cut_apart(page), page)
        self.assertIs(order_columns(page)[0], page)

    def test_a_page_number_over_a_table_alone(self):
        page = _table_page()
        number = Region("n", RegionType.TEXT, Box(380, 20, 40, 25),
                        [Line("n0", Box(380, 20, 40, 25), [Word("17", Box(380, 20, 40, 25), 1.0)])], 0)
        table = page.regions[0].table  # three rows and a fourth
        rows = replace(table, rows=[*table.rows, 300], cells=[*table.cells, Cell(3, 0, ["e"])])
        more = Line("e", Box(210, 260, 60, 25), [Word("three", Box(210, 260, 60, 25), 1.0)])
        page = replace(page, regions=[number, replace(page.regions[0], reading_order=1, table=rows,
                                                      lines=[*page.regions[0].lines, more])])
        marked, found = mark_furniture(page)
        self.assertEqual((found, [r.type for r in marked.regions]), (1, [RegionType.PAGE_NUMBER, RegionType.TABLE]))


if __name__ == "__main__":
    unittest.main()
