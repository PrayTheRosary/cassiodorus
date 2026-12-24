"""The finished PDF held against the scan, and what the report says about corrections."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.cli import _list_pdf_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Page, PageImages, Rule
from cassiodorus.stages.emit.correction_summary import summarize_corrections
from cassiodorus.stages.emit.finished_pages import (DRAWN_DPI, compare_page, move_ink, read_page_moves,
                                                    read_scanned_ink, summarize_pages)
from cassiodorus.stages.emit.page_margins import Sheet

POINT = DRAWN_DPI / 72  # pixels


def draw_words(*places: tuple[float, float, str]) -> np.ndarray:
    """A page of 400 x 300 points with words on it, their left end and baseline in points."""
    page = np.zeros((round(300 * POINT), round(400 * POINT)), np.uint8)
    for x, y, text in places:
        cv2.putText(page, text, (round(x * POINT), round(y * POINT)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1, 2)
    return page > 0


class ComparePageTest(unittest.TestCase):
    line = [(50, 100, "Dominus"), (130, 100, "vobiscum")]

    def test_a_page_like_its_scan_has_nothing_amiss(self):
        found = compare_page(0, draw_words(*self.line), draw_words(*self.line))
        self.assertEqual((found.missing, found.added, found.displaced), ([], [], []))

    def test_words_a_little_beside_their_print_are_in_their_place(self):
        found = compare_page(0, draw_words(*self.line), draw_words((51.5, 100.6, "Dominus"), (128.5, 100.6, "vobiscum")))
        self.assertEqual((found.missing, found.added, found.displaced), ([], [], []))

    def test_a_word_left_out_is_missing_and_one_put_in_is_added(self):
        found = compare_page(0, draw_words(*self.line), draw_words(self.line[0], (50, 200, "oremus")))
        self.assertEqual((len(found.missing), len(found.added), found.displaced), (1, 1, []))
        x, y, w, h = found.missing[0]
        self.assertTrue(125 < x < 135 and x + w > 175 and y < 100 < y + h + 4, found.missing)
        self.assertGreater(found.missing_ink, 40)

    def test_a_word_beside_its_place_is_displaced_by_so_much(self):
        found = compare_page(0, draw_words((50, 100, "Dominus")), draw_words((61, 100, "Dominus")))
        self.assertEqual((found.missing, found.added), ([], []))
        for row in found.displaced:
            self.assertAlmostEqual(row["moved_pt"][0], 11, delta=0.7)
            self.assertAlmostEqual(row["moved_pt"][1], 0, delta=0.7)
        self.assertTrue(found.displaced)

    def test_specks_do_not_count(self):
        for name, rows, columns in (("a point", 8, 8), ("a scratch", 1, 25)):
            with self.subTest(name):
                scan = draw_words(*self.line)
                scan[400:400 + rows, 500:500 + columns] = True
                self.assertEqual(compare_page(0, scan, draw_words(*self.line)).missing, [])

    def test_the_worst_page_is_named_first(self):
        blank = draw_words()
        little, much = compare_page(3, draw_words(self.line[0]), blank), compare_page(4, draw_words(*self.line), blank)
        summary = summarize_pages([little, compare_page(5, blank, blank), much])
        self.assertEqual([row["page"] for row in summary["missing"]], [4, 3])
        self.assertEqual((summary["pages"], summary["added"], summary["displaced"]), (3, [], []))


class ListPagesTest(unittest.TestCase):
    def test_the_terminal_names_pages_of_the_pdf(self):
        self.assertEqual(_list_pdf_pages([{"page": 0}, {"page": 20}]), "1, 21 (pages of the PDF)")
        self.assertEqual(_list_pdf_pages([{"page": n} for n in range(11)]),
                         "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ... (pages of the PDF)")
        self.assertEqual(_list_pdf_pages([]), "")


class ScanTest(unittest.TestCase):
    def test_a_scan_moves_with_its_page_and_what_leaves_the_page_is_cut(self):
        ink = np.zeros((30, 40), bool)
        ink[10, 20] = ink[29, 39] = True
        moved = move_ink(ink, (3 / POINT, -4 / POINT), (28, 41))
        self.assertEqual(moved.shape, (28, 41))
        self.assertEqual(np.argwhere(moved).tolist(), [[6, 23]])

    def test_dirt_is_no_print(self):
        with tempfile.TemporaryDirectory() as folder:
            bilevel, dirt = np.full((600, 500), 255, np.uint8), np.zeros((600, 500), np.uint8)
            bilevel[100:150, 100:200] = bilevel[300:350, 100:200] = 0
            dirt[300:350, 100:200] = 255
            cv2.imwrite(f"{folder}/b.png", bilevel)
            cv2.imwrite(f"{folder}/d.png", dirt)
            page = Page(0, 500, 600, 2 * DRAWN_DPI, PageImages("b.png", bilevel="b.png", dirt="d.png"))
            ink = read_scanned_ink(page, Workspace(Path(folder)))
        self.assertEqual(ink.shape, (300, 250))
        self.assertTrue(ink[55:70, 55:95].all())
        self.assertFalse(ink[140:].any())


class CorrectionSummaryTest(unittest.TestCase):
    def summarize(self) -> dict:
        crooked, level = Rule(100, 200, 900, 220, 4), Rule(100, 210, 900, 210, 2)
        upright = Rule(50, 100, 50, 900, 4)
        pages = [Page(i, 1000, 1000, 144, PageImages("p.png"), rules=[crooked, upright]) for i in range(2)]
        corrected_pages = [Page(i, 1000, 1000, 144, PageImages("p.png"), rules=[level]) for i in range(2)]
        return summarize_corrections(Book("b", "b.pdf", "", pages=pages), Book("b", "b.pdf", "", pages=corrected_pages),
                                     {0: Sheet(500, 500, 1, -2), 1: Sheet(500, 500, -7, 0.5)})

    def test_the_largest_moves_come_first(self):
        summary = self.summarize()
        self.assertEqual([m["page"] for m in summary["pages"]["largest"]], [1, 0])
        self.assertEqual(summary["pages"]["moved_pt"], {"median": [4.0, 1.25], "most": 7.0})

    def test_rules_are_told_by_how_far_they_were_out_of_level(self):
        rules = self.summarize()["rules"]
        self.assertEqual((rules["scanned"], rules["drawn"], rules["straightened"]), (4, 2, 2))
        self.assertEqual(rules["largest"][0]["out_of_level_pt"], 10.0)
        self.assertEqual(rules["thickness_pt"], {"scanned": 2.0, "drawn": 1.0})

    def test_the_moves_are_read_back_for_the_finished_pages(self):
        with tempfile.TemporaryDirectory() as folder:
            report_file = Path(folder) / "out" / "report" / "report.json"
            report_file.parent.mkdir(parents=True)
            report_file.write_text(json.dumps({"corrections": self.summarize()}))
            self.assertEqual(read_page_moves(Path(folder)), {0: (1, -2), 1: (-7, 0.5)})


if __name__ == "__main__":
    unittest.main()
