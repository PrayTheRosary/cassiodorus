"""Printed rules made even before the LaTeX is written."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Page, PageImages, Rule
from cassiodorus.stages.emit.rule_corrections import correct_rules

DPI, WIDTH, HEIGHT = 360, 1200, 900  # five pixels in a point


def page(rules: list[Rule], index: int = 0) -> Page:
    return Page(index, WIDTH, HEIGHT, DPI, PageImages(f"{index}.png", gray=f"{index}.png"), rules=rules)


class RuleTest(unittest.TestCase):
    def even(self, found: list[Rule], printed: list[tuple[float, ...]] | None = None) -> list[Rule]:
        """The rules of a page once corrected. printed: what the scan shows, ends and thickness; as found without it."""
        image = np.full((HEIGHT * 4, WIDTH * 4), 250, np.uint8)  # drawn four times as large, for gray edges
        for x0, y0, x1, y1, t in printed or [(r.x0, r.y0, r.x1, r.y1, r.thickness) for r in found]:
            across = np.array([y0 - y1, x1 - x0]) / np.hypot(x1 - x0, y1 - y0) * t / 2
            corners = [np.array(end) + side * across for end, side in (((x0, y0), 1), ((x1, y1), 1), ((x1, y1), -1),
                                                                      ((x0, y0), -1))]
            cv2.fillPoly(image, [np.round(np.array(corners) * 4 * 16).astype(np.int32)], 20, cv2.LINE_8, 4)
        cv2.rectangle(image, (40, 40), (400, 400), 20, -1)  # something in full ink
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(f"{folder}/0.png", cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
            book = Book("b", "b.pdf", "", pages=[page(found)])
            out = correct_rules(book, Workspace(Path(folder)))
        self.assertIs(book.pages[0].rules, found, "the book itself keeps what the scan shows")
        return sorted(out.pages[0].rules, key=lambda r: (r.upright, r.y0, r.x0))

    def test_a_crooked_rule_is_made_level_about_its_middle(self):
        rule, = self.even([Rule(200, 500, 1000, 508, 3)])
        self.assertAlmostEqual(rule.y0, 504, delta=0.5)
        self.assertEqual(rule.y0, rule.y1)
        self.assertEqual((rule.x0, rule.x1), (200, 1000))

    def test_a_slanted_stroke_stays_slanted(self):
        rule, = self.even([Rule(200, 500, 1000, 600, 3)])
        self.assertAlmostEqual(rule.y1 - rule.y0, 100, delta=1)

    def test_a_hairline_is_as_thick_as_its_ink(self):
        rule, = self.even([Rule(200, 500, 1000, 500, 3)], [(200, 500, 1000, 500, 1.25)])
        self.assertAlmostEqual(rule.thickness, 1.25, delta=0.35)

    def test_a_double_rule_found_as_one_is_two(self):
        rules = self.even([Rule(200, 502, 1000, 502, 6)],
                          [(200, 500, 1000, 500, 2.25), (200, 503.5, 1000, 503.5, 2.25)])
        self.assertEqual(len(rules), 2)
        self.assertAlmostEqual(rules[1].y0 - rules[0].y0, 3.5, delta=0.7)

    def test_like_rules_get_one_thickness_and_a_heavy_one_keeps_its_own(self):
        rules = self.even([Rule(200, 300, 1000, 300, 2), Rule(200, 400, 1000, 400, 2.25),
                           Rule(200, 500, 1000, 500, 1.75), Rule(200, 600, 1000, 600, 6)])
        self.assertEqual(len({r.thickness for r in rules[:3]}), 1)
        self.assertGreater(rules[3].thickness, 2 * rules[0].thickness)

    def test_pieces_of_a_worn_rule_are_one(self):
        rule, = self.even([Rule(200, 500, 590, 501, 3), Rule(605, 501, 1000, 502, 3)])
        self.assertEqual((rule.x0, rule.x1), (200, 1000))

    def test_pieces_far_apart_stay_two_on_one_line(self):
        rules = self.even([Rule(200, 500, 500, 500, 3), Rule(700, 502, 1000, 502, 3)])
        self.assertEqual(len(rules), 2)
        self.assertEqual(rules[0].y0, rules[1].y0)

    def test_the_corner_of_a_frame_is_closed(self):
        rules = self.even([Rule(208, 200, 1000, 200, 3), Rule(200, 209, 200, 800, 3)])
        level, upright = rules
        self.assertAlmostEqual(level.x0, upright.x0, delta=upright.thickness)
        self.assertAlmostEqual(upright.y0, level.y0, delta=level.thickness)

    def test_half_of_a_double_rule_is_as_long_as_the_other_where_it_is_printed(self):
        printed = [(200, 500, 1000, 500, 1.5), (200, 506, 1000, 506, 1.5)]
        long, short = self.even([Rule(200, 500, 1000, 500, 2), Rule(200, 506, 700, 506, 2)], printed)
        self.assertAlmostEqual(short.x1, long.x1, delta=1)
        printed[1] = (200, 506, 700, 506, 1.5)
        long, short = self.even([Rule(200, 500, 1000, 500, 2), Rule(200, 506, 700, 506, 2)], printed)
        self.assertAlmostEqual(short.x1, 700, delta=1)

    def test_a_book_without_rules_is_left_alone(self):
        book = Book("b", "b.pdf", "", pages=[page([])])
        self.assertIs(correct_rules(book, Workspace(Path("."))), book)


if __name__ == "__main__":
    unittest.main()
