"""Printed rules: measured as lines, told from shadows and drawings, held by the ink check, drawn in LaTeX and ALTO."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Rule, Word
from cassiodorus.shared.model.ink_claims import find_page_pieces
from cassiodorus.stages.assets.ink_colors import find_inks
from cassiodorus.stages.emit.alto_xml import ALTO_NAMESPACE, convert_page_to_alto
from cassiodorus.stages.emit.ink_check import check_ink
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.special_blocks.page_decoration import _remove_drawn_rules
from cassiodorus.stages.special_blocks.ornaments import find_strokes
from cassiodorus.stages.special_blocks.rule_measurement import find_printed_rules, measure_rules
from cassiodorus.stages.complete_read.unread_ink import find_loose_ink

LH = 40
TEXT = [Box(150, 200 + 50 * n, 600, 40) for n in range(12)]


def _found(image: np.ndarray, ornaments: list[Box] = (), lines: list[Box] = TEXT) -> list[Rule]:
    ink = image < 128
    _, boxes, own = find_strokes(np.where(ink, 255, 0).astype(np.uint8), LH)
    return find_printed_rules(ink, boxes, own, list(ornaments), lines, LH)[0]


def _blank() -> np.ndarray:
    return np.full((1200, 900), 255, np.uint8)


class MeasureTest(unittest.TestCase):
    def test_a_level_rule(self):
        image = _blank()
        image[300:304, 200:700] = 0
        rule, = _found(image)
        self.assertEqual((rule.x0, rule.y0, rule.x1, rule.y1, rule.thickness), (200, 302, 700, 302, 4))
        self.assertEqual((rule.upright, rule.box), (False, Box(200, 300, 500, 4)))

    def test_a_worn_leaning_one_is_drawn_whole(self):
        image = _blank()
        cv2.line(image, (100, 300), (800, 312), 0, 4)
        image[:, 340:352] = 255
        image[:, 700:720] = 255
        rule, = _found(image)
        self.assertTrue(abs(rule.x0 - 100) <= 3 and abs(rule.x1 - 801) <= 3, rule)
        self.assertTrue(abs(rule.y0 - 300.5) <= 1 and abs(rule.y1 - 312.5) <= 1, rule)

    def test_a_double_rule_whose_strokes_touch_is_two(self):
        image = _blank()
        image[300:303, 200:700] = image[308:314, 200:700] = 0
        image[300:314, 400:440] = 0  # ink between them
        rules = sorted(_found(image), key=lambda r: r.y0)
        self.assertEqual([(r.y0, r.thickness) for r in rules], [(301.5, 3), (311, 6)])

    def test_a_double_rule_is_two_where_a_third_of_its_gap_is_filled(self):
        """A narrow gap: the strokes are found apart, each touched by the other over a third of its length."""
        for is_upright in (False, True):
            for x_offsets in ((300, 304), (304, 300)):
                image = _blank()
                for y in x_offsets:
                    image[y:y + 3, 150:750] = 0
                for x in range(150, 750, 60):
                    image[303, x:x + 21] = 0
                ink = (image.T if is_upright else image) < 128
                own = np.zeros((3, 600), bool) | True
                box = Box(150, x_offsets[0], 600, 3)
                if is_upright:
                    own, box = own.T, Box(box.y, box.x, box.h, box.w)
                rule, = measure_rules(ink, own, box, LH)
                self.assertEqual((rule.y0 if not is_upright else rule.x0, rule.thickness), (x_offsets[0] + 1.5, 3))

    def test_two_lines_that_run_together_are_an_ornament(self):
        """A tapering rule, hollow at its thick end; the same two lines side by side are a double rule."""
        for drop, rule_count in ((6, 0), (0, 1)):
            image = _blank()
            for x in range(150, 750):
                other_top = 308 - drop * (x - 150) // 600
                image[300:303, x] = image[other_top:other_top + 3, x] = 0
                if x % 60 < 21:
                    image[300:other_top, x] = 0
            ink = image < 128
            rules = measure_rules(ink, np.ones((3, 600), bool), Box(150, 300, 600, 3), LH)
            self.assertEqual(len(rules), rule_count)

    def test_a_line_that_nothing_answers_is_none_where_it_is_often_thicker(self):
        chain, jagged, teeth_above, teeth_below = _blank(), _blank(), _blank(), _blank()
        chain[300:303, 150:750] = jagged[300:302, 150:750] = 0
        teeth_above[300:303, 150:750] = teeth_below[300:303, 150:750] = 0
        for x in range(150, 750, 50):
            chain[297:306, x:x + 18] = 0  # small ornaments on a line
            chain[303:309, x:x + 2] = 0
            jagged[302:304, x:x + 20] = 0  # an edge
            teeth_above[296:300, x:x + 18] = teeth_below[303:307, x:x + 18] = 0
        for image, thickness in ((chain, 3), (jagged, 2), (teeth_above, 3), (teeth_below, 3)):
            ink = image < 128
            box = Box(150, 300, 600, thickness)
            self.assertEqual(measure_rules(ink, ink[box.y:box.bottom, box.x:box.right], box, LH), [])

    def test_rules_that_cross_are_each_whole(self):
        image = _blank()
        for y in (100, 300, 500):
            image[y:y + 4, 100:801] = 0
        for x in (100, 400, 798):
            image[100:504, x:x + 3] = 0
        rules = _found(image)
        self.assertEqual(sorted((r.upright, round(r.length)) for r in rules), [(False, 701)] * 3 + [(True, 404)] * 3)

    def test_a_swelled_or_wavy_rule_is_none(self):
        image = _blank()
        x = np.arange(200, 700)
        for i, half in zip(x, 2 + 8 * np.sin((x - 200) / 500 * np.pi)):
            image[300 - int(half):301 + int(half), i] = 0
        for i, y in zip(x, 500 + 9 * np.sin(x / 25)):
            image[int(y):int(y) + 4, i] = 0
        self.assertEqual(_found(image), [])


class BentRuleTest(unittest.TestCase):
    """A frame is drawn straight where the page bent its print: the ink beside the drawn rule is the rule's own."""

    def setUp(self):
        self.ink = np.zeros((600, 900), np.uint8)
        self.rule = Rule(100, 300, 800, 300, 8)

    def test_a_strip_beside_the_drawn_rule_is_its_own_print(self):
        self._draw([(100, 310), (640, 303), (800, 300)], 8)
        self.assertFalse(self._find_kept().any())

    def test_a_second_rule_close_by_is_kept(self):
        self._draw([(100, 300), (800, 300)], 8)
        self.ink[309:312, 100:800] = 1
        self.assertGreater(self._find_kept()[309:312, 100:800].mean(), 0.9)

    def test_a_curve_past_the_end_of_the_rule_is_kept(self):
        self._draw([(40, 340), (60, 310), (99, 305), (240, 300), (800, 300)], 8)
        self.assertGreater(self._find_kept()[:, 40:90].sum(), 0.9 * self.ink[:, 40:90].sum())

    def test_a_small_ornament_on_a_rule_is_kept(self):
        self._draw([(100, 300), (800, 300)], 8)
        self.ink[289:312, 435:465] = 1  # it stands out no more than a bent rule does, but is short
        self.assertGreater(self._find_kept()[289:312, 435:465].mean(), 0.6)

    def test_the_ink_checks_hold_the_strip_as_well(self):
        self._draw([(100, 310), (400, 308)], 8)  # a piece of its own, that lies mostly beside the drawn rule
        self._draw([(410, 306), (640, 303), (800, 300)], 8)
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(f"{folder}/bilevel.png", np.where(self.ink > 0, 0, 255).astype(np.uint8))
            page = Page(0, 900, 600, 300, PageImages("", bilevel="bilevel.png"), rules=[self.rule])
            self.assertFalse(find_page_pieces(page, Path(folder), LH).free(LH).any())
            loose_ink = find_loose_ink(page, self.ink > 0, Path(folder), LH).free
            self.assertLess(np.count_nonzero(loose_ink), 0.02 * LH ** 2)  # specks at the bend

    def _draw(self, points: list[tuple[int, int]], thickness: int) -> None:
        cv2.polylines(self.ink, [np.array(points)], False, 1, thickness)

    def _find_kept(self) -> np.ndarray:
        return _remove_drawn_rules(self.ink * 255, [self.rule], LH)[0] > 0


class KindTest(unittest.TestCase):
    def test_the_gutters_shadow_is_none_but_a_frame_is(self):
        image = _blank()
        image[100:1000, 60:64] = 0
        self.assertEqual(_found(image), [])
        image[100:1000, 840:844] = 0  # it has a counterpart
        self.assertEqual(len(_found(image)), 2)
        image[:, 840:844] = 255
        image[100:104, 60:700] = 0  # or a level rule meets it
        self.assertEqual(len(_found(image)), 2)

    def test_a_leaning_edge_beside_the_text_is_none(self):
        image = _blank()
        cv2.line(image, (50, 100), (70, 1000), 0, 4)
        image[100:1000, 840:844] = 0
        self.assertEqual(_found(image), [])

    def test_strokes_of_a_drawing_are_none(self):
        image = _blank()
        image[300:304, 200:700] = 0
        self.assertEqual(_found(image, [Box(150, 250, 600, 300)]), [])


    def test_a_frame_around_the_text_leaves_the_rules_inside(self):
        image = _blank()
        image[300:304, 200:700] = 0
        self.assertEqual(len(_found(image, [Box(100, 150, 700, 700)])), 1)

    def test_a_long_rule_is_thick_beside_small_print(self):
        image = _blank()
        image[300:310, 50:850] = 0
        ink = np.where(image < 128, 255, 0).astype(np.uint8)
        small = [Box(150, 400 + 20 * n, 600, 14) for n in range(12)]
        for length, found in ((800, 1), (400, 0)):
            ink[:, 50 + length:] = 0
            _, boxes, own = find_strokes(ink, 14)
            self.assertEqual(len(find_printed_rules(ink > 0, boxes, own, [], small, 14)[0]), found)


class _Drawn:
    """A page with a frame of rules, a word, and an ornament in the middle of one rule."""

    def __init__(self, test: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.ws = Workspace(Path(tmp.name))
        self.image = _blank()
        self.image[100:104, 100:800] = self.image[900:904, 100:800] = 0
        self.image[300:330, 200:300] = 0
        self.rules = [Rule(100, 102, 800, 102, 4), Rule(100, 902, 800, 902, 4)]

    def page(self) -> Page:
        folder = self.ws.make_page_folder(0)
        cv2.imwrite(str(folder / "bilevel.png"), self.image)
        cv2.imwrite(str(folder / "gray.png"), self.image)
        word = Word("verba", Box(195, 295, 110, 40))
        lines = [Line("l0", word.box, [word])]
        return Page(0, 900, 1200, 300.0, PageImages("m.png", "pages/0000/gray.png", "pages/0000/bilevel.png"),
                    regions=[Region("r0", RegionType.TEXT, word.box, lines, 0)], rules=self.rules)


class OutputTest(unittest.TestCase):
    def test_the_ink_check_counts_drawn_rules(self):
        drawn = _Drawn(self)
        page = drawn.page()
        self.assertEqual(np.count_nonzero(find_page_pieces(page, drawn.ws.root, LH, is_finished=True).rule), 2)
        ink = check_ink(Book("b", "", "", pages=[page]), drawn.ws)
        self.assertTrue(ink["complete"])
        self.assertAlmostEqual(ink["shares"]["rules"], 5600 / 8600, 4)
        page.rules = page.rules[:1]
        missing = check_ink(Book("b", "", "", pages=[page]), drawn.ws)["missing"]
        self.assertEqual(missing[0]["largest"], [[100, 900, 700, 4]])

    def test_what_stands_out_from_a_rule_stays_whole(self):
        mask = np.zeros((200, 900), np.uint8)
        mask[100:104, 100:800] = 255
        cv2.circle(mask, (450, 102), 20, 255, -1)
        rest, shown = _remove_drawn_rules(mask, [Rule(100, 102, 800, 102, 4)], LH)
        self.assertTrue(shown[102, 110:790].all())
        self.assertFalse(rest[:, 100:420].any())
        rest[100:104, 100:800] = 255  # the rule as it is drawn
        self.assertTrue((rest[84:120, 445:455] == mask[84:120, 445:455]).all())

    def test_latex_draws_them_and_alto_names_them(self):
        drawn = _Drawn(self)
        drawn.rules = [Rule(100, 102, 800, 102, 4), Rule(100, 102, 104, 902, 3, ink="ink1")]
        book = Book("b", "", "", pages=[drawn.page()])
        tex = convert_book_to_latex(book, drawn.ws.root)
        self.assertIn("\\usepackage{pict2e}", tex)
        self.assertIn("\\put(0,0){\\linethickness{0.96bp}\\Line(24.00,263.52)(192.00,263.52)}", tex)
        self.assertIn("\\textcolor{ink1}{\\linethickness{0.72bp}\\Line(24.00,263.52)(24.96,71.52)}", tex)
        elements = list(convert_page_to_alto(book,
                                             book.pages[0]).getroot().iter(f"{{{ALTO_NAMESPACE}}}GraphicalElement"))
        self.assertEqual([(e.get("HPOS"), e.get("WIDTH"), e.get("HEIGHT")) for e in elements][0], ("100", "700", "4"))
        plain = Book("b", "", "", pages=[Page(0, 9, 9, 300.0, PageImages("m.png"))])
        self.assertNotIn("pict2e", convert_book_to_latex(plain, drawn.ws.root))

    def test_a_red_rule_is_red(self):
        drawn = _Drawn(self)
        page = drawn.page()
        folder = drawn.ws.make_page_folder(0)
        # enough red letters for the book to have a red ink
        color = np.full((1200, 900, 3), 255, np.uint8)
        color[drawn.image < 128] = 30
        color[895:910] = np.where(drawn.image[895:910, :, None] < 128, (40, 30, 200), 255)
        words = []
        for n in range(30):
            box = Box(150 + 20 * n, 500, 12, 30)
            color[500:530, box.x:box.right] = (40, 30, 200)
            drawn.image[500:530, box.x:box.right] = 0
            words.append(Word("i", box, glyphs=[Glyph("i", box)]))
        for n in range(60):
            box = Box(120 + 11 * n, 600, 6, 30)
            color[600:630, box.x:box.right] = 30
            drawn.image[600:630, box.x:box.right] = 0
            words.append(Word("i", box, glyphs=[Glyph("i", box)]))
        for name in ("bilevel", "gray"):
            cv2.imwrite(str(folder / f"{name}.png"), drawn.image)
        cv2.imwrite(str(drawn.ws.root / "m.png"), color)
        lines = [Line("a", Box(100, 495, 700, 40), words[:30]), Line("b", Box(100, 595, 700, 40), words[30:])]
        page.regions.append(Region("r1", RegionType.TEXT, Box(100, 495, 700, 140), lines, 1))
        book = find_inks(Book("b", "", "", pages=[page]), drawn.ws)
        self.assertEqual([r.ink for r in book.pages[0].rules], [None, book.inks[1].id])


if __name__ == "__main__":
    unittest.main()
