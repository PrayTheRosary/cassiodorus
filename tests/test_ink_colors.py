"""Inks: which words are printed in color, and how the LaTeX and ALTO files say so."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Book, Box, Glyph, Ink, Line, Page, PageImages, Region, RegionType, Rule, Word,
                                      build_book_from_dict, convert_book_to_dict)
from cassiodorus.stages.assets.page_color import load_color_page
from cassiodorus.stages.assets.ink_colors import (_color_words, _find_commonest_hue, _group_inks, _OtherInk,
                                                  _PageLetters, _settle_frame_inks, find_inks)
from cassiodorus.stages.assets.crop_assets import AssetCropper
from cassiodorus.stages.emit.alto_xml import ALTO_NAMESPACE, convert_page_to_alto
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.preprocess.clean_pages import PageCleaner, flatten

PAPER, BLACK, RED = (190, 220, 232), (45, 50, 55), (50, 45, 190)  # BGR: yellowed paper, scanned inks


def _draw(root: Path, lines: list[list[list[tuple[int, int, int]]]], gray: bool = False,
          blur: int = 3) -> tuple[Workspace, Page]:
    """A page of block letters: lines of words of letters' colors. A word's first letter in a color of its own is a
    capital."""
    image = np.full((900, 1000, 3), PAPER, np.uint8)
    out = []
    for n, words in enumerate(lines):
        x, y, made = 60, 60 + 60 * n, []
        for letters in words:
            glyphs = []
            for color in letters:
                image[y + 4:y + 36, x + 3:x + 9] = color
                image[y + 28:y + 36, x + 3:x + 17] = color
                is_red_capital = not glyphs and color != letters[-1]
                glyphs.append(Glyph("L" if is_red_capital else "l", Box(x, y, 20, 40)))
                x += 20
            made.append(Word("".join(glyph.text for glyph in glyphs), Box(glyphs[0].box.x, y, 20 * len(letters), 40),
                             glyphs=glyphs))
            x += 20
        out.append(Line(f"l{n}", Box(60, y, x - 80, 40), made))
    image = cv2.GaussianBlur(image, (blur, blur), 0)
    if gray:
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    workspace = Workspace(root)
    folder = workspace.make_page_folder(0)
    cv2.imwrite(str(folder / "master.png"), image)
    ink = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 140
    cv2.imwrite(str(folder / "bilevel.png"), np.where(ink, 0, 255).astype(np.uint8))
    images = PageImages(workspace.to_relative(folder / "master.png"),
                        bilevel=workspace.to_relative(folder / "bilevel.png"))
    return workspace, Page(0, 1000, 900, 300.0, images, regions=[Region("r", RegionType.TEXT, Box(50, 50, 900, 800),
                                                                        out, 0)])


def _inks(book: Book) -> list[list[str]]:
    """Each word's letters' inks, b for the usual one."""
    return [["b" if (g.ink or w.ink) in (None, "ink0") else "r" for g in w.glyphs]
            for p in book.pages for r in p.regions for ln in r.lines for w in ln.words]


class InkTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def _find(self, lines, **kw) -> Book:
        ws, page = _draw(self.root, lines, **kw)
        return find_inks(Book("b", "", "", pages=[page]), ws)

    def test_red_words_and_red_initials(self):
        plain, rubric, initial = [BLACK] * 4, [RED] * 5, [RED] + [BLACK] * 3
        book = self._find([[plain, rubric, plain], [initial, plain, plain], [plain, rubric, initial]] * 3)
        self.assertEqual([i.id for i in book.inks], ["ink0", "ink1"])
        r, g, b = book.inks[1].rgb
        self.assertTrue(r > 170 and g < 80 and b < 90, book.inks[1])
        one = [["b"] * 4, ["r"] * 5, ["b"] * 4, ["r", "b", "b", "b"], ["b"] * 4, ["b"] * 4, ["b"] * 4, ["r"] * 5,
               ["r", "b", "b", "b"]]
        self.assertEqual(_inks(book), one * 3)

    def test_a_red_sign_is_no_letter_of_the_word_after_it(self):
        initial, plain = [RED] + [BLACK] * 3, [BLACK] * 4
        with tempfile.TemporaryDirectory() as folder:
            workspace, page = _draw(Path(folder), [[initial, plain, plain]] * 4 + [[initial, initial, initial]] * 8)
            words = [w for ln in page.regions[0].lines for w in ln.words]
            for word, text in zip(words, ["CEtl", "Etl,", "etll", "PArl", "parl", "parl", "†Et.", "et", "et",
                                          "Del,", "etll", "etll", "MDel"]):
                word.text = text
                for glyph, letter in zip(word.glyphs, text):
                    glyph.text = letter
            page.regions[0].lines[3].initial = "M"  # its first word, "Del", lacks a letter
            book = find_inks(Book("b", "", "", pages=[page]), workspace)
        lines = [[(w.text, w.ink) for w in ln.words] for ln in book.pages[0].regions[0].lines]
        self.assertEqual(lines[0], [("C", "ink1"), ("Etl", None), ("Etl,", None), ("etll", None)])
        self.assertEqual([text for text, _ in lines[1]], ["PArl", "parl", "parl"])  # a drop cap read as a letter
        self.assertEqual(lines[2][:2], [("†", "ink1"), ("Et.", None)])
        self.assertEqual((lines[3][0][0], lines[4][0][0]), ("Del,", "MDel"))
        sign, word = book.pages[0].regions[0].lines[0].words[:2]
        self.assertEqual((sign.box, word.box), (Box(60, 60, 20, 40), Box(80, 60, 60, 40)))

    def test_the_color_is_that_of_the_strokes_cores(self):
        plain, rubric = [BLACK] * 4, [RED] * 5
        book = self._find([[plain, rubric, plain]] * 6, blur=7)
        solid = [round(255 * ink / paper) for ink, paper in zip(RED[::-1], PAPER[::-1])]
        for ours, theirs in zip(book.inks[1].rgb, solid):
            self.assertAlmostEqual(ours, theirs, delta=10)

    def test_thin_red_letters_are_paler_than_the_ink_they_are_in(self):
        red, pale, dull = (66, 62, 160), (62, 62, 122), (52, 52, 68)  # 42, 26 and 7 from BLACK as they are measured
        plain = [BLACK] * 8
        lines = [[plain, [red] * 5, [pale] * 4], [plain, [dull] * 4, [pale] + [BLACK] * 3], [plain, plain]]
        book = self._find(lines * 4)
        self.assertEqual(len(book.inks), 2)
        self.assertEqual(_inks(book)[:3], [["b"] * 8, ["r"] * 5, ["r"] * 4])
        self.assertEqual(_inks(book)[3:6], [["b"] * 8, ["b"] * 4, ["r", "b", "b", "b"]])

    def test_a_word_is_in_the_ink_of_its_letters_together(self):
        """Two letters of three are just far enough from black to count as red, but the word is not."""
        red, pale = (66, 62, 160), (62, 62, 122)
        workspace, page = _draw(self.root, [[[BLACK] * 8, [red] * 5, [pale, pale, BLACK]]] * 8)
        for line in page.regions[0].lines:
            line.words[2].glyphs[0].text = "l"
        self.assertEqual(_inks(find_inks(Book("b", "", "", pages=[page]), workspace))[2], ["b"] * 3)

    def test_a_pale_color_alone_shows_no_ink(self):
        self.assertEqual(self._find([[[BLACK] * 5, [(62, 62, 122)] * 5]] * 8).inks, [])

    def test_a_page_with_a_paler_red_is_measured_by_its_own(self):
        lines = [[("black", 1.0), ("duplex", 18.0), ("letters", 0.5), ("comm", 14.0)]] * 8
        self.assertEqual(self._color(lines)[0], ["b", "r", "b", "r"])
        few = [[("black", 1.0)] * 9, [("red", 18.0)], [("duplex", 14.0)]]  # too few to measure: the book's limit holds
        self.assertEqual(self._color(few)[1:], [["r"], ["b"]])

    def test_a_short_word_with_little_color_needs_a_neighbor(self):
        lines = [[("black", 1.0), ("duplex", 18.0), ("letters", 0.5)]] * 8
        short = [[("nn", 0.5), ("b", 10.0), ("vv", 0.5)], [("b", 13.0)], [("S", 10.0), ("Marci", 18.0)],
                 [("Marci", 18.0)], [("e", 10.0)], [("black", 10.0)]]
        self.assertEqual(self._color(lines + short)[8:], [["b", "b", "b"], ["r"], ["r", "r"], ["r"], ["b"], ["r"]])

    def _color(self, lines: list[list[tuple[str, float]]]) -> list[list[str]]:
        """The inks of lines of words, each with its distance from black, in a book whose red is 34 from it."""
        words = [Word(text, Box(0, 0, 9, 9), glyphs=[Glyph(c, Box(0, 0, 9, 9)) for c in text])
                 for line in lines for text, _ in line]
        line_numbers = [n for n, line in enumerate(lines) for _ in line]
        rows = [(word_idx, letter_idx, distance) for word_idx, (text, distance)
                in enumerate(pair for line in lines for pair in line) for letter_idx in range(len(text))]
        word, index, distances = (np.array(column) for column in zip(*rows))
        letters = _PageLetters(words, line_numbers, word, index, np.ones(len(rows)),
                               np.stack([distances, np.zeros(len(rows))], axis=1), np.zeros((len(rows), 3)),
                               len(words), [])
        _color_words(letters, np.zeros(2), [_OtherInk(0.0, (30.0, 30.0), 34.0, (200, 40, 40))], ["ink0", "ink1"])
        return [["r" if w.ink else "b" for w, n in zip(words, line_numbers) if n == number]
                for number in range(len(lines))]

    def test_a_stray_letter_of_color_changes_nothing(self):
        plain = [BLACK] * 6
        book = self._find([[plain, plain], [[BLACK, BLACK, RED, BLACK, BLACK, BLACK], plain]] * 4)
        self.assertEqual(book.inks, [])

    def test_where_a_word_changes_ink(self):
        plain, rubric = [BLACK] * 6, [RED] * 6
        words = {"etllll": [RED] + [BLACK] * 5, "Prid.l": [BLACK] + [RED] * 5, "duplex": [RED] * 2 + [BLACK] * 4,
                 "Ps.Bea": [RED] * 3 + [BLACK] * 3, "adJoan": [BLACK] * 2 + [RED] * 4,
                 "IIIull": [RED] * 3 + [BLACK] * 3,
                 "BEATUS": [RED] + [BLACK] * 5, "DOMINE": [BLACK] * 2 + [RED] + [BLACK] * 3,
                 "SANCTI": [BLACK] * 2 + [RED] * 4}
        workspace, page = _draw(self.root, [[word, plain, plain, plain] for word in words.values()] + [[rubric]])
        for text, line in zip(words, page.regions[0].lines):
            for glyph, letter in zip(line.words[0].glyphs, text):
                glyph.text = letter
        found = _inks(find_inks(Book("b", "", "", pages=[page]), workspace))[:36:4]
        self.assertEqual(["".join(inks) for inks in found],
                         ["bbbbbb", "rrrrrr", "bbbbbb", "rrrbbb", "bbrrrr", "rrrbbb", "rbbbbb", "bbbbbb", "rrrrrr"])

    def test_an_ink_whose_hue_wanders_is_one_ink_and_two_reds_apart_are_two(self):
        def mix(hue: float) -> tuple[int, int, int]:
            lab = np.float32([[[45, 45 * np.cos(np.radians(hue)), 45 * np.sin(np.radians(hue))]]])
            b, g, r = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)[0, 0] * 255)
            return int(b), int(g), int(r)
        plain = [BLACK] * 6
        for hues, ink_count in (((-10, 0, 8, 16, 24, 32, 40, 48), 2), ((0, 4, 0, 4, 70, 74, 70, 74), 3)):
            book = self._find([[plain, [mix(hue)] * 8, plain] for hue in hues])
            self.assertEqual(len(book.inks), ink_count, hues)
            self.assertEqual(sum(ink != "b" for word in _inks(book) for ink in word), 8 * len(hues))

    def test_an_ink_ends_where_its_letters_do_or_the_next_ink_begins(self):
        def spread(low: float, high: float, count: int) -> np.ndarray:
            return np.linspace(low, high, count)
        red = spread(-10, 10, 2000)
        self.assertEqual(_find_commonest_hue(np.concatenate((red, spread(40, 50, 10))))[1], (30.0, 30.0))
        self.assertEqual(_find_commonest_hue(np.concatenate((red, spread(45, 65, 400))))[1][1], 30.0)
        wide = np.concatenate((red, spread(10, 60, 1000)))
        self.assertEqual(_find_commonest_hue(wide)[1][1], 60.0)
        for hues, ink_count in ((np.concatenate((wide, spread(60, 70, 40))), 1),  # the edge of the same ink
                                (np.concatenate((red, spread(45, 65, 400))), 2)):
            hues = np.radians(np.concatenate((hues, hues * 0)))
            lab_ab = 50 * np.stack((np.cos(hues), np.sin(hues)), axis=1)
            lab_ab = np.concatenate((lab_ab, np.zeros((len(hues) + 1, 2))))
            self.assertEqual(len(_group_inks(lab_ab, np.zeros((len(lab_ab), 3)))[1]), ink_count)

    def test_a_side_of_a_frame_has_the_ink_of_those_it_meets(self):
        def settle(*sides: tuple[tuple[float, float, float, float], str | None]) -> list[str | None]:
            rules = [Rule(*ends, 6.0, ink) for ends, ink in sides]
            _settle_frame_inks(rules)
            return [rule.ink for rule in rules]

        top, foot = (130, 142, 1904, 155), (157, 2804, 1935, 2804)
        left, right = (124, 148, 149, 2802), (1909, 157, 1932, 2804)
        self.assertEqual(settle((top, None), (foot, "ink1"), (left, "ink1"), (right, "ink1")), ["ink1"] * 4)
        self.assertEqual(settle((top, "ink1"), (foot, None), (left, None), (right, None)), [None] * 4)
        self.assertEqual(settle((top, None), (foot, "ink1"), (left, "ink1"), (right, "ink2")),
                         [None, "ink1", "ink1", "ink2"])
        head_rule, column_rule = (175, 262, 1860, 269), (1012, 263, 1034, 2760)  # these end on sides, not at corners
        self.assertEqual(settle((head_rule, None), (column_rule, None), (top, "ink1"), (foot, "ink1"), (left, "ink1"),
                                (right, "ink1")), [None, None, *["ink1"] * 4])
        outer_left, outer_right = (104, 128, 129, 2822), (1929, 137, 1952, 2824)  # a frame of two lines
        self.assertEqual(settle((top, None), (left, None), (right, None), (outer_left, "ink1"), (outer_right, "ink1")),
                         [None, None, None, "ink1", "ink1"])

    def test_a_books_red_frame_with_a_gray_top_is_red(self):
        workspace, page = _draw(self.root, [[[RED] * 5, [BLACK] * 4, [BLACK] * 6]] * 9)
        master = str(workspace.to_absolute(page.images.master))
        image = cv2.imread(master)
        sides = {"top": (20, 20, 960, 20), "foot": (20, 870, 960, 870), "left": (20, 20, 20, 870),
                 "right": (960, 20, 960, 870), "column": (700, 60, 700, 800)}
        for name, (x0, y0, x1, y1) in sides.items():
            cv2.line(image, (x0, y0), (x1, y1), BLACK if name in ("top", "column") else RED, 5)
            page.rules.append(Rule(x0, y0, x1, y1, 5.0))
        cv2.imwrite(master, image)
        cv2.imwrite(str(workspace.to_absolute(page.images.bilevel)),
                    np.where(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 140, 0, 255).astype(np.uint8))
        find_inks(Book("b", "", "", pages=[page]), workspace)
        self.assertEqual([rule.ink or "ink0" for rule in page.rules], ["ink1"] * 4 + ["ink0"])

    def test_a_gray_scan_and_a_one_ink_book_have_no_inks(self):
        self.assertEqual(self._find([[[RED] * 5, [BLACK] * 5]] * 8, gray=True).inks, [])
        self.assertEqual(self._find([[[BLACK] * 5, [BLACK] * 5]] * 8).inks, [])

    def test_the_writers_name_the_inks(self):
        book = self._find([[[BLACK] * 4, [RED] * 5, [RED] + [BLACK] * 3]] * 8)
        tex = convert_book_to_latex(book, self.root)
        self.assertIn("\\definecolor{ink1}{RGB}", tex)
        self.assertIn("\\textcolor{ink1}{lllll L}lll", tex)
        alto = convert_page_to_alto(book, book.pages[0]).getroot()
        styles = {s.get("ID"): s.get("FONTCOLOR") for s in alto.iter(f"{{{ALTO_NAMESPACE}}}TextStyle")}
        self.assertEqual(styles["ink1"], "%02X%02X%02X" % book.inks[1].rgb)
        self.assertTrue({s.get("STYLEREFS") for s in alto.iter(f"{{{ALTO_NAMESPACE}}}String")} - {None} <= set(styles))

    def test_a_one_ink_book_is_written_without_color(self):
        self.assertNotIn("color", convert_book_to_latex(self._find([[[BLACK] * 4]] * 8), self.root))


class ColorPageTest(unittest.TestCase):
    setUp = InkTest.setUp

    def test_the_color_page_fits_the_cleaned_images(self):
        workspace, page = _draw(self.root, [[[BLACK] * 20, [RED] * 20]] * 12)
        master = workspace.to_absolute(page.images.master)
        turn = cv2.getRotationMatrix2D((500, 450), -1.0, 1.0)
        cv2.imwrite(str(master), cv2.warpAffine(cv2.imread(str(master)), turn, (1000, 900),
                                                borderMode=cv2.BORDER_REPLICATE))
        [cleaned] = PageCleaner().process(page, workspace)
        self.assertAlmostEqual(cleaned.rotation, 1.0, delta=0.1)
        self.assertEqual(build_book_from_dict(convert_book_to_dict(Book("b", "", "", pages=[cleaned]))).pages[0],
                         cleaned)
        color = flatten(cv2.cvtColor(load_color_page(cleaned, workspace),
                                     cv2.COLOR_BGR2GRAY)).astype(int)  # as stage 1 evens it
        gray = cv2.imread(str(workspace.to_absolute(cleaned.images.gray)), cv2.IMREAD_GRAYSCALE).astype(int)
        self.assertLess(np.abs(color - gray)[50:-50, 50:-50].mean(), 2.0)

    def test_crops_are_in_color_on_white(self):
        ws, page = _draw(self.root, [[[RED] * 20]])
        crop = cv2.imread(str(AssetCropper().crop(page, (60, 60, 200, 40), self.root / "c.png", ws)))
        self.assertGreater(crop.reshape(-1, 3).max(0).min(), 250)  # paper
        b, g, r = crop.reshape(-1, 3)[crop.reshape(-1, 3).sum(1).argmin()]
        self.assertTrue(r > 170 and g < 80, (r, g, b))

    def test_a_speck_is_cropped_as_it_is(self):
        ws, page = _draw(self.root, [[[RED] * 20]])
        for size in ((2, 25), (25, 1)):  # a block the layout made of a speck beside the text
            crop = AssetCropper().crop(page, (60, 60, *size), self.root / "c.png", ws, print_only=True)
            self.assertEqual(cv2.imread(str(crop)).shape[1::-1], size)

    def test_a_dark_plate_to_the_edges_is_not_brightened(self):
        ws, page = _draw(self.root, [[[RED] * 20]])
        cv2.imwrite(str(ws.to_absolute(page.images.master)), np.full((900, 1000, 3), (40, 60, 90), np.uint8))
        crop = cv2.imread(str(AssetCropper().crop(page, (0, 0, 1000, 900), self.root / "c.png", ws)))
        self.assertEqual(crop[10, 10].tolist(), [40, 60, 90])


if __name__ == "__main__":
    unittest.main()
