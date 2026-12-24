"""Drop caps set as text: their fonts, their inks, and what is left of the page's decoration image."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Book, Box, Font, Glyph, Initial, Line, Page, PageImages, Region, RegionType,
                                      TextStyle, Word, build_book_from_dict, convert_book_to_dict)
from cassiodorus.stages.assets.ink_colors import find_inks
from cassiodorus.stages.assets.crop_assets import AssetCropper
from cassiodorus.stages.assets.assets_stage import _crop_region
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.font_loop.initial_fonts import (
    _is_clear_of_text,
    _collect_designs,
    _group_into_faces,
    build_initial_fonts,
)

RED = (50, 45, 190)  # BGR


def _initial(letter: str, box: Box, design: str = "", **kw) -> Initial:
    return Initial(Glyph(letter, box, cluster_id=design or letter, **kw), None)


def _drawn(folder: Path, letters: str, height: float = 4.0) -> Book:
    """Pages of three initials each, drawn with a pen, and a line of text far from them."""
    book = Book("b", "", "", styles=[TextStyle("s0", "f0", 10.0)], fonts=[Font("f0", "")])
    rng = np.random.default_rng(1)
    for n in range(0, len(letters), 3):
        image = np.full((400, 900), 235, np.uint8)
        page = Page(n // 3, 900, 400, 300.0, PageImages(f"{n}.png", f"{n}.png", f"{n}.png"))
        for i, c in enumerate(letters[n:n + 3]):
            alone = np.zeros_like(image)
            cv2.putText(alone, c, (60 + 280 * i + int(rng.integers(5)), 200 + int(rng.integers(5))),
                        cv2.FONT_HERSHEY_TRIPLEX, height, 255, 9)
            x, y, w, h = cv2.boundingRect(alone)
            image[alone > 0] = 30
            page.initials.append(_initial(c, Box(x, y, w, h)))
        cv2.imwrite(str(folder / f"{n}.png"), cv2.GaussianBlur(image, (3, 3), 0))
        text = Line("t", Box(50, 330, 700, 40), [Word("text", Box(50, 330, 200, 40))])
        page.regions = [Region("r", RegionType.TEXT, text.box, [text], 0)]
        book.pages.append(page)
    return book


class FaceTest(unittest.TestCase):
    def _book(self, *caps: tuple[str, str, int]) -> Book:
        """Three prints of each (letter, design, height)."""
        page = Page(0, 5000, 5000, 300.0, PageImages(""))
        page.initials = [_initial(c, Box(200 * n + 9, 9, 80, h), design) for n, (c, design, h) in enumerate(caps * 3)]
        return Book("b", "", "", pages=[page])

    def test_designs_of_a_height_are_a_face_and_a_second_design_of_a_letter_goes_into_the_next(self):
        faces = _group_into_faces(_collect_designs(self._book(("D", "a", 90), ("O", "b", 92), ("D", "c", 91),
                                                              ("S", "d", 250))))
        self.assertEqual(sorted("".join(sorted(f.designs)) for f in faces), ["D", "DO", "S"])

    def test_a_tail_does_not_make_a_letter_taller(self):
        faces = _group_into_faces(_collect_designs(self._book(("D", "a", 90), ("Q", "b", 110), ("O", "c", 110))))
        self.assertEqual(sorted("".join(sorted(f.designs)) for f in faces), ["DQ", "O"])

    def test_a_print_that_a_word_reaches_into_is_not_alone(self):
        def page(word: Box) -> Page:
            line = Line("l", word, [Word("N", word)])
            return Page(0, 900, 900, 300.0, PageImages(""), regions=[Region("r", RegionType.TEXT, word, [line])])

        cap = Box(100, 100, 100, 100)
        self.assertTrue(_is_clear_of_text(cap, page(Box(195, 100, 60, 40))))
        self.assertFalse(_is_clear_of_text(cap, page(Box(170, 100, 60, 40))))
        self.assertTrue(_is_clear_of_text(cap, page(Box(100, 190, 300, 40))))  # the line below, which a box may touch


class BuildTest(unittest.TestCase):
    def test_prints_are_set_where_they_stand(self):
        with tempfile.TemporaryDirectory() as d:
            book = _drawn(Path(d), "DOEDOEDOE")
            self.assertEqual(build_initial_fonts(book, Workspace(Path(d))), 9)
            self.assertEqual([s.id for s in book.styles], ["s0", "initials0"])  # the text's style stays the first
            self.assertTrue((Path(d) / book.fonts[1].path).exists())
            self.assertEqual(Path(book.fonts[1].path).parent, Path("stages/06-font_loop/fonts"))
            for page in book.pages:
                for g in (i.letter for i in page.initials):
                    self.assertEqual(g.style_id, "initials0")
                    self.assertAlmostEqual(g.baseline, g.box.bottom, delta=3)
                    self.assertTrue(g.box.x - 0.15 * g.box.w <= g.origin <= g.box.x + 3, (g.text, g.origin, g.box))

    def test_a_design_with_few_prints_stays_a_picture(self):
        with tempfile.TemporaryDirectory() as d:
            book = _drawn(Path(d), "DODODS")
            self.assertEqual(build_initial_fonts(book, Workspace(Path(d))), 3)  # O and S: two prints and one
            self.assertEqual({i.letter.text for p in book.pages for i in p.initials if i.letter.style_id}, {"D"})


class OutputTest(unittest.TestCase):
    def test_the_layer_loses_the_initials_that_are_text(self):
        with tempfile.TemporaryDirectory() as d:
            layer = np.zeros((300, 300, 4), np.uint8)
            layer[50:120, 50:120, 3] = layer[200:204, 10:290, 3] = 255  # a letter and a rule
            cv2.imwrite(str(Path(d) / "layer.png"), layer)
            cropper, path, dest = AssetCropper(), Path(d) / "layer.png", Path(d) / "images" / "left.png"
            self.assertEqual(cropper.clear(path, [Box(50, 50, 70, 70)], dest), dest)
            left = cv2.imread(str(dest), cv2.IMREAD_UNCHANGED)[..., 3] > 0
            self.assertEqual((left[50:120, 50:120].any(), left[200:204, 10:290].all()), (False, True))
            self.assertIsNone(cropper.clear(path, [Box(50, 50, 70, 70), Box(10, 200, 280, 4)], dest))

            box = Box(0, 0, 300, 300)
            region = Region("p0-decoration", RegionType.FIGURE, box, fallback_image="layer.png")
            page = Page(0, 300, 300, 300.0, PageImages("layer.png"), regions=[region])
            page.initials = [_initial("I", Box(50, 50, 70, 70), style_id="initials0"), _initial("J", Box(10, 200, 280, 4))]
            got = _crop_region(cropper, page, region, Path(d) / "images", Workspace(Path(d)))
            left = cv2.imread(str(Path(d) / got.fallback_image), cv2.IMREAD_UNCHANGED)[..., 3] > 0
            self.assertTrue(left[200:204, 10:290].all())  # J has no font: it stays

    def test_a_red_initial_is_set_in_red_before_its_line(self):
        with tempfile.TemporaryDirectory() as d:
            workspace = Workspace(Path(d))
            image = np.full((900, 1000, 3), (190, 220, 232), np.uint8)
            words, initials = [], []
            for n in range(30):  # words of black strokes, and red initials left of every line
                x, y = 200 + 120 * (n % 6), 60 + 160 * (n // 6)
                image[y:y + 40, x:x + 60] = (45, 50, 55)
                words.append(Word("a", Box(x, y, 80, 44), glyphs=[Glyph("a", Box(x, y, 80, 44))]))
            for n in range(24):
                x, y = 40 + 30 * (n % 5), 50 + 160 * (n // 5)
                image[y:y + 90, x:x + 14] = RED
                initials.append(_initial("I", Box(x - 4, y, 24, 90), style_id="initials0", origin=float(x),
                                         baseline=float(y + 90)))
            initials[0].line_id = "l0"
            cv2.imwrite(str(Path(d) / "m.png"), image)
            cv2.imwrite(str(Path(d) / "b.png"), np.where(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 140, 0, 255))
            lines = [Line(f"l{i}", Box(200, 60 + 160 * i, 760, 44), words[6 * i:6 * i + 6]) for i in range(5)]
            page = Page(0, 1000, 900, 300.0, PageImages("m.png", bilevel="b.png"), initials=initials,
                        regions=[Region("r", RegionType.TEXT, Box(200, 60, 760, 700), lines, 0)])
            book = find_inks(Book("b", "", "", pages=[page], styles=[TextStyle("s0"), TextStyle("initials0", "f1", 40.0)],
                                  fonts=[Font("f1", "I", path="i.otf")]), workspace)
            (Path(d) / "i.otf").touch()
            self.assertEqual({i.letter.ink for i in book.pages[0].initials}, {"ink1"})
            self.assertEqual(build_book_from_dict(convert_book_to_dict(book)), book)
            tex = [row for row in convert_book_to_latex(book, Path(d)).splitlines() if "\\textcolor{ink1}{I}" in row]
        self.assertRegex(tex[0], r"\\cedrop\{.*\\fontsize\{40\.00bp\}.*\\textcolor\{ink1\}\{I\}\}.*a a a")
        self.assertEqual(len(tex), 24)


if __name__ == "__main__":
    unittest.main()
