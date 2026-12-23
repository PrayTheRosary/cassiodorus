"""The fonts of the finished PDF, and the text that its readers find in it (stages/emit/faces.py)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.ttLib import TTFont

from cassiodorus.shared.model import (Book, Box, Font, Glyph, Line, Page, PageImages, Region, RegionType, TextStyle,
                                      Word, alternate)
from cassiodorus.stages.emit.faces import ABOVE, BELOW, STEP, Faces
from cassiodorus.stages.emit.latex_page import XHEIGHT_EM, _bounds, _font_commands, _nominal_size, book_to_latex

WIDE = 0.5  # em: every letter's advance, its ink a bar from 0.05 to 0.45
SIZE = 10.0  # points
DPI = 720.0  # ten pixels a point
TOOLS = shutil.which("lualatex") and shutil.which("pdftotext")


def write_font(path: Path, letters: str = "abcdefghijklmnopqrstuvwxyz.") -> None:
    names = {ord(c): f"uni{ord(c):04X}" for c in letters} | {0x20: "space", ord(alternate("a")): "uni0061.alt"}
    shapes = {}
    for name in [".notdef", *names.values()]:
        pen = T2CharStringPen(500, None)
        if name != "space":
            top = 250 if name.endswith(".alt") else 460
            pen.moveTo((50, 0))
            for point in ((50, top), (450, top), (450, 0)):
                pen.lineTo(point)
            pen.closePath()
        shapes[name] = pen.getCharString()
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(list(shapes))
    fb.setupCharacterMap(names)
    fb.setupCFF("Test-s0", {"FullName": "Test s0"}, shapes, {})
    fb.setupHorizontalMetrics({name: (500, 50) for name in shapes})
    fb.setupHorizontalHeader(ascent=1050, descent=-420)
    fb.setupNameTable({"familyName": "Test s0", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=1050, sTypoDescender=-420, usWinAscent=1050, usWinDescent=420)
    fb.setupPost()
    fb.save(str(path))


def line(name: str, text: str, x: float, y: float, end: float | None = None) -> Line:
    """A line in points, set in the test font; justified to `end` when given."""
    parts = text.split()
    gap = 3.0
    if end is not None and len(parts) > 1:
        gap = (end - x - WIDE * SIZE * sum(map(len, parts))) / (len(parts) - 1)
    k, words = DPI / 72, []
    for part in parts:
        glyphs = []
        for c in part:
            box = Box(round((x + 0.5) * k), round((y - 4.6) * k), round(4 * k), round(4.6 * k))
            glyphs.append(Glyph(c, box, origin=x * k, baseline=y * k))
            x += WIDE * SIZE
        left = glyphs[0].box.x
        words.append(Word(part, Box(left, glyphs[0].box.y, glyphs[-1].box.right - left, round(4.6 * k)), glyphs=glyphs,
                          style_id="s0"))
        x += gap
    left = words[0].box.x
    return Line(name, Box(left, words[0].box.y, words[-1].box.right - left, round(4.6 * k)), words,
                x_height=XHEIGHT_EM * SIZE * k)


def two_columns(font: str, gutter: float) -> Book:
    """Two justified columns, 100 points wide, their lines 10 points apart; a page number above the gap."""
    left = [line(f"l{i}", "annos dominorum mensi", 20, 40 + 10 * i, 120) for i in range(12)]
    right = [line(f"r{i}", "salves reginas matrum", 120 + gutter, 40 + 10 * i, 220 + gutter) for i in range(12)]
    regions = [Region("n", RegionType.PAGE_NUMBER, Box(1150, 100, 100, 50), [line("n", "xx", 117, 15)], 0),
               Region("l", RegionType.TEXT, Box(200, 350, 1000, 1200), left, 1),
               Region("r", RegionType.TEXT, Box(1250, 350, 1000, 1200), right, 2)]
    page = Page(0, 2500, 2000, DPI, PageImages("m.png"), regions=regions)
    return Book("b", "", "", pages=[page], styles=[TextStyle("s0", "f0")], fonts=[Font("f0", "", path=font)])


class FacesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        write_font(self.root / "s0.otf")
        self.path = str(self.root / "s0.otf")

    def test_a_letter_is_as_wide_as_the_next_stands_after_it(self):
        faces = Faces(self.root / "fonts")
        self.assertEqual(faces.letter(self.path, "n", room=WIDE + 0.03), "n")  # about where the font puts it
        self.assertEqual(faces.letter(self.path, "n", most=WIDE), "n")
        far, near, last = (faces.letter(self.path, "n", **at) for at in ({"room": 0.96}, {"room": 0.3}, {"most": 0.3}))
        self.assertEqual(faces.letter(self.path, "n", room=0.98), far)  # one copy for all about so wide
        second = faces.letter(self.path, alternate("a"))
        self.assertEqual(len({far, near, last, second, "n", alternate("a")}), 6)
        self.assertEqual(faces.letter(self.path, "\u00f1", room=1.0), "\u00f1")  # not in the font
        faces.write()
        font = TTFont(str(self.root / "fonts" / "s0.otf"))
        shapes, cmap = font.getGlyphSet(), font.getBestCmap()
        for copy, of, width in ((far, "n", 0.96), (near, "n", 0.3), (last, "n", 0.3), (second, alternate("a"), WIDE)):
            name = cmap[ord(copy)]
            self.assertEqual(name.split(".")[0], cmap[ord(of)].split(".")[0])  # it tells the PDF the letter
            self.assertAlmostEqual(font["hmtx"][name][0] / 1000, width, delta=STEP)
            bounds = []
            for glyph in (name, cmap[ord(of)]):
                pen = BoundsPen(shapes)
                shapes[glyph].draw(pen)
                bounds.append(pen.bounds)
            self.assertEqual(*bounds)

    def test_a_letter_that_begins_later_keeps_its_place(self):
        faces = Faces(self.root / "fonts")
        copy = faces.letter(self.path, "n", room=WIDE - 3 * STEP, lead=3)
        faces.write()
        font = TTFont(str(self.root / "fonts" / "s0.otf"))
        name, pen = font.getBestCmap()[ord(copy)], BoundsPen(font.getGlyphSet())
        font.getGlyphSet()[name].draw(pen)
        self.assertAlmostEqual(pen.bounds[0], 50 - 3000 * STEP, delta=1)

    def test_a_smaller_nominal_size_has_larger_glyphs(self):
        faces = Faces(self.root / "fonts", em=0.5)
        self.assertIn("Scale=0.5", faces.options(Path(self.path)))
        faces.write()
        font = TTFont(str(self.root / "fonts" / "s0.otf"))
        pen = BoundsPen(font.getGlyphSet())
        font.getGlyphSet()["uni006E"].draw(pen)
        self.assertEqual(pen.bounds, (100, 0, 900, 920))
        self.assertEqual(font["head"].unitsPerEm, 1000)
        self.assertEqual((font["hhea"].ascent, font["hhea"].descent), (2000 * ABOVE, -2000 * BELOW))

    def test_without_a_folder_the_fonts_are_used_as_they_are(self):
        faces = Faces()
        self.assertEqual(faces.letter(self.path, "n", room=1.0), "n")
        self.assertEqual(faces.options(Path(self.path)), f"Path={self.root}/")

    def test_columns_that_stand_close_get_a_smaller_nominal_size_and_bounds(self):
        for gutter, close in ((5.0, True), (15.0, False)):
            book = two_columns(self.path, gutter)
            _, commands = _font_commands(book, self.root, Faces())
            book.pages *= 2
            em = _nominal_size(book, commands)
            self.assertAlmostEqual(em, 0.687 if close else 1.0, delta=0.01)  # joins lines 10 points apart
            bounds = _bounds(book.pages[0], dict.fromkeys((f"{c}{i}" for c in "lr" for i in range(12)), SIZE), em)
            if not close:
                self.assertEqual(bounds, {})
                continue
            self.assertEqual(len(bounds), 24)
            (_, end), (begin, _) = bounds["l3"], bounds["r3"]
            self.assertAlmostEqual((begin - end) / DPI * 72, em * SIZE, delta=0.5)
            self.assertGreater(begin / DPI * 72, 125)
            self.assertLess(end / DPI * 72, 120)

    @unittest.skipUnless(TOOLS, "needs lualatex and poppler")
    def test_readers_of_the_pdf_find_whole_words_column_by_column(self):
        book = two_columns(self.path, 5.0)
        spaced = book.pages[0].regions[1].lines[4].words[1]  # its letters are set apart, over some of the gap
        for i, g in enumerate(spaced.glyphs):
            g.origin += 2.0 * (i - 4) + (15.0 if i > 5 else 0.0)
        book.pages.append(two_columns(self.path, 5.0).pages[0])
        (self.root / "book.tex").write_text(book_to_latex(book, self.root, self.root / "fonts"))
        subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=self.root, capture_output=True)
        text = subprocess.run(["pdftotext", "-l", "1", "book.pdf", "-"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(text.stdout.split(), ["xx", *["annos", "dominorum", "mensi"] * 12,
                                               *["salves", "reginas", "matrum"] * 12])


if __name__ == "__main__":
    unittest.main()
