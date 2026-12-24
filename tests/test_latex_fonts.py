"""The fonts of the finished PDF, and the text that its readers find in it (stages/emit/latex_fonts.py)."""

from __future__ import annotations

import re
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
                                      Word, to_alternate_character)
from cassiodorus.stages.emit.latex_blocks import choose_nominal_size, measure_type_sizes
from cassiodorus.stages.emit.latex_fonts import (
    SECOND_SHAPE_BASE_CODE,
    SELECTION_ASCENT_EM,
    SELECTION_DESCENT_EM,
    LETTER_SPACING_STEP_EM,
    MARGIN_TRIM_EM,
    SPACING_SCRIPT_NAME,
    Faces,
)
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.emit.latex_words import XHEIGHT_EM, FontCommands

WIDE = 0.5  # em: every letter's advance, its ink a bar from 0.05 to 0.45
SIZE = 10.0  # points
DPI = 720.0  # ten pixels a point
TOOLS = shutil.which("lualatex") and shutil.which("pdftotext")


def write_font(path: Path, letters: str = "abcdefghijklmnopqrstuvwxyz.",
               left_side: tuple[tuple[int, int], ...] = ()) -> None:
    """Letters that are plain bars; `left_side`: points between the lower and the upper left corner."""
    names = {ord(c): f"uni{ord(c):04X}" for c in letters} | {0x20: "space",
                                                             ord(to_alternate_character("a")): "uni0061.alt"}
    shapes = {}
    for name in [".notdef", *names.values()]:
        pen = T2CharStringPen(500, None)
        if name != "space":
            top = 250 if name.endswith(".alt") else 460
            pen.moveTo((50, 0))
            for point in (*left_side, (50, top), (450, top), (450, 0)):
                pen.lineTo(point)
            pen.closePath()
        shapes[name] = pen.getCharString()
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(list(shapes))
    fb.setupCharacterMap(names)
    fb.setupCFF("Test-s0", {"FullName": "Test s0"}, shapes, {})
    fb.setupHorizontalMetrics({name: (500, 50) for name in shapes})
    fb.setupHorizontalHeader(ascent=1050, descent=-420)
    fb.setupNameTable({"familyName": "Test s0", "styleName": "Regular", "fullName": "Test s0", "psName": "Test-s0"})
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
        self.path = self.root / "s0.otf"

    def written(self, faces: Faces, name: str) -> TTFont:
        faces.write()
        return TTFont(str(self.root / "fonts" / name))

    def bounds(self, font: TTFont, glyph: str) -> tuple[float, float, float, float]:
        pen = BoundsPen(font.getGlyphSet())
        font.getGlyphSet()[glyph].draw(pen)
        return pen.bounds

    def test_letterspaced_type_has_no_font_file_of_its_own(self):
        faces = Faces(self.root / "fonts")
        plain, plain_options = faces.get_file_and_options(self.path)
        self.assertEqual(faces.preamble(), [])
        spaced, spaced_options = faces.get_file_and_options(self.path, 4)
        self.assertEqual(spaced, plain)
        self.assertNotEqual(spaced_options, plain_options)
        self.assertIn("-liga", spaced_options)  # no two letters joined
        (self.root / "fonts").mkdir()
        write_font(self.root / "fonts" / "s0-+4.otf")  # left by an earlier run
        faces.write()
        self.assertEqual(sorted(file.name for file in (self.root / "fonts").iterdir()), [SPACING_SCRIPT_NAME, "s0.otf"])

    @unittest.skipUnless(TOOLS, "needs lualatex and poppler")
    def test_letterspaced_words_are_as_wide_as_asked_and_stay_whole(self):
        for em in (1.0, 0.5):
            with self.subTest(em):
                # luaotfload knows a font that it has cached by name, size and second
                font_path = self.root / f"spaced-{em}.otf"
                write_font(font_path)
                faces = Faces(self.root / "fonts", em)
                declared = "".join(f"\\newfontfamily\\{name}{{{file}}}[{options}]\n" for name, (file, options) in (
                    ("plain", faces.get_file_and_options(font_path)),
                    ("spaced", faces.get_file_and_options(font_path, 10))))
                faces.write()
                cmap = TTFont(str(self.root / "fonts" / font_path.name)).getBestCmap()
                last_n = f"\\char{next((code for code, name in cmap.items() if name == 'uni006E.end'), ord('n'))} "
                boxes = "\\plain nn", "\\spaced nn", f"\\plain{last_n}", f"\\spaced{last_n}"
                (self.root / "book.tex").write_text("\n".join((
                    "\\documentclass{article}\\usepackage{fontspec}\\pagestyle{empty}\\newcount\\cebreaks",
                    *faces.preamble(), declared + "\\begin{document}\\fontsize{10}{12}",
                    *(f"\\setbox0\\hbox{{{box}}}\\typeout{{WIDTH \\the\\wd0}}" for box in boxes),
                    "\\plain annos {\\spaced dominorum} mensium\\end{document}\n")))
                log = subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=self.root,
                                     capture_output=True, text=True).stdout
                widths = [float(width) for width in re.findall(r"WIDTH ([\d.]+)pt", log)]
                self.assertAlmostEqual(widths[0], 20 * WIDE, delta=0.02)
                self.assertAlmostEqual(widths[1], 20 * (WIDE + 10 * LETTER_SPACING_STEP_EM), delta=0.02)
                if em != 1.0:  # a line's last letter has a form of its own, which ends at its ink
                    self.assertAlmostEqual(widths[3], widths[2], delta=0.02)
                text = subprocess.run(["pdftotext", "book.pdf", "-"], cwd=self.root, capture_output=True, text=True)
                self.assertEqual(text.stdout.split(), ["annos", "dominorum", "mensium"])

    def test_a_second_shape_has_a_character_of_its_own(self):
        faces = Faces(self.root / "fonts")
        name, _ = faces.get_file_and_options(self.path)
        self.assertEqual(faces.letter(str(self.path), "n"), "n")
        second = faces.letter(str(self.path), to_alternate_character("a"))
        self.assertTrue(0xE000 <= ord(second) <= 0xF8FF)  # poppler reads the names of these alone
        self.assertEqual(self.written(faces, name).getBestCmap()[ord(second)], "uni0061.alt")

    def test_a_letter_the_font_lacks_is_set_beside_a_second_shape(self):
        book = two_columns("s0.otf", 15.0)
        first_word = book.pages[0].regions[1].lines[0].words[0]  # "annos"
        first_word.text, first_word.glyphs[1].text = "aËnos", "Ë"
        first_word.glyphs[0].variant = 1
        tex = convert_book_to_latex(book, self.root, self.root / "fonts")
        second_shape = chr(SECOND_SHAPE_BASE_CODE)
        self.assertIn(second_shape + "{\\cefallback Ë}nos", tex)

    def test_a_smaller_nominal_size_has_larger_glyphs(self):
        faces = Faces(self.root / "fonts", em=0.5)
        name, options = faces.get_file_and_options(self.path)
        self.assertIn("Scale=0.5", options)
        font = self.written(faces, name)
        self.assertEqual(self.bounds(font, "uni006E"), (100, 0, 900, 920))
        self.assertEqual(font["head"].unitsPerEm, 1000)
        self.assertEqual((font["hhea"].ascent, font["hhea"].descent),
                         (2000 * SELECTION_ASCENT_EM, -2000 * SELECTION_DESCENT_EM))

    def test_an_outline_of_many_steps_keeps_its_shape(self):
        """An ornate initial has thousands of steps of a unit or two; rounded one by one, they made it twice as wide."""
        write_font(self.path, left_side=tuple((50 + height % 2, height) for height in range(1, 460)))
        for em in (0.65, 0.61):
            faces = Faces(self.root / "fonts", em=em)
            font = self.written(faces, faces.get_file_and_options(self.path)[0])
            for form in ("", ".begin", ".end"):
                left, bottom, right, top = self.bounds(font, "uni006E" + form)
                for measured, true_size in ((bottom, 0), (right - left, 400 / em), (top, 460 / em)):
                    self.assertAlmostEqual(measured, true_size, delta=1.5, msg=f"{em} {form}")

    def test_the_letters_at_a_margin_leave_out_the_paper_beside_them(self):
        faces = Faces(self.root / "fonts", em=0.5)  # every measure of the font twice as large
        font = self.written(faces, faces.get_file_and_options(self.path)[0])
        inside = 2000 * MARGIN_TRIM_EM
        self.assertEqual(font["hmtx"]["uni006E.end"][0], 900 - inside)  # its ink ends at 900
        self.assertEqual(self.bounds(font, "uni006E.end"), (100, 0, 900, 920))
        self.assertEqual(font["hmtx"]["uni006E.begin"][0], 1000 - 100 - inside)
        self.assertEqual(self.bounds(font, "uni006E.begin"), (-inside, 0, 800 - inside, 920))
        self.assertTrue(faces.preamble())
        self.assertEqual(Faces(self.root / "fonts").preamble(), [])  # no columns that stand close

    def test_without_a_folder_the_fonts_are_used_as_they_are(self):
        faces = Faces()
        self.assertEqual(faces.letter(str(self.path), "n"), "n")
        self.assertIn(f"Path={self.root}/", faces.get_file_and_options(self.path)[1])

    def test_only_columns_that_stand_close_get_a_smaller_nominal_size(self):
        for gutter, em in ((5.0, 0.687), (15.0, 1.0)):
            book = two_columns("s0.otf", gutter)
            book.pages *= 2
            commands, styles = FontCommands(book, self.root, Faces()), {s.id: s for s in book.styles}
            found = choose_nominal_size(book, measure_type_sizes(book, commands, styles), commands, styles)
            self.assertAlmostEqual(found, em, delta=0.01)  # joins lines 10 points apart

    @unittest.skipUnless(TOOLS, "needs lualatex and poppler")
    def test_readers_of_the_pdf_find_whole_words_column_by_column(self):
        book = two_columns("s0.otf", 5.0)
        book.pages.append(two_columns("s0.otf", 5.0).pages[0])
        (self.root / "book.tex").write_text(convert_book_to_latex(book, self.root, self.root / "fonts"))
        subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=self.root, capture_output=True)
        text = subprocess.run(["pdftotext", "-l", "1", "book.pdf", "-"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(text.stdout.split(), ["xx", *["annos", "dominorum", "mensi"] * 12,
                                               *["salves", "reginas", "matrum"] * 12])


if __name__ == "__main__":
    unittest.main()
