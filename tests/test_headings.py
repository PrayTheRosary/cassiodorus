"""Headings in capitals, set in a font made for the text (stages/emit/latex_words.py, latex_blocks.py)."""

import unittest
from pathlib import Path
from unittest.mock import patch

from cassiodorus.shared.model import (Book, Box, Font, Glyph, Line, Page, PageImages, Region, RegionType, TextStyle,
                                      Word)
from cassiodorus.stages.emit import latex_blocks, latex_words
from cassiodorus.stages.emit.latex_fonts import Faces
from cassiodorus.stages.emit.latex_words import XHEIGHT_EM, FontCommands, measure_line_sizes, measure_width_ratio

CMDS = FontCommands(Book("b", "", "", styles=[TextStyle("s0", "f0")], fonts=[Font("f0", "", path="s0.otf")]),
                    Path("/fonts"), Faces())


class _Font:
    """Capitals 0.7 em high, small letters as high as their x-height; all have ink 0.6 em wide after 0.05 em."""

    def has(self, letter: str) -> bool:
        return letter.isalpha()

    def height(self, letter: str) -> float:
        return 0.7 if letter.isupper() else XHEIGHT_EM

    def width(self, letter: str) -> float:
        return 0.6

    def left(self, text: str) -> float:
        return 0.05

    right = left

    def advance(self, text: str) -> float:
        return 0.7 * len(text)


def _set(name: str, text: str, size: float, wide: float = 1.0, pitch: float = 0.7) -> Line:
    """A line printed at this size (72 dpi: a pixel is a point), its letters so many times as wide as the font's."""
    glyphs, parts, x = [], [], 100.0
    for word in text.split():
        glyphs = []
        for c in word:
            box = Box(round(x), 100, round(0.6 * size * wide), round(_Font().height(c) * size))
            # measured by the middle of its print
            glyphs.append(Glyph(c, box, origin=x + 0.3 * size * wide - 0.35 * size))
            x += pitch * size * wide
        parts.append(Word(word, Box(glyphs[0].box.x, 100, glyphs[-1].box.right - glyphs[0].box.x, 70), glyphs=glyphs,
                          style_id="s0"))
        x += 0.3 * size
    return Line(name, Box(100, 100, round(x) - 100, 70), parts)


@patch.object(latex_blocks, "load_metrics", lambda path: _Font())
@patch.object(latex_words, "load_metrics", lambda path: _Font())
class HeadingTest(unittest.TestCase):
    def _sizes(self, *lines: Line) -> dict[str, float]:
        return measure_line_sizes(Region("r", RegionType.TEXT, Box(0, 0, 900, 500), list(lines)), 72.0, CMDS)

    def test_a_heading_above_small_print_keeps_its_size(self):
        sizes = self._sizes(_set("a", "IN FESTO", 100), _set("b", "summa ecclesia romana", 50))
        self.assertAlmostEqual(sizes["a"], 100, delta=2)
        self.assertAlmostEqual(sizes["b"], 50, delta=2)

    def test_a_few_capitals_have_the_size_of_their_block(self):
        sizes = self._sizes(_set("a", "DIE", 100), _set("b", "summa ecclesia romana", 50))
        self.assertEqual(sizes["a"], sizes["b"])

    def test_capitals_of_about_the_blocks_size_have_it_too(self):
        sizes = self._sizes(_set("a", "EADEM DIE", 55), _set("b", "summa ecclesia romana", 50))
        self.assertEqual(sizes["a"], sizes["b"])

    def test_narrow_and_wide_capitals(self):
        for wide, expected in ((0.6, 0.6), (1.5, 1.5), (0.95, 1.0), (1.1, 1.0), (3.0, 1.0)):
            line = _set("a", "FERIA QUINTA", 100, wide)
            self.assertAlmostEqual(measure_width_ratio(line, 100, 72.0, CMDS), expected, delta=0.01)
        self.assertEqual(measure_width_ratio(_set("a", "FERIA quinta", 100, 0.6), 100, 72.0, CMDS), 1.0)  # text
        self.assertEqual(measure_width_ratio(_set("a", "DIE", 100, 0.6), 100, 72.0, CMDS), 1.0)  # too few to tell

    def test_a_line_in_narrow_letters_is_scaled(self):
        page = Page(0, 1000, 1000, 72.0, PageImages("m.png"))
        left, _, tex = latex_blocks.build_line_tex(page, _set("a", "FERIA QUINTA", 100, 0.6), 100, CMDS, {})
        self.assertIn("\\scalebox{0.600}[1]{FERIA QUINTA}", tex)
        self.assertAlmostEqual(left, 100 - 0.05 * 60, delta=0.1)
        self.assertNotIn("scalebox", latex_blocks.build_line_tex(page, _set("a", "FERIA QUINTA", 100), 100, CMDS,
                                                                 {})[2])


if __name__ == "__main__":
    unittest.main()
