"""Headings in capitals, set in a font made for the text (stages/emit/latex_page.py)."""

import re
import unittest
from unittest.mock import patch

from cassiodorus.shared.model import Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.emit import latex_page
from cassiodorus.stages.emit.latex_page import XHEIGHT_EM, _line, _line_sizes, _stretch

CMDS = {"s0": "\\cefontA", "@\\cefontA": "/fonts/s0.otf"}


class _Font:
    """Capitals 0.7 em high, small letters as high as their x-height; all have ink 0.6 em wide after 0.05 em."""

    def has(self, ch: str) -> bool:
        return ch.isalpha()

    def height(self, ch: str) -> float:
        return 0.7 if ch.isupper() else XHEIGHT_EM

    def width(self, ch: str) -> float:
        return 0.6

    def left(self, text: str) -> float:
        return 0.05

    right = left


def _set(name: str, text: str, size: float, wide: float = 1.0, pitch: float = 0.7) -> Line:
    """A line printed at this size (72 dpi: a pixel is a point), its letters so many times as wide as the font's."""
    glyphs, words, x = [], [], 100.0
    for word in text.split():
        glyphs = []
        for c in word:
            box = Box(round(x), 100, round(0.6 * size * wide), round(_Font().height(c) * size))
            # measured by the middle of its print
            glyphs.append(Glyph(c, box, origin=x + 0.3 * size * wide - 0.35 * size))
            x += pitch * size * wide
        words.append(Word(word, Box(glyphs[0].box.x, 100, glyphs[-1].box.right - glyphs[0].box.x, 70), glyphs=glyphs,
                          style_id="s0"))
        x += 0.3 * size
    return Line(name, Box(100, 100, round(x) - 100, 70), words)


@patch.object(latex_page, "_bearings", lambda path: _Font())
class HeadingTest(unittest.TestCase):
    def _sizes(self, *lines: Line) -> dict[str, float]:
        return _line_sizes(Region("r", RegionType.TEXT, Box(0, 0, 900, 500), list(lines)), 72.0, CMDS)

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
        for wide, expected in ((0.6, 0.6), (1.5, 1.5), (0.95, 1.0), (1.1, 1.0)):
            line = _set("a", "FERIA QUINTA", 100, wide)
            self.assertAlmostEqual(_stretch(line, 100, 72.0, CMDS), expected, delta=0.01)
        self.assertEqual(_stretch(_set("a", "FERIA quinta", 100, 0.6), 100, 72.0, CMDS), 1.0)  # text
        self.assertEqual(_stretch(_set("a", "DIE", 100, 0.6), 100, 72.0, CMDS), 1.0)  # too few to tell

    def test_narrow_letters_are_set_in_the_middle_of_their_print(self):
        line = _set("a", "FERIA", 100, 0.6)
        page = Page(0, 1000, 1000, 72.0, PageImages("m.png"))
        tex = _line(page, line, 100, CMDS, {})
        self.assertEqual(re.findall(r"\\scalebox\{([\d.]+)\}\[1\]\{(\w)\}", tex), [("0.600", c) for c in "FERIA"])
        self.assertAlmostEqual(float(re.match(r"\\put\(([\d.]+),", tex)[1]), 100 - 0.05 * 0.6 * 100, delta=0.6)
        self.assertNotIn("scalebox", _line(page, _set("a", "FERIA", 100), 100, CMDS, {}))


if __name__ == "__main__":
    unittest.main()
