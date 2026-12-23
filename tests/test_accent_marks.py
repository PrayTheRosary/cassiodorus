import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Baseline, Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, TextStyle,
                                      Word)
from cassiodorus.stages.font_loop.accent_marks import MarkReader

XH, PER_LINE = 20, 20  # pixels per x-height; letters in a line


def set_letter(book, g, letter: str) -> bool:
    word = g.line.words[g.word]
    word.glyphs[g.index].text = word.text = letter
    return True


class MarkTest(unittest.TestCase):
    def read(self, prints: list[tuple[str, str]]) -> list[str]:
        """The letters of a page once read. prints: how each was read, and what stands above its body: an accent
        ("/"), the foot of a letter of the line above ("|"), a rule ("-"), more of a letter too large for its line ("^")
        or nothing (" ")."""
        lines, rng = [], np.random.default_rng(1)
        page = np.full((80 * (len(prints) // PER_LINE + 2), 60 * PER_LINE + 80), 245, np.uint8)
        glyphs = []
        for i, (letter, above) in enumerate(prints):
            x, foot = 40 + 60 * (i % PER_LINE), 80 * (i // PER_LINE + 1)
            if i % PER_LINE == 0:
                lines.append(Line(f"l{len(lines)}", Box(40, foot - 2 * XH, 60 * PER_LINE, 2 * XH + 8),
                                  baseline=Baseline(((40, foot), (40 + 60 * PER_LINE, foot))), x_height=XH))
            cv2.rectangle(page, (x, foot - XH + 3), (x + 23, foot - 3), 20, 4)
            dx = int(rng.integers(-1, 2))
            if above == "/":
                cv2.line(page, (x + 10 + dx, foot - XH - 6), (x + 16 + dx, foot - XH - 14), 20, 4)
            elif above == "|":
                cv2.line(page, (x + 2, foot - 2 * XH), (x + 2, foot - XH - 8), 20, 5)
            elif above == "-":
                cv2.line(page, (x - 14, foot - XH - 8), (x + 38, foot - XH - 8), 20, 3)
            elif above == "^":
                cv2.line(page, (x + 9, foot - XH), (x + 16, foot - XH - 14), 20, 9)
            box = Box(x, foot - XH, 24, XH)
            lines[-1].words.append(Word(letter, box, glyphs=[Glyph(letter, box)], style_id="s0"))
            glyphs.append(SimpleNamespace(page=0, line=lines[-1], word=i % PER_LINE, index=0, label=letter, x0=x,
                                          x1=x + 24))
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "gray.png"), page)
            region = Region("r0", RegionType.TEXT, Box(0, 0, page.shape[1], page.shape[0]), lines=lines)
            images = PageImages("gray.png", gray="gray.png")
            book = Book("t", "t.pdf", "", pages=[Page(0, page.shape[1], page.shape[0], 300, images, regions=[region])],
                        styles=[TextStyle("s0")])
            changed = MarkReader(lambda: glyphs, set_letter).read(book, Workspace(Path(folder)))
        read = [w.text for line in lines for w in line.words]
        self.assertEqual(changed, sum(a != b for a, (b, _) in zip(read, prints)))
        self.assertEqual(read, [g.label for g in glyphs])
        return read

    def test_a_letter_the_readers_do_not_know_gets_its_mark(self):
        read = self.read([("æ", " ")] * 60 + [("ǽ", "/")] * 30 + [("æ", "/")] * 20)
        self.assertEqual(read, ["æ"] * 60 + ["ǽ"] * 50)

    def test_letters_that_the_readers_know_stay(self):
        prints = [("e", " ")] * 200 + [("é", "/")] * 60 + [("e", "/")] * 3
        self.assertEqual(self.read(prints), [letter for letter, _ in prints])

    def test_what_is_no_accent_makes_none(self):
        read = self.read([("æ", " ")] * 60 + [("ǽ", "/")] * 30 + [("æ", "/")] * 20
                         + [("æ", "-")] * 5 + [("æ", "|")] * 5)
        self.assertEqual(read, ["æ"] * 60 + ["ǽ"] * 50 + ["æ"] * 10)

    def test_a_letter_larger_than_its_line_bears_no_mark(self):
        prints = [("a", " ")] * 120 + [("ä", "/")] * 40 + [("a", "^")] * 20
        self.assertEqual(self.read(prints), [letter for letter, _ in prints])

    def test_a_mark_below_is_not_looked_for_above(self):
        prints = [("c", " ")] * 60 + [("ç", "/")] * 30 + [("c", "/")] * 20
        self.assertEqual(self.read(prints), [letter for letter, _ in prints])


if __name__ == "__main__":
    unittest.main()
