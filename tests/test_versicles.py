import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Baseline, Book, Box, Glyph, Line, Page, PageImages, Reading, Region, RegionType,
                                      TextStyle, Word)
from cassiodorus.stages.typography.versicles import VersicleReader

XH, PER_LINE = 20, 10  # pixels per x-height; words in a line


def set_letter(book, g, letter: str) -> bool:
    word = g.line.words[g.word]
    word.glyphs[g.index].text, word.text = letter, letter + word.text[1:]
    return True


def draw(page: np.ndarray, x: int, foot: int, how: str) -> None:
    """A V whose left leg is heavy ("V"), with a stroke through the right one ("/"), or of another cut ("v")."""
    legs = (3, 9) if how == "v" else (7, 3)
    cv2.line(page, (x + 3, foot - 30), (x + 15, foot), 30, legs[0], cv2.LINE_AA)
    cv2.line(page, (x + 15, foot), (x + 28, foot - 30), 30, legs[1], cv2.LINE_AA)
    if how == "/":
        cv2.line(page, (x + 17, foot - 32), (x + 28, foot - 10), 30, 3, cv2.LINE_AA)


class VersicleTest(unittest.TestCase):
    def read(self, prints: list[tuple[str, str]], off: int = 0) -> list[str]:
        """The words of a page once read. prints: how each was read and drawn; off: pixels that the letter's box lies
        beside its print, where the word is a letter and a point."""
        lines, glyphs = [], []
        page = np.full((80 * (len(prints) // PER_LINE + 2), 100 * PER_LINE + 80), 245, np.uint8)
        for i, (text, how) in enumerate(prints):
            x, foot = 40 + 100 * (i % PER_LINE), 80 * (i // PER_LINE + 1)
            if i % PER_LINE == 0:
                lines.append(Line(f"l{len(lines)}", Box(40, foot - 2 * XH, 100 * PER_LINE, 2 * XH + 8), x_height=XH,
                                  baseline=Baseline(((40, foot), (40 + 100 * PER_LINE, foot)))))
            draw(page, x, foot, how)
            if len(text) > 2:  # the letters after a capital
                cv2.rectangle(page, (x + 40, foot - XH), (x + 74, foot), 30, 5)
            else:
                cv2.circle(page, (x + 38, foot - 3), 3, 30, -1)
            place = Box(x + (off if len(text) == 2 else 0), foot - 32, 32, 34)
            marks = [Glyph(text[0], place), *(Glyph(c, Box(x + 38, foot - XH, 10, XH)) for c in text[1:])]
            lines[-1].words.append(Word(text, place, glyphs=marks, style_id="s0", first=Reading("Y.", 0.5)))
            glyphs.append(SimpleNamespace(page=0, line=lines[-1], word=i % PER_LINE, index=0, label=text[0],
                                          x0=place.x, x1=place.right))
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "gray.png"), page)
            region = Region("r0", RegionType.TEXT, Box(0, 0, page.shape[1], page.shape[0]), lines=lines)
            images = PageImages("gray.png", gray="gray.png")
            book = Book("t", "t.pdf", "", pages=[Page(0, page.shape[1], page.shape[0], 300, images, regions=[region])],
                        styles=[TextStyle("s0")])
            changed = VersicleReader(lambda: glyphs, set_letter).read(book, Workspace(Path(folder)))
        words = [w for line in lines for w in line.words]
        self.assertEqual(changed, sum(w.text != text for w, (text, _) in zip(words, prints)))
        self.assertTrue(all((w.first is None) == ("℣" in w.text) for w in words))
        return [w.text for w in words]

    def test_a_lone_letter_with_a_stroke_is_the_sign(self):
        read = self.read([("Vas", "V")] * 12 + [("V.", "/")] * 12 + [("W.", "/")] + [("V.", "V")] * 3)
        self.assertEqual(read, ["Vas"] * 12 + ["℣."] * 13 + ["V."] * 3)

    def test_lone_letters_without_one_stay(self):
        self.assertEqual(self.read([("Vas", "V")] * 12 + [("V.", "V")] * 12), ["Vas"] * 12 + ["V."] * 12)

    def test_another_cut_of_type_is_no_sign(self):
        self.assertEqual(self.read([("Vas", "V")] * 12 + [("V.", "v")] * 12), ["Vas"] * 12 + ["V."] * 12)

    def test_the_print_is_found_beside_a_box_that_is_off(self):
        self.assertEqual(self.read([("Vas", "V")] * 12 + [("V.", "/")] * 12, off=12), ["Vas"] * 12 + ["℣."] * 12)


if __name__ == "__main__":
    unittest.main()
