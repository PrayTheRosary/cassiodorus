import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.complete_read.daggers import read_daggers

SIGN = 20, 36  # width and height of a dagger; its bar stands 12 pixels down


def dagger(page: np.ndarray, x: int, y: int) -> None:
    cv2.rectangle(page, (x + 8, y), (x + 11, y + SIGN[1] - 1), 90, -1)
    cv2.rectangle(page, (x, y + 8), (x + SIGN[0] - 1, y + 15), 90, -1)


def plus(page: np.ndarray, x: int, y: int) -> None:
    cv2.rectangle(page, (x + 8, y + 8), (x + 11, y + 27), 20, -1)
    cv2.rectangle(page, (x, y + 16), (x + SIGN[0] - 1, y + 19), 20, -1)


def rule(page: np.ndarray, x: int, y: int) -> None:
    cv2.rectangle(page, (x + 8, y - 20), (x + 11, y + 56), 20, -1)


class DaggerTest(unittest.TestCase):
    def read(self, signs: list[tuple[str, float, object]]) -> list[str]:
        """The texts of a line of signs (text, confidence, how it is drawn), each beside a letter, once read."""
        page = np.full((140, 100 + 100 * len(signs)), 250, np.uint8)
        words = []
        for i, (text, confidence, draw) in enumerate(signs):
            x = 60 + 100 * i
            draw(page, x, 50)
            cv2.rectangle(page, (x + 50, 52), (x + 60, 84), 20, -1)
            box = Box(x, 60, SIGN[0], 20)  # the reader saw a piece of the sign
            share = SIGN[0] // len(text)
            glyphs = [Glyph(c, Box(x + share * k, 60, share, 20)) for k, c in enumerate(text)]
            words += [Word(text, box, confidence, glyphs=glyphs), Word("l", Box(x + 50, 52, 11, 33))]
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "gray.png"), page)
            line = Line("l0", Box(60, 48, page.shape[1] - 100, 40), words)
            region = Region("r0", RegionType.TEXT, line.box, lines=[line])
            images = PageImages("gray.png", gray="gray.png")
            book = Book("t", "t.pdf", "", pages=[Page(0, page.shape[1], page.shape[0], 300, images, regions=[region])])
            done = read_daggers(book, Workspace(Path(folder)))
        found = done.pages[0].regions[0].lines[0].words[::2]
        for word in found:
            self.assertEqual("".join(g.text for g in word.glyphs), word.text)
        return [w.text for w in found]

    def test_crosses_with_a_long_foot_are_daggers(self):
        self.assertEqual(self.read([("+", 0.9, dagger)] * 4), ["†"] * 4)

    def test_plus_signs_stay(self):
        self.assertEqual(self.read([("+", 0.9, plus)] * 4 + [("+", 0.9, dagger)]), ["+"] * 5)

    def test_a_plus_among_daggers_stays(self):
        self.assertEqual(self.read([("+", 0.9, dagger)] * 5 + [("+", 0.9, plus)]), ["†"] * 5 + ["+"])

    def test_an_unsure_sign_that_looks_like_the_books_daggers_is_one(self):
        read = self.read([("+", 0.9, dagger)] * 4 + [("**", 0.3, dagger), ("«", 0.9, dagger), ("|", 0.3, rule)])
        self.assertEqual(read, ["†"] * 5 + ["«", "|"])

    def test_two_crosses_do_not_tell(self):
        self.assertEqual(self.read([("+", 0.9, dagger)] * 2), ["+", "+"])


if __name__ == "__main__":
    unittest.main()
