import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop import text_styles
from cassiodorus.stages.font_loop.loop_control import LabelPolicy
from cassiodorus.stages.font_loop.text_styles import measure_word_slant, measure_word_stroke


def _strokes(angle: float) -> np.ndarray:
    """Five vertical strokes, sheared to lean right by `angle` degrees."""
    ink = np.zeros((40, 120), np.float32)
    for x in range(20, 100, 18):
        ink[5:35, x:x + 4] = 1.0
    t = np.tan(np.radians(angle))
    m = np.float32([[1, -t, t * 40], [0, 1, 0]])  # the top moves right: a forward lean
    return cv2.warpAffine(ink, m, (120 + 40, 40))


class WordSlant(unittest.TestCase):
    def test_upright_strokes_measure_zero(self):
        self.assertEqual(measure_word_slant(_strokes(0)), 0.0)

    def test_italic_lean_is_measured(self):
        self.assertAlmostEqual(measure_word_slant(_strokes(15)), 15.0, delta=1.0)

    def test_empty_image(self):
        self.assertEqual(measure_word_slant(np.zeros((0, 5), np.float32)), 0.0)


class WordStroke(unittest.TestCase):
    def test_stroke_width(self):
        ink = np.zeros((40, 120), np.uint8)
        for x in range(20, 100, 20):
            ink[5:35, x:x + 6] = 1  # strokes 6 px wide
        self.assertAlmostEqual(measure_word_stroke(ink), 6.0, delta=1.0)

    def test_bold_is_heavier(self):
        regular, bold = np.zeros((40, 120), np.uint8), np.zeros((40, 120), np.uint8)
        for x in range(20, 100, 20):
            regular[5:35, x:x + 4] = 1
            bold[5:35, x:x + 8] = 1
        self.assertGreater(measure_word_stroke(bold), 1.5 * measure_word_stroke(regular))

    def test_no_ink(self):
        self.assertEqual(measure_word_stroke(np.zeros((10, 10), np.uint8)), 0.0)

    def test_a_smudge_is_not_bold(self):
        self.assertEqual(measure_word_stroke(np.ones((4, 30), np.uint8)), 0.0)


class SlantStylesTest(unittest.TestCase):
    def test_italic_words_get_their_style_with_one_worker_or_two(self):
        found = []
        for workers in (1, 2):
            with tempfile.TemporaryDirectory() as d, patch.object(text_styles, "MIN_WORDS_FOR_PROCESSES", 1):
                book = Book("b", "", "")
                for n in range(2):
                    words = [Word("nunc", Box(160 * i, 0, 160, 40)) for i in range(4)]
                    ink = np.hstack([_strokes(15 if i == n else 0) for i in range(4)])
                    cv2.imwrite(str(Path(d) / f"{n}.png"), np.where(ink >= 0.5, 0, 255).astype(np.uint8))
                    line = Line("l", Box(0, 0, 640, 40), words)
                    region = Region(f"r{n}", RegionType.TEXT, Box(0, 0, 640, 40), lines=[line])
                    book.pages.append(Page(n, 640, 40, 300.0, PageImages(f"{n}.png", bilevel=f"{n}.png"),
                                           regions=[region]))
                labels = text_styles.SlantStyles(workers).assign(book, [], LabelPolicy(0.02, 2), Workspace(Path(d)))
            self.assertEqual([s.id for s in labels.styles], ["s0", "s1"])
            found.append([w.style_id for p in book.pages for w in p.regions[0].lines[0].words])
        self.assertEqual(found, [["s1", "s0", "s0", "s0", "s0", "s1", "s0", "s0"]] * 2)

    def test_a_titles_fount_borrows_no_letters_of_the_text(self):
        lines = [Line(f"l{n}", Box(0, 50 * n, 640, 40), [Word("DEUS", Box(0, 50 * n, 160, 40))]) for n in range(3)]
        book = Book("b", "", "", pages=[Page(0, 640, 150, 300.0, PageImages("m.png"), regions=[
            Region("r", RegionType.TEXT, Box(0, 0, 640, 150), lines=lines)])])
        founts = {id(lines[1]): 0, id(lines[2]): 1}, {1}
        with patch.object(text_styles, "set_capitals", return_value=founts), tempfile.TemporaryDirectory() as folder:
            labels = text_styles.SlantStyles().assign(book, [], LabelPolicy(0.02, 2), Workspace(Path(folder)))
        self.assertEqual({s.id: s.kin for s in labels.styles}, {"s0": [], "c0": ["s0"], "c1": []})
        self.assertEqual([line.words[0].style_id for line in lines], ["s0", "c0", "c1"])


if __name__ == "__main__":
    unittest.main()
