"""Printed decoration: rules and drop caps found in the ink, a cap's letter put back, the cropper."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Line, Page, PageImages, Word, with_initial
from cassiodorus.stages.assets.opencv import OpenCvCropper
from cassiodorus.stages.recognize.decorate import cap_letter, fold
from cassiodorus.stages.recognize.ornaments import find_decoration

LH = 40  # line height of the synthetic page


def _page() -> tuple[np.ndarray, list[tuple[Box, str, float]]]:
    """A framed page: a drop cap two lines tall, three lines of "text" beside and under it."""
    img = np.full((1200, 900), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (860, 1160), 0, 8)  # the frame
    words = []
    cv2.rectangle(img, (100, 200), (175, 290), 0, -1)  # the cap: a solid block 2.25 lines tall
    cv2.rectangle(img, (120, 220), (155, 270), 255, -1)
    for row, (x0, y0) in enumerate([(190, 205), (190, 250), (100, 300)]):
        for k in range(4):  # words: rows of small blobs, 0.7 line heights tall
            x = x0 + k * 140
            for c in range(5):
                cv2.rectangle(img, (x + c * 22, y0 + 4), (x + c * 22 + 14, y0 + 30), 0, -1)
            words.append((Box(x, y0, 110, 32), "verba", 0.95))
    return img, words


class DecorationTest(unittest.TestCase):
    def test_frame_and_cap(self):
        img, words = _page()
        deco = find_decoration(img, LH, words, [])
        self.assertGreaterEqual(len(deco.rules), 4)  # the frame's four sides
        self.assertEqual(len(deco.caps), 1)
        cap = deco.caps[0]
        self.assertTrue(abs(cap.x - 100) <= 2 and abs(cap.y - 200) <= 2)
        self.assertFalse(deco.ornaments)
        for box, _, _ in words:  # no text ink is taken for decoration
            self.assertEqual(int(np.count_nonzero(deco.mask[box.y:box.bottom, box.x:box.right])), 0)

    def test_text_is_not_decoration(self):
        img, words = _page()
        img[200:291, 100:176] = 255  # no cap: the first two rows simply start further right
        deco = find_decoration(img, LH, words, [])
        self.assertFalse(deco.caps)
        self.assertFalse(deco.ornaments)


class InitialTest(unittest.TestCase):
    def test_with_initial(self):
        self.assertEqual(with_initial("Q", "Uos"), "Quos")
        self.assertEqual(with_initial("I", "N"), "In")
        self.assertEqual(with_initial("F", "RATRES"), "FRATRES")
        self.assertEqual(with_initial("A", "Doráte:"), "Adoráte:")

    def test_line_text_reads_whole(self):
        line = Line("l", Box(0, 0, 10, 10), [Word("Uos", Box(0, 0, 5, 5)), Word("tantis,", Box(6, 0, 4, 5))],
                    initial="Q")
        self.assertEqual(line.text, "Quos tantis,")

    def test_cap_letter(self):
        counts = Counter({"quos": 150, "suos": 100, "tuos": 90, "fratres": 110, "deus": 300, "meus": 40})
        lexicons = [frozenset({"quos", "suos", "tuos", "fratres", "deus", "meus", "nillo"})]
        self.assertEqual(cap_letter("Ratres:", (), counts, lexicons), "F")  # only one letter makes a word
        self.assertEqual(cap_letter("Eus,", (), counts, lexicons), "D")  # far more often than "meus"
        self.assertEqual(cap_letter("Uos", (), counts, lexicons), "")  # quos, suos, tuos: too close...
        self.assertEqual(cap_letter("Uos", ("Q",), counts, lexicons), "Q")  # ...until the cap is read
        self.assertEqual(cap_letter("illo", (), counts, lexicons), "")  # in the word list, never in the book
        self.assertEqual(cap_letter("—", (), counts, lexicons), "")

    def test_fold(self):
        self.assertEqual(fold("Concéde"), "concede")
        self.assertEqual(fold("Chriſtus"), "christus")


class CropperTest(unittest.TestCase):
    def test_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((100, 80), 200, np.uint8)
            img[10:30, 20:50] = 0
            cv2.imwrite(str(root / "gray.png"), img)
            page = Page(0, 80, 100, 300.0, PageImages(master="gray.png", gray="gray.png"))
            out = OpenCvCropper().crop(page, (20, 10, 30, 20), root / "out" / "r.png", Workspace(root))
            crop = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(crop.shape, (20, 30))
            self.assertEqual(int(crop.max()), 0)


if __name__ == "__main__":
    unittest.main()
