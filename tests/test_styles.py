import unittest

import cv2
import numpy as np

from cassiodorus.stages.typography.styles import word_slant, word_stroke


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
        self.assertEqual(word_slant(_strokes(0)), 0.0)

    def test_italic_lean_is_measured(self):
        self.assertAlmostEqual(word_slant(_strokes(15)), 15.0, delta=1.0)

    def test_empty_image(self):
        self.assertEqual(word_slant(np.zeros((0, 5), np.float32)), 0.0)


class WordStroke(unittest.TestCase):
    def test_stroke_width(self):
        ink = np.zeros((40, 120), np.uint8)
        for x in range(20, 100, 20):
            ink[5:35, x:x + 6] = 1  # strokes 6 px wide
        self.assertAlmostEqual(word_stroke(ink), 6.0, delta=1.0)

    def test_bold_is_heavier(self):
        regular, bold = np.zeros((40, 120), np.uint8), np.zeros((40, 120), np.uint8)
        for x in range(20, 100, 20):
            regular[5:35, x:x + 4] = 1
            bold[5:35, x:x + 8] = 1
        self.assertGreater(word_stroke(bold), 1.5 * word_stroke(regular))

    def test_no_ink(self):
        self.assertEqual(word_stroke(np.zeros((10, 10), np.uint8)), 0.0)

    def test_a_smudge_is_not_bold(self):
        self.assertEqual(word_stroke(np.ones((4, 30), np.uint8)), 0.0)


if __name__ == "__main__":
    unittest.main()
