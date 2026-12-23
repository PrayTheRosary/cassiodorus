"""Taking the scan's blur out of an averaged letter: strokes of a known width, blurred by a known amount."""

import unittest

import cv2
import numpy as np

from cassiodorus.stages.typography.sharpen import blur_of, own_ink, sharpen, usual_blur, usual_ink

FINE = 8  # the letter is drawn this many times larger, then blurred and brought down like a scan


def letter(blur: float, stem: int = 12, hairline: int = 3) -> np.ndarray:
    """Two stems joined by a hairline."""
    ink = np.zeros((120 * FINE, 100 * FINE), np.float32)
    for x in (20, 60):
        ink[20 * FINE:100 * FINE, x * FINE:(x + stem) * FINE] = 1
    ink[20 * FINE:(20 + hairline) * FINE, 20 * FINE:(60 + stem) * FINE] = 1
    if blur:
        ink = cv2.GaussianBlur(ink, (0, 0), blur * FINE)
    return cv2.resize(ink, (100, 120), interpolation=cv2.INTER_AREA)


def widths(ink: np.ndarray) -> tuple[float, float]:
    """The stem's and the hairline's width, where the ink is over half dark."""
    large = cv2.resize(ink, None, fx=FINE, fy=FINE, interpolation=cv2.INTER_CUBIC) > 0.5
    return (float(np.count_nonzero(large[70 * FINE, 10 * FINE:45 * FINE]) / FINE),
            float(np.count_nonzero(large[10 * FINE:40 * FINE, 46 * FINE]) / FINE))


class SharpenTest(unittest.TestCase):
    def test_the_blur_is_measured_without_what_measuring_adds(self):
        for blur in (0.8, 1.6, 3.0):
            self.assertAlmostEqual(blur_of(letter(blur)), blur, delta=0.12)
        self.assertEqual(blur_of(np.zeros((20, 20), np.float32)), 0.0)

    def test_strokes_get_their_width_back(self):
        for blur, off in ((0.8, 0.3), (1.6, 0.6), (2.5, 0.8)):
            mean = letter(blur)
            stem, hairline = widths(sharpen(mean, blur_of(mean)))
            self.assertAlmostEqual(stem, 12, delta=off)
            self.assertAlmostEqual(hairline, 3, delta=off)

    def test_a_hairline_too_soft_for_half_darkness_comes_back(self):
        mean = letter(2.5)
        self.assertEqual(widths(mean)[1], 0)  # nothing of it is half dark in the mean
        self.assertGreater(widths(sharpen(mean, 2.5))[1], 2)

    def test_a_letter_without_blur_stays_as_it_is(self):
        sharp = letter(0)
        self.assertEqual(widths(sharpen(sharp, 0)), widths(sharp))

    def test_a_font_has_one_blur(self):
        means = [letter(1.6), letter(1.6, 10, 5), letter(3.0), np.zeros((9, 9), np.float32)]
        self.assertAlmostEqual(usual_blur(means), 1.6, delta=0.12)
        self.assertEqual(usual_blur([]), 0.0)

    def test_solid_ink_is_measured_where_strokes_are_wide(self):
        for dark in (0.6, 0.8, 0.95):  # red among black, uneven ink, a sharp scan
            means = [dark * letter(1.6, stem) for stem in (12, 14, 16)]
            self.assertAlmostEqual(usual_ink(means, 1.6), dark, delta=0.03 * dark)
        self.assertEqual(usual_ink([letter(2.5, 2, 2)], 2.5), 1.0)  # nothing wide enough: as dark as the lines' ink
        self.assertEqual(usual_ink([1.2 * letter(1.6)], 1.6), 1.0)  # never darker

    def test_strokes_of_pale_ink_keep_their_width(self):
        ink = sharpen(0.6 * letter(1.6), 1.6 / 0.6, 0.6)  # the slope of a pale edge is that of a wider blur
        self.assertAlmostEqual(widths(ink)[0], 12, delta=0.6)
        self.assertLessEqual(float(ink.max()), 1.0)

    def test_a_letter_in_another_ink_is_cut_by_its_own(self):
        self.assertAlmostEqual(own_ink(0.6 * letter(1.6), 1.6, 1.0), 0.6, delta=0.05)
        self.assertEqual(own_ink(0.95 * letter(1.6), 1.6, 1.0), 1.0)  # as good as the same


if __name__ == "__main__":
    unittest.main()
