"""Stage 1's skew estimate on drawn pages."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from cassiodorus.stages.preprocess.opencv import MAX_SKEW_DEG, clear_bed, estimate_skew, measure_skew, rotate


def _page(seed: int = 0) -> np.ndarray:
    """A page of 40 lines of letter-sized strokes, some with ascenders."""
    rng = np.random.default_rng(seed)
    page = np.full((2000, 1400), 235, np.uint8)
    for y in range(200, 1800, 40):
        x = 180
        while x < 1200:
            tall = 10 if rng.random() < 0.25 else 0
            page[y - tall:y + 18, x:x + 5] = 30
            page[y + 14:y + 18, x:x + 12] = 30
            x += int(rng.integers(16, 30))
    return cv2.GaussianBlur(page, (3, 3), 0)


class SkewTest(unittest.TestCase):
    def test_finds_small_and_large_tilts(self):
        for tilt in (-2.5, -0.3, -0.07, 0.0, 0.12, 0.6, 3.0):
            self.assertAlmostEqual(estimate_skew(rotate(_page(), -tilt)), tilt, delta=0.05)

    def test_a_dark_scanner_bed_does_not_change_the_answer(self):
        page = rotate(_page(), -0.8)
        page[:, :90] = 10  # upright strips, while the print is tilted
        page[:110] = 10
        self.assertAlmostEqual(estimate_skew(page), 0.8, delta=0.05)

    def test_no_clear_angle_means_no_rotation(self):
        noise = np.random.default_rng(0).integers(0, 256, (1500, 1000)).astype(np.uint8)
        self.assertEqual(estimate_skew(cv2.GaussianBlur(noise, (0, 0), 6)), 0.0)

    def test_a_blank_page_has_no_angle(self):
        self.assertEqual(measure_skew(np.full((1500, 1000), 240, np.uint8)), (0.0, 0.0))

    def test_never_past_the_limit(self):
        self.assertLessEqual(abs(estimate_skew(rotate(_page(), -7))), MAX_SKEW_DEG)


class BedTest(unittest.TestCase):
    def test_the_bed_becomes_paper_and_the_print_stays(self):
        page = _page()
        scan = page.copy()
        scan[:, :70] = 25
        scan[-40:] = 25
        got = clear_bed(scan)
        self.assertGreater(got[:, :70].min(), 200)
        self.assertGreater(got[-40:].min(), 200)
        np.testing.assert_array_equal(got[150:1850, 150:1300], page[150:1850, 150:1300])

    def test_a_white_bed_beside_toned_paper_becomes_paper(self):
        page = np.minimum(_page(), 170)
        scan = page.copy()
        scan[:, :70] = 250
        got = clear_bed(scan)
        self.assertLess(got[:, :70].max(), 190)
        np.testing.assert_array_equal(got[150:1850, 150:1300], page[150:1850, 150:1300])

    def test_the_bright_halos_of_a_sharpened_scan_stay(self):
        page = np.minimum(_page(), 170)
        page[400:1200, 300:306] = 240
        np.testing.assert_array_equal(clear_bed(page), page)

    def test_a_picture_printed_to_the_edge_stays(self):
        page = _page()
        page[1000:1700, 0:900] = 40
        np.testing.assert_array_equal(clear_bed(page), page)

    def test_print_cut_off_by_the_scans_edge_stays(self):
        page = _page()[:, 185:]  # the lines' first letters touch the edge
        np.testing.assert_array_equal(clear_bed(page), page)


if __name__ == "__main__":
    unittest.main()
