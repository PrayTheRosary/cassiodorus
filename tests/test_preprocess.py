"""Stage 1's skew estimate on drawn pages."""

from __future__ import annotations

import unittest
from unittest import mock

import cv2
import numpy as np

from cassiodorus.stages.preprocess import opencv
from cassiodorus.stages.preprocess.opencv import (MAX_SKEW_DEG, clear_bed, estimate_curl, estimate_lean,
                                                    estimate_skew, measure_skew, rotate, straighten)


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


class LeanTest(unittest.TestCase):
    """Lines that lean apart down the page, which no single turn makes straight."""

    def _leaning(self, top: float, bottom: float) -> np.ndarray:
        return straighten(_page(), 0.0, (-top, -bottom))

    def test_lines_that_lean_apart_are_made_level(self):
        for top, bottom in ((0.8, -0.8), (0, 1.2), (-1, 0.4)):
            page = self._leaning(top, bottom)
            angle = estimate_skew(page)
            lean = estimate_lean(rotate(page, angle))
            self.assertAlmostEqual(lean[0] - lean[-1], top - bottom, delta=0.15)
            self.assertEqual(estimate_lean(straighten(page, angle, lean)), ())

    def test_a_page_with_a_crease_is_made_level(self):
        """Level lines above, leaning ones below, as in the Civilprozessordnung: no even change fits them."""
        page = straighten(_page(), 0.0, (0, 0, 0, 0, 0, 0, -1.2, -1.2, -1.2, -1.2, -1.2))
        lean = estimate_lean(page)
        self.assertAlmostEqual(lean[2], 0, delta=0.1)
        self.assertAlmostEqual(lean[8], 1.2, delta=0.1)
        self.assertEqual(estimate_lean(straighten(page, 0.0, lean)), ())

    def test_strokes_that_are_no_lines_do_not_bend_the_page(self):
        """The hatching of an engraving slants its own way; the text around it is level."""
        page = _page()
        page[700:1300, 200:1200] = 235
        for x in range(-500, 1200, 14):
            cv2.line(page, (200 + max(x, 0), 700 + max(-x, 0)), (min(200 + x + 600, 1199), 1299), 40, 2)
        self.assertEqual(estimate_lean(page), ())

    def test_a_straight_or_blank_page_is_left_alone(self):
        self.assertEqual(estimate_lean(_page()), ())
        self.assertEqual(estimate_lean(np.full((2000, 1400), 235, np.uint8)), ())
        page = _page()
        self.assertIs(straighten(page, 0.0), page)

    def test_a_color_page_moves_with_the_gray_one(self):
        page = self._leaning(0.7, -0.5)
        color = straighten(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), 1.2, (0.7, -0.5))[..., 1].astype(int)
        self.assertLess(int(np.abs(color - straighten(page, 1.2, (0.7, -0.5))).max()), 2)


class CurlTest(unittest.TestCase):
    """Lines whose ends rise or fall into the gutter."""

    @staticmethod
    def _curled(deep: float) -> np.ndarray:
        """The page with the first letters of its lines `deep` pixels too low, and less and less further in."""
        page = _page()
        y, x = np.mgrid[0:page.shape[0], 0:page.shape[1]].astype(np.float32)
        return cv2.remap(page, x, y - deep * np.clip(1 - (x - 180) / 350, 0, 1) ** 2, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def test_curled_line_ends_are_made_level(self):
        for deep in (12, -12):
            page = self._curled(deep)
            curl = estimate_curl(page)
            self.assertAlmostEqual(curl[len(curl) * 200 // 1400], deep, delta=2.5)
            before = np.abs(page.astype(int) - _page())[:, :500].mean()
            after = np.abs(straighten(page, 0.0, (), curl).astype(int) - _page())[:, :500].mean()
            self.assertLess(after, before / 2)

    def test_a_curl_of_a_pixel_is_left(self):
        """Letters 7 pixels high came out blurred, and were read worse, for lines that were hardly straighter."""
        for deep, straightened in ((2, False), (5, True)):
            small = cv2.resize(self._curled(deep), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
            self.assertEqual(bool(estimate_curl(small)), straightened, deep)

    @staticmethod
    def _two_columns(lower: int, deep: float = 0.0) -> np.ndarray:
        """Two columns, the right one `lower` pixels lower; the first letters of the left one `deep` pixels too low."""
        left, right = CurlTest._curled(deep)[:, 100:980], np.roll(CurlTest._curled(0), lower, axis=0)[:, 180:1160]
        return np.hstack([left, np.full((2000, 24), 235, np.uint8), right, np.full((2000, 80), 235, np.uint8)])

    def test_a_column_set_lower_than_its_neighbour_is_no_curl(self):
        for lower in (0, 3, 6, 9, 13):
            self.assertEqual(estimate_curl(self._two_columns(lower)), (), lower)

    def test_the_curl_of_one_column_is_found_beside_a_lower_one(self):
        for lower in (0, 4):
            curl = estimate_curl(self._two_columns(lower, 12))
            self.assertAlmostEqual(curl[1], 12, delta=2.5)  # where the lines begin
            self.assertLess(max(abs(c) for c in curl[len(curl) // 3:]), 1)

    def test_straight_lines_are_left_alone(self):
        self.assertEqual(estimate_curl(_page()), ())
        self.assertEqual(estimate_curl(np.full((2000, 1400), 235, np.uint8)), ())


class StripsTest(unittest.TestCase):
    """Large pages are worked on a strip of rows at a time, which must not show."""

    def test_strips_give_the_page_that_one_piece_gives(self):
        page = cv2.resize(_page(), (1237, 1811))  # no multiple of a strip, nor of the quarter-size copies
        page = (page * np.linspace(1, 0.75, 1811)[:, None]).astype(np.uint8)
        for image in (page, cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)):
            for step in (lambda im: straighten(im, 0.7, (0.6, -0.8)),):
                strips = step(image).astype(int)
                with mock.patch.object(opencv, "ROWS", 10_000):
                    whole = step(image)
                self.assertLessEqual(int(np.abs(strips - whole).max()), 1)


if __name__ == "__main__":
    unittest.main()
