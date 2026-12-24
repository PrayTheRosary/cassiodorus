"""Stage 1 on drawn pages: skew, scanner bed, and paper made even."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from cassiodorus.shared.core.run_settings import parse_settings
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page, PageImages
from cassiodorus.stages.preprocess import clean_pages
from cassiodorus.stages.preprocess.clean_pages import (MAX_SKEW_DEG, PageCleaner, clear_bed, clear_edges,
                                                         clear_facing_page, clear_label, estimate_curl, estimate_lean,
                                                         estimate_skew, flatten, measure_skew, estimate_paper_tone,
                                                       rotate,
                                                         find_show_through, straighten)
from cassiodorus.stages.preprocess.preprocess_stage import _build_page_cleaner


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


class SurroundingsTest(unittest.TestCase):
    """What the scan shows beside the page is no part of the book."""

    def test_a_librarys_label_strip_is_cleared(self):
        page = _page().astype(int) + np.random.default_rng(1).integers(-9, 10, _page().shape)
        page = np.clip(page, 0, 225).astype(np.uint8)
        page[-24:] = 240
        cv2.putText(page, "Library 2216", (4, page.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        cleared = clear_label(page)
        self.assertEqual(int(np.ptp(cleared[-24:])), 0)
        self.assertTrue(np.array_equal(cleared[:-30], page[:-30]))

    def test_the_edges_of_the_leaves_below_are_cleared(self):
        page = _page()
        page[page > 200] = 254
        edged = page.copy()
        for x in range(1340, 1400, 9):
            cv2.line(edged, (x, 0), (x + 3, page.shape[0]), 120, 4)
        self.assertGreater(int(clear_edges(edged)[:, 1330:].min()), 240)
        self.assertTrue(np.array_equal(clear_edges(page), page))

    def test_print_beside_the_edge_of_a_leaf_is_kept(self):
        """Without a clean gap between them, a title at the top and line ends in the gutter went with the edge."""
        page = _page()
        page[page > 200] = 254
        title = page.copy()
        title[:14] = 120
        for y in range(14, 90, 24):  # specks, so that no row between the edge and the title is clean
            title[y:y + 6, ::14] = 150
        cv2.putText(title, "Sammlung von Vortraegen fuer das Volk", (120, 130), cv2.FONT_HERSHEY_TRIPLEX, 1.7, 0, 4)
        self.assertTrue(np.array_equal(clear_edges(title)[92:], title[92:]))
        gutter = page[:, :1240].copy()  # its lines end about 40 pixels from the edge
        gutter[:, 1212:] = np.linspace(225, 90, 28).astype(np.uint8)
        done = clear_edges(gutter)
        self.assertTrue(np.array_equal(done[:, :1205], gutter[:, :1205]))
        self.assertGreater(int(done[:, -8:].min()), 240)

    def test_the_last_staff_of_a_page_is_no_edge(self):
        """The words under it stood between a long dark line and the scan's edge, and went with it (Missale 1962)."""
        page = _page()
        page[page > 200] = 254
        page = cv2.resize(page, (800, 1158), interpolation=cv2.INTER_AREA)  # a small scan: little white between them
        page[960:] = 254
        for y in (1048, 1066, 1084, 1102):
            page[y:y + 4, 28:780] = 20
        for x in range(50, 300, 12):
            page[1118:1136, x:x + 4] = page[1132:1136, x:x + 9] = 20
        for x in range(270, 520, 9):  # a web site's name
            page[1141:1151, x:x + 4] = 200
        self.assertTrue(np.array_equal(clear_edges(page), page))

    def test_a_dark_table_around_a_page_in_shadow_is_cleared(self):
        """Left dark, it moves Tesseract's threshold and faint print is lost (Nam Kỳ: errors doubled)."""
        page = _page().astype(float)
        page *= np.linspace(0.35, 0.95, page.shape[0])[:, None]
        page[:, 1290:] = 12
        page[1880:] = 12
        with tempfile.TemporaryDirectory() as d:
            cv2.imwrite(str(Path(d) / "m.png"), page.astype(np.uint8))
            [done] = PageCleaner().process(Page(0, 1400, 2000, 300.0, PageImages("m.png")), Workspace(Path(d)))
            gray = cv2.imread(str(Path(d) / "gray.png"), cv2.IMREAD_GRAYSCALE)
        self.assertEqual((done.width, done.height), (1400, 2000))
        self.assertGreater(int(np.percentile(gray[:, 1320:], 2)), 230)
        self.assertGreater(int(np.percentile(gray[1910:], 2)), 230)
        self.assertLess(int(gray[200:1800, 180:1200].min()), 90)

    def test_the_facing_page_beyond_the_gutter_is_cleared(self):
        page = _page()
        page[page > 200] = 254
        spread = np.hstack([page[:, 1000:1200], page])  # the ends of the facing page's lines
        for x in range(165, 226):  # the shadow of the gutter, which leans by one degree and is darkest in its fold
            cv2.line(spread, (x + 17, 0), (x - 17, 1999), 90 + 5 * abs(x - 195), 2)
        for facing, side in ((spread, "left"), (spread[:, ::-1], "right")):
            with self.subTest(side):
                done = clear_facing_page(facing)
                done = done if side == "left" else done[:, ::-1]
                self.assertEqual(int(done[:, :170].min()), 255)
                self.assertGreater(int(done.min(axis=0)[200]), 90)  # the fold is gone
                self.assertTrue(np.array_equal(done[:, 230:], spread[:, 230:]))
                self.assertLess(int(done[:, 200:230].min()), 210)  # its shadow stays: print may begin there

    def test_a_page_without_a_gutter_keeps_its_margins(self):
        """A printed rule is no gutter, nor are lines of print, nor a table that reaches the scan's edge."""
        page = _page()
        page[page > 200] = 254
        ruled = page.copy()
        ruled[60:1940, 150:153] = 30
        table = page.copy()
        table[:, 1330:] = 20
        for name, drawn in (("print", page), ("print at the edge", page[:, 150:]), ("rule", ruled), ("table", table)):
            with self.subTest(name):
                self.assertTrue(np.array_equal(clear_facing_page(drawn), drawn))

    def test_what_stands_behind_a_printed_rule_is_no_facing_page(self):
        """Side notes, the outer column of a table and a frame: a rule does not fade, and the scan cuts nothing off."""
        page = _page()
        page[page > 200] = 254
        notes = np.full_like(page, 254)
        notes[:, 240:] = page[:, 100:1260]
        notes[200:1800:2, 40:180] = cv2.resize(page[200:1800:2, 180:460], (140, 800))
        double = notes.copy()
        double[60:1940, 205:208] = double[60:1940, 215:218] = 30
        thick = notes.copy()
        thick[60:1940, 200:214] = 30
        table = page.copy()
        table[100:1900:50] = 30
        table[100:1900, 1225:1228] = table[100:1900, 1234:1237] = 30
        frame = page.copy()
        cv2.rectangle(frame, (60, 60), (1340, 1940), 30, 3)
        cv2.rectangle(frame, (72, 72), (1328, 1928), 30, 8)
        columns = page.copy()
        columns[:, 670:730] = 254
        columns[180:1830, 698:702] = 30
        for name, drawn in (("notes", notes), ("double rule", double), ("thick rule", thick), ("table", table),
                            ("frame", frame), ("two columns", columns)):
            with self.subTest(name):
                self.assertTrue(np.array_equal(clear_facing_page(drawn), drawn))
                turned = rotate(drawn, 1.0)
                self.assertTrue(np.array_equal(clear_facing_page(turned), turned))

    def test_a_corner_of_the_table_may_reach_inside(self):
        page = _page()
        page[:, :100] = 12
        page[1880:] = 12
        page[295:310, 100:215] = 12  # past the outer 15% of the width
        self.assertGreater(int(np.percentile(clear_bed(page)[:, :100], 2)), 200)
        page[400:1500, 100:700] = 12  # a picture printed to the edge
        self.assertTrue(np.array_equal(clear_bed(page), page))

    def test_print_cut_off_at_the_scans_edge_is_kept(self):
        page = _page()
        page[page > 200] = 254
        self.assertTrue(np.array_equal(clear_edges(page[:, 300:]), page[:, 300:]))


class ShowThroughTest(unittest.TestCase):
    def test_print_from_the_back_goes_and_the_picture_stays(self):
        picture = np.full((600, 800), 254, np.uint8)
        cv2.putText(picture, "backwards", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, 215, 6)  # faint: from the back
        shades = np.tile(np.linspace(40, 250, 400, dtype=np.uint8), (300, 1))  # soft shading out to near white
        picture[200:500, 200:600] = shades
        picture[540:542, 100:102] = 90  # a single dot of a stippled drawing
        ghost = find_show_through(picture)
        self.assertTrue(ghost[:120].all())
        self.assertFalse(ghost[200:500, 200:560].any())
        self.assertFalse(ghost[540:542, 100:102].any())

    def test_a_cloud_that_touches_no_ink_stays(self):
        picture = np.full((600, 800), 254, np.uint8)
        picture[450:] = 80
        cv2.circle(picture, (300, 160), 70, 222, -1)
        ghost = find_show_through(cv2.GaussianBlur(picture, (0, 0), 4))
        self.assertFalse(ghost[120:200, 260:340].any())

    def test_a_blank_or_wholly_dark_crop(self):
        self.assertTrue(find_show_through(np.full((50, 60), 255, np.uint8)).all())
        self.assertFalse(find_show_through(np.full((50, 60), 80, np.uint8)).any())


class StripsTest(unittest.TestCase):
    """Large pages are worked on a strip of rows at a time, which must not show."""

    def test_strips_give_the_page_that_one_piece_gives(self):
        page = cv2.resize(_page(), (1237, 1811))  # no multiple of a strip, nor of the quarter-size copies
        page = (page * np.linspace(1, 0.75, 1811)[:, None]).astype(np.uint8)
        for image in (page, cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)):
            for step in (flatten, lambda im: straighten(im, 0.7, (0.6, -0.8))):
                strips = step(image).astype(int)
                with mock.patch.object(clean_pages, "ROWS_PER_BATCH", 10_000):
                    whole = step(image)
                self.assertLessEqual(int(np.abs(strips - whole).max()), 1)


class PaperTest(unittest.TestCase):
    """The paper is made evenly white; what is printed on it keeps its tones."""

    def _shade(self, page: np.ndarray, lowest: float) -> np.ndarray:
        """The page under light that falls off to `lowest` toward its right side."""
        return np.clip(page * np.linspace(1, lowest, page.shape[1])[None, :], 0, 255).astype(np.uint8)

    def _paper(self, page: np.ndarray) -> np.ndarray:
        """Its tone in the margins, all around the print."""
        sides = page[20:150], page[1850:1980], page[:, 20:150], page[:, 1250:1380]
        return np.concatenate([side.ravel() for side in sides])

    def test_toned_and_shaded_paper_becomes_white(self):
        for page in (_page(), (_page() * 0.7).astype(np.uint8), self._shade(_page(), 0.6)):
            self.assertGreaterEqual(int(np.percentile(self._paper(flatten(page)), 2)), 250)

    def test_a_stain_goes_and_the_print_in_it_stays(self):
        y, x = np.mgrid[0:2000, 0:1400]
        stain = 1 - 0.35 * np.exp(-((y - 900) ** 2 + (x - 600) ** 2) / (2 * 250.0 ** 2))
        even = flatten((_page() * stain).astype(np.uint8))
        clean = flatten(_page())
        self.assertLess(float(np.abs(even.astype(int) - clean).mean()), 3)

    def test_a_dark_photograph_keeps_its_tones(self):
        page = _page()
        photo = np.tile(np.linspace(60, 140, 800, dtype=np.uint8), (900, 1))  # no paper shows in it
        page[500:1400, 300:1100] = photo
        for lowest in (1, 0.8):
            got = flatten(self._shade(page, lowest))[500:1400, 300:1100].astype(float)
            want = photo.astype(float) * 255 / 235
            self.assertLess(float(np.abs(got - want)[60:-60, 60:-60].max()), 14)

    def test_a_white_page_is_not_changed_again(self):
        """Stage 6 whitens a gray scan's page that stage 1 made white: its pictures must not grow lighter."""
        page = _page()
        page[500:1400, 300:1100] = np.tile(np.linspace(60, 140, 800, dtype=np.uint8), (900, 1))
        once = flatten(self._shade(page, 0.8))
        self.assertLessEqual(int(np.abs(flatten(once).astype(int) - once).max()), 2)

    def test_a_page_that_is_all_picture_is_left_alone(self):
        page = np.full((2000, 1400), 235, np.uint8)
        page[100:1900, 80:1320] = np.random.default_rng(1).integers(40, 120, (1800, 1240), np.uint8)
        self.assertIsNone(estimate_paper_tone(page))
        self.assertTrue(np.array_equal(flatten(page), page))

    def test_colors_lose_the_papers_cast_only(self):
        page = cv2.cvtColor(_page(), cv2.COLOR_GRAY2BGR).astype(np.float32) * (0.72, 0.88, 0.94)
        page[700:760, 300:900] = 0.9 * np.array((40, 40, 190))  # a red band
        even = flatten(page.astype(np.uint8))
        self.assertGreaterEqual(int(even[40:140, 40:1300].min()), 250)
        b, g, r = even[730, 600].tolist()
        self.assertTrue(r > 160 and b < 80 and g < 60, (b, g, r))



class SettingsTest(unittest.TestCase):
    def test_the_stage_cleans_as_its_settings_say(self):
        self.assertEqual(_build_page_cleaner(parse_settings({})), PageCleaner())
        settings = parse_settings({"target_letter": "28", "min_rotation": "0.3", "flatten_spread": "40"})
        self.assertEqual(_build_page_cleaner(settings), PageCleaner(28, 0.3, 40))


if __name__ == "__main__":
    unittest.main()
