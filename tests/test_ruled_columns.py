"""Columns parted by printed rules (shared/engines/ruled_columns.py)."""

import unittest

import cv2
import numpy as np

from cassiodorus.shared.engines.ruled_columns import split_page_into_parts

HEIGHT, WIDTH = 2000, 1400


def _text(ink: np.ndarray, x0: int, x1: int, y0: int, y1: int, seed: int = 0) -> None:
    """Lines of words: strokes 24 px high, 44 px apart, with gaps between the words."""
    rng = np.random.default_rng(seed)
    for y in range(y0, y1 - 24, 44):
        x = x0
        while x < x1 - 20:
            end = min(x + int(rng.integers(40, 130)), x1)
            ink[y:y + 24, x:end:8] = ink[y:y + 24, x + 1:end:8] = ink[y:y + 24, x + 2:end:8] = 1
            x = end + 16


def _title(ink: np.ndarray, x0: int, x1: int, y: int) -> None:
    """One line without a gap: a gap between words may fall just where a rule would run."""
    for i in range(3):
        ink[y:y + 24, x0 + i:x1:8] = 1


def _page() -> np.ndarray:
    """Two columns of text under a running title."""
    ink = np.zeros((HEIGHT, WIDTH), np.uint8)
    _title(ink, 300, 1100, 100)
    _text(ink, 120, 680, 200, 1850, seed=1)
    _text(ink, 720, 1280, 200, 1850, seed=2)
    return ink


class ColumnsTest(unittest.TestCase):
    def assert_columns(self, ink: np.ndarray, first: int) -> None:
        parts = split_page_into_parts(ink)
        left, right = parts[first:first + 2]
        self.assertTrue(680 <= left.box.right <= 701 and 699 <= right.box.x <= 720, parts)
        for part in (left, right):
            self.assertTrue(124 <= part.box.y <= 200 and part.box.bottom >= 1850, parts)

    def test_a_rule_parts_two_columns_below_the_running_title(self):
        ink = _page()
        ink[200:1850, 699:702] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 3)
        self.assert_columns(ink, 1)

    def test_a_rule_beside_bold_print(self):
        ink = cv2.dilate(_page(), np.ones((4, 4), np.uint8))
        self.assertGreater(ink[200:1850, 540:680].mean(), 0.36)
        ink[200:1850, 699:702] = 1
        self.assert_columns(ink, 1)
        ink[200:1850, 500:690] = 1  # a shadow
        self.assertEqual(len(split_page_into_parts(ink)), 1)

    def test_a_worn_rule_is_followed_to_the_columns_ends(self):
        ink = _page()
        ink[500:800, 699:702] = ink[1100:1500, 700:703] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 3)
        self.assert_columns(ink, 1)

    def test_columns_are_cut_along_a_leaning_rule(self):
        page = _page()
        ink = np.zeros_like(page)
        for y in range(HEIGHT):  # everything leans 20 pixels to the right over the page
            ink[y] = np.roll(page[y], round(20 * y / HEIGHT))
            if 200 <= y < 1850:
                ink[y, 699 + round(20 * y / HEIGHT)] = 1
        left, right = split_page_into_parts(ink)[1:]
        self.assertGreater(left.box.right, right.box.x)  # the boxes overlap, their print does not
        words = ink.copy()
        for y in range(HEIGHT):
            words[y, 690 + round(20 * y / HEIGHT):712 + round(20 * y / HEIGHT)] = 0
        rows = slice(left.box.y, left.box.bottom)
        self.assertEqual(int(left.cut(ink, 0).sum()) + int(right.cut(ink, 0).sum()), int(words[rows].sum()))

    def test_the_cut_follows_a_bent_rule(self):
        page = _page()
        shift = np.rint(12 * np.sin(np.arange(HEIGHT) / HEIGHT * np.pi)).astype(int)
        ink = np.array([np.roll(row, by) for row, by in zip(page, shift)])
        words = ink.copy()
        ink[np.arange(200, 1850), 700 + shift[200:1850]] = 1
        left, right = split_page_into_parts(ink)[1:]
        rows = slice(left.box.y, left.box.bottom)
        for part, side in ((left, slice(0, 700)), (right, slice(700, None))):  # its letters whole, the rule gone
            self.assertEqual(int(part.cut(ink, 0).sum()), int(page[rows, side].sum()))
        self.assertGreater(int(ink.sum()), int(words.sum()))

    def test_a_rule_across_the_columns_ends_them(self):
        ink = _page()
        ink[1040:1110, 100:1300] = 0
        ink[200:1070, 699:702] = ink[1080:1850, 699:702] = 1
        ink[1073:1076, 110:1290] = 1
        parts = split_page_into_parts(ink)
        self.assertEqual(len(parts), 5)  # the title, two columns above the rule, two below
        self.assertEqual([p.box.y < 1000 for p in parts], [True, True, True, False, False])
        self.assertEqual([p.box.x < 600 for p in parts], [True, True, False, True, False])

    def test_white_space_alone_is_left_to_tesseract(self):
        self.assertEqual(len(split_page_into_parts(_page())), 1)

    def test_a_heading_across_the_columns_parts_the_page(self):
        ink = _page()
        ink[900:1010, 100:1300] = 0
        _title(ink, 200, 1200, 940)
        ink[200:890, 699:702] = ink[1020:1850, 699:702] = 1
        parts = split_page_into_parts(ink)
        self.assertEqual([p.box.w == WIDTH for p in parts], [True, False, False, True, False, False])

    def test_a_spaced_title_is_not_cut_where_the_rule_would_run(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        _text(ink, 120, 680, 400, 1850, seed=1)
        _text(ink, 720, 1280, 400, 1850, seed=2)
        ink[400:1850, 699:702] = 1
        for x in range(320, 1080, 100):  # letters 60 wide and 70 high, the rule's line in the paper between two
            ink[290:360, x:x + 14] = ink[290:300, x:x + 60] = 1
        parts = split_page_into_parts(ink)
        self.assertEqual(len(parts), 3)
        self.assertTrue(360 <= parts[0].box.bottom == parts[1].box.y <= 400, parts)
        ink[290:360, 698:712] = 1  # a letter's stem right over the rule looks like a part of it
        ink[290:300, 698:758] = 1
        ink[290:360, 720:734] = 0
        self.assertTrue(360 <= split_page_into_parts(ink)[1].box.y <= 400)
        ink[225:280, 699:702] = 1  # nor is a stroke over the title a rule between columns
        ink[240:262, 600:690:8] = ink[240:262, 710:800:8] = 1
        self.assertEqual([part.box.y for part in split_page_into_parts(ink)][0], 0)
        self.assertEqual(len(split_page_into_parts(ink)), 3)

    def test_the_columns_go_on_under_a_title_across_them(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        _title(ink, 300, 1100, 150)
        for top, foot in ((240, 560), (700, 1850)):  # the first section is too short for columns of its own
            _text(ink, 120, 680, top, foot, seed=1)
            _text(ink, 720, 1280, top, foot, seed=2)
            ink[top - 10:foot + 10, 699:702] = 1
        for x in range(320, 1080, 100):
            ink[590:660, x:x + 14] = ink[590:600, x:x + 60] = 1
        tops = [part.box.y for part in split_page_into_parts(ink)]
        self.assertEqual(len(tops), 6)  # the running title, two columns, the title, two columns
        self.assertEqual((tops[1], tops[4]), (tops[2], tops[5]))
        self.assertTrue(174 <= tops[1] <= 240 and 550 < tops[3] <= 590 and 660 <= tops[4] <= 700, tops)
        ink[580:670] = 0
        ink[620:623, 120:1280] = 1  # under a printed line other columns begin
        self.assertEqual(len(split_page_into_parts(ink)), 3)

    def test_a_title_in_the_columns_own_type_is_not_cut(self):
        ink = _page()
        ink[200:1850, 699:702] = 1
        ink[880:1020, 110:1290] = 0  # the rule stops, and between the columns' ends stands a small title
        for x in range(400, 1000, 24):  # "T"s 12 pixels apart, one gap on the rule's line; the columns are 40 apart
            ink[940:966, x - 5:x - 2] = ink[940:943, x - 9:x + 3] = 1
        self.assertFalse(ink[930:970, 698:703].any())
        parts = split_page_into_parts(ink)
        self.assertEqual([part.box.w == WIDTH for part in parts], [True, False, False, True, False, False])
        ink[930:970, 680:720] = 0  # the same print in two columns, with the rule worn away between them
        self.assertEqual(len(split_page_into_parts(ink)), 3)

    def test_a_small_heading_over_the_columns_is_not_cut_through_a_letter(self):
        """"Duplex 1. classis": the rule's line runs through the figure, and a small letter stands before the next tall
        one. "ET EJUS": the J goes below the line."""
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        _title(ink, 300, 1100, 100)
        _text(ink, 120, 660, 400, 1850, seed=1)
        _text(ink, 740, 1280, 400, 1850, seed=2)
        ink[400:1850, 699:702] = 1
        figure, hanging = ink.copy(), ink.copy()
        figure[340:366, 696:704] = figure[340:366, 738:744] = 1  # "1" and "l"
        figure[348:366, 718:721] = figure[348:351, 718:732] = figure[363:366, 718:732] = 1  # the "c" between them
        hanging[340:366, 672:675] = hanging[340:343, 672:690] = 1  # "E", in outline
        hanging[340:372, 708:711] = hanging[369:372, 702:711] = 1  # "J"
        for page in (figure, hanging):
            parts = split_page_into_parts(page)
            self.assertEqual(len(parts), 3)
            self.assertTrue(366 <= parts[0].box.bottom <= parts[1].box.y <= 400, parts)
        figure[330:380, 706:709] = 1  # a piece of the rule between them: these are letters of two columns
        self.assertLess(split_page_into_parts(figure)[1].box.y, 340)

    def test_a_word_space_over_a_worn_rule_between_near_columns_is_no_title(self):
        ink = _page()
        ink[200:1850, 681:719] = 0
        _text(ink, 120, 688, 200, 1850, seed=1)  # columns 24 pixels apart, as wide as a letter is tall
        _text(ink, 712, 1280, 200, 1850, seed=2)
        ink[200:1850, 699:702] = 1
        ink[1080:1124, 689:712] = 0  # the rule is worn beside one line, whose ends come near it
        ink[1080:1104, 685:695] = ink[1080:1104, 705:715] = 1
        self.assert_columns(ink, 1)
        self.assertEqual(len(split_page_into_parts(ink)), 3)
        ink[1080:1104, 685:715] = 0  # two marks over the rule's line whose boxes meet, like a "Γ" and a "⅃"
        ink[1090:1114, 691:694] = ink[1090:1093, 691:700] = ink[1090:1114, 706:709] = ink[1111:1114, 700:709] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 3)

    def test_a_cut_beside_a_frame_does_not_touch_the_title(self):
        ink = _page()
        ink[200:900, 699:702] = ink[1000:1850, 699:702] = 1
        ink[880:1020, 110:1290] = 0
        for x in range(400, 1000, 24):  # letters on a line that leans a little: the first stand higher
            y = 936 if x > 600 else 932
            ink[y:y + 26, x - 5:x - 2] = ink[y:y + 3, x - 9:x + 3] = 1
        ink[60:1950, 60:64] = ink[60:1950, 1336:1340] = 1
        title = [part.box for part in split_page_into_parts(ink)][3]
        self.assertTrue(880 < title.y < 932 and 962 < title.bottom < 1020, title)

    def test_large_letters_beside_the_rule_do_not_end_it(self):
        ink = _page()
        cv2.ellipse(ink, (725, 1040), (26, 40), 0, 0, 360, 1, 4)  # a drop cap that touches it
        for y, *centers in ((640, 650, 750), (900, 550, 635)):  # with the rule between them; in one column
            ink[y - 50:y + 50, 500:900] = 0
            for x in centers:
                cv2.ellipse(ink, (x, y), (30, 40), 0, 0, 360, 1, 4)
        ink[200:1850, 699:702] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 3)
        self.assert_columns(ink, 1)

    def test_a_line_over_smaller_type_may_begin_footnotes(self):
        ink = _page()
        ink[200:1850, 699:702] = 1
        ink[1390:1420, 120:680] = 0
        ink[1400:1402, 120:400] = 1
        self.assertEqual([p.footnote_rows for p in split_page_into_parts(ink)], [(), (), ()])  # the same type goes on
        small = np.zeros((900, WIDTH), np.uint8)
        _text(small, 150, 850, 0, 560, seed=7)
        ink[1410:1850, 110:690] = 0
        ink[1420:1840, 110:690] = cv2.resize(small[:560, 130:903], (580, 420), interpolation=cv2.INTER_NEAREST)
        _, left, right = split_page_into_parts(ink)
        self.assertTrue(len(left.footnote_rows) == 1 and 1396 <= left.footnote_rows[0] <= 1402
                        and not right.footnote_rows, (left, right))

    def test_a_rule_that_runs_into_a_title_and_an_engraving(self):
        """The stem of a title's letter stands just over the rule, and strokes of the engraving on the letter."""
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        _text(ink, 120, 680, 500, 1850, seed=1)
        _text(ink, 720, 1280, 500, 1850, seed=2)
        ink[466:1850, 699:702] = 1  # a few pixels under the title, which a worn rule may have as well
        for x in range(300, 1100, 100):
            ink[380:460, x:x + 14] = ink[380:392, x:x + 60] = 1
        ink[100:372, 640:760:6] = ink[30:100, 699:702] = 1  # hatching, and a narrow stroke over it
        parts = split_page_into_parts(ink)
        self.assertEqual([part.box.w == WIDTH for part in parts], [True, False, False])
        self.assertTrue(460 <= parts[1].box.y <= 500, parts)

    def test_a_table_stays_whole(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        for i in range(6):
            _text(ink, 110 + 200 * i, 290 + 200 * i, 200, 1500, seed=i)
            ink[200:1500, 299 + 200 * i:302 + 200 * i] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 1)

    def test_a_tables_wide_columns_stay_together(self):
        ink = _page()  # one rule has text enough on both sides, the ones near it do not
        ink[200:1850, 699:702] = ink[200:1850, 560:563] = ink[200:1850, 840:843] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 1)

    def test_columns_that_hold_tables_are_parted_but_not_the_tables(self):
        ink = _page()
        ink[200:1850, 699:702] = 1
        ink[300:900, 1000:1003] = ink[300:560, 1180:1183] = ink[1000:1500, 560:563] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 3)
        self.assert_columns(ink, 1)

    def test_a_line_under_the_running_title_ends_the_columns(self):
        ink = _page()
        ink[:190] = 0
        for x in range(110, 1290, 60):  # words with a gap where the rule would run
            if not 640 < x < 720:
                ink[100:124, x:x + 40] = 1
        ink[150:153, 100:1300] = 1
        ink[200:1850, 699:702] = 1
        parts = split_page_into_parts(ink)
        self.assertEqual([p.box.w == WIDTH for p in parts], [True, False, False])

    def test_the_edge_of_a_picture_is_no_rule(self):
        ink = _page()
        ink[200:1850, 120:680] = np.random.default_rng(5).random((1650, 560)) < 0.2
        ink[200:1850, 699:702] = 1
        self.assertEqual(len(split_page_into_parts(ink)), 1)

    def test_an_empty_page(self):
        self.assertEqual(len(split_page_into_parts(np.zeros((HEIGHT, WIDTH), np.uint8))), 1)


if __name__ == "__main__":
    unittest.main()
