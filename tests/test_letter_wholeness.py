"""Whole letters (font_loop/letter_wholeness.py): pieces and holes, and what mends them."""

import unittest

import cv2
import numpy as np

from cassiodorus.stages.font_loop.average_shapes import (
    ALTERNATE_SUFFIX, _compute_baseline_row, _compute_canvas_size, _Shape
)
from cassiodorus.stages.font_loop.letter_outlines import _extract_glyph_bitmap
from cassiodorus.stages.font_loop.letter_wholeness import (
    count_expected_holes, count_expected_pieces, mend_letters, merge_incomplete_shapes
)

WIDTH, HEIGHT = _compute_canvas_size()
BASELINE_ROW, MIDDLE = int(_compute_baseline_row()), WIDTH // 2


def _draw(*strokes: tuple[tuple[int, int], tuple[int, int], int, float]) -> np.ndarray:
    """A mean of strokes: from a point to a point (right of the middle and up from the baseline), width, darkness."""
    mean = np.zeros((HEIGHT, WIDTH), np.float32)
    for start, end, width, darkness in strokes:
        drawing = np.zeros_like(mean)
        points = [(MIDDLE + x, BASELINE_ROW - y) for x, y in (start, end)]
        cv2.line(drawing, *points, float(darkness), width)
        mean = np.maximum(mean, drawing)
    return mean


def _count(bitmap: np.ndarray) -> tuple[int, int]:
    """Its pieces and holes."""
    paper = cv2.copyMakeBorder(1 - bitmap, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    return (cv2.connectedComponents(bitmap, connectivity=8)[0] - 1,
            cv2.connectedComponents(paper, connectivity=4)[0] - 2)


def _mend(label: str, mean: np.ndarray, is_fraktur: bool = False) -> tuple[np.ndarray, int]:
    shape = _Shape(label, mean, 10, (MIDDLE - 60, MIDDLE + 60))
    changed_count = mend_letters({label: shape}, is_fraktur)
    return _extract_glyph_bitmap(shape), changed_count


LEFT_STEM, RIGHT_STEM = ((-30, 0), (-30, 95), 16, 1.0), ((30, 0), (30, 95), 16, 1.0)


class ExpectedShapeTest(unittest.TestCase):
    def test_pieces(self):
        for text, count in (("o", 1), ("i", 2), ("í", 2), ("ï", 3), ("é", 2), ("ấ", 3), ("ç", 2), ("fi", 3), (";", 2),
                            ("5", 1), ("æ", 1), ("đ", 1), ("ő", 3), ("ĳ", 4)):
            self.assertEqual(count_expected_pieces(text), count, text)
        for text in "✠\U000F1234Ξ":
            self.assertIsNone(count_expected_pieces(text), text)

    def test_holes(self):
        self.assertEqual([count_expected_holes(text) for text in ("e", "é", "B", "å", "n", "ob")], [1, 1, 2, 2, 0, 2])


class MendedLetterTest(unittest.TestCase):
    def test_a_whole_letter_stays_as_it_is(self):
        mean = _draw(LEFT_STEM, RIGHT_STEM, ((-30, 90), (30, 90), 6, 1.0))
        bitmap, changed_count = _mend("n", mean)
        self.assertEqual(changed_count, 0)
        np.testing.assert_array_equal(bitmap, (mean >= 0.5).astype(np.uint8))

    def test_a_pale_hairline_joins_two_stems_with_the_ink_it_has(self):
        bitmap, _ = _mend("n", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.4)))
        self.assertEqual(_count(bitmap), (1, 0))
        across = bitmap[BASELINE_ROW - 95:BASELINE_ROW - 65, MIDDLE].sum()  # 14 pixels of 0.4 are 5.6 black ones
        self.assertTrue(4 <= across <= 8, across)

    def test_parts_with_nothing_between_them_are_left_alone(self):
        bitmap, changed_count = _mend("n", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.15)))
        self.assertEqual((_count(bitmap)[0], changed_count), (2, 0))

    def test_specks_go_and_dots_stay(self):
        speck = ((25, 40), (25, 46), 6, 1.0)
        bitmap, _ = _mend("i", _draw(((0, 0), (0, 95), 16, 1.0), ((0, 130), (0, 136), 14, 1.0), speck))
        self.assertEqual(_count(bitmap)[0], 2)
        self.assertTrue(bitmap[BASELINE_ROW - 133, MIDDLE])
        self.assertFalse(bitmap[BASELINE_ROW - 43, MIDDLE + 25])

    def test_only_dark_ink_joins_a_speck(self):
        stem, speck = ((0, 0), (0, 95), 16, 1.0), ((24, 90), (24, 92), 5, 1.0)
        for darkness, is_kept in ((0.27, False), (0.42, True)):
            bitmap, _ = _mend("l", _draw(stem, speck, ((0, 91), (24, 91), 8, darkness)))
            self.assertEqual((_count(bitmap)[0], bool(bitmap[BASELINE_ROW - 91, MIDDLE + 24])), (1, is_kept), darkness)

    def test_a_speck_larger_than_the_dots_does_not_take_their_place(self):
        dots = [((x, 125), (x, 129), 5, 1.0) for x in (-20, 20)]
        bitmap, _ = _mend("ü", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 5), (30, 5), 8, 1.0), *dots,
                                     ((0, 60), (0, 64), 8, 1.0)))
        self.assertTrue(all(bitmap[BASELINE_ROW - 127, MIDDLE + x] for x in (-20, 20)))
        self.assertFalse(bitmap[BASELINE_ROW - 62, MIDDLE])

    def test_an_accent_is_joined_to_nothing(self):
        accent, shade = ((0, 115), (20, 135), 10, 1.0), ((-28, 90), (0, 115), 12, 0.45)
        bitmap, _ = _mend("ń", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.3), accent, shade))
        self.assertEqual(_count(bitmap)[0], 2)
        self.assertEqual(bitmap[BASELINE_ROW - 60, MIDDLE - 30], 1)
        self.assertEqual(_count(bitmap[BASELINE_ROW - 98:])[0], 1)

    def test_a_bowl_joined_on_one_side_is_closed_on_the_other(self):
        bowl = LEFT_STEM, RIGHT_STEM, ((-30, 92), (30, 92), 12, 0.42), ((-30, 4), (30, 4), 12, 0.3)
        self.assertEqual(_count(_mend("o", _draw(*bowl))[0]), (1, 1))
        self.assertEqual(_count(_mend("n", _draw(*bowl))[0]), (1, 0))

    def test_an_e_is_closed_at_its_bar_only(self):
        around = [((-30, 0), (-30, 95), 16, 1.0), ((-30, 92), (30, 92), 8, 1.0), ((30, 92), (30, 60), 14, 1.0),
                  ((-30, 4), (30, 4), 8, 1.0)]
        shaded_mouth = ((30, 4), (30, 60), 8, 0.4)
        self.assertEqual(_count(_mend("e", _draw(*around, shaded_mouth))[0])[1], 0)
        bitmap, _ = _mend("e", _draw(*around, shaded_mouth, ((-30, 52), (30, 52), 8, 0.3)))
        self.assertEqual(_count(bitmap), (1, 1))
        self.assertTrue(bitmap[BASELINE_ROW - 60:BASELINE_ROW - 45, MIDDLE].any())

    def test_cracks_are_filled_and_eyes_are_not(self):
        mean = _draw(((0, 0), (0, 95), 60, 1.0))
        mean[BASELINE_ROW - 60:BASELINE_ROW - 52, MIDDLE - 4:MIDDLE + 4] = 0
        self.assertEqual(_count(_mend("l", mean)[0])[1], 0)
        self.assertEqual(_count(_mend("e", mean)[0])[1], 1)  # it has a hole, if a small one
        mean[BASELINE_ROW - 70:BASELINE_ROW - 40, MIDDLE - 10:MIDDLE + 10] = 0
        self.assertEqual(_count(_mend("l", mean)[0])[1], 1)  # too large for a crack

    def test_capitals_of_fraktur_may_have_loose_strokes(self):
        mean = _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.4))
        self.assertEqual([_count(_mend(label, mean, is_fraktur=True)[0])[0] for label in "Nn"], [2, 1])

    def test_nothing_is_done_to_signs_it_does_not_know(self):
        self.assertEqual(_mend("✠", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.4)))[1], 0)

    def test_the_next_letter_under_a_hook_is_left_out(self):
        letter = [((0, 0), (0, 130), 16, 1.0), ((0, 125), (45, 125), 16, 1.0)]
        next_letter = ((45, 5), (45, 60), 12, 1.0)
        whole, _ = _mend("f", _draw(*letter))
        for text, part_count in (("f", 1), ("T", 1), ("r", 2)):
            bitmap, _ = _mend(text, _draw(*letter, next_letter))
            self.assertEqual(_count(bitmap)[0], part_count, text)
        np.testing.assert_array_equal(_mend("f", _draw(*letter, next_letter))[0], whole)
        np.testing.assert_array_equal(_mend("f", _draw(*letter, ((-45, 5), (-45, 60), 12, 1.0)))[0], whole)

    def test_a_hook_broken_off_stays(self):
        bitmap, _ = _mend("f", _draw(((0, 0), (0, 110), 16, 1.0), ((30, 125), (45, 125), 16, 1.0)))
        self.assertEqual(_count(bitmap)[0], 2)


class SecondShapeTest(unittest.TestCase):
    STEM, DOT = ((0, 0), (0, 95), 16, 1.0), ((0, 125), (0, 130), 16, 1.0)

    def _merge(self, letter: str, first: np.ndarray, second: np.ndarray) -> tuple[dict[str, _Shape], list[str]]:
        shapes = {label: _Shape(label, mean, 10, (MIDDLE - 60, MIDDLE + 60))
                  for label, mean in ((letter, first), (letter + ALTERNATE_SUFFIX, second))}
        return shapes, merge_incomplete_shapes(shapes)

    def test_the_shape_without_its_dot_goes(self):
        dotted, dotless = _draw(self.STEM, self.DOT), _draw(self.STEM)
        for first, second in ((dotted, dotless), (dotless, dotted)):
            shapes, merged_letters = self._merge("i", first, second)
            self.assertEqual((merged_letters, list(shapes), shapes["i"].label), (["i"], ["i"], "i"))
            np.testing.assert_array_equal(shapes["i"].mean, dotted)

    def test_two_designs_stay(self):
        dotted, slim = _draw(self.STEM, self.DOT), _draw(((0, 0), (0, 95), 10, 1.0), self.DOT)
        self.assertEqual(self._merge("i", dotted, slim)[1], [])
        self.assertEqual(self._merge("l", _draw(self.STEM), dotted)[1], [], "the extra piece is a speck")


if __name__ == "__main__":
    unittest.main()
