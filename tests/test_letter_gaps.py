"""Letters that do not touch (font_loop/letter_gaps.py)."""

import unittest

import numpy as np

from cassiodorus.stages.font_loop.average_shapes import _Shape
from cassiodorus.stages.font_loop.font_file import _Spacing
from cassiodorus.stages.font_loop.letter_gaps import MIN_LETTER_GAP_UPM, separate_letters


def _shape(label: str, *corners: tuple[int, int]) -> _Shape:
    contour = [("M", corners[0]), *(("L", corner) for corner in corners[1:])]
    xs = [x for x, _ in corners]
    return _Shape(label, np.zeros((1, 1), np.float32), 10, (0, 1), contours=[contour], x_min=min(xs), x_max=max(xs))


def _box(label: str, left: int, bottom: int, right: int, top: int) -> _Shape:
    return _shape(label, (left, bottom), (right, bottom), (right, top), (left, top))


class SeparatedLettersTest(unittest.TestCase):
    def _separate(self, *shapes: _Shape, bearing: float = 4, kerning: dict | None = None) -> tuple[_Spacing, int]:
        bearings = {shape.label: bearing for shape in shapes}
        spacing = _Spacing(bearings, dict(bearings), 250, dict(kerning or {}))
        return spacing, separate_letters({shape.label: shape for shape in shapes}, spacing)

    def test_letters_too_near_are_kerned_apart(self):
        spacing, count = self._separate(_box("n", -100, 0, 100, 460))
        self.assertEqual((spacing.kerning, count), ({("n", "n"): MIN_LETTER_GAP_UPM - 8}, 1))

    def test_kerning_that_the_book_shows_counts(self):
        spacing, _ = self._separate(_box("n", 0, 0, 200, 460), bearing=20, kerning={("n", "n"): -60})
        self.assertEqual(spacing.kerning["n", "n"], MIN_LETTER_GAP_UPM - 40)
        spacing, count = self._separate(_box("n", 0, 0, 200, 460), kerning={("n", "n"): 12})
        self.assertEqual((spacing.kerning["n", "n"], count), (12, 0))

    def test_one_letter_may_reach_over_another(self):
        flagged = _shape("f", (0, 0), (60, 0), (60, 600), (200, 600), (200, 700), (0, 700))
        spacing, _ = self._separate(flagged, _box("o", -90, 0, 110, 460), _box("l", 70, 0, 130, 700),
                                    kerning={("f", "o"): -100, ("f", "l"): -100})
        self.assertEqual(spacing.kerning["f", "o"], -100)
        self.assertEqual(spacing.kerning["f", "l"], MIN_LETTER_GAP_UPM - 8)

    def test_corners_that_meet_between_two_rows_touch(self):
        spacing, _ = self._separate(_box("a", 0, 0, 100, 199), _box("b", 0, 201, 100, 400), bearing=0)
        self.assertEqual(spacing.kerning["a", "b"], MIN_LETTER_GAP_UPM)
        spacing, _ = self._separate(_box("a", 0, 0, 100, 199), _box("b", 0, 240, 100, 400), bearing=0)
        self.assertNotIn(("a", "b"), spacing.kerning)

    def test_signs_and_letters_without_an_outline_are_left_alone(self):
        empty = _Shape("x", np.zeros((1, 1), np.float32), 1, (0, 1))
        spacing, count = self._separate(_box(".", 0, 0, 50, 50), _box("»", 0, 0, 50, 50), empty, bearing=0)
        self.assertEqual((spacing.kerning, count), ({}, 0))


if __name__ == "__main__":
    unittest.main()
