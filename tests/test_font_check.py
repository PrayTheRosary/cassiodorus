"""The finished font files against the rules (emit/font_check.py)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cassiodorus.stages.emit.font_check import check_font
from cassiodorus.stages.font_loop.average_shapes import _Shape
from cassiodorus.stages.font_loop.font_file import _Spacing, _write_font


def _box(left: int, bottom: int, right: int, top: int) -> list[tuple]:
    return [("M", (left, bottom)), ("L", (right, bottom)), ("L", (right, top)), ("L", (left, top))]


def _hole(left: int, bottom: int, right: int, top: int) -> list[tuple]:
    return [("M", (left, bottom)), ("L", (left, top)), ("L", (right, top)), ("L", (right, bottom))]


SOUND_LETTERS = {"h": [_box(0, 0, 200, 700)], "l": [_box(0, 0, 80, 700)], "m": [_box(0, 0, 300, 460)],
                 "o": [_box(0, -8, 200, 468), _hole(60, 50, 140, 400)],
                 "i": [_box(0, 0, 80, 460), _box(0, 560, 80, 640)]}


class FontCheckTest(unittest.TestCase):
    def _check(self, changed: dict[str, list], is_fraktur: bool = False, kerning: dict | None = None) -> dict:
        shapes = {}
        for label, contours in (SOUND_LETTERS | changed).items():
            xs = [point[0] for contour in contours for _, point in contour]
            shapes[label] = _Shape(label, np.zeros((1, 1), np.float32), 9, (0, 1), contours=contours, x_min=min(xs),
                                   x_max=max(xs))
        bearings = dict.fromkeys(shapes, 30.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "font.otf"
            _write_font(path, "Test", "Regular", shapes, _Spacing(bearings, dict(bearings), 250, dict(kerning or {})))
            return check_font(path, is_fraktur)

    def test_a_sound_font_has_no_faults(self):
        self.assertEqual(self._check({}), {})

    def test_letters_in_pieces(self):
        halves = [_box(0, 0, 80, 460), _box(120, 0, 200, 460)]
        self.assertEqual(self._check({"n": halves, "H": halves}), {"too_many_pieces": ["H", "n"]})
        self.assertEqual(self._check({"n": halves, "H": halves}, is_fraktur=True), {"too_many_pieces": ["n"]})
        self.assertEqual(self._check({"n": [_box(0, 0, 200, 460), _box(210, 0, 214, 4)]}), {}, "nobody sees that")

    def test_open_bowls(self):
        self.assertEqual(self._check({"e": [_box(0, 0, 200, 460)]}), {"open_bowls": ["e"]})
        self.assertEqual(self._check({"e": [_box(0, 0, 200, 460)]}, is_fraktur=True), {})

    def test_feet(self):
        self.assertEqual(self._check({"n": [_box(0, -6, 200, 460)], "k": [_box(0, -20, 200, 700)]}),
                         {"feet_off_the_baseline": ["n"]})
        lowered = {label: [_box(0, -5, 100, 460)] for label in "hlmn"}
        lowered["i"] = [_box(0, -5, 80, 400), _box(0, 560, 80, 640)]
        self.assertEqual(self._check(lowered), {}, "all stand together")

    def test_pairs_that_touch(self):
        self.assertEqual(self._check({}, kerning={("l", "m"): -61}), {"touching_pairs": ["lm"]})
        self.assertEqual(self._check({}, kerning={("l", "m"): -50}), {})


if __name__ == "__main__":
    unittest.main()
