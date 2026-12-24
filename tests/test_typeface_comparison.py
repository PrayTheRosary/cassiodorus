"""A rebuilt font against a reference font (offline/evaluation/typeface_comparison.py), on fonts drawn from plain
boxes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from cassiodorus.offline.evaluation import typeface_comparison
from cassiodorus.shared.model import Box

UPM, XHEIGHT = 1000, 500
STEM, BAR = 80, 40
LETTERS = {  # boxes: left, bottom, right, top
    "l": [(60, 0, 60 + STEM, 750)],
    "i": [(60, 0, 60 + STEM, XHEIGHT), (60, 600, 60 + STEM, 700)],
    "n": [(60, 0, 60 + STEM, XHEIGHT), (300, 0, 300 + STEM, XHEIGHT), (60, XHEIGHT - BAR, 300 + STEM, XHEIGHT)],
    "u": [(60, 0, 60 + STEM, XHEIGHT), (300, 0, 300 + STEM, XHEIGHT), (60, 0, 300 + STEM, BAR)],
    "x": [(60, 0, 360, BAR), (170, 0, 170 + STEM, XHEIGHT), (60, XHEIGHT - BAR, 360, XHEIGHT)],
    "z": [(60, 0, 380, BAR), (60, XHEIGHT - BAR, 380, XHEIGHT), (260, 0, 260 + STEM, XHEIGHT)],
    "H": [(60, 0, 60 + STEM, 700), (400, 0, 400 + STEM, 700), (60, 340, 400 + STEM, 340 + BAR)],
}


def _font(path: Path, letters: dict[str, list[tuple]], fatter: int = 0, looser: int = 0) -> Path:
    """A font of boxes, each grown by `fatter` units a side and set with `looser` units more on its right."""
    glyphs, metrics = {".notdef": TTGlyphPen(None).glyph()}, {".notdef": (500, 0)}
    for letter, boxes in letters.items():
        pen = TTGlyphPen(None)
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = x0 - fatter, y0 - fatter, x1 + fatter, y1 + fatter
            pen.moveTo((x0, y0))
            for point in ((x0, y1), (x1, y1), (x1, y0)):
                pen.lineTo(point)
            pen.closePath()
        glyphs[letter] = pen.glyph()
        metrics[letter] = (max(b[2] for b in boxes) + 60 + looser, min(b[0] for b in boxes) - fatter)
    font = FontBuilder(UPM, isTTF=True)
    font.setupGlyphOrder(list(glyphs))
    font.setupCharacterMap({ord(ch): ch for ch in letters})
    font.setupGlyf(glyphs)
    font.setupHorizontalMetrics(metrics)
    font.setupHorizontalHeader(ascent=800, descent=-200)
    font.setupNameTable({"familyName": "Boxes", "styleName": "Regular"})
    font.setupPost()
    font.save(path)
    return path


class TypefacesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.reference = _font(self.folder / "reference.ttf", LETTERS)

    def compare(self, letters=LETTERS, **changes) -> typeface_comparison.FontReport:
        return typeface_comparison.compare_fonts(_font(self.folder / "ours.ttf", letters, **changes), self.reference)

    def test_a_font_agrees_with_itself(self):
        report = self.compare()
        self.assertEqual((report.missing, report.doubtful), ({}, []))
        self.assertEqual({x.label for x in report.letters}, set(LETTERS))
        for x in report.letters:
            self.assertAlmostEqual(x.iou, 1.0, places=3, msg=x.label)
            self.assertAlmostEqual(x.weight, 0.0, places=3, msg=x.label)
            self.assertAlmostEqual(x.gap, 0.0, places=6, msg=x.label)
        self.assertAlmostEqual(report.proportions["stem"][0], STEM / XHEIGHT, delta=0.01)
        self.assertAlmostEqual(report.proportions["hairline"][0], BAR / XHEIGHT, delta=0.015)

    def test_ink_spread_shows_as_weight_not_as_shape(self):
        report = self.compare(fatter=10)
        # both fonts are drawn at one x-height, and the fatter one's is 10 units taller
        figures = typeface_comparison.summarize_report(report)
        self.assertAlmostEqual(figures["weight"], 10 / (XHEIGHT + 10), delta=0.006)
        self.assertLess(figures["shape"], figures["weight"])  # what is left comes from the scale
        ours, reference = report.proportions["stem"]
        self.assertAlmostEqual(ours, (STEM + 20) / (XHEIGHT + 10), delta=0.01)
        self.assertGreater(ours, reference)

    def test_looser_setting_shows_as_gap(self):
        for x in self.compare(looser=50).letters:
            self.assertAlmostEqual(x.gap, 50 / XHEIGHT, places=5)
            self.assertAlmostEqual(x.lsb, 0.0, places=5)

    def test_missing_and_mistaken_letters_are_named(self):
        letters = {ch: boxes for ch, boxes in LETTERS.items() if ch != "z"} | {"l": LETTERS["n"]}
        report = self.compare(letters)
        self.assertEqual(report.missing, {"z": 0})
        self.assertIn(("l", "n"), report.doubtful)

    def test_a_print_on_the_page_lies_where_the_font_draws_it(self):
        face, xh, origin, baseline = typeface_comparison.Face(self.reference), 40.0, 30.0, 100.0
        unit = xh / XHEIGHT
        page = np.full((140, 120), 230, np.uint8)
        for x0, y0, x1, y1 in LETTERS["n"]:
            page[round(baseline - y1 * unit):round(baseline - y0 * unit),
                 round(origin + x0 * unit):round(origin + x1 * unit)] = 30
        page[60:100, 75:80] = 30  # the next letter, beyond the print's cut
        page = cv2.GaussianBlur(page, (0, 0), 0.7)
        mask = typeface_comparison._extract_print_mask(page, (230.0, 30.0), Box(34, 58, 28, 44), origin, baseline, xh)
        iou, weight, *_ = typeface_comparison._measure_agreement(mask, face.mask("n"))
        self.assertGreater(iou, 0.9)
        self.assertLess(abs(weight), 0.01)


if __name__ == "__main__":
    unittest.main()
