"""The font builder's tracing and font writing (typography/fonts.py), on drawn shapes."""

import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from cassiodorus.model import Baseline, Box, Glyph, Line, Word, ink_baseline
from cassiodorus.typography import fonts
from cassiodorus.typography.fonts import (CANVAS_XH, UPM, XHEIGHT_EM, _baseline_row, _canvas_size,
                                          _parse_svg_paths, _Shape, _Spacing, _trace, _write_font)


def ring(label: str, width_px: int, height_px: int = CANVAS_XH, accent: bool = False) -> _Shape:
    """A shape like an o: an ellipse ring of the given ink size standing on the baseline, centred."""
    w, h = _canvas_size()
    mean = np.zeros((h, w), np.float32)
    base = int(round(_baseline_row()))
    centre = (w // 2, base - height_px // 2)
    cv2.ellipse(mean, centre, (width_px // 2, height_px // 2), 0, 0, 360, 1.0, thickness=12)
    if accent:
        cv2.circle(mean, (w // 2, base - height_px - 25), 8, 1.0, -1)
    return _Shape(label, mean, prints=10, cut=(w / 2 - width_px / 2, w / 2 + width_px / 2))


class ParseTest(unittest.TestCase):
    def test_relative_and_absolute_commands(self):
        svg = '<path d="M10 20 l30 0 0 40 c-10 0 -20 -10 -30 -40z M100 100 L110 100 L110 110z"/>'
        contours = _parse_svg_paths(svg)
        self.assertEqual(len(contours), 2)
        first = contours[0]
        self.assertEqual(first[0], ("M", (10.0, 20.0)))
        self.assertEqual(first[1], ("L", (40.0, 20.0)))
        self.assertEqual(first[2], ("L", (40.0, 60.0)))  # a pair after l continues the line
        self.assertEqual(first[3], ("C", (30.0, 60.0), (20.0, 50.0), (10.0, 20.0)))
        self.assertEqual(contours[1][2], ("L", (110.0, 110.0)))


@unittest.skipUnless(shutil.which("potrace"), "potrace not installed")
class TraceTest(unittest.TestCase):
    def test_outline_in_font_units(self):
        shape = ring("o", 90)
        _trace(shape)
        k = UPM * XHEIGHT_EM / CANVAS_XH  # font units per canvas pixel
        self.assertEqual(len(shape.contours), 2)  # outside and the counter
        self.assertAlmostEqual(shape.x_max - shape.x_min, (90 + 12) * k, delta=3 * k)
        self.assertAlmostEqual((shape.x_min + shape.x_max) / 2, 0, delta=2 * k)  # centred on the middle column
        ys = [pt[1] for contour in shape.contours for c in contour for pt in c[1:]]
        self.assertAlmostEqual(min(ys), -6 * k, delta=2 * k)  # stands on the baseline
        self.assertAlmostEqual(max(ys), (CANVAS_XH + 6) * k, delta=2 * k)  # up to the x-height

    def test_accent_kept_and_noise_dropped(self):
        shape = ring("ó", 90, accent=True)
        w, _ = _canvas_size()
        cv2.circle(shape.mean, (int(w / 2 + 160), 30), 6, 1.0, -1)  # a speck far off to the side
        _trace(shape)
        self.assertEqual(len(shape.contours), 3)  # ring, counter and accent; no speck

    def test_written_font(self):
        shapes = {"o": ring("o", 90), "n": ring("n", 80)}
        for s in shapes.values():
            _trace(s)
        spacing = _Spacing(lsb={"o": 20, "n": 40}, rsb={"o": 25, "n": 45}, space=300,
                           kerning={("o", "n"): -30})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fonts" / "test.otf"
            count = _write_font(path, "Cassiodorus", "s0", shapes, spacing)
            self.assertEqual(count, 4)  # .notdef, space, n, o
            font = TTFont(str(path))
            cmap = font.getBestCmap()
            self.assertEqual(cmap[ord("o")], "uni006F")
            names = {n.nameID: n.toUnicode() for n in font["name"].names}
            self.assertEqual(names[4], "Cassiodorus s0")  # luaotfload's HarfBuzz mode needs these two
            self.assertEqual(names[6], "Cassiodorus-s0")
            self.assertEqual(font["hmtx"]["space"][0], 300)
            glyphs = font.getGlyphSet()
            o = shapes["o"]
            pen = BoundsPen(glyphs)
            glyphs["uni006F"].draw(pen)
            advance = font["hmtx"]["uni006F"][0]
            self.assertAlmostEqual(pen.bounds[0], 20, delta=1)
            self.assertAlmostEqual(advance - pen.bounds[2], 25, delta=1)
            self.assertAlmostEqual(advance, 20 + (o.x_max - o.x_min) + 25, delta=1)
            self.assertEqual(font["OS/2"].sxHeight, round(XHEIGHT_EM * UPM))
            pairs = [(r.FirstGlyph if hasattr(r, "FirstGlyph") else None)
                     for lookup in font["GPOS"].table.LookupList.Lookup for r in lookup.SubTable]
            self.assertTrue(pairs)  # the kerning feature was compiled


class LigatureTest(unittest.TestCase):
    def test_merge_takes_the_longest_run(self):
        line = Line("l", Box(0, 0, 100, 30))
        word = [fonts._Print(0, line, ch, 10 * i, 10 * i + 12, 20.0, False, None) for i, ch in enumerate("affix")]
        merged = fonts._merge(word, frozenset({"ff", "ffi", "fi"}))
        self.assertEqual([p.label for p in merged], ["a", "ffi", "x"])
        self.assertEqual((merged[1].x0, merged[1].x1), (10, 42))

    @unittest.skipUnless(shutil.which("potrace"), "potrace not installed")
    def test_ligature_glyph_and_substitution(self):
        shapes = {"f": ring("f", 60), "i": ring("i", 30), "fi": ring("fi", 80)}
        for s in shapes.values():
            _trace(s)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lig.otf"
            _write_font(path, "Cassiodorus", "s0", shapes, _Spacing({}, {}, 300, {}))
            font = TTFont(str(path))
            self.assertIn("uni0066_uni0069", font.getGlyphOrder())
            self.assertNotIn("uni0066_uni0069", font.getBestCmap().values())
            features = [r.FeatureTag for r in font["GSUB"].table.FeatureList.FeatureRecord]
            self.assertIn("liga", features)


class InkBaselineTest(unittest.TestCase):
    @staticmethod
    def line(feet: list[tuple[str, int, int]], engine_y: float | None = 110) -> Line:
        glyphs = [Glyph(ch, Box(x, bottom - 30, 20, 30)) for ch, x, bottom in feet]
        words = [Word("".join(g.text for g in glyphs), Box(0, 60, 1000, 60), glyphs=glyphs)]
        base = Baseline(((0, engine_y), (1000, engine_y))) if engine_y is not None else None
        return Line("l", Box(0, 60, 1000, 60), words, base)

    def test_fits_a_tilted_line_through_the_feet(self):
        feet = [("n", x, round(100 + 0.004 * (x + 10))) for x in range(0, 1000, 60)]  # 4 px drop
        base = ink_baseline(self.line(feet))
        self.assertAlmostEqual(base.y_at(0), 100, delta=0.6)
        self.assertAlmostEqual(base.y_at(1000), 104, delta=0.6)

    def test_follows_a_curved_line(self):
        # a line sagging 6 px in the middle, as on a page that curls into the gutter
        feet = [("n", x, round(100 + 6 * (1 - ((x + 10 - 500) / 500) ** 2))) for x in range(0, 1000, 50)]
        base = ink_baseline(self.line(feet))
        self.assertGreater(len(base.points), 2)
        self.assertAlmostEqual(base.y_at(500), 106, delta=0.6)
        self.assertAlmostEqual(base.y_at(0), 100, delta=0.8)

    def test_straight_line_stays_straight(self):
        feet = [("n", x, 100 + (x // 50) % 2) for x in range(0, 1000, 50)]  # 1 px of jitter, no curve
        self.assertEqual(len(ink_baseline(self.line(feet)).points), 2)

    def test_few_feet_move_the_engine_baseline(self):
        base = ink_baseline(self.line([("n", 100, 106), ("m", 300, 107), ("i", 500, 106), ("g", 700, 125)]))
        self.assertAlmostEqual(base.y_at(0), 106)  # the g's descender is no foot
        self.assertAlmostEqual(base.y_at(1000), 106)

    def test_nothing_to_go_by(self):
        self.assertIsNone(ink_baseline(self.line([("g", 100, 125)], engine_y=None)))


class ModuleTest(unittest.TestCase):
    def test_public_names(self):
        self.assertTrue(callable(fonts.build_font))
        self.assertTrue(hasattr(fonts.TracedFonts, "build"))


if __name__ == "__main__":
    unittest.main()
