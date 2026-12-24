"""The font builder's tracing and font writing (font_loop/font_builder.py), on drawn shapes."""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Baseline, Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, TextStyle,
                                      Word, fit_ink_baseline)
from cassiodorus.stages.font_loop import font_file, font_builder, average_shapes
from cassiodorus.stages.emit import latex_words
from cassiodorus.stages.font_loop.font_file import _Spacing, _write_font
from cassiodorus.stages.font_loop.letter_outlines import _extract_glyph_bitmap, _parse_svg_paths, _trace_outline
from cassiodorus.stages.font_loop.letter_positions import _compute_advance, set_origins
from cassiodorus.stages.font_loop.average_shapes import (CANVAS_XHEIGHT_PX, UNITS_PER_EM, XHEIGHT_EM,
                                                         _compute_baseline_row, _compute_canvas_size, _Print,
                                                          _Shape)


def ring(label: str, width_px: int, height_px: int = CANVAS_XHEIGHT_PX, accent: bool = False) -> _Shape:
    """A shape like an o: an ellipse ring of the given ink size standing on the baseline, centred."""
    w, h = _compute_canvas_size()
    mean = np.zeros((h, w), np.float32)
    base = int(round(_compute_baseline_row()))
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
        _trace_outline(shape)
        k = UNITS_PER_EM * XHEIGHT_EM / CANVAS_XHEIGHT_PX  # font units per canvas pixel
        self.assertEqual(len(shape.contours), 2)  # outside and the counter
        self.assertAlmostEqual(shape.x_max - shape.x_min, (90 + 12) * k, delta=3 * k)
        self.assertAlmostEqual((shape.x_min + shape.x_max) / 2, 0, delta=2 * k)  # centred on the middle column
        ys = [pt[1] for contour in shape.contours for c in contour for pt in c[1:]]
        self.assertAlmostEqual(min(ys), -6 * k, delta=2 * k)  # stands on the baseline
        self.assertAlmostEqual(max(ys), (CANVAS_XHEIGHT_PX + 6) * k, delta=2 * k)  # up to the x-height

    def test_accent_kept_and_noise_dropped(self):
        shape = ring("ó", 90, accent=True)
        w, _ = _compute_canvas_size()
        cv2.circle(shape.mean, (int(w / 2 + 160), 30), 6, 1.0, -1)  # a speck far off to the side
        _trace_outline(shape)
        self.assertEqual(len(shape.contours), 3)  # ring, counter and accent; no speck

    def test_a_neighbours_sliver_goes_and_the_letters_own_piece_stays(self):
        w, h = _compute_canvas_size()
        mean = np.zeros((h, w), np.float32)
        mid, base = w // 2, int(_compute_baseline_row())
        mean[base - 90:base, mid - 20:mid + 10] = 1  # the letter
        mean[base - 60:base - 10, mid + 40:mid + 70] = 1  # a neighbour that stands beside it
        mean[base - 130:base - 105, mid - 5:mid + 60] = 1  # the letter's own arm, which touches the neighbour's column
        own = np.ones((h, w), bool)
        own[:, mid + 48:] = False  # from here on the prints show something else each time
        shape = _Shape("x", mean, prints=10, cut=(mid - 25, mid + 50), own_area=own)
        out = _extract_glyph_bitmap(shape)
        self.assertTrue(out[base - 50, mid])
        self.assertFalse(out[base - 40, mid + 44])
        self.assertTrue(out[base - 120, mid + 20])
        self.assertFalse(out[base - 120, mid + 52])

    def test_written_font(self):
        shapes = {"o": ring("o", 90), "n": ring("n", 80)}
        for s in shapes.values():
            _trace_outline(s)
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
            self.assertEqual(font["OS/2"].sxHeight, round(XHEIGHT_EM * UNITS_PER_EM))
            pairs = [(r.FirstGlyph if hasattr(r, "FirstGlyph") else None)
                     for lookup in font["GPOS"].table.LookupList.Lookup for r in lookup.SubTable]
            self.assertTrue(pairs)  # the kerning feature was compiled


class LigatureTest(unittest.TestCase):
    def test_merge_takes_the_longest_run(self):
        line = Line("l", Box(0, 0, 100, 30))
        word = [font_builder._Print(0, line, ch, 10 * i, 10 * i + 12, 20.0, False, None)
                for i, ch in enumerate("affix")]
        merged = font_builder._merge_ligatures(word, frozenset({"ff", "ffi", "fi"}))
        self.assertEqual([p.label for p in merged], ["a", "ffi", "x"])
        self.assertEqual((merged[1].x0, merged[1].x1), (10, 42))

    def test_three_letters_whose_halves_are_joined_sorts_are_one_glyph(self):
        """An "ffi" of f and a joined fi is not joined itself, and ff and i would be the wrong parts of it."""
        self.assertEqual(self._find_ligatures({"ff", "fi"}), {"ff", "fi", "ffi"})
        self.assertEqual(self._find_ligatures({"ff", "fl"}), {"ff", "fl", "ffl"})
        self.assertEqual(self._find_ligatures({"fi"}), {"fi"})

    def _find_ligatures(self, joined: set[str]) -> frozenset[str]:
        prints = {label: [None] * font_builder.MIN_LIGATURE_PRINTS for label in ("ff", "fi", "fl", "ffi", "ffl")}
        with patch.multiple(font_builder, _collect_prints=lambda *_: (prints, []),
                                 _average_prints=lambda *_: {label: label for label in prints},
                                 _is_joined=lambda shape: shape in joined):
            return font_builder._find_ligatures(None, None, None, None)

    @unittest.skipUnless(shutil.which("potrace"), "potrace not installed")
    def test_ligature_glyph_and_substitution(self):
        shapes = {"f": ring("f", 60), "i": ring("i", 30), "fi": ring("fi", 80)}
        for s in shapes.values():
            _trace_outline(s)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lig.otf"
            _write_font(path, "Cassiodorus", "s0", shapes, _Spacing({}, {}, 300, {}))
            font = TTFont(str(path))
            self.assertIn("uni0066_uni0069", font.getGlyphOrder())
            self.assertNotIn("uni0066_uni0069", font.getBestCmap().values())
            features = [r.FeatureTag for r in font["GSUB"].table.FeatureList.FeatureRecord]
            self.assertIn("liga", features)


class _Letters:
    """Stands in for a rebuilt font's file: the letters it has."""

    def __init__(self, letters: str):
        self.letters = letters

    def has(self, letter: str) -> bool:
        return letter in self.letters


class OriginTest(unittest.TestCase):
    """Stage 4 writes where each letter begins: its origin."""

    def setUp(self):
        self.shapes = {"o": ring("o", 90), "n": ring("n", 80)}
        for s in self.shapes.values():
            _trace_outline(s)
        self.spacing = _Spacing(lsb={"o": 20, "n": 40}, rsb={"o": 25, "n": 45}, space=300, kerning={})
        # page pixels per em, for prints whose line x-height is CANVAS_XHEIGHT_PX
        self.em = CANVAS_XHEIGHT_PX / XHEIGHT_EM

    def word(self, labels: str, misplaced: dict[int, float] | None = None) -> list[_Print]:
        """Prints standing where the font's advances put them, some moved by the given em."""
        width, _ = _compute_canvas_size()
        line = Line("l", Box(0, 0, 1000, 100), [])
        out, origin = [], 100.0
        for i, letter in enumerate(labels):
            s = self.shapes[letter]
            at = origin + (misplaced or {}).get(i, 0.0) * self.em
            u = s.to_canvas_u(s.x_min - self.spacing.lsb[letter])  # where the font's origin is on the canvas
            out.append(_Print(0, line, letter, 0, 0, CANVAS_XHEIGHT_PX, False, None, center_x=at - u + width / 2,
                              glyphs=(Glyph(letter, Box(0, 0, 1, 1)),)))
            after = labels[i + 1] if i + 1 < len(labels) else None
            origin += _compute_advance(self.shapes, self.spacing, letter, after) / UNITS_PER_EM * self.em
        return out

    def test_origins_where_the_prints_stand(self):
        word = self.word("non")
        set_origins([word], self.shapes, self.spacing)
        origins = [p.glyphs[0].origin for p in word]
        self.assertAlmostEqual(origins[0], 100.0, delta=0.01)
        step = _compute_advance(self.shapes, self.spacing, "n", "o") / UNITS_PER_EM * self.em
        self.assertAlmostEqual(origins[1] - origins[0], step, delta=0.02)

    def assertPlaces(self, word: list[_Print], right: list[_Print], off: dict[int, float] | None = None) -> None:
        """The letters of `word` stand where those of `right` do, some off by the given em."""
        for i, (a, b) in enumerate(zip(word, right)):
            self.assertAlmostEqual((a.glyphs[0].origin - b.glyphs[0].origin) / self.em, (off or {}).get(i, 0.0),
                                   delta=0.005, msg=f"letter {i}")

    def test_letters_aligned_onto_a_neighbour_are_set_by_advance(self):
        right = self.word("nonon")
        set_origins([right], self.shapes, self.spacing)
        for misplaced in ({2: 0.4}, {2: -0.4}, {0: 0.4}, {4: -0.4}, {1: 0.3, 2: 0.3}):
            word = self.word("nonon", misplaced)
            set_origins([word], self.shapes, self.spacing)
            self.assertPlaces(word, right)

    def test_a_wide_gap_stays(self):
        """As between the syllables of chant."""
        for off in ({i: 0.5 for i in range(3, 6)}, {0: -0.5}, {5: 0.5}):
            right, word = self.word("nonono"), self.word("nonono", off)
            set_origins([right], self.shapes, self.spacing)
            set_origins([word], self.shapes, self.spacing)
            self.assertPlaces(word, right, off)

    def test_letters_crowded_into_a_part_of_their_word_are_spread(self):
        right = self.word("nonono")
        set_origins([right], self.shapes, self.spacing)
        steps = np.diff([p.glyphs[0].origin for p in right]) / self.em
        word = self.word("nonono", {i: -0.95 * float(steps[:i].sum()) for i in range(6)})
        set_origins([word], self.shapes, self.spacing)
        got = np.diff([p.glyphs[0].origin for p in word]) / self.em
        self.assertTrue(np.allclose(got, steps, atol=0.08), (got, steps))

    def test_letterspaced_word_keeps_its_origins(self):
        right = self.word("nononono")
        word = self.word("nononono", misplaced={i: 0.2 * i for i in range(8)})  # every gap 0.2 em wider
        set_origins([right], self.shapes, self.spacing)
        set_origins([word], self.shapes, self.spacing)
        for i, (a, b) in enumerate(zip(right, word)):
            self.assertAlmostEqual(b.glyphs[0].origin, a.glyphs[0].origin + 0.2 * i * self.em, delta=0.5)

    def lower(self, words: list[list[_Print]], off) -> list[list[float]]:
        """The words set on one line, their letters printed off(word, letter, page x) x-heights below its baseline; how
        far below it they are set."""
        for n, word in enumerate(words):
            for i, p in enumerate(word):
                p.line, p.x0 = words[0][0].line, 1000 * n
                p.center_x += 1000 * n
                p.shift = (0.0, -off(n, i, p.center_x) * CANVAS_XHEIGHT_PX)
        set_origins(words, self.shapes, self.spacing)
        return [[(p.glyphs[0].baseline - p.line.box.bottom) / CANVAS_XHEIGHT_PX for p in word] for word in words]

    def test_unevenly_set_letters_stay_and_one_far_off_its_word_is_brought_back(self):
        rng = np.random.default_rng(1)
        uneven = {(n, i): 0.03 + float(rng.normal(0, 0.012)) for n in range(3) for i in range(9)}
        printed = {**uneven, (0, 2): 0.35}  # aligned onto something else
        got = self.lower([self.word("nonon"), self.word("nonono"), self.word("nonononon")],
                         lambda n, i, x: printed[n, i])
        for n, word in enumerate(got):
            for i, off in enumerate(word):
                self.assertAlmostEqual(off, 0.03 if (n, i) == (0, 2) else uneven[n, i], delta=0.02)

    def test_words_of_a_line_keep_their_own_heights_and_share_its_tilt(self):
        """Red words were printed by themselves; a baseline drawn through them and the black ones is tilted."""
        def printed(n: int, i: int, x: float) -> float:
            return (0.15 if n == 1 else 0.0) - 0.3 * x / 3000

        words = [self.word("nonononono"), self.word("nonono"), self.word("nonononono")]
        got = self.lower(words, printed)
        for n, word in enumerate(got):
            for i, off in enumerate(word):
                self.assertAlmostEqual(off, printed(n, i, words[n][i].center_x), delta=0.01)

    def test_a_line_in_another_face_keeps_its_letters_places(self):
        """Its o are set much closer than the font's, so its letters do not stand where the font would have them."""
        off = {i: -0.06 * ((i + 1) // 2) + 0.05 * (i // 2) for i in range(9)}
        right, word = self.word("nonononon"), self.word("nonononon", misplaced=off)
        set_origins([right], self.shapes, self.spacing)
        set_origins([word], self.shapes, self.spacing)
        for i, (a, b) in enumerate(zip(right, word)):
            self.assertAlmostEqual((b.glyphs[0].origin - a.glyphs[0].origin) / self.em, off[i], delta=0.03)

    def test_unevenly_spaced_letters_stay_and_so_does_a_lone_one(self):
        right, word = self.word("nonononono"), self.word("nonononono", misplaced={4: 0.01})
        set_origins([right], self.shapes, self.spacing)
        set_origins([word], self.shapes, self.spacing)
        self.assertPlaces(word, right, {4: 0.01})
        alone = self.word("o")
        set_origins([alone], self.shapes, self.spacing)
        self.assertAlmostEqual(alone[0].glyphs[0].origin, 100.0, delta=0.01)

    def test_a_letter_the_font_lacks_is_set_in_the_fallback_font(self):
        cmds = {"s0": "\\cefontA", "@\\cefontA": "s0.otf", "!\\cefontA": "\\cefallback"}
        with patch.object(latex_words, "load_metrics", lambda path: _Letters("abc\u00e9")):
            self.assertEqual(latex_words.set_text("ab\u0111\u0111c", "\\cefontA", cmds),
                             "ab{\\cefallback \u0111\u0111}c")
            self.assertEqual(latex_words.set_text("e\u0301a", "\\cefontA", cmds),
                             "e\u0301a")  # the font has the accented letter
            self.assertEqual(latex_words.set_text("ax\u0301", "\\cefontA", cmds),
                             "a{\\cefallback x\u0301}")  # with its accent
        self.assertEqual(latex_words.set_text("\u0111&", "", cmds), "\u0111\\&")  # no rebuilt font: all is FreeSerif


class BorrowTest(unittest.TestCase):
    def test_a_letter_a_style_hardly_has_takes_prints_of_its_kin(self):
        """Small print with one Q gets the text's; of its many n none come from elsewhere."""
        lines, cuts = [], []
        for n in range(30):
            style, text = ("s0-1", "nQ" if n == 0 else "nn") if n < 10 else ("s0", "nQ")
            glyphs = [Glyph(c, Box(100 + 30 * i, 100 + 60 * n, 25, 30)) for i, c in enumerate(text)]
            box = Box(100, 90 + 60 * n, 60, 50)
            line = Line(f"l{n}", box, [Word(text, box, glyphs=glyphs)],
                        baseline=Baseline(((100, 130 + 60 * n), (160, 130 + 60 * n))), x_height=20.0)
            line.words[0].style_id = style
            lines.append(line)
            cuts += [SimpleNamespace(page=0, line=line, word=0, index=i, label=c, x0=g.box.x, x1=g.box.right)
                     for i, (c, g) in enumerate(zip(text, glyphs))]
        one = Book("b", "", "", pages=[Page(0, 400, 2000, 300.0, PageImages("m.png"), regions=[
            Region("r", RegionType.TEXT, Box(0, 0, 400, 2000), lines)])])
        prints, words = font_builder._collect_prints(one, SimpleNamespace(glyphs=cuts), TextStyle("s0-1", kin=["s0"]))
        self.assertEqual((len(prints["Q"]), len(prints["n"]), len(words)), (21, 19, 10))
        alone, _ = font_builder._collect_prints(one, SimpleNamespace(glyphs=cuts), TextStyle("s0-1"))
        self.assertEqual(len(alone["Q"]), 1)


class AverageTest(unittest.TestCase):
    """Prints aligned and averaged into their letter's shape."""

    def _average(self, folder: Path, workers: int) -> tuple[list[_Print], dict]:
        """Rings printed at uneven places on two pages, and their mean."""
        book, prints = Book("b", "", ""), []
        for n in range(2):
            image = np.full((120, 900), 235, np.uint8)
            line = Line(f"l{n}", Box(0, 30, 900, 60), [])
            base = Baseline(((0, 80), (900, 80)))
            for i in range(8):
                x = 60 + 100 * i + (7 * i + 3 * n) % 5
                cv2.circle(image, (x, 60), 17, 20, 6)
                wide = 40 if i == 3 else 0  # a cut that takes in the space beside its letter
                prints.append(_Print(n, line, "o", x - 22, x + 22 + wide, 40.0, False, base))
            cv2.imwrite(str(folder / f"{n}.png"), image)
            book.pages.append(Page(n, 900, 120, 300.0, PageImages(f"{n}.png", gray=f"{n}.png")))
        means = average_shapes._average_prints(book, Workspace(folder), {"o": prints[::2]}, prints, workers)
        return prints, means

    def test_an_accent_above_its_lines_box_is_part_of_the_print(self):
        """The dots of the one "Ë" of a heading stand over the line's box; what is over them is the line above."""
        gray = np.full((200, 100), 255, np.uint8)
        gray[100:140, 40:60] = gray[86:92, 40:60] = gray[60:70, 40:60] = 0  # the letter, its dots, the line above
        gray[146:150, 40:60] = 0  # a tail under the line's box
        line = Line("l", Box(0, 98, 100, 44), [])
        base = Baseline(((0, 140), (100, 140)))

        def draw(*glyphs: Glyph) -> list[bool]:
            print_ = _Print(0, line, "Ë", 38, 62, 27.0, False, base, center_x=50.0, glyphs=glyphs)
            drawn = average_shapes._draw_on_canvas(gray, print_, (255.0, 0.0))
            rows = [average_shapes._compute_baseline_row() + (y - 140) * CANVAS_XHEIGHT_PX / 27 for y in (89, 65, 148)]
            return [bool(drawn[round(row)].max() > 0.9) if row >= 0 else False for row in rows]

        self.assertEqual(draw(), [False, False, False])
        self.assertEqual(draw(Glyph("Ë", Box(38, 86, 24, 64))), [True, False, True])
        self.assertEqual(draw(Glyph("Ë", Box(38, 0, 24, 0))), [False, False, False])  # a letter without a box

    def test_worker_processes_give_the_same_shapes_and_places(self):
        with tempfile.TemporaryDirectory() as d, patch.object(average_shapes, "MIN_PRINTS_FOR_PROCESSES", 1):
            alone, one = self._average(Path(d), 1)
            shared, two = self._average(Path(d), 2)
        self.assertEqual([(p.center_x, p.shift) for p in alone], [(p.center_x, p.shift) for p in shared])
        np.testing.assert_array_equal(one["o"].mean, two["o"].mean)

    def test_a_print_with_too_wide_a_cut_is_put_where_the_others_are(self):
        with tempfile.TemporaryDirectory() as d:
            prints, means = self._average(Path(d), 1)
        ink = means["o"].to_canvas_u(0)  # the middle of the canvas, where the mean ring's centre is
        rings = [p.to_page_x(ink) for p in prints[:8]]
        for i, x in enumerate(rings):
            self.assertAlmostEqual(x, 60.5 + 100 * i + (7 * i) % 5, delta=1.0)


class SpacingTest(unittest.TestCase):
    """Side bearings and kerning measured from the gaps between letters."""

    labels = ["a", "b", "o", "v"]

    def _gaps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(3)
        first, second = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
        left, right = np.array([40.0, 60.0, 30.0, 10.0]), np.array([50.0, 35.0, 30.0, 10.0])
        gaps = right[first] + left[second] + rng.normal(0, 3, 500)
        gaps[(first == 3) & (second == 2)] -= 40.0  # "vo" is kerned
        return first, second, gaps

    def test_bearings_equal_plain_least_squares(self):
        first, second, gaps = self._gaps()
        rows, rhs = np.zeros((500, 8)), list(gaps)
        rows[np.arange(500), 4 + first] = 1.0
        rows[np.arange(500), second] = 1.0
        prior = font_file.BEARING_PRIOR_PRINTS ** 0.5 * 0.1 * font_file.XHEIGHT_EM * font_file.UNITS_PER_EM
        for i, label in enumerate(self.labels):
            if label in font_file.SYMMETRIC_LETTERS:
                rows = np.vstack((rows, 3.0 * (np.eye(8)[i] - np.eye(8)[4 + i])))
                rhs.append(0.0)
        rows, rhs = np.vstack((rows, font_file.BEARING_PRIOR_PRINTS ** 0.5 * np.eye(8))), [*rhs, *[prior] * 8]
        plain = np.linalg.lstsq(rows, np.array(rhs), rcond=None)[0]
        np.testing.assert_allclose(np.concatenate(font_file._solve_bearings(first, second, gaps, self.labels)), plain,
                                   atol=1e-6)

    def test_a_pair_set_closer_is_kerned(self):
        first, second, gaps = self._gaps()
        left, right = font_file._solve_bearings(first, second, gaps, self.labels)
        kerning = font_file._measure_pair_kerning(first, second, gaps - right[first] - left[second], self.labels)
        self.assertLess(kerning["v", "o"], -15)
        self.assertNotIn(("a", "b"), kerning)

    def test_letters_cut_in_the_wrong_place_do_not_count(self):
        first, second, gaps = self._gaps()
        few = np.flatnonzero((first == 0) & (second == 1))
        kept = np.setdiff1d(np.arange(500), few[5:])  # "ab" printed five times, always cut half a letter off
        first, second, gaps = first[kept], second[kept], gaps[kept]
        gaps[(first == 0) & (second == 1)] += 230.0
        left, right = font_file._solve_robust_bearings(first, second, gaps, self.labels)
        self.assertAlmostEqual(right[0] + left[2], 80.0, delta=6.0)  # "ao" as before
        off = gaps - right[first] - left[second]
        self.assertNotIn(("a", "b"), font_file._measure_pair_kerning(first, second, off, self.labels))
        # a pair whose prints disagree is not kerned either
        gaps[(first == 0) & (second == 1)] = 110.0 + 30.0 + np.array([-90.0, 90.0, -60.0, 60.0, 0.0])
        off = gaps - right[first] - left[second]
        self.assertNotIn(("a", "b"), font_file._measure_pair_kerning(first, second, off, self.labels))

    def test_no_letters_and_no_gaps(self):
        self.assertEqual(font_file._measure_spacing([], {}).lsb, {})


class InkBaselineTest(unittest.TestCase):
    @staticmethod
    def line(feet: list[tuple[str, int, int]], engine_y: float | None = 110) -> Line:
        glyphs = [Glyph(ch, Box(x, bottom - 30, 20, 30)) for ch, x, bottom in feet]
        words = [Word("".join(g.text for g in glyphs), Box(0, 60, 1000, 60), glyphs=glyphs)]
        base = Baseline(((0, engine_y), (1000, engine_y))) if engine_y is not None else None
        return Line("l", Box(0, 60, 1000, 60), words, base)

    def test_fits_a_tilted_line_through_the_feet(self):
        feet = [("n", x, round(100 + 0.004 * (x + 10))) for x in range(0, 1000, 60)]  # 4 px drop
        base = fit_ink_baseline(self.line(feet))
        self.assertAlmostEqual(base.interpolate_y(0), 100, delta=0.6)
        self.assertAlmostEqual(base.interpolate_y(1000), 104, delta=0.6)

    def test_follows_a_curved_line(self):
        # a line sagging 6 px in the middle, as on a page that curls into the gutter
        feet = [("n", x, round(100 + 6 * (1 - ((x + 10 - 500) / 500) ** 2))) for x in range(0, 1000, 50)]
        base = fit_ink_baseline(self.line(feet))
        self.assertGreater(len(base.points), 2)
        self.assertAlmostEqual(base.interpolate_y(500), 106, delta=0.6)
        self.assertAlmostEqual(base.interpolate_y(0), 100, delta=0.8)

    def test_straight_line_stays_straight(self):
        feet = [("n", x, 100 + (x // 50) % 2) for x in range(0, 1000, 50)]  # 1 px of jitter, no curve
        self.assertEqual(len(fit_ink_baseline(self.line(feet)).points), 2)

    def test_few_feet_move_the_engine_baseline(self):
        base = fit_ink_baseline(self.line([("n", 100, 106), ("m", 300, 107), ("i", 500, 106), ("g", 700, 125)]))
        self.assertAlmostEqual(base.interpolate_y(0), 106)  # the g's descender is no foot
        self.assertAlmostEqual(base.interpolate_y(1000), 106)

    def test_letters_cut_with_ink_of_the_next_line_do_not_tip_the_line(self):
        # the last five letters' boxes reach into the line below, one more than the other
        feet = [("n", x, 100) for x in range(0, 700, 50)] + [("n", 700 + 50 * i, 112 + 3 * i) for i in range(5)]
        base = fit_ink_baseline(self.line(feet))
        self.assertAlmostEqual(base.interpolate_y(0), 100, delta=0.5)
        self.assertAlmostEqual(base.interpolate_y(1000), 100, delta=0.5)

    def test_two_far_groups_at_different_heights_do_not_tip_the_line(self):
        feet = [("n", x, 100) for x in (0, 30, 60, 90)] + [("n", x, 118) for x in (900, 930, 960)]
        base = fit_ink_baseline(self.line(feet, engine_y=100))
        self.assertAlmostEqual(base.interpolate_y(0), 100, delta=0.5)
        self.assertAlmostEqual(base.interpolate_y(1000), 100, delta=0.5)

    def test_outliers_make_no_curve(self):
        feet = [("n", x, 100 + (18 if 400 <= x < 600 else 0)) for x in range(0, 1000, 50)]
        base = fit_ink_baseline(self.line(feet))
        self.assertAlmostEqual(base.interpolate_y(500), 100, delta=1.0)

    def test_nothing_to_go_by(self):
        self.assertIsNone(fit_ink_baseline(self.line([("g", 100, 125)], engine_y=None)))


class ModuleTest(unittest.TestCase):
    def test_public_names(self):
        self.assertTrue(callable(font_builder.build_font))
        self.assertTrue(hasattr(font_builder.TracedFonts, "build"))


if __name__ == "__main__":
    unittest.main()
