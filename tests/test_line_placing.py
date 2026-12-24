"""Letters moved to their ink: each line set in the book's fonts and held against its print."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Book, Box, Cell, Font, Glyph, Line, Page, PageImages, Region, RegionType, Table,
                                      TextStyle, Word, find_enclosing_box)
from cassiodorus.stages.font_loop import line_placing

EM = 60  # pixels
XHEIGHT = -ImageFont.load_default(200).getbbox("x", anchor="ls")[1] / 200  # of the tests' font; rebuilt ones have 0.46
FOOT = 100  # the baseline's row at the page's left edge


def _font_file(folder: str) -> str:
    """Pillow's own font as a file: the tests need one, whichever the machine has."""
    path = Path(folder) / "font.ttf"
    source = ImageFont.load_default(40).path
    path.write_bytes(source.getvalue() if hasattr(source, "getvalue") else Path(source).read_bytes())
    return str(path)


class PlaceLettersTest(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.font = ImageFont.truetype(_font_file(self._folder.name), EM)
        patched = mock.patch.object(line_placing, "XHEIGHT_EM", XHEIGHT)
        patched.start()
        self.addCleanup(patched.stop)

    def _book(self, words: list[tuple[str, float]], off: dict[tuple[int, int], float], ink: int = 0,
              slope: float = 0.0) -> tuple[Book, list[list[float]]]:
        """A page with the words printed from the given x on, and the book as read, some letters (word, letter) so many
        pixels off their print; with the places of the print."""
        image = Image.new("L", (900, 200), 255)
        draw = ImageDraw.Draw(image)
        read, printed = [], []
        for n, (text, x) in enumerate(words):
            glyphs, places = [], []
            for i, c in enumerate(text):
                at = x + self.font.getlength(text[:i])
                foot = FOOT + slope * at
                draw.text((at, foot), c, font=self.font, fill=ink, anchor="ls")
                origin = at + off.get((n, i), 0.0)
                box = Box(round(origin), round(foot) - 40, max(round(self.font.getlength(c)), 1), 40)
                glyphs.append(Glyph(c, box, origin=origin, baseline=foot))
                places.append(at)
            read.append(Word(text, find_enclosing_box([g.box for g in glyphs]), glyphs=glyphs))
            printed.append(places)
        image.save(Path(self._folder.name) / "gray.png")
        line = Line("l", find_enclosing_box([w.box for w in read]), read, x_height=XHEIGHT * EM)
        page = Page(0, 900, 200, 300, PageImages("", gray="gray.png"),
                    regions=[Region("r", RegionType.TEXT, line.box, [line])])
        return Book("b", "x.pdf", "0", pages=[page], styles=[TextStyle("s0", font_id="f")],
                    fonts=[Font("f", "Test", path="font.ttf")]), printed

    def _place(self, book: Book) -> tuple[int, list[list[float]]]:
        self.placement = line_placing.place_letters(book, book.fonts, Workspace(Path(self._folder.name)))
        moved = self.placement.moved
        return moved, [[g.origin for g in w.glyphs] for w in book.pages[0].regions[0].lines[0].words]

    def assertPlaces(self, found: list[list[float]], printed: list[list[float]], delta: float):
        for a, b in zip(found, printed, strict=True):
            np.testing.assert_allclose(a, b, atol=delta)

    def test_a_word_cut_too_far_left_moves_to_its_print(self):
        words = [("Festa", 60.0), ("Novembris.", 260.0)]
        off = {(1, i): -16.0 + i for i in range(10)}
        book, printed = self._book(words, off, ink=130)  # in pale ink
        moved, places = self._place(book)
        self.assertEqual(moved, 1)
        self.assertPlaces(places, printed, 1.5)

    def test_letters_that_stand_on_their_print_stay_as_measured(self):
        book, printed = self._book([("minum", 60.0), ("nostrum.", 300.0)], {(0, 1): 0.7, (1, 3): -1.1})
        before = [[g.origin for g in w.glyphs] for w in book.pages[0].regions[0].lines[0].words]
        self.assertEqual(self._place(book), (0, before))

    def test_a_tilted_line(self):
        book, printed = self._book([("mus", 60.0), ("audi", 260.0), ("nos.", 520.0)], {(0, i): 14.0 for i in range(3)},
                                   slope=0.03)
        moved, places = self._place(book)
        self.assertEqual(moved, 1)
        self.assertPlaces(places, printed, 1.5)

    def test_letters_stay_out_of_the_print_beside_their_word(self):
        """Between two columns: the letters measured too far left stand nearer to the other column's than to theirs."""
        wide = round(self.font.getlength("tu"))
        book, printed = self._book([("tu", 300.0)], {(0, i): -0.7 * wide for i in range(2)})
        with Image.open(Path(self._folder.name) / "gray.png") as image:
            ImageDraw.Draw(image).text((300.0 - wide, FOOT), "tu", font=self.font, fill=0, anchor="ls")
            image.save(Path(self._folder.name) / "gray.png")
        word = book.pages[0].regions[0].lines[0].words[0]
        word.box = Box(300, word.box.y, wide, word.box.h)
        moved, places = self._place(book)
        self.assertEqual(moved, 1)
        self.assertPlaces(places, printed, 1.5)

    def test_a_word_with_a_letter_unlike_its_print_is_doubted(self):
        book, printed = self._book([("tenant", 60.0), ("omittat", 260.0), ("Om", 560.0)], {})
        image = Image.open(Path(self._folder.name) / "gray.png")
        for word, letter in ((1, 1), (2, 0)):  # nothing is printed there; the second word is too short to go by
            image.paste(255, (round(printed[word][letter]), 0, round(printed[word][letter + 1]), 200))
        image.save(Path(self._folder.name) / "gray.png")
        self._place(book)
        self.assertEqual((self.placement.words, self.placement.doubted), (3, [(0, "l", "omittat")]))

    def test_a_word_without_print_stays(self):
        book, _ = self._book([("Deus", 60.0), ("noster", 300.0)], {})
        page = Image.open(Path(self._folder.name) / "gray.png")
        page.paste(255, (290, 0, 900, 200))
        page.save(Path(self._folder.name) / "gray.png")
        before = [[g.origin for g in w.glyphs] for w in book.pages[0].regions[0].lines[0].words]
        self.assertEqual(self._place(book), (0, before))

    def test_letters_on_the_print_of_others_go_back_to_their_own(self):
        for text, off in (("communis", {(1, 6): -80.0}), ("immolatio", {(1, 0): 50.0, (1, 1): 50.0})):
            with self.subTest(text=text):
                book, printed = self._book([("Deus", 60.0), (text, 300.0)], off)
                moved, places = self._place(book)
                self.assertEqual(moved, 1)
                self.assertPlaces(places, printed, 1.5)

    def test_letters_crowded_into_a_part_of_their_word_are_spread_through_it(self):
        for apart in (0.0, 12.0):  # pixels of letterspacing in print
            with self.subTest(apart=apart):
                book, printed = self._book([("Beata", 60.0), ("Decreto", 300.0)], {})
                word = book.pages[0].regions[0].lines[0].words[1]
                image = Image.open(Path(self._folder.name) / "gray.png")
                image.paste(255, (290, 0, 900, 200))
                places = [300.0 + self.font.getlength(word.text[:i]) + apart * i for i in range(7)]
                for at, g in zip(places, word.glyphs):
                    ImageDraw.Draw(image).text((at, FOOT), g.text, font=self.font, fill=0, anchor="ls")
                image.save(Path(self._folder.name) / "gray.png")
                end = round(places[-1] + self.font.getlength("o"))
                word.box = Box(300, word.box.y, end - 300, word.box.h)
                for i, g in enumerate(word.glyphs):  # read as if all stood at the word's end
                    g.origin = end - 45.0 + 6 * i
                moved, found = self._place(book)
                self.assertEqual(moved, 1)
                self.assertPlaces(found, [printed[0], places], 1.5)

    def test_a_pale_word_printed_lower_than_its_line(self):
        book, _ = self._book([("Dicto", 60.0), ("ultimo", 230.0), ("Kyrie", 470.0)], {})
        word = book.pages[0].regions[0].lines[0].words[2]
        image = Image.open(Path(self._folder.name) / "gray.png")
        image.paste(255, (460, 0, 900, 200))
        places = [470.0 + self.font.getlength("Kyrie"[:i]) for i in range(5)]
        for at, g in zip(places, word.glyphs):
            ImageDraw.Draw(image).text((at, FOOT + 9), g.text, font=self.font, fill=150, anchor="ls")
            g.origin, g.baseline = at + 14, FOOT + 9.0
        image.save(Path(self._folder.name) / "gray.png")
        moved, found = self._place(book)
        self.assertEqual(moved, 1)
        self.assertPlaces(found[2:], [places], 1.5)

    def _lowered(self, by: int, below: int | None = None) -> tuple[Book, list[float]]:
        """A line whose last word is printed so many pixels lower than it was measured, and the baselines after placing;
        with `below`, another word is printed so many pixels below the measured one, and nothing in its place."""
        book, _ = self._book([("Dicto", 60.0), ("ultimo", 230.0), ("Kyrie", 470.0)], {})
        image = Image.open(Path(self._folder.name) / "gray.png")
        image.paste(255, (460, 0, 900, 200))
        text, foot = ("Kyrie", FOOT + by) if below is None else ("HEHEH", FOOT + below)
        ImageDraw.Draw(image).text((470, foot), text, font=self.font, fill=0, anchor="ls")
        image.save(Path(self._folder.name) / "gray.png")
        self._place(book)
        words = book.pages[0].regions[0].lines[0].words
        self.assertEqual({g.baseline for w in words[:2] for g in w.glyphs}, {FOOT})
        return book, [g.baseline for g in words[2].glyphs]

    def test_a_word_measured_at_the_wrong_height_goes_to_its_print(self):
        for by in (-12, 10, 20):
            with self.subTest(by=by):
                np.testing.assert_allclose(self._lowered(by)[1], FOOT + by, atol=1.0)

    def test_a_word_stays_out_of_the_print_of_the_next_line(self):
        self.assertEqual(set(self._lowered(0, below=60)[1]), {FOOT})

    def _sized(self, printed: float, read: float) -> tuple[Book, Line]:
        """A page with a line printed at one share of the type's size and measured as another, and lines that make the
        book's two sizes known: 32 and 24 pixels, both in the one font."""
        big, small = XHEIGHT * EM, XHEIGHT * EM * 0.75
        book, _ = self._book([("Ad", 60.0), ("annulum", 200.0), ("cordis.", 520.0)], {})
        line = book.pages[0].regions[0].lines[0]
        font = ImageFont.truetype(str(Path(self._folder.name) / "font.ttf"), round(EM * printed))
        image = Image.new("L", (900, 200), 255)
        for word in line.words:
            for i, g in enumerate(word.glyphs):
                g.origin = word.box.x + font.getlength(word.text[:i])
                ImageDraw.Draw(image).text((g.origin, FOOT), g.text, font=font, fill=0, anchor="ls")
        image.save(Path(self._folder.name) / "gray.png")
        line.x_height = {1.0: big, 0.75: small}[read]
        others = [Line(f"l{n}", Box(0, 0, 9, 9), [Word("et", Box(0, 0, 9, 9), style_id=style)], x_height=height)
                  for n, (style, height) in enumerate((("s0", big), ("s0-1", small)) * 3)]
        book.pages.append(Page(1, 900, 200, 300, PageImages("", gray="gray.png"),
                               regions=[Region("s", RegionType.TEXT, line.box, others)]))
        for word in line.words:
            word.style_id = {1.0: "s0", 0.75: "s0-1"}[read]
        book.styles = [TextStyle("s0", font_id="f", kin=["s0-1"]), TextStyle("s0-1", font_id="f", kin=["s0"])]
        return book, line

    def test_a_line_measured_in_the_wrong_size_gets_its_own(self):
        for printed, read, style in ((0.75, 1.0, "s0-1"), (1.0, 0.75, "s0"), (1.0, 1.0, "s0"), (0.75, 0.75, "s0-1")):
            with self.subTest(printed=printed, read=read):
                book, line = self._sized(printed, read)
                self._place(book)
                self.assertEqual({w.style_id for w in line.words}, {style})
                self.assertAlmostEqual(line.x_height, XHEIGHT * EM * printed, delta=0.5)

    def test_a_line_of_no_known_size_gets_the_one_that_fits(self):
        for printed, style in ((1.0, "s0"), (0.75, "s0-1")):
            with self.subTest(printed=printed):
                book, line = self._sized(printed, 1.0)
                line.x_height = None
                self._place(book)
                self.assertEqual({w.style_id for w in line.words}, {style})
                self.assertAlmostEqual(line.x_height, XHEIGHT * EM * printed, delta=0.5)

    def test_a_short_line_has_the_size_around_it(self):
        paths = dict.fromkeys(("s0", "s0-1"), "font.ttf")
        for explained, taken in ((0.80, 1), (0.88, 1), (0.95, 0)):  # by its own size; 0.9 by that around it
            row = line_placing._TypeLine((), (), (0, 1), 32.0, 32.0, beside=24.0)
            shares = {32.0: explained, 24.0: 0.9}
            rows = [row, replace(row, xh=24.0)]
            with (
                self.subTest(explained=explained),
                mock.patch.object(
                    line_placing,
                    "_place_line",
                    lambda gray, row, *_, **__: line_placing._PlacedLine((), (), (), shares[row.xh]),
                ),
            ):
                self.assertEqual(line_placing._find_best_size(np.zeros((1, 1)), rows,
                                                              line_placing._LetterFaces(paths))[0], taken)

    def test_the_size_around_a_line_is_its_columns(self):
        def line(name: str, text: str, style: str) -> Line:
            return Line(name, Box(0, 0, 9, 9), [Word(text, Box(0, 0, 9, 9), style_id=style)])

        lines = [line("a", "xviii", "s1"), line("b", "Januarii", "s0"), line("c", "xxii", "s0"),
                 line("d", "xxiii", "s0"), line("e", "Commemoratio omnium fidelium", "s1")]
        region = Region("r", RegionType.TEXT, Box(0, 0, 9, 9), lines)
        heights = {"s0": 14.0, "s1": 19.0}
        self.assertEqual(line_placing._find_sizes_beside(region, "s0", heights), dict.fromkeys("acd", 19.0))
        region.table = Table([0, 1, 2], [0, 1], cells=[Cell(0, 0, ["a", "b", "c", "d"]), Cell(0, 1, ["e"])])
        self.assertEqual(line_placing._find_sizes_beside(region, "s0", heights), dict.fromkeys("acd", 14.0))

    def test_a_letter_takes_the_shape_that_fits(self):
        book, _ = self._book([("Beatus", 60.0), ("xi.", 400.0)], {})
        words = book.pages[0].regions[0].lines[0].words
        words[1].text = "Xi."
        words[1].glyphs[0].text = "X"  # read as a capital, and the font's first X is one; its second is a small x
        both = {"X": "X", "\U000f0058": "x"}
        real, has = line_placing._LetterFaces.letter, line_placing._LetterFaces.has
        with (mock.patch.object(line_placing._LetterFaces, "letter", lambda s, style,
                                c: real(s, style, both.get(c, c))),
              mock.patch.object(line_placing._LetterFaces, "has", lambda s, style, c: has(s, style, both.get(c, c)))):
            self._place(book)
        self.assertEqual([g.variant for w in words for g in w.glyphs], [0] * 6 + [1, 0, 0])

    def test_a_heading_is_tried_in_the_other_founts(self):
        paths = dict.fromkeys(("s0", "c0"), str(Path(self._folder.name) / "font.ttf"))
        faces = line_placing._LetterFaces(paths)
        book, _ = self._book([("DOMINICA", 60.0), ("XXI.", 500.0)], {})
        line = book.pages[0].regions[0].lines[0]
        book.pages[0].regions[0].lines.append(replace(line, words=[replace(w, style_id="c0") for w in line.words]))
        ladder = line_placing._TypeSizes(book, faces)
        row, _ = line_placing._build_type_line(line, "s0", faces, {})
        (other, instead), = ladder.build_other_lines(row)
        self.assertEqual(({u.style for u in other.units}, other.xh, instead), ({"c0"}, row.xh, {"s0": "c0"}))
        for ratio, is_tried in ((2.6, False), (2.4, True), (1 / 2.4, True), (1 / 2.6, False)):
            ladder.style_heights["c0"] = row.xh * ratio  # from print much smaller its letters would be coarse
            self.assertEqual(bool(list(ladder.build_other_lines(row))), is_tried, ratio)
        text, _ = self._book([("Dominica", 60.0)], {})
        row, _ = line_placing._build_type_line(text.pages[0].regions[0].lines[0], "s0", faces, {})
        self.assertEqual(list(ladder.build_other_lines(row)), [])  # it comes in one size, and is no heading

    def test_a_size_without_the_lines_letters_is_not_tried(self):
        book, line = self._sized(0.75, 1.0)
        ladder = line_placing._TypeSizes(book,
                                         line_placing._LetterFaces({"s0": str(Path(self._folder.name) / "font.ttf")}))
        row, _ = line_placing._build_type_line(line, "s0",
                                               line_placing._LetterFaces({"s0": str(Path(self._folder.name)
                                                                                    / "font.ttf")}), {})
        self.assertEqual(list(ladder.build_other_lines(row)), [])

    def test_a_ligatures_later_letters_go_with_the_first(self):
        book, _ = self._book([("fit", 60.0)], {})
        word = book.pages[0].regions[0].lines[0].words[0]
        word.glyphs[1].origin = word.glyphs[1].baseline = None
        faces = line_placing._LetterFaces({"s0": str(Path(self._folder.name) / "font.ttf")})
        self.assertEqual([u.text for u, _ in line_placing._build_units(word, "s0", faces)], ["fi", "t"])
        word.glyphs[0].origin = None
        self.assertIsNone(line_placing._build_units(word, "s0", faces))

    def test_nothing_to_do_without_fonts(self):
        book, _ = self._book([("Deus", 60.0)], {})
        self.assertEqual(line_placing.place_letters(book, [], Workspace(Path(self._folder.name))).moved, 0)


if __name__ == "__main__":
    unittest.main()
