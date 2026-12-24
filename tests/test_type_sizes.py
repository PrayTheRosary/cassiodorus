"""The sizes of type a book is set in, and its headings' founts of capitals."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop import type_sizes
from cassiodorus.stages.font_loop.type_sizes import find_sizes, set_capitals, set_sizes, measure_small_height

RISE = 1.5  # a capital's height in x-heights
LETTER_WIDTHS = {"m": 1.5, "u": 1.1, "s": 0.8, "c": 0.85, "e": 0.9, "i": 0.5, "l": 0.5}  # against the usual letter's


def line(name: str, text: str, height: float, y: int, rng: np.random.Generator, wide: float = 0.7) -> Line:
    """A line whose letters are drawn at an x-height and measured in whole pixels, a little unevenly."""
    words, x = [], 100
    for part in text.split():
        glyphs = []
        for c in part:
            tall = height * (RISE if c.isupper() or c in "bdfhklt" else 1.0)
            h = max(round(tall + rng.normal(0, 0.3)), 1)
            w = max(round(tall * wide * LETTER_WIDTHS.get(c, 1.0)), 1)
            glyphs.append(Glyph(c, Box(x, y - h, w, h)))
            x += w + 3
        words.append(Word(part, Box(glyphs[0].box.x, y - 40, x - glyphs[0].box.x, 50), glyphs=glyphs))
        x += 12
    return Line(name, Box(100, y - 40, x - 100, 50), words)


def book(pages: list[list[list[Line]]]) -> Book:
    out = []
    for n, blocks in enumerate(pages):
        regions = [Region(f"p{n}-r{k}", RegionType.TEXT, Box(0, 0, 1000, 1000), lines)
                   for k, lines in enumerate(blocks)]
        out.append(Page(n, 1800, 2600, 300.0, PageImages("m.png"), regions=regions))
    return Book("b", "", "", pages=out)


class SizesTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def block(self, name: str, height: float, count: int,
              text: str = "nos omnes amamus Dominum benedicimus") -> list[Line]:
        return [line(f"{name}-{i}", text, height, 100 + 50 * i, self.rng) for i in range(count)]

    def test_text_and_small_print(self):
        one = book([[self.block(f"a{n}", 23.6, 30), self.block(f"b{n}", 14.0, 20)] for n in range(6)])
        sizes, of = set_sizes(one)
        self.assertEqual([round(s.height) for s in sizes], [24, 14])
        for page in one.pages:
            for region, size in zip(page.regions, (0, 1)):
                self.assertEqual({of[id(ln)] for ln in region.lines}, {size})
                self.assertEqual(len({ln.x_height for ln in region.lines}), 1)  # one height for the size on a page
                self.assertAlmostEqual(region.lines[0].x_height, (23.6, 14.0)[size], delta=0.25)

    def test_scans_of_different_scale_are_one_size(self):
        measured = [(float(h), 40) for h in np.random.default_rng(1).normal(27.5, 1.6, 900)]
        self.assertEqual(len(find_sizes(measured)), 1)
        self.assertEqual(find_sizes([]), [])

    def test_boxes_as_high_as_the_line_tell_nothing(self):
        odd = line("odd", "nos Dominum benedicimus", 23.6, 100, self.rng)
        for word in odd.words:
            for g in word.glyphs:
                g.box = Box(g.box.x, 60, g.box.w, 48)
        self.assertEqual(measure_small_height(odd), (0.0, 0))
        short = line("short", "tui.", 14.0, 200, self.rng)
        one = book([[self.block("a", 23.6, 200), [*self.block("b", 14.0, 120), odd, short]]])
        _, of = set_sizes(one)
        self.assertEqual((of[id(odd)], of[id(short)]), (1, 1))
        self.assertAlmostEqual(odd.x_height, 14.0, delta=0.3)

    def boxed(self, text: str, height: float, as_high: dict[int, float], y: int = 5000) -> Line:
        """A line some of whose letters have a box as high as another letter's."""
        out = line(text, text, height, y, self.rng)
        glyphs = [g for w in out.words for g in w.glyphs]
        for i, h in {**{i: 1.4 for i, g in enumerate(glyphs) if g.text == "i"}, **as_high}.items():
            glyphs[i].box = Box(glyphs[i].box.x, y - round(h * height), glyphs[i].box.w, round(h * height))
        return out

    def test_small_letters_with_the_box_of_a_higher_one_do_not_make_their_line_large(self):
        """The Missale's text is 23.4 pixels high and the type of its Canon 36.7: as high as an accented letter."""
        accented = self.boxed("sp\u00edcias.", 23.4, {1: 1.5, 2: 1.5, 3: 1.5, 5: 1.4, 6: 1.5, 7: 1.0})
        whole = self.boxed("cumque", 23.4, {i: 1.6 for i in range(6)})
        uneven = self.boxed("tuo, dona", 23.4, {0: 2.2, 1: 1.45, 4: 2.2, 6: 1.6})
        small = self.boxed("Oratio.", 19.1, {1: 1.6})
        one = book([[self.block("a", 23.4, 200), self.block("b", 36.7, 80), self.block("c", 19.1, 120)],
                    [[*self.block("d", 23.4, 9), accented, whole, uneven, small]]])
        sizes, of = set_sizes(one)
        self.assertEqual([round(s.height) for s in sizes], [23, 19, 37])
        self.assertEqual([of[id(ln)] for ln in (accented, whole, uneven, small)], [0, 0, 0, 1])

    def test_a_smudged_line_is_of_its_blocks_size_by_its_letters_widths(self):
        blocks = [self.block("a", 16.5, 90), self.block("b", 19.7, 90)]
        smudged, real = self.block("s", 16.5, 1)[0], self.block("r", 19.7, 1)[0]
        for word in smudged.words:
            for g in word.glyphs:
                g.box = Box(g.box.x, g.box.y - 3, g.box.w, g.box.h + 3)
        blocks[0] += [smudged, real]
        one = book([blocks])
        sizes, of = set_sizes(one)
        self.assertEqual(sorted(round(s.height) for s in sizes), [16, 20])
        self.assertEqual([round(sizes[of[id(ln)]].height) for ln in (smudged, real)], [16, 20])
        self.assertAlmostEqual(smudged.x_height, 16.5, delta=0.3)

    def test_a_few_lines_of_a_size_of_their_own_keep_it(self):
        """The words of consecration: "Hoc est enim Corpus meum." has 59 pixels where the book has 23 and 37."""
        large = [line(f"large-{i}", text, 59.0, 900 + 120 * i, self.rng)
                 for i, text in enumerate(("Calix sanguinis mei", "Hoc est", "missionem peccatorum"))]
        one = book([[self.block("a", 23.4, 200), self.block("b", 36.7, 80)], [self.block("c", 23.4, 9), large]])
        sizes, of = set_sizes(one)
        self.assertEqual([round(s.height) for s in sizes], [23, 37])
        self.assertTrue(all(abs(ln.x_height - 59) < 1.5 and id(ln) not in of for ln in large))
        self.assertEqual(len({ln.x_height for ln in large}), 1)

    def test_high_letters_that_are_no_wider_are_no_size(self):
        smudged = line("smudged", "nos omnes amamus Dominum", 23.4 * 1.3, 900, self.rng, wide=0.7 / 1.3)
        one = book([[self.block("a", 23.4, 200), [*self.block("b", 23.4, 9), smudged]]])
        sizes, of = set_sizes(one)
        self.assertEqual((of[id(smudged)], round(smudged.x_height)), (0, 23))

    def test_a_box_shared_out_among_its_letters_tells_nothing(self):
        shared = line("shared", "versum omnes", 23.4, 900, self.rng)
        for word in shared.words:
            for i, glyph in enumerate(word.glyphs):
                glyph.box = Box(word.box.x + 25 * i, 860, 25 + i % 2, 32)
        self.assertEqual(measure_small_height(shared), (0.0, 0))

    def test_figures_tell_the_size_of_a_table(self):
        """Few of its lines have small letters enough to be measured, and none of these are of the book's text."""
        text = "eorum 1852 adversus carmen 30 nos"
        table = [line(f"f{n}", "18 30", 23.6, 100 + 40 * n, self.rng) for n in range(40)]
        odd = line("odd", "x", 33, 1900, self.rng)  # one letter, smudged: about as high as the text's
        pages = [[self.block(f"t{n}", 36, 30, text)] for n in range(5)] + [[self.block("s", 23.6, 90, text)]]
        pages.append([self.block("u", 36, 5, text), [*table, odd]])
        sizes, size_by_line = set_sizes(book(pages))
        self.assertEqual([round(size.height) for size in sizes], [36, 24])
        self.assertEqual({size_by_line[id(entry)] for entry in [*table, odd]}, {1})

    def test_page_numbers_are_of_one_size(self):
        """Theirs lies between two of the book's sizes: each alone would go to one or the other."""
        text, pages, numbers = "Nos 1852 Amamus Dominum 30", [], []
        for n in range(30):
            number = line(f"n{n}", str(100 + n), 23.4, 90, self.rng)
            for glyph in number.words[0].glyphs:
                glyph.box = Box(glyph.box.x, 60, glyph.box.w, 29 + n % 5)
            numbers.append(number)
            pages.append([[number], self.block(f"a{n}", 23.4, 20, text), self.block(f"b{n}", 19.1, 14, text)])
            for block, figure_height in zip(pages[-1][1:], (34, 28)):
                for glyph in (g for ln in block for w in ln.words for g in w.glyphs if g.text.isdecimal()):
                    glyph.box = Box(glyph.box.x, glyph.box.y, glyph.box.w, figure_height)
        sizes, of = set_sizes(book(pages))
        self.assertEqual([round(s.height) for s in sizes], [23, 19])
        self.assertEqual(len({of[id(number)] for number in numbers}), 1)

    def test_rows_of_figures_and_two_capitals(self):
        """They have no small letters: their own height, against the figures and capitals of the text, tells."""
        rows = [line(f"n{i}", "16. 17. 18.", 14.0, 100 + 50 * i, self.rng) for i in range(3)]
        rows += [line("AD", "AD", 23.6, 400, self.rng)]
        for row in rows[:3]:
            for word in row.words:
                for g in word.glyphs:
                    if g.text.isdecimal():
                        g.box = Box(g.box.x, g.box.y - 6, g.box.w, 20)
        text = "Nos 1852 Amamus Dominum 30"
        blocks = [self.block("a", 23.6, 200, text), [*self.block("b", 14.0, 200, text), *rows]]
        for block, high in zip(blocks, (34, 20)):
            for ln in block:
                for word in ln.words:
                    for g in word.glyphs:
                        if g.text.isdecimal():
                            g.box = Box(g.box.x, g.box.bottom - high, g.box.w, high)
        one = book([blocks])
        sizes, of = set_sizes(one)
        self.assertEqual([round(sizes[of[id(ln)]].height) for ln in rows], [14, 14, 14, 24])

    def test_headings_in_capitals(self):
        text = "Nos Omnes Amamus Dominum Benedicimus Et Servimus"
        pages = [[self.block(f"a{n}", 23.6, 30, text),
                  [line(f"own{n}", "DOMINE NOSTER", 23.6, 100, self.rng)],
                  [line(f"narrow{n}", "EADEM DIE", 30.0, 200, self.rng, wide=0.4)],
                  [line(f"wide{n}", "SANCTE DOMINE", 30.0, 300, self.rng)]] for n in range(12)]
        one = book(pages)
        sizes, of = set_sizes(one)
        founts = set_capitals(one, sizes, of)
        kinds = [{founts.get(id(ln)) for page in one.pages for ln in page.regions[k].lines} for k in (1, 2, 3)]
        self.assertEqual(kinds[0], {None})  # the text's own capitals
        self.assertEqual((len(kinds[1]), len(kinds[2]), kinds[1] & kinds[2]), (1, 1, set()))
        self.assertAlmostEqual(one.pages[0].regions[2].lines[0].x_height, 30.0, delta=0.6)

    def test_a_heading_may_end_in_a_small_word(self):
        """Its capitals tell its height; three small letters, of whatever size, do not."""
        text = "Nos Omnes Amamus Dominum Benedicimus Et Servimus"
        pages = [[self.block(f"a{n}", 23.6, 30, text), self.block(f"b{n}", 14.0, 30, text)] for n in range(12)]
        pages[0] += [[line("title", "PRÆLATUS DOMESTICUS ET SOLIO ASSISTENS etc", 33.0, 100, self.rng)],
                     [line("mixed", "DOMINICA PRIMA Adventus", 23.6, 200, self.rng)]]
        one = book(pages)
        title, mixed = (one.pages[0].regions[k].lines[0] for k in (2, 3))
        for glyph in title.words[-1].glyphs:
            glyph.box = Box(glyph.box.x, glyph.box.y, glyph.box.w, 14)
        sizes, size_by_line = set_sizes(one)
        set_capitals(one, sizes, size_by_line)
        self.assertAlmostEqual(title.x_height, 33.0, delta=0.7)
        self.assertAlmostEqual(mixed.x_height, 23.6, delta=0.3)
        with patch.object(type_sizes, "_find_founts", wraps=type_sizes._find_founts) as find_founts:
            set_capitals(one, sizes, size_by_line)
        self.assertEqual([heading[0].id for heading in find_founts.call_args_list[0].args[0]], ["title"])

    def test_a_title_in_large_type_is_a_fount_of_few_letters(self):
        text = "Nos Omnes Amamus Dominum Benedicimus Et Servimus"
        pages = [[self.block(f"a{n}", 23.6, 30, text),
                  [line(f"narrow{n}", "EADEM DIE", 30.0, 200, self.rng, wide=0.4)]] for n in range(12)]
        pages[0] += [[line("title", "MISSALE ROMANUM", 70.0, 100, self.rng)],  # its capitals are 100 pixels high
                     [line("larger", "ORDO MISSÆ", 73.5, 200, self.rng)],
                     [line("own", "DOMINE NOSTER", 23.6, 300, self.rng)],
                     [line("small", "SANCTE DOMINE", 33.0, 300, self.rng)],  # not large
                     [line("short", "AMEN", 52.0, 400, self.rng)]]  # large, but only four
        one = book(pages)
        founts = set_capitals(one, *set_sizes(one))
        by_line = {ln.id: founts.get(id(ln)) for region in one.pages[0].regions for ln in region.lines}
        self.assertEqual((by_line["own"], by_line["small"], by_line["short"]), (None, None, None))
        self.assertEqual((by_line["narrow0"], by_line["title"], by_line["larger"]), (0, 1, 1))
        title, larger = (one.pages[0].regions[k].lines[0].x_height for k in (2, 3))
        self.assertAlmostEqual(larger / title, 73.5 / 70.0, delta=0.012)  # one fount, each line at its own height


if __name__ == "__main__":
    unittest.main()
