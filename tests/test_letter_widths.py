"""Words whose letters were cut apart in the wrong places are found by the usual widths of the book's letters."""

import unittest

import numpy as np

from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop import glyph_clusters
from cassiodorus.stages.font_loop.letter_widths import measure_cut_offset, measure_usual_widths, place_usual_cuts

LETTER_WIDTHS_PX = {"M": 30, "a": 18, "j": 10, "i": 10, "u": 20, "s": 16, "m": 30, "n": 20, "e": 17}
WORDS = ("Musa", "anima", "manus", "minus", "jam", "jus", "janua", "Maius", "sumus", "suis", "Mansi", "nimia",
         "majus", "unius", "Minas", "jussum", "juniam", "Minuam", "mea")


def _cut(word: str, scale: float = 1.0) -> list[float]:
    return np.concatenate(([0], np.cumsum([LETTER_WIDTHS_PX[c] * scale for c in word]))).tolist()


class UsualWidthsTest(unittest.TestCase):
    def test_words_of_all_sizes_give_the_letters_widths(self):
        usual_widths = measure_usual_widths((tuple(word), _cut(word, scale)) for word in WORDS for scale in (0.5, 1, 3))
        cuts = place_usual_cuts("Maji", 100, 100 + 68, usual_widths)
        np.testing.assert_allclose(cuts, [100, 130, 148, 158, 168], atol=0.5)

    def test_a_word_that_is_always_cut_wrongly_does_not_set_the_rule(self):
        words = [(tuple(word), _cut(word)) for word in WORDS]
        words += [(tuple("Maji"), [0, 15, 30, 48, 68])] * 200
        usual_widths = measure_usual_widths(words)
        usual_cuts = place_usual_cuts("Maji", 0, 68, usual_widths)
        np.testing.assert_allclose(usual_cuts, [0, 30, 48, 58, 68], atol=1.5)
        self.assertGreater(measure_cut_offset([0, 15, 30, 48, 68], usual_cuts), 0.8)
        self.assertLess(measure_cut_offset([0, 31, 47, 58, 68], usual_cuts), 0.15)

    def test_nothing_is_said_of_a_letter_seen_in_few_words(self):
        usual_widths = measure_usual_widths([(tuple(word), _cut(word)) for word in WORDS])
        self.assertIsNone(place_usual_cuts("eMa", 0, 60, usual_widths))

    def test_a_rare_accented_letter_is_as_wide_as_without_its_accent(self):
        usual_widths = measure_usual_widths([(tuple(word), _cut(word)) for word in WORDS])
        cuts = place_usual_cuts("M\u00e4s", 0, 64, usual_widths)
        np.testing.assert_allclose(cuts, [0, 30, 48, 64], atol=1.5)
        np.testing.assert_allclose(place_usual_cuts(("M", "a\u0308", "s"), 0, 64, usual_widths), cuts)
        self.assertIsNone(place_usual_cuts(("M", "a", "ss"), 0, 80, usual_widths))
        self.assertIsNone(place_usual_cuts(("M", "\u0308"), 0, 64, usual_widths))
        self.assertAlmostEqual(place_usual_cuts(("\u00e4", "M"), 0, 48, {**usual_widths, "\u00e4": 30.0,
                                                                         "M": 30.0})[1], 24.0)  # its own comes first


class RecutTest(unittest.TestCase):
    def test_a_word_cut_a_letter_off_is_cut_again_where_the_paper_shows(self):
        cuts = self._recut([0, 15, 30, 48, 68], pale_column=15)
        self.assertEqual(cuts, [0, 29, 47, 57, 68])

    def test_a_words_own_cuts_stay_where_the_usual_ones_run_through_ink(self):
        own_cuts = [0, 14, 28, 46, 68]
        self.assertEqual(self._recut(own_cuts, gaps=(14, 28, 46)), own_cuts)

    def test_letters_that_stand_apart_are_cut_between_them_however_near_the_usual_place_a_cut_is(self):
        self.assertEqual(self._recut([0, 29, 47, 62, 68]), [0, 29, 47, 57, 68])
        self.assertEqual(self.is_parted, [True] * 4)

    def test_as_many_pieces_as_letters_by_chance_do_not_count(self):
        broken_m_and_joined_a = (15, 47, 57)  # four pieces, but none is an "M"
        cuts = self._recut([0, 33, 48, 58, 68], gaps=broken_m_and_joined_a)
        self.assertEqual(cuts, [0, 28, 47, 57, 68])  # its own, at the first of the columns with the least ink
        self.assertEqual(self.is_parted, [False] * 4)

    def _recut(self, cuts: list[int], pale_column: int | None = None,
               gaps: tuple[int, ...] = (29, 47, 57)) -> list[int]:
        """The cuts of a "Maji" on a page of other words, once its letters' cuts have been set."""
        lines, ink = [], np.zeros((40 * (len(WORDS) + 1), 200), np.uint8)
        for line_idx, (word, word_cuts) in enumerate([(w, [round(x) for x in _cut(w)]) for w in WORDS]
                                                     + [("Maji", cuts)]):
            top = 40 * line_idx
            for left, right in zip(word_cuts, word_cuts[1:]):
                ink[top + 5:top + 35, left:right - 1] = 1
            if word == "Maji":
                ink[top + 5:top + 35, :68] = 1
                ink[top + 5:top + 35, [*gaps, *([pale_column] if pale_column else [])]] = 0
            glyphs = [Glyph(c, Box(a, top + 5, b - a, 30)) for c, a, b in zip(word, word_cuts, word_cuts[1:])]
            box = Box(0, top, word_cuts[-1], 40)
            lines.append(Line(f"l{line_idx}", box, [Word(word, box, glyphs=glyphs)]))
        page = Page(0, 200, len(ink), 300.0, PageImages("master.png"))
        page.regions = [Region("r0", RegionType.TEXT, Box(0, 0, 200, len(ink)), lines=lines)]
        book_glyphs = glyph_clusters._collect_glyphs(Book("book", "source.pdf", "", pages=[page]))
        glyph_clusters._set_initial_cuts(book_glyphs, {0: glyph_clusters._PageInk(np.packbits(ink, axis=1), 200)})
        members = book_glyphs.words[0, f"l{len(WORDS)}", 0]
        self.is_parted = book_glyphs.is_parted[members].tolist()
        glyphs = [book_glyphs.glyphs[i] for i in members]
        return [glyphs[0].x0, *(g.x1 for g in glyphs)]


if __name__ == "__main__":
    unittest.main()
