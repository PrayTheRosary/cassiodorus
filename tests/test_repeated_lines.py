"""Lines of standing type, repeated on many pages, are set in one font; other lines keep theirs."""

import unittest

from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.structure.repeated_lines import settle_repeated_fonts


class RepeatedLinesTest(unittest.TestCase):
    def test_the_pages_vote_on_the_font_of_a_signature(self):
        fonts = self._settle([("Pars Hiemalis. 1", 2850, "small"), ("Pars Hiemalis. 2", 2850, "small"),
                              ("Pars Hiemalis. 3", 2861, "bold"), ("Pars Hiemalis, 4*", 2850, "small"),
                              ("Pars Hiemalis. 27*", 2839, "large"), ("Pars Hiemalis. 6", 2850, "small")])
        self.assertEqual(fonts, ["small"] * 6)

    def test_a_few_copies_do_not_vote(self):
        fonts = ["small", "small", "small", "bold"]
        self.assertEqual(self._settle([("Pars Hiemalis.", 2850, font) for font in fonts]), fonts)

    def test_copies_that_do_not_agree_keep_their_fonts(self):
        fonts = ["small", "bold"] * 4
        self.assertEqual(self._settle([("Pars Hiemalis.", 2850, font) for font in fonts]), fonts)

    def test_the_same_words_elsewhere_on_the_page_are_another_line(self):
        lines = [("Pars Hiemalis. 1", 2850, "small")] * 6 + [("Pars Hiemalis.", 900, "title")]
        self.assertEqual(self._settle(lines)[-1], "title")

    def test_lines_without_longer_words_keep_their_fonts(self):
        fonts = ["small"] * 6 + ["bold"]
        self.assertEqual(self._settle([("B 2", 2850, font) for font in fonts]), fonts)

    def test_a_line_with_shapes_of_its_own_font_keeps_it(self):
        pages = [make_page(index, "Pars Hiemalis.", 2850, "small") for index in range(6)]
        page = make_page(6, "Pars Hiemalis.", 2850, "bold")
        page.regions[0].lines[0].words[0].glyphs.append(Glyph("P", Box(0, 0, 9, 9), variant=1))
        book = settle_repeated_fonts(Book("book", "source.pdf", "", pages=[*pages, page]))
        self.assertEqual(book.pages[-1].regions[0].lines[0].words[0].style_id, "bold")

    def _settle(self, lines: list[tuple[str, int, str]]) -> list[str]:
        book = settle_repeated_fonts(Book("book", "source.pdf", "", pages=[make_page(index, *line) for index, line in enumerate(lines)]))
        fonts = []
        for page in book.pages:
            word_fonts = {word.style_id for line in page.lines() for word in line.words}
            self.assertEqual(len(word_fonts), 1)
            fonts.append(word_fonts.pop())
        return fonts


def make_page(index: int, text: str, y: int, font: str) -> Page:
    words = [Word(word, Box(300 + 200 * word_idx, y, 150, 30), style_id=font)
             for word_idx, word in enumerate(text.split())]
    line = Line(f"p{index}-l0", Box(300, y, 600, 30), words)
    return Page(index, 2040, 2990, 300, PageImages(""),
                regions=[Region(f"p{index}-r0", RegionType.TEXT, line.box, lines=[line])])


if __name__ == "__main__":
    unittest.main()
