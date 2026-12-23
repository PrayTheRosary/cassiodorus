"""Columns that go on past a figure: read as wholes when their text says so."""

from __future__ import annotations

import unittest

from cassiodorus.shared.model import Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.structure.interrupted_columns import join_columns

WIDTH = 600
LEFT, RIGHT = 100, 800
FILLER = "Zeile mit vielen Worten darin und noch mehr"


def _block(name: str, x: int, y: int, first: str, last: str, w: int = WIDTH,
           type_: RegionType = RegionType.TEXT) -> Region:
    lines = [Line(f"{name}-{n}", Box(x, y + 40 * n, w, 30), [Word(t, Box(x, y + 40 * n, w, 30))])
             for n, t in enumerate((first, FILLER, FILLER, last))]
    return Region(name, type_, Box(x, y, w, 150), lines)


def _cut_by_a_figure() -> list[Region]:
    """Two columns, what stands above the figure and what below it, whose text goes on below."""
    return [_block("a", LEFT, 100, "Der Schuh ist", "eine der beiden Teile ein-"),
            _block("b", RIGHT, 100, "Abb. 24", "die Um-"), _block("c", LEFT, 900, "treten muss.", "verschoben."),
            _block("d", RIGHT, 900, "stellung geschieht", "Mann")]


def _order(*regions: Region, known: tuple[str, ...] = ()) -> str:
    """The names of the regions, given in the order layout read them, as they are read now."""
    page = Page(0, 1500, 2000, 300.0, PageImages("m.png"),
                regions=[Region(**{**vars(r), "reading_order": i}) for i, r in enumerate(regions)])
    joined, moved = join_columns(page, lambda word: word in known)
    ordered = sorted(joined.regions, key=lambda r: r.reading_order)
    assert (moved > 0) == ([r.id for r in ordered] != [r.id for r in regions])
    return " ".join(r.id for r in ordered)


class JoinTest(unittest.TestCase):
    def test_words_broken_at_the_figure(self):
        """Two columns cut by a figure, as layout reads them: above it, then below it."""
        a, b, c, d = _cut_by_a_figure()
        self.assertEqual(_order(a, b, c, d), "a c b d")

    def test_sections_that_end_with_their_sentences_stay(self):
        a, b = _block("a", LEFT, 100, "Der Schuh", "der beiden Tei-"), _block("b", RIGHT, 100, "le ist", "zu Ende.")
        c, d = _block("c", LEFT, 900, "Ein neuer", "geht wei-"), _block("d", RIGHT, 900, "ter bis", "zum Schluss.")
        self.assertEqual(_order(a, b, c, d), "a b c d")

    def test_text_that_says_nothing_stays(self):
        blocks = [_block(n, x, y, "Neue Worte", "am Ende.")
                  for n, x, y in (("a", LEFT, 100), ("b", RIGHT, 100), ("c", LEFT, 900), ("d", RIGHT, 900))]
        self.assertEqual(_order(*blocks), "a b c d")

    def test_the_halves_of_a_word_decide(self):
        """In a language that writes nouns small, every joint may go on: only one of them makes a word."""
        a, b = _block("a", LEFT, 100, "je wiernie", "coraz to"), _block("b", RIGHT, 100, "fan Batory", "nawet szlachta")
        c = _block("c", LEFT, 900, "re w okolicach", "duchownych. Ste-")
        d = _block("d", RIGHT, 900, "i starostowie", "za")
        self.assertEqual(_order(a, b, c, d), "a b c d")
        self.assertEqual(_order(a, b, c, d, known=("Stefan",)), "a c b d")

    def test_the_words_in_a_drawing_are_no_column(self):
        a, b, c, d = _cut_by_a_figure()
        labels = [Region(f"k{n}", RegionType.TEXT, Box(x, 500, 60, 80),
                         [Line(f"k{n}-{i}", Box(x, 500 + 40 * i, 60, 30), [Word("w", Box(x, 500 + 40 * i, 60, 30))])
                          for i in range(3)]) for n, x in enumerate((RIGHT + 20, RIGHT + 400))]
        self.assertEqual(_order(a, b, *labels, c, d), "a c b k0 k1 d")

    def test_a_block_across_the_page_parts_them(self):
        a, b, c, d = _cut_by_a_figure()
        across = _block("x", LEFT, 500, "Ein Vorspann", "im Satz.", w=RIGHT + WIDTH - LEFT)
        self.assertEqual(_order(a, b, across, c, d), "a b x c d")

    def test_one_column_and_furniture_are_left_alone(self):
        a, c = _block("a", LEFT, 100, "Der Schuh", "Teile ein-"), _block("c", LEFT, 900, "treten muss.", "Ende.")
        self.assertEqual(_order(a, c), "a c")
        b, d = _block("b", RIGHT, 100, "Abb. 24", "die Um-"), _block("d", RIGHT, 900, "stellung geschieht", "Mann")
        head = _block("h", LEFT, 20, "Kopf", "Kopf", type_=RegionType.RUNNING_HEADER)
        self.assertEqual(_order(head, a, b, c, d), "h a c b d")


if __name__ == "__main__":
    unittest.main()
