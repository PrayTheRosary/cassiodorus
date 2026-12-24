import unittest

from cassiodorus.shared.model import (
    Baseline,
    Book,
    Box,
    Cell,
    Glyph,
    Line,
    Page,
    PageImages,
    Region,
    RegionType,
    Table,
    Word,
)
from cassiodorus.stages.complete_read.letter_columns import read_letter_columns

ROW_HEIGHT = 50
FOOT_ROW = 40  # of a row, where its baseline is


class LetterColumnTest(unittest.TestCase):
    def read(self, *columns: list[tuple[str, int]]) -> list[list[str]]:
        """The entries of a table's columns, given as (text, pixels that its print hangs below the line), once read."""
        lines, cells = [], []
        for column_idx, entries in enumerate(columns):
            for row_idx, (text, hang) in enumerate(entries):
                x, y = 100 * column_idx, ROW_HEIGHT * row_idx
                glyphs = [Glyph(c, Box(x + 20 * i, y + 5 + hang, 20, 35)) for i, c in enumerate(text)]
                word = Word(text, Box(x, y + 5 + hang, 20 * len(text), 35), 0.99, glyphs=glyphs, first="7")
                lines.append(Line(f"l{column_idx}-{row_idx}", word.box, [word],
                                  baseline=Baseline(((0, y + FOOT_ROW), (500, y + FOOT_ROW)))))
                cells.append(Cell(row_idx, column_idx, [lines[-1].id]))
        table = Table([100.0 * i for i in range(len(columns) + 1)], [50.0 * i for i in range(20)], cells=cells)
        region = Region("t", RegionType.TABLE, Box(0, 0, 500, 1000), lines=lines, table=table)
        page = Page(0, 500, 1000, 300, PageImages("m.png"), regions=[region])
        done = read_letter_columns(Book("t", "t.pdf", "", pages=[page])).pages[0].regions[0]
        words = {ln.id: ln.words[0] for ln in done.lines}
        for word in words.values():
            self.assertEqual("".join(g.text for g in word.glyphs), word.text)
        return [[words[f"l{c}-{r}"].text for r in range(len(entries))] for c, entries in enumerate(columns)]

    def test_a_hanging_8_among_letters_is_a_g(self):
        week = [("A", 0), ("b", 0), ("c", 0), ("d", 0), ("e", 0), ("f", 0), ("8", 9), ("A", 0), ("8.", 9)]
        self.assertEqual(self.read(week), [["A", "b", "c", "d", "e", "f", "g", "A", "g."]])

    def test_an_8_on_the_line_stays(self):
        week = [("A", 0), ("b", 0), ("c", 0), ("d", 0), ("e", 0), ("8", 2)]
        self.assertEqual(self.read(week), [["A", "b", "c", "d", "e", "8"]])

    def read_letters(self, letters: str) -> str:
        return "".join(self.read([(letter, 0) for letter in letters])[0])

    def test_the_neighbours_in_the_week_say_which_letter_it_is(self):
        self.assertEqual(self.read_letters("AbedefBAbcdcfpAbcdefg"), "AbcdefgAbcdefgAbcdefg")
        self.assertEqual(self.read_letters("BAbcdefgAbcdc"), "gAbcdefgAbcde")  # at an end one neighbour is enough
        self.assertEqual(self.read_letters("Abcdefg-BAbcdefg"), "Abcdefg-gAbcdefg")  # and beside what is no letter
        self.assertEqual(self.read_letters("AbedcfgAbcd"), "AbcdefgAbcd")  # the d between two misread ones

    def test_what_no_reader_takes_for_the_letter_stays(self):
        for letters in ("AbcdxfgAbcd", "AbcdffgAbcd", "AbbdefgAbcd"):
            self.assertEqual(self.read_letters(letters), letters)

    def test_letters_whose_neighbours_disagree_stay(self):
        self.assertEqual(self.read_letters("AbcdefgAbeAbcdefg"), "AbcdefgAbeAbcdefg")

    def test_letters_in_another_order_stay(self):
        for letters in ("gfcdcbAgfedcbA", "decfAgbcdcfbA"):
            self.assertEqual(self.read_letters(letters), letters)

    def test_a_hanging_8_among_figures_stays(self):
        days = [("5", 0), ("6", 0), ("7", 9), ("8", 9), ("9", 9), ("10", 0), ("11", 0), ("12", 0)]
        week = [("A", 0), ("b", 0), ("c", 0), ("d", 0), ("e", 0), ("f", 0), ("b", 0), ("A", 0)]
        self.assertEqual(self.read(week, days), [[t for t, _ in week], [t for t, _ in days]])

    def test_few_letters_make_no_column_of_letters(self):
        few = [("A", 0), ("b", 0), ("c", 0), ("d", 0), ("8", 9)]
        self.assertEqual(self.read(few)[0][-1], "8")
        mixed = [*few, ("e", 0), *[(str(n), 0) for n in range(11, 17)]]
        self.assertEqual(self.read(mixed)[0][4], "8")


if __name__ == "__main__":
    unittest.main()
