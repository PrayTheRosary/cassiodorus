"""Footnotes under a column, moved behind the other columns (shared/engines/footnotes.py)."""

import unittest

from cassiodorus.shared.engines.ruled_columns import PagePart
from cassiodorus.shared.engines.footnotes import move_footnotes_last
from cassiodorus.shared.model import Box, Line, RegionType, Word, find_enclosing_box


def _line(text: str, x: int, y: int) -> Line:
    words, at = [], x
    for word in text.split():
        words.append(Word(word, Box(at, y, 12 * len(word), 30), 0.9))
        at += 12 * len(word) + 12
    return Line(f"{x}-{y}", Box(x, y, at - x, 30), words, None)


def _block(*lines: Line):
    return find_enclosing_box([line.box for line in lines]), RegionType.TEXT, list(lines)


def _texts(blocks) -> list[list[str]]:
    return [[line.text for line in lines] for _, _, lines in blocks]


RULE = (object(),)  # what a rule looks like does not matter here


class FootnotesTest(unittest.TestCase):
    def setUp(self):
        self.title = PagePart(Box(0, 0, 1000, 100)), [_block(_line("Titel", 400, 30))]
        self.right = PagePart(Box(500, 100, 500, 900), after=RULE), [_block(_line("geht hier weiter", 510, 110))]

    def _left(self, note: str, feet: tuple[int, ...] = (800,)):
        """A column whose text and what stands under the line are one block to Tesseract."""
        return PagePart(Box(0, 100, 490, 900), before=RULE, footnote_rows=feet), [
            _block(_line("Der Text", 10, 110), _line("im Haupttheil", 10, 700), _line(note, 10, 820),
                   _line("und ihr Ende", 10, 860))]

    def test_a_footnote_comes_after_the_next_column(self):
        for note in ("1 Siehe oben", "*) Siehe oben", "(2) Siehe oben", "a) Siehe oben"):
            got = move_footnotes_last([self.title, self._left(note), self.right])
            self.assertEqual(_texts(got), [["Titel"], ["Der Text", "im Haupttheil"], ["geht hier weiter"],
                                           [note, "und ihr Ende"]])

    def test_a_raised_mark_counts_whatever_was_read(self):
        left = self._left("í Siehe oben")
        mark = left[1][0][2][2].words[0]
        self.assertEqual(len(move_footnotes_last([left, self.right])), 2)
        mark.box = Box(mark.box.x, mark.box.y, 8, 16)
        self.assertEqual(len(move_footnotes_last([left, self.right])), 3)

    def test_a_note_from_the_page_before_goes_too_when_another_follows(self):
        left = self._left("von der vorigen Seite")
        left[1][0][2].append(_line("1 Siehe oben", 10, 900))
        self.assertEqual(len(move_footnotes_last([left, self.right])), 2)  # an article may have such a line
        mark = left[1][0][2][4].words[0]
        mark.box = Box(mark.box.x, mark.box.y, 8, 16)
        self.assertEqual(_texts(move_footnotes_last([left, self.right])),
                         [["Der Text", "im Haupttheil"], ["geht hier weiter"],
                          ["von der vorigen Seite", "und ihr Ende", "1 Siehe oben"]])

    def test_an_article_or_a_table_under_a_line_stays(self):
        for text in ("Verloren wurde gestern", "1 86.5 75.2 .86", "a Dog was found"):
            got = move_footnotes_last([self._left(text), self.right])
            self.assertEqual([len(lines) for lines in _texts(got)], [4, 1])

    def test_footnotes_stay_above_what_follows_the_columns(self):
        below = PagePart(Box(0, 1000, 1000, 200)), [_block(_line("Schluss", 10, 1050))]
        got = move_footnotes_last([self._left("1 Siehe oben"), self.right, below])
        first = [lines[0] for lines in _texts(got)]
        self.assertEqual(first, ["Der Text", "geht hier weiter", "1 Siehe oben", "Schluss"])


if __name__ == "__main__":
    unittest.main()
