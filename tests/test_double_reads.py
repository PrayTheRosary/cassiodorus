"""Words read twice at one place are in the book once (stages/complete_read/double_reads.py)."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word, find_enclosing_box
from cassiodorus.stages.complete_read.double_reads import drop_double_reads
from cassiodorus.stages.special_blocks.find_initials import Cap
from cassiodorus.stages.complete_read.complete_read_stage import _move_to_heirs


def _line(line_id: str, y: int, *words: tuple[str, int]) -> Line:
    placed_words = [Word(text, Box(x, y, 20 * len(text), 30)) for text, x in words]
    return Line(line_id, find_enclosing_box([w.box for w in placed_words]), placed_words)


class DoubleReadsTest(unittest.TestCase):
    def _drop(self, *blocks: list[Line], **more) -> tuple[list[list[str]], dict, list]:
        regions = [Region(f"r{n}", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines=lines, **more)
                   for n, lines in enumerate(blocks)]
        book, line_heirs, flags = drop_double_reads(
            Book("b", "b", "b", pages=[Page(4, 1000, 1000, 300.0, PageImages("", "", ""), regions=regions)]), Path())
        return [[ln.text for ln in r.lines] for r in book.pages[0].regions], line_heirs, flags

    def test_a_line_read_twice_is_kept_once_and_where_it_is_longer(self):
        texts, line_heirs, flags = self._drop([_line("a", 100, ("adhuc", 200)), _line("b", 150, ("tecum", 200))],
                                              [_line("c", 102, ("et", 140), ("adhuc", 201))])
        self.assertEqual(texts, [["tecum"], ["et adhuc"]])
        self.assertEqual(line_heirs, {(4, "a"): "c"})
        self.assertEqual([f.page for f in flags], [4])

    def test_a_block_without_words_of_its_own_goes(self):
        texts, _, _ = self._drop([_line("a", 100, ("CANON", 200))], [_line("b", 100, ("CANON", 200))])
        self.assertEqual(texts, [["CANON"]])

    def test_only_the_words_that_are_double_go(self):
        texts, line_heirs, _ = self._drop([_line("a", 100, ("vezeti", 200), ("nostrae", 400))],
                                          [_line("b", 100, ("vegeti", 200), ("quaesumus", 700), ("Domine", 900))])
        self.assertEqual((texts, line_heirs), ([["nostrae"], ["vegeti quaesumus Domine"]], {}))

    def test_a_piece_of_a_word_goes(self):
        self.assertEqual(self._drop([_line("a", 100, ("us", 300))], [_line("b", 100, ("Piritus", 200))])[0],
                         [["Piritus"]])
        self.assertEqual(self._drop([_line("a", 100, ("138", 300))], [_line("b", 100, ("a", 200), ("1", 320))])[0],
                         [["138"], ["a"]])

    def test_a_piece_of_a_word_in_its_own_line_goes(self):
        for words, expected in (((("Dómine,", 100), ("e,", 200)), "Dómine,"), ((("R", 100), ("R.", 101)), "R."),
                                ((("2.", 100), ("2.", 100)), "2."),
                                ((("possit", 100), ("a", 130)), "possit a"),  # another word: its box is wrong
                                ((("Steud", 100), ("te", 150)), "Steud te"),  # the end of the name
                                ((("Agnus", 100), ("us", 200)), "Agnus us")):  # beside it
            self.assertEqual(self._drop([_line("a", 100, *words)])[0], [[expected]])

    def test_a_line_read_out_of_the_tops_of_letters_goes(self):
        """Of 30 pixels, the line that was cut too low has the upper 6 or 14."""
        def build_line(line_id: str, y: int, height: int, text: str) -> Line:
            return Line(line_id, Box(100, y, 400, height), [Word(text, Box(100, y, 400, height))])

        ink = np.zeros((400, 600), np.uint8)
        ink[300:330, 100:500:20] = ink[330:344, 100:200:8] = 1  # the letters of the last line, and a number under it
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(f"{folder}/bilevel.png", np.where(ink > 0, 0, 255).astype(np.uint8))
            for y, height, bilevel, is_kept in ((299, 6, "", False), (300, 14, "bilevel.png", False),
                                                (300, 14, "", True),  # nothing says whose ink it is
                                                (329, 16, "bilevel.png", True),  # the number, in both boxes
                                                (339, 6, "", True)):  # hardly in the line
                lines = [*(build_line(f"l{n}", 60 * n, 30, "quia") for n in range(5)),
                         build_line("last", 300, 40, "nostrum"), build_line("low", y, height, "aefa")]
                region = Region("r", RegionType.TEXT, Box(0, 0, 600, 400), lines=lines)
                book, heirs, _ = drop_double_reads(Book("b", "b", "b", pages=[
                    Page(4, 600, 400, 300.0, PageImages("", "", bilevel=bilevel), regions=[region])]), Path(folder))
                self.assertEqual("low" in [line.id for line in book.pages[0].regions[0].lines], is_kept, (y, height))
                self.assertEqual(heirs, {} if is_kept else {(4, "low"): "last"})

    def test_words_that_differ_or_stand_elsewhere_stay(self):
        for other in (_line("b", 100, ("quia", 200)), _line("b", 125, ("adhuc", 200)), _line("b", 100, ("adhuc", 270))):
            texts, _, flags = self._drop([_line("a", 100, ("adhuc", 200))], [other])
            self.assertEqual((len(texts), flags), (2, []), other.words)

    def test_images_are_left_alone(self):
        lines = [_line("a", 100, ("adhuc", 200))], [_line("b", 100, ("adhuc", 200))]
        self.assertEqual(self._drop(*lines, fallback_image="x.png")[0], [["adhuc"], ["adhuc"]])

    def test_a_drop_cap_goes_with_the_words_beside_it(self):
        cap = Cap(4, Box(0, 0, 9, 9), "a", (), 2.0, None, "above")
        moved_cap = _move_to_heirs(cap, {(4, "a"): "c", (5, "above"): "d"})
        self.assertEqual((moved_cap.line_id, moved_cap.line_id_above), ("c", "above"))


if __name__ == "__main__":
    unittest.main()
