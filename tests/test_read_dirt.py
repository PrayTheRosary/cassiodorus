"""Specks of dirt read as letters leave the text (stages/first_read/read_dirt.py)."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.first_read.read_dirt import drop_read_dirt


def _build_line(line_id: str, y: int, *words: tuple[str, int, int]) -> Line:
    """Words given as (text, width, height), 60 pixels from each other's left side."""
    built = [Word(text, Box(100 + 60 * n, y, w, h), 0.97) for n, (text, w, h) in enumerate(words)]
    return Line(line_id, Box(100, y, 60 * len(words), max(w.box.h for w in built)), built)


def _drop(*loose_lines: Line, text_line_count: int = 6, bilevel: np.ndarray | None = None,
          **region_fields) -> list[str]:
    text = Region("text", RegionType.TEXT, Box(0, 0, 900, 500),
                  [_build_line(f"t{n}", 60 * n, ("Dómine", 50, 50)) for n in range(text_line_count)])
    loose = [Region(f"loose{n}", RegionType.TEXT, line.box, [line], **region_fields)
             for n, line in enumerate(loose_lines)]
    with tempfile.TemporaryDirectory() as folder:
        if bilevel is not None:
            cv2.imwrite(f"{folder}/bilevel.png", bilevel)
        page = Page(0, 1000, 1500, 300, PageImages("", "", "" if bilevel is None else "bilevel.png"),
                    regions=[text, *loose])
        regions = drop_read_dirt(Book("b", "b", "b", pages=[page]), Workspace(Path(folder))).pages[0].regions
    assert all(region.lines for region in regions)
    return [line.text for region in regions for line in region.lines][text_line_count:]


class ReadDirtTest(unittest.TestCase):
    def test_a_speck_is_no_letter(self):
        self.assertEqual(_drop(_build_line("a", 1400, ("A", 5, 5)), _build_line("b", 1420, ("ki", 13, 10))), [])
        self.assertEqual(_drop(_build_line("a", 1400, (":", 4, 3))), [])

    def test_small_print_stays(self):
        raised_figure, full_stop, dash = (_build_line("a", 1400, word) for word in (("2", 11, 13), (".", 8, 8),
                                                                                   ("—", 40, 5)))
        self.assertEqual(_drop(raised_figure, full_stop, dash), ["2", ".", "—"])
        self.assertEqual(_drop(_build_line("a", 1400, ("minimis", 60, 10))), ["minimis"])  # low, but long
        self.assertEqual(_drop(_build_line("a", 1400, ("a", 5, 5), ("b", 5, 5))), ["a b"])  # its boxes may be wrong

    def test_specks_at_the_ends_of_a_line_go(self):
        self.assertEqual(_drop(_build_line("a", 1400, (":", 3, 4), ("|", 1, 4), ("nobis", 90, 40), ("`", 4, 4))),
                         ["nobis"])
        line = _build_line("a", 1400, (":", 3, 4), ("nobis", 90, 40))
        text = Region("text", RegionType.TEXT, Box(0, 0, 900, 1500),
                      [_build_line(f"t{n}", 60 * n, ("Dómine", 50, 50)) for n in range(6)] + [line])
        page = Page(0, 1000, 1500, 300, PageImages("", "", ""), regions=[text])
        region, = drop_read_dirt(Book("b", "b", "b", pages=[page]), Workspace(Path("."))).pages[0].regions
        self.assertEqual(region.lines[-1].box, Box(160, 1400, 90, 40))

    def test_strips_of_a_rule_are_no_letters(self):
        self.assertEqual(_drop(_build_line("a", 1400, ("iail", 204, 4))), [])
        self.assertEqual(_drop(_build_line("a", 1400, ("a", 45, 2), ("m", 67, 2))), [])
        self.assertEqual(_drop(_build_line("a", 1400, ("|", 55, 3), ("ve", 52, 29), ("|", 55, 3))), ["ve"])
        self.assertEqual(_drop(_build_line("a", 1400, ("1.", 30, 6), ("Pax", 90, 40))), ["1. Pax"])  # its dot's height
        self.assertEqual(_drop(_build_line("a", 1400, ("Pax", 90, 40), ("—", 40, 3))), ["Pax —"])

    def test_a_strip_that_letters_run_through_is_a_word(self):
        """Tesseract's box for "Thả-đức," was 178 pixels wide and 2 high."""
        rule, letters = np.full((1500, 1000), 255, np.uint8), np.full((1500, 1000), 255, np.uint8)
        rule[1400:1402, 100:250] = 0
        for n in range(4):
            letters[1385:1415, 105 + 35 * n:120 + 35 * n] = 0
        word, two_words = ("Pium", 150, 2), (("Pium", 150, 2), ("Pax", 90, 40))
        self.assertEqual(_drop(_build_line("a", 1400, word), bilevel=letters), ["Pium"])
        self.assertEqual(_drop(_build_line("a", 1400, *two_words), bilevel=letters), ["Pium Pax"])
        self.assertEqual(_drop(_build_line("a", 1400, word), bilevel=rule), [])
        self.assertEqual(_drop(_build_line("a", 1400, *two_words), bilevel=rule), ["Pax"])

    def test_a_rule_beside_other_print_is_no_word(self):
        def draw(*pieces: tuple[int, int, int, int]) -> np.ndarray:
            page = np.full((1500, 1000), 255, np.uint8)
            for x, y, w, h in pieces:
                page[y:y + h, x:x + w] = 0
            return page
        crumbs = [(105 + 35 * n, 1400, 15, 2) for n in range(4)]
        uprights = [(105 + 35 * n, 1300, 3, 200) for n in range(4)]
        blots = [(100, 1385, 80, 30), (182, 1385, 80, 30)]
        for name, bilevel in (("crumbs", draw(*crumbs)), ("uprights", draw(*uprights)), ("blots", draw(*blots)),
                              ("a letter it touches", draw((100, 1400, 150, 2), (105, 1385, 15, 30)))):
            with self.subTest(name):
                self.assertEqual(_drop(_build_line("a", 1400, ("Pium", 180, 2)), bilevel=bilevel), [])
        one_piece = draw((110, 1385, 30, 30))
        self.assertEqual(_drop(_build_line("a", 1400, ("e", 63, 2)), bilevel=one_piece), [])

    def test_leader_dots_and_marks_inside_a_line_stay(self):
        for words in ((("Pax", 90, 40), (".", 5, 5), (".", 5, 5)), (("Pax", 90, 40), ("'", 4, 5), ("vobis", 90, 40)),
                      (("—", 40, 5), ("Pax", 90, 40)), (("a", 5, 6), ("Pax", 90, 40))):
            self.assertEqual(_drop(_build_line("a", 1400, *words)), [" ".join(text for text, _, _ in words)])

    def test_only_loose_text_on_pages_that_show_how_high_a_line_is(self):
        speck = _build_line("a", 1400, ("A", 5, 5))
        self.assertEqual(_drop(speck, text_line_count=3), ["A"])
        self.assertEqual(_drop(speck, fallback_image="speck.png"), ["A"])

    def test_the_other_lines_of_its_block_stay(self):
        speck, line = _build_line("a", 1400, ("A", 5, 5)), _build_line("b", 1420, ("Amen", 80, 40))
        text = Region("text", RegionType.TEXT, Box(0, 0, 900, 1500),
                      [_build_line(f"t{n}", 60 * n, ("Dómine", 50, 50)) for n in range(6)])
        text = replace(text, lines=[*text.lines, speck, line])
        page = Page(0, 1000, 1500, 300, PageImages("", "", ""), regions=[text])
        region, = drop_read_dirt(Book("b", "b", "b", pages=[page]), Workspace(Path("."))).pages[0].regions
        self.assertEqual([ln.id for ln in region.lines], ["t0", "t1", "t2", "t3", "t4", "t5", "b"])


if __name__ == "__main__":
    unittest.main()
