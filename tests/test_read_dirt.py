"""Specks of dirt read as letters leave the text (stages/first_read/read_dirt.py)."""

import unittest
from dataclasses import replace

from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.first_read.read_dirt import drop_read_dirt


def _build_line(line_id: str, y: int, *words: tuple[str, int, int]) -> Line:
    """Words given as (text, width, height), 60 pixels from each other's left side."""
    built = [Word(text, Box(100 + 60 * n, y, w, h), 0.97) for n, (text, w, h) in enumerate(words)]
    return Line(line_id, Box(100, y, 60 * len(words), max(w.box.h for w in built)), built)


def _drop(*loose_lines: Line, text_line_count: int = 6, **region_fields) -> list[str]:
    text = Region("text", RegionType.TEXT, Box(0, 0, 900, 500),
                  [_build_line(f"t{n}", 60 * n, ("Dómine", 50, 50)) for n in range(text_line_count)])
    loose = [Region(f"loose{n}", RegionType.TEXT, line.box, [line], **region_fields)
             for n, line in enumerate(loose_lines)]
    page = Page(0, 1000, 1500, 300, PageImages("", "", ""), regions=[text, *loose])
    regions = drop_read_dirt(Book("b", "b", "b", pages=[page])).pages[0].regions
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
        region, = drop_read_dirt(Book("b", "b", "b", pages=[page])).pages[0].regions
        self.assertEqual(region.lines[-1].box, Box(160, 1400, 90, 40))

    def test_strips_of_a_rule_are_no_letters(self):
        self.assertEqual(_drop(_build_line("a", 1400, ("iail", 204, 4))), [])
        self.assertEqual(_drop(_build_line("a", 1400, ("a", 45, 2), ("m", 67, 2))), [])
        self.assertEqual(_drop(_build_line("a", 1400, ("|", 55, 3), ("ve", 52, 29), ("|", 55, 3))), ["ve"])
        self.assertEqual(_drop(_build_line("a", 1400, ("1.", 30, 6), ("Pax", 90, 40))), ["1. Pax"])  # its dot's height
        self.assertEqual(_drop(_build_line("a", 1400, ("Pax", 90, 40), ("—", 40, 3))), ["Pax —"])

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
        region, = drop_read_dirt(Book("b", "b", "b", pages=[page])).pages[0].regions
        self.assertEqual([ln.id for ln in region.lines], ["t0", "t1", "t2", "t3", "t4", "t5", "b"])


if __name__ == "__main__":
    unittest.main()
