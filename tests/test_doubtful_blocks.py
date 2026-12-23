"""Blocks read with little confidence (stages/first_read/doubtful_blocks.py)."""

import unittest
from dataclasses import replace

from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.first_read.doubtful_blocks import is_text, settle_doubtful_blocks

BOX = Box(0, 0, 100, 20)


def _region(text: str, confidence: float, name: str = "r") -> Region:
    words = [Word(w, BOX, confidence) for w in text.split()]
    return Region(name, RegionType.TEXT, BOX, lines=[Line(f"{name}-l", BOX, words, None)], confidence=confidence)


class DoubtfulTest(unittest.TestCase):
    known = {"dominica", "post", "pentecosten", "filii", "tui"}

    def test_known_words_make_text(self):
        self.assertTrue(is_text(_region("Dominica xxi. post Pentecósten.", 0.5), self.known))
        self.assertFalse(is_text(_region("Va : zÈ . SOR", 0.5), self.known))
        self.assertFalse(is_text(_region("Filii tni inearnatióuem eoguóvimns", 0.5), self.known))
        self.assertFalse(is_text(_region("tui", 0.5), self.known))  # too short to tell

    def test_a_paragraph_may_have_misread_words_but_no_strange_lines(self):
        speckled = "Filii tui post Dominica dorniinca tui Filii post pentecosten"
        self.assertTrue(is_text(_region(speckled, 0.59), self.known))
        paragraph = _region(speckled, 0.59)
        music = _region("Lan ie EEEL tst", 0.59).lines
        self.assertFalse(is_text(replace(paragraph, lines=[*paragraph.lines, *music]), self.known))
        self.assertTrue(is_text(replace(paragraph, lines=[*10 * paragraph.lines, *music]), self.known))

    def test_the_books_own_words_count_and_only_known_blocks_come_back(self):
        picture = [Region(name, RegionType.TEXT, BOX, fallback_reason="unsure", fallback_image="") for name in "ab"]
        page = Page(0, 100, 100, 300.0, PageImages("x"), regions=[
            _region("Dominica prima post Pentecosten", 0.95, "sure"), *picture])
        book = Book("t", "t.pdf", "", pages=[page])
        doubtful = {"a": _region("Dominica post Pentecosten", 0.5, "a"),
                    "b": _region("Dvmjnjca pqst Pcntccqstcn", 0.5, "b")}
        got, kept = settle_doubtful_blocks(book, doubtful, [])
        self.assertEqual(kept, {"a"})
        self.assertEqual([bool(r.fallback_reason) for r in got.pages[0].regions], [False, False, True])


if __name__ == "__main__":
    unittest.main()
