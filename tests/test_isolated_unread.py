"""Blocks that only the second reader can read: which ones are text, and where their words stand."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.complete_read.isolated_unread import is_sure, is_unread, place_words_by_ink, select_lines_to_ask
from cassiodorus.stages.complete_read.second_reading import read_again

LH = 40.0


def _sure(text: str, confidence: float = 0.97) -> tuple[str, list[float]]:
    return text, [confidence] * len(text)


def _ink(spans: list[tuple[int, int]]) -> np.ndarray:
    ink = np.zeros((300, 600), bool)
    for a, b in spans:
        ink[110:135, a:b] = True
    return ink


class _Reader:
    name = "reader"

    def __init__(self, said: dict[str, tuple[str, list[float]]]):
        self.said, self.asked = said, []

    def read_lines(self, page, lines, languages, workspace, threads=1):
        self.asked += [ln.id for ln in lines]
        return self.said

    def close(self) -> None:
        pass


class AskTest(unittest.TestCase):
    def test_the_first_readers_lines_or_the_whole_block(self):
        region = Region("r", RegionType.TEXT, Box(100, 100, 200, 40), [], 0, fallback_image="")
        self.assertTrue(is_unread(region))
        self.assertEqual([ln.id for ln in select_lines_to_ask(region, None, LH)], ["r-l0"])
        line = Line("l3", region.box, [Word("x", region.box, 0.3)])
        read = Region("r", RegionType.TEXT, region.box, [line, Line("l4", region.box, [])], 0)
        self.assertEqual(select_lines_to_ask(region, read, LH), [line])

    def test_blocks_of_no_height_of_a_line_are_not_asked_for(self):
        for box in (Box(100, 100, 400, 10), Box(100, 100, 400, 200), Box(100, 100, 10, 40)):
            self.assertEqual(select_lines_to_ask(Region("r", RegionType.TEXT, box, [], 0, fallback_image=""), None, LH),
                             [])


class SureTest(unittest.TestCase):
    def test_print_it_knows(self):
        self.assertTrue(is_sure([_sure("\u2014 14 \u2014")]))
        self.assertFalse(is_sure([_sure("CAPUT", 0.8)]))
        self.assertFalse(is_sure([_sure("\u2014 : \u2014")]))  # an ornament
        self.assertFalse(is_sure([]))

    def test_a_single_letter_needs_more(self):
        self.assertEqual([is_sure([_sure("t", c)]) for c in (0.92, 0.97)], [False, True])

    def test_every_line_is_read(self):
        self.assertTrue(is_sure([_sure("Encyklopedia katolicka"), _sure("lor", 0.8)]))
        self.assertFalse(is_sure([_sure("Encyklopedia katolicka"), _sure("lor", 0.5)]))
        self.assertFalse(is_sure([_sure("Encyklopedia katolicka"), ("", [])]))

    def test_other_scripts(self):
        self.assertFalse(is_sure([_sure("a \u062c b")]))


class PlaceTest(unittest.TestCase):
    def test_words_stand_between_the_widest_gaps(self):
        ink = _ink([(100, 120), (150, 160), (164, 175), (205, 225)])
        line = place_words_by_ink(Line("l", Box(95, 105, 140, 35), []), *_sure("\u2014 14 \u2014"), ink, LH)
        self.assertEqual([(w.text, w.box) for w in line.words], [
            ("\u2014", Box(100, 110, 20, 25)), ("14", Box(150, 110, 25, 25)), ("\u2014", Box(205, 110, 20, 25))])
        self.assertEqual([len(w.glyphs) for w in line.words], [1, 2, 1])

    def test_words_that_the_ink_does_not_part(self):
        line = place_words_by_ink(Line("l", Box(100, 105, 200, 35), []), *_sure("lor em"), _ink([(100, 300)]), LH)
        self.assertEqual([(w.box.x, w.box.right) for w in line.words], [(100, 220), (220, 300)])

    def test_more_letters_than_the_block_has_room_for(self):
        line = Line("l", Box(100, 105, 40, 35), [])
        self.assertIsNone(place_words_by_ink(line, *_sure("Encyklopedia"), _ink([(100, 140)]), LH))

    def test_words_that_stand_close_keep_their_widths(self):
        """"neque secúndum" with a gap between two letters as wide as the space: no word is left without ink."""
        letters = [(100 + 14 * n, 111 + 14 * n) for n in range(5)] + [(176 + 14 * n, 187 + 14 * n) for n in range(4)]
        letters += [(240 + 14 * n, 251 + 14 * n) for n in range(4)]
        ink = _ink(letters)
        line = place_words_by_ink(Line("l", Box(95, 105, 220, 35), []), *_sure("neque secundno"), ink, LH)
        self.assertEqual([(w.text, w.box.x, w.box.right) for w in line.words],
                         [("neque", 100, 167), ("secundno", 176, 293)])


class BlockTest(unittest.TestCase):
    def _read(self, ink: np.ndarray, confidence: float = 0.97,
              text_said: str = "CAPUT IV.") -> tuple[Region, _Reader]:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            path = workspace.make_page_folder(0) / "bilevel.png"
            cv2.imwrite(str(path), np.where(ink, 0, 255).astype(np.uint8))
            text = [Line(f"l{n}", Box(100, 150 + 45 * n, 400, 40), [Word("lorem", Box(100, 150 + 45 * n, 90, 40), 0.9)])
                    for n in range(3)]
            block = Region("r0", RegionType.TEXT, Box(95, 105, 140, 35), [], 0, fallback_image="",
                           fallback_reason="unsure")
            page = Page(0, 600, 300, 300.0, PageImages("m.png", None, workspace.to_relative(path)),
                        regions=[block, Region("r1", RegionType.TEXT, Box(100, 150, 400, 130), text, 1)])
            reader = _Reader({"r0-l0": _sure(text_said, confidence)})
            book, _ = read_again(Book("b", "", "", pages=[page]), reader, workspace, 1)
            return book.pages[0].regions[0], reader

    def test_a_block_becomes_text(self):
        region, reader = self._read(_ink([(100, 170), (190, 230)]))
        self.assertIn("r0-l0", reader.asked)
        self.assertEqual((region.lines[0].text, region.fallback_image, region.fallback_reason), ("CAPUT IV.", None, ""))
        self.assertAlmostEqual(region.confidence, 0.97)

    def test_a_block_it_is_unsure_of_stays_an_image(self):
        region, _ = self._read(_ink([(100, 170), (190, 230)]), 0.7)
        self.assertEqual((region.lines, region.fallback_image), ([], ""))

    def test_handwriting_stays_an_image(self):
        def draw_pieces(count: int, height: int = 25) -> np.ndarray:
            ink = np.zeros((300, 600), bool)
            for piece_idx in range(count):
                ink[110:110 + height, 100 + 12 * piece_idx:108 + 12 * piece_idx] = True
            return ink

        joined, apart = draw_pieces(4), draw_pieces(5)  # of ten letters
        dotted = joined | np.roll(draw_pieces(5, height=6), 60, axis=1)  # five dots beside the four strokes
        for ink, text, is_image in ((joined, "Laurentius", True), (dotted, "Laurentius", True),
                                    (apart, "Laurentius", False), (joined, "Laurentiu.", False)):
            self.assertEqual(is_unread(self._read(ink, text_said=text)[0]), is_image, text)

    def test_the_line_beside_does_not_say_it_again(self):
        """The first words of a line, kept as an image: read alone, they are not the line's as well."""
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            path = workspace.make_page_folder(0) / "bilevel.png"
            cv2.imwrite(str(path), np.where(_ink([(100, 120), (140, 200)]), 0, 255).astype(np.uint8))
            row = [Line(f"l{n}", Box(260, 107 + 45 * n, 300, 40), [Word(w, Box(260 + 60 * i, 107 + 45 * n, 50, 40), 0.9)
                                                               for i, w in enumerate("der in vielem diesem".split())])
                   for n in range(3)]
            block = Region("r0", RegionType.TEXT, Box(95, 105, 110, 35), [], 0, fallback_image="", fallback_reason="")
            page = Page(0, 600, 300, 300.0, PageImages("m.png", None, workspace.to_relative(path)),
                        regions=[block, Region("r1", RegionType.TEXT, Box(260, 107, 300, 130), row, 1)])
            for sure, texts in ((0.97, ["p. 124.", "der in vielem diesem"]),
                                (0.6, ["", "p. 124. der in vielem diesem"])):
                reader = _Reader({"r0-l0": _sure("p. 124.", sure), "l0": _sure("p. 124. der in vielem diesem")})
                read, _ = read_again(Book("b", "", "", pages=[page]), reader, workspace, 1)
                self.assertEqual([" ".join(ln.text for ln in r.lines[:1]) for r in read.pages[0].regions], texts)

    def test_a_strip_through_other_letters_stays_an_image(self):
        ink = _ink([(100, 170), (190, 230)])
        ink[130:170, 100:170] = ink[130:170, 190:230] = True
        self.assertTrue(is_unread(self._read(ink)[0]))


if __name__ == "__main__":
    unittest.main()
