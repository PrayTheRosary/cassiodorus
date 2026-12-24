"""A word whose letters stand apart is cut between them."""

import unittest

import numpy as np

from cassiodorus.stages.font_loop.letter_pieces import find_piece_cuts

MIDDLE_ROW, LETTER_HEIGHT = 30, 30.0


def _draw(*pieces: tuple[int, int, int, int]) -> np.ndarray:
    """Ink of a word 120 columns wide: blocks from x0 to x1 and from row y0 to row y1."""
    ink = np.zeros((60, 120), np.uint8)
    for x0, x1, y0, y1 in pieces:
        ink[y0:y1, x0:x1] = 1
    return ink


N, O, E = (4, 20, 15, 45), (26, 40, 15, 45), (50, 62, 15, 45)  # letters
DOT, STOP = (52, 55, 4, 9), (68, 72, 41, 45)


class PieceCutsTest(unittest.TestCase):
    def _find(self, letters: str, *pieces: tuple[int, int, int, int]) -> list[int] | None:
        return find_piece_cuts(_draw(*pieces), letters, MIDDLE_ROW, LETTER_HEIGHT)

    def test_letters_that_stand_apart_are_cut_in_the_paper_between_them(self):
        self.assertEqual(self._find("NOE", N, O, E), [4, 23, 45, 62])
        self.assertEqual(self._find("NOË", N, O, E, DOT), [4, 23, 45, 62])

    def test_a_mark_after_the_word(self):
        self.assertEqual(self._find("NOE.", N, O, E, STOP), [4, 23, 45, 65, 72])
        upper, tail = (68, 72, 24, 28), (66, 70, 42, 50)
        self.assertEqual(self._find("NOE;", N, O, E, upper, tail), [4, 23, 45, 64, 72])
        speck_beyond = (100, 104, 41, 45)
        self.assertEqual(self._find("NOE.", N, O, E, STOP, speck_beyond), [4, 23, 45, 65, 72])
        self.assertEqual(self._find("NOE.", N, O, E, (64, 65, 43, 44), STOP), [4, 23, 45, 65, 72])  # a tiny speck
        self.assertEqual(self._find("NOE.", N, O, E, (8, 12, 50, 56), STOP), [4, 23, 45, 65, 72])  # dirt below the word
        self.assertIsNone(self._find("NOE.", N, O, E))

    def test_nothing_is_said_where_letters_touch_or_break(self):
        touching = (18, 30, 40, 42)
        self.assertIsNone(self._find("NOE", N, O, E, touching))
        self.assertIsNone(self._find("NOE", N, O, E, (80, 90, 15, 45)))
        self.assertIsNone(self._find("N-E", N, O, E))  # a hyphen is no large piece
        self.assertIsNone(self._find("N.", N, STOP))

    def test_only_pieces_across_the_middle_and_half_as_high_as_letters_count(self):
        above, low, below = (70, 90, 2, 24), (70, 90, 24, 36), (70, 90, 32, 56)
        self.assertEqual(self._find("NOE", N, O, E, above), [4, 23, 45, 62])
        self.assertEqual(self._find("NOE", N, O, E, low), [4, 23, 45, 62])
        self.assertEqual(self._find("NOE", N, O, E, below), [4, 23, 45, 62])
        self.assertIsNone(self._find("NOE", N, O, E, (70, 90, 24, 41)))

    def test_a_letter_that_reaches_over_the_next_is_cut_where_there_is_least_ink(self):
        ink = _draw((4, 14, 15, 45), (14, 30, 15, 18), (24, 40, 22, 45))
        ink[15:18, 26] = 0
        ink[14, 25:28] = 1  # the reaching part is thinnest at column 26
        self.assertEqual(find_piece_cuts(ink, "fo", MIDDLE_ROW, LETTER_HEIGHT), [4, 26, 40])


if __name__ == "__main__":
    unittest.main()
