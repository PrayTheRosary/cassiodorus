"""Lines that the first reader got wrong altogether, and the second one's reading of them."""

from __future__ import annotations

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Line, Word
from cassiodorus.stages.complete_read.unread_ink import LooseInk
from cassiodorus.stages.complete_read.misread_lines import reread_line

LH = 40.0  # line heights; a usual letter is 16 pixels wide


def _printed(*words: tuple[str, int]) -> np.ndarray:
    """A page with words in letters of 14 pixels, 2 apart, from the given places on, at the height of _line's."""
    ink = np.zeros((300, 900), bool)
    for text, x in words:
        for i in range(len(text)):
            ink[105:132, x + 16 * i:x + 16 * i + 14] = True
    return ink


def _line(*words: tuple[str, int, int, float]) -> Line:
    """What the first reader read: words with their places, widths and confidences."""
    return Line("l", Box(words[0][1], 100, words[-1][1] + words[-1][2] - words[0][1], 40),
                [Word(t, Box(x, 104, w, 30), c) for t, x, w, c in words])


class MisreadTest(unittest.TestCase):
    def read(self, line: Line, text: str, ink: np.ndarray, others: tuple[str, ...] = (), confidence: float = 0.98):
        loose = LooseInk(ink, [w.box for w in line.words])
        return reread_line(line, text, [confidence] * len(text), others, loose, LH)

    def test_a_garbled_line_gets_the_second_reading_on_its_ink(self):
        ink = _printed(("Festa", 100), ("Januarum", 200))
        got = self.read(_line(("Festa", 100, 78, 0.9), ("=", 200, 60, 0.3)), "Festa Januarum", ink)
        self.assertEqual([(w.text, w.box.x, w.box.right) for w in got.words],
                         [("Festa", 100, 178), ("Januarum", 200, 326)])

    def test_letters_among_the_decoration_are_the_lines(self):
        words, vine = _printed(("meam", 300)), _printed(("ctionem", 180))
        vine[90:220, 100:110] = True
        line = _line(("meam", 300, 62, 0.95))
        for text, pieces in (("ctionem meam", 7), ("ctionem tuam", 0)):  # the second lacks what the first is sure of
            loose = LooseInk(words, [w.box for w in line.words], vine, LH)
            got = reread_line(line, text, [0.98] * len(text), (), loose, LH)
            self.assertEqual(len(loose.letters_in_decoration), pieces)
            if pieces:
                self.assertEqual([(w.text, w.box.x, w.box.right) for w in got.words],
                                 [("ctionem", 180, 290), ("meam", 300, 362)])
        words = _printed(("meam", 300), ("quoniam", 372))
        line = _line(("meam", 300, 62, 0.95), ("quoniam", 372, 110, 0.9))
        loose = LooseInk(words, [w.box for w in line.words], _printed(("c", 280)), LH)
        text = "ctio meam quoniam"
        self.assertIsNotNone(reread_line(line, text, [0.98] * len(text), (), loose, LH))
        self.assertEqual(loose.letters_in_decoration, set())  # a leaf is not four letters

    def test_the_line_above_or_below_is_not_taken(self):
        ink = _printed(("honore", 100), ("tuo", 210))
        line = _line(("honore", 100, 94, 0.95), ("tuo", 210, 46, 0.9))
        self.assertIsNone(self.read(line, "Adducuntur regi", ink))  # it lacks what the first reader was sure of
        line = _line(("bo:n", 100, 94, 0.2), ("tuo", 210, 46, 0.3))
        self.assertIsNone(self.read(line, "Adducuntur", ink, ("Adducuntur regi", "virgines", "Adducuntnr")))
        self.assertIsNotNone(self.read(line, "honore tuo", ink, ("virgines", "Adducuntur")))

    def test_a_reading_of_another_length_than_the_print_is_not_taken(self):
        ink = _printed(("ab", 100))
        line = _line(("1b", 100, 30, 0.4))
        self.assertIsNone(self.read(line, "Nativitatis Domini", ink))
        self.assertEqual(self.read(line, "ab", ink).text, "ab")
        self.assertIsNone(self.read(_line(("1b", 100, 30, 0.4)), "ab", ink, confidence=0.9))  # nor an unsure one

    def test_figures_far_apart_are_as_long_as_their_ink(self):
        places = [100 + 120 * i for i in range(6)]
        ink = _printed(*((c, x) for c, x in zip("456789", places)))
        line = _line(("Auiti", 100, 140, 0.3), ("Ba", 340, 140, 0.3), ("Sera", 580, 134, 0.4))
        got = self.read(line, "4 5 6 7 8 9", ink)
        self.assertEqual([(w.text, w.box.x) for w in got.words], list(zip("456789", places)))


if __name__ == "__main__":
    unittest.main()
