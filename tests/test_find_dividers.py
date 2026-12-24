"""Ornamental dividers are told from words and rules by their shape (stages/special_blocks/find_dividers.py)."""

import unittest

import cv2
import numpy as np

from cassiodorus.shared.model import Box
from cassiodorus.stages.special_blocks.find_dividers import find_dividers

LH = 50


def _draw_divider(gap: int = 0, arm: int = 100, rise: int = 0, thickness: int = 4) -> np.ndarray:
    """An arm, a circle, a star, a circle and an arm, the middle ones 28 pixels tall, with gaps between them."""
    ink = np.zeros((300, 900), np.uint8)
    x = 200
    ink[150:150 + thickness, x:x + arm] = 1
    x += arm + gap
    cv2.circle(ink, (x + 6, 152), 6, 1, 2)
    x += 13 + gap
    cv2.fillPoly(ink, [np.array([(x, 152), (x + 20, 138), (x + 40, 152), (x + 20, 165)])], 1)
    x += 40 + gap
    cv2.circle(ink, (x + 6, 152), 6, 1, 2)
    x += 13 + gap
    ink[150 + rise:150 + thickness + rise, x:x + arm] = 1
    return ink


def _find(ink: np.ndarray, *words: tuple[str, float]) -> list[Box]:
    return find_dividers(ink > 0, [(Box(190, 130, 420, 45), text, confidence) for text, confidence in words], LH)


class DividerTest(unittest.TestCase):
    def test_a_line_with_an_ornament_in_its_middle(self):
        for gap in (0, 12):  # whole, and in pieces
            ink = _draw_divider(gap)
            x, y = np.flatnonzero(ink.any(axis=0)), np.flatnonzero(ink.any(axis=1))
            self.assertEqual(_find(ink, ("3E", 0.4)),
                             [Box(x[0], y[0], x[-1] - x[0] + 1, y[-1] - y[0] + 1)])

    def test_what_is_read_well_is_text(self):
        self.assertEqual(_find(_draw_divider(), ("12", 0.97)), [])
        self.assertEqual(len(_find(_draw_divider(), ("—", 0.97))), 1)  # no letter

    def test_other_shapes_are_none(self):
        columns, tall = np.arange(900), _draw_divider()
        tall[118:182, 330:340] = 1  # an ornament of this height is found by its size
        dotted = _draw_divider() * ((columns % 14 < 7) | (np.abs(columns - 333) < 34))
        for name, ink in (("short arms", _draw_divider(arm=30)), ("arms that are not level", _draw_divider(rise=12)),
                          ("thick ends", _draw_divider(thickness=14)), ("dotted arms", dotted), ("a tall one", tall),
                          ("pieces far apart", _draw_divider(gap=30, arm=200)),
                          ("one arm", _draw_divider() * (columns < 330)),
                          ("a rule", _draw_divider() * (np.abs(np.arange(300) - 151)[:, None] <= 2))):
            self.assertEqual(_find(ink), [], name)

    def test_rules_with_something_on_them_are_none(self):
        """A frame's worn rule, a letter's accent that touches a rule, two rules of a table that cross."""
        def draw(length: int, thing: Box) -> np.ndarray:
            ink = np.zeros((300, 1300), np.uint8)
            ink[150:154, 100:100 + length] = 1
            ink[thing.y:thing.bottom, thing.x:thing.right] = 1
            return ink

        self.assertEqual(len(_find(draw(400, Box(285, 138, 30, 28)))), 1)
        for name, ink in (("a wide one", draw(1100, Box(635, 138, 30, 28))),
                          ("two lines that touch", draw(400, Box(285, 143, 30, 18))),
                          ("a mark near one end", draw(400, Box(190, 138, 30, 28))),
                          ("an accent under it", draw(400, Box(285, 150, 30, 28))),
                          ("a letter over it", draw(400, Box(285, 126, 30, 28))),
                          ("another rule", draw(400, Box(298, 138, 6, 28)))):
            self.assertEqual(_find(ink), [], name)

    def test_words_are_none(self):
        ink = np.zeros((300, 900), np.uint8)
        cv2.putText(ink, "nostrum - et semper", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 1, 4)
        self.assertEqual(find_dividers(ink > 0, [], LH), [])

    def test_a_long_word_between_dashes_is_none(self):
        ink = np.zeros((300, 900), np.uint8)
        ink[150:154, 100:150] = ink[150:154, 700:750] = 1
        ink[135:168, 160:690:14] = 1
        ink[150:154, 160:690] = 1
        self.assertEqual(find_dividers(ink > 0, [], LH), [])


if __name__ == "__main__":
    unittest.main()
