"""Which of a letter's prints show the same shape (font_loop/print_agreement.py), on drawn shapes."""

import unittest

import cv2
import numpy as np

from cassiodorus.stages.font_loop.print_agreement import find_agreement, isolate_cut, fit_print, is_like_other_letter

SIZE = 106, 125  # rows, columns: the reduced canvas
CUT = 45.0, 80.0


def drawn(kind: str, dx: float = 0.0, dy: float = 0.0, dark: float = 1.0, seed: int = 0) -> np.ndarray:
    """A small print of a round, a square or a barred letter between two neighbours that differ every time."""
    rng, image = np.random.default_rng(seed), np.zeros(SIZE, np.uint8)
    for x in (8, 100):
        cv2.line(image, (x + int(rng.integers(0, 12)), 40), (x + int(rng.integers(0, 12)), 76), 255, 5)
    if kind == "round":
        cv2.ellipse(image, (62, 60), (14, 17), 0, 0, 360, 255, 6)
    elif kind == "square":
        cv2.rectangle(image, (48, 43), (76, 77), 255, 6)
    else:
        cv2.line(image, (62, 20), (62, 77), 255, 7)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    soft = cv2.GaussianBlur(cv2.warpAffine(image, m, SIZE[::-1], flags=cv2.INTER_LINEAR), (0, 0), 1.5)
    return np.clip(soft * dark + rng.normal(scale=6, size=SIZE), 0, 255).astype(np.uint8)


def sorted_out(prints: list[np.ndarray], **more):
    n = len(prints)
    return find_agreement(np.stack(prints), np.tile(CUT, (n, 1)), np.ones(n, bool), **more)


class FitTest(unittest.TestCase):
    def test_finds_the_shift_to_a_fraction_of_a_pixel(self):
        shape = drawn("round").astype(np.float32)
        dx, dy, score = fit_print(drawn("round", 2.4, -1.7, seed=1).astype(np.float32), shape, (44, 81), 5)
        self.assertAlmostEqual(dx, -2.4, delta=0.15)
        self.assertAlmostEqual(dy, 1.7, delta=0.15)
        self.assertGreater(score, 0.95)


class AgreeTest(unittest.TestCase):
    def test_misread_prints_are_left_out(self):
        found = sorted_out([drawn("round", seed=i) for i in range(5)] + [drawn("bar", seed=9), drawn("square", seed=8)])
        self.assertEqual(found.group.tolist(), [0] * 5 + [-1, -1])
        self.assertEqual(len(found.shapes), 1)

    def test_a_second_shape_is_kept_apart(self):
        prints = [drawn("round", seed=i) for i in range(8)] + [drawn("square", seed=20 + i) for i in range(5)]
        found = sorted_out(prints)
        self.assertEqual(found.group.tolist(), [0] * 8 + [1] * 5)

    def test_the_preferred_prints_choose_the_letters_shape(self):
        prints = [drawn("round", seed=i) for i in range(8)] + [drawn("square", seed=20 + i) for i in range(5)]
        found = sorted_out(prints, prefer=np.array([False] * 8 + [True] * 5))
        self.assertEqual(found.group.tolist(), [1] * 8 + [0] * 5)
        # a heading's five capitals, all in mixed words, do not outweigh the running text's six of eight
        found = sorted_out(prints, prefer=np.array([False] * 2 + [True] * 11))
        self.assertEqual(found.group.tolist(), [0] * 8 + [1] * 5)

    def test_one_shape_unevenly_placed_stays_one(self):
        rng = np.random.default_rng(3)
        found = sorted_out([drawn("round", *rng.uniform(-2, 2, 2), seed=i) for i in range(30)])
        self.assertEqual(len(found.shapes), 1)
        self.assertEqual(found.members(), 30)

    def test_ink_beside_the_cut_is_the_letters_own_where_all_prints_have_it(self):
        prints = [drawn("round", seed=i) for i in range(12)]
        for i, image in enumerate(prints):
            image[60:64, 78:90] = 255  # an arm that reaches out of the cut in every print...
            image[30:34, 84:90] = 255 * (i % 3 > 0)  # ...and a neighbour's in two of three
        own = sorted_out(prints).own_area[0]
        self.assertTrue(own[62, 86])
        self.assertFalse(own[32, 87])
        self.assertTrue(own[:, 50:75].all())

    def test_ink_beside_the_cut_that_is_not_there_at_a_words_start_is_a_neighbours(self):
        prints = [drawn("round", seed=i) for i in range(30)]
        after = ["e"] * 12 + ["u"] * 12 + [""] * 6  # letters whose strokes stand at the same distance, or none
        for image, before in zip(prints, after):
            image[60:64, 34:46] = 255  # the letter's own tail reaches out of the cut in every print
            if before:
                image[30:34, 36:42] = 255
        beside = [(before, "s") for before in after]
        self.assertTrue(sorted_out(prints).own_area[0][32, 38])
        own = sorted_out(prints, beside=beside).own_area[0]
        self.assertTrue(own[62, 38])
        self.assertFalse(own[32, 38])

    def test_strange_prints_have_no_part_but_get_a_place(self):
        found = sorted_out([drawn("bar", seed=1), drawn("bar", seed=2), drawn("round", seed=3)],
                           strange=np.array([True, True, False]))
        self.assertEqual(found.group.tolist(), [-1, -1, 0])

    def test_a_single_print_is_its_own_shape(self):
        found = sorted_out([drawn("round")])
        self.assertEqual(found.group.tolist(), [0])


class LooksLikeTest(unittest.TestCase):
    def test_a_stem_inside_a_wide_letter_is_no_l(self):
        bar = isolate_cut(drawn("bar").astype(np.float32) / 255, (56.0, 69.0))
        self.assertTrue(is_like_other_letter(drawn("bar", seed=5), (56.0, 69.0), [(*bar, 0.85)]))
        self.assertFalse(is_like_other_letter(drawn("square", seed=5), CUT, [(*bar, 0.85)]))


if __name__ == "__main__":
    unittest.main()
