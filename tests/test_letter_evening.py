"""Letters of a font made even: feet and tops on common levels, upright stems, and good type left as it is."""

import math
import unittest

from cassiodorus.shared.model import (
    Book,
    Box,
    Line,
    Page,
    PageImages,
    Region,
    RegionType,
    TextStyle,
    Word,
    to_alternate_character,
)
from cassiodorus.stages.font_loop.letter_evening import even_out_letters, share_bodies
from cassiodorus.stages.font_loop.font_builder import _is_mostly_fraktur

CAPITAL, SHORT, TALL, FIGURE = 700, 450, 730, 660
K = 0.5523  # a quarter circle's control points


def serifed(low: float, high: float, lean: float = 0.0, width: float = 300) -> list:
    """An I: a stem with serifs below and above, turned `lean` degrees to the right."""
    w, s = width / 2, 40
    points = [(-w, low), (w, low), (w, low + 30), (s, low + 30), (s, high - 30), (w, high - 30), (w, high), (-w, high),
              (-w, high - 30), (-s, high - 30), (-s, low + 30), (-w, low + 30)]
    a = math.radians(lean)
    turned = [(x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)) for x, y in points]
    return [[("M", turned[0]), *(("L", p) for p in turned[1:])]]


def ring(low: float, high: float, width: float = 400) -> list:
    """An O without its hole."""
    a, b, y = width / 2, (high - low) / 2, (high + low) / 2
    return [[("M", (a, y)),
             ("C", (a, y + K * b), (K * a, high), (0, high)), ("C", (-K * a, high), (-a, y + K * b), (-a, y)),
             ("C", (-a, y - K * b), (-K * a, low), (0, low)), ("C", (K * a, low), (a, y - K * b), (a, y))]]


def ends(contours: list) -> tuple[float, float]:
    y = [p[1] for contour in contours for c in contour for p in c[-1:]]
    return min(y), max(y)


def farthest(one: dict, other: dict, *axes: int) -> float:
    """How far any point of any letter lies from where the other set has it: sideways (0), up or down (1), or either."""
    return max(abs(p[axis] - q[axis]) for k in one for a, b in zip(one[k], other[k]) for c, d in zip(a, b)
               for p, q in zip(c[1:], d[1:]) for axis in axes or (0, 1))


def good_type() -> dict[str, list]:
    return {**{c: serifed(0, CAPITAL) for c in "BDEFHIKLMNPRT"}, **{c: ring(-14, CAPITAL + 14) for c in "CGOS"},
            **{c: serifed(0, SHORT) for c in "imnrxz"}, **{c: ring(-12, SHORT + 12) for c in "aceos"},
            **{c: serifed(0, TALL) for c in "fhkl"}, **{c: serifed(0, FIGURE) for c in "1247"},
            **{c: ring(-12, FIGURE + 12) for c in "03689"}, ",": ring(-150, 90, 100)}


class EvenTest(unittest.TestCase):
    def test_good_type_stays_as_it_is(self):
        letters = good_type()
        self.assertLess(farthest(letters, even_out_letters(letters)), 0.5)

    def test_feet_stand_on_the_baseline_and_tops_are_one_height(self):
        letters = good_type() | {"H": serifed(14, CAPITAL + 9), "I": serifed(-11, CAPITAL - 12),
                                 "n": serifed(9, SHORT + 8)}
        even = even_out_letters(letters)
        for k, top in (("H", CAPITAL), ("I", CAPITAL), ("n", SHORT)):
            self.assertAlmostEqual(ends(even[k])[0], 0, delta=0.5)
            self.assertAlmostEqual(ends(even[k])[1], top, delta=0.5)

    def test_lumpy_feet_are_feet_still(self):
        top = serifed(0, CAPITAL)[0][2:]
        lumps = [("L", (x, 10 if n % 2 else -10)) for n, x in enumerate(range(-120, 121, 30))]
        lumpy = [("M", (-150, 0)), *lumps, ("L", (150, 0)), *top]
        foot = ends(even_out_letters(good_type() | {"H": [lumpy]})["H"])[0]
        self.assertGreater(foot, -9)  # not set down as far as a round, whose place is 14 below

    def test_a_second_shape_and_an_accented_letter_stand_with_the_others(self):
        accented = serifed(12, SHORT) + [[("M", (0, 520)), ("L", (60, 600)), ("L", (20, 520))]]
        even = even_out_letters(good_type() | {to_alternate_character("H"): serifed(13, CAPITAL), "í": accented,
                                               "fi": serifed(-10, TALL)})
        for k in (to_alternate_character("H"), "í", "fi"):
            self.assertAlmostEqual(ends(even[k])[0], 0, delta=0.5)

    def test_rounds_reach_past_the_feet_even_if_the_books_stop_short(self):
        even = even_out_letters(good_type() | {c: ring(6, CAPITAL - 5) for c in "CGOS"})
        low, high = ends(even["O"])
        self.assertTrue(-22 <= low <= -5 and CAPITAL + 5 <= high <= CAPITAL + 22, (low, high))

    def test_a_letter_that_leans_is_set_upright(self):
        letters = good_type() | {"H": serifed(0, CAPITAL, lean=1.5)}
        stem = [p for c in even_out_letters(letters)["H"][0] for p in c[1:]][3:5]
        self.assertAlmostEqual(stem[0][0], stem[1][0], delta=1.5)

    def test_an_italic_keeps_its_slant(self):
        slant = math.tan(math.radians(14))
        letters = {k: [[(c[0], *((x + slant * y, y) for x, y in c[1:])) for c in contour] for contour in v]
                   for k, v in good_type().items()}
        letters["H"] = serifed(0, CAPITAL, lean=2)  # nearly upright, unlike the others: that is no fault in an italic
        self.assertLess(farthest(letters, even_out_letters(letters), 0), 0.5)

    def test_a_letter_far_off_and_a_stop_keep_their_places(self):
        letters = good_type() | {"T": serifed(80, CAPITAL), ".": ring(20, 120, 100)}
        even = even_out_letters(letters)
        self.assertAlmostEqual(ends(even["T"])[0], 80, delta=0.5)
        self.assertEqual(ends(even["."]), (20, 120))

    def test_nothing_to_make_even(self):
        self.assertEqual(even_out_letters({}), {})
        self.assertEqual(even_out_letters({"a": []}), {"a": []})


class AccentTest(unittest.TestCase):
    ACUTE = [("M", (0, 520)), ("L", (60, 600)), ("L", (20, 520))]

    def test_an_accented_letter_is_the_plain_one_with_its_own_accent(self):
        bowl, dot = ring(-12, SHORT + 12), ring(520, 600, 80)
        letters = {"e": bowl, "é": ring(-9, SHORT + 5, 380) + [self.ACUTE], "i": serifed(0, SHORT) + dot,
                   "í": serifed(3, SHORT, width=290) + [self.ACUTE]}
        shared = share_bodies(letters)
        self.assertEqual(shared["é"], bowl + [self.ACUTE])
        self.assertEqual(shared["í"], serifed(0, SHORT) + [self.ACUTE], "an i leaves its dot behind")
        self.assertEqual((shared["e"], shared["i"]), (letters["e"], letters["i"]))

    def test_the_plain_letter_goes_where_the_accented_one_stood(self):
        moved = [[(c[0], *((x + 30, y) for x, y in c[1:])) for c in ring(-12, SHORT + 12)[0]]]
        shared = share_bodies({"e": ring(-12, SHORT + 12), "é": moved + [self.ACUTE]})
        self.assertLess(farthest({"é": moved}, {"é": shared["é"][:1]}), 0.01)

    def test_a_body_may_have_lost_the_end_of_a_hairline(self):
        plain = ring(-12, SHORT + 12)
        for width, is_shared in ((330, True), (300, False)):
            shared = share_bodies({"e": plain, "é": ring(-12, SHORT + 12, width) + [self.ACUTE]})
            self.assertEqual(shared["é"] == plain + [self.ACUTE], is_shared, width)

    def test_capitals_other_designs_and_joined_accents_stay(self):
        letters = {"E": serifed(0, CAPITAL), "É": serifed(0, CAPITAL - 25) + [[("M", (0, 740)), ("L", (60, 800)),
                                                                              ("L", (20, 740))]],
                   "o": ring(-12, SHORT + 12), "ó": ring(-12, SHORT + 120) + [[("M", (0, 600)), ("L", (60, 680)),
                                                                               ("L", (20, 600))]],
                   "c": ring(-12, SHORT + 12), "ç": ring(-20, SHORT + 12)}
        self.assertEqual(share_bodies(letters), letters)


class FrakturTest(unittest.TestCase):
    def test_a_style_in_fraktur_is_told_by_most_of_its_words(self):
        def book(scripts: list[str | None]) -> Book:
            box = Box(0, 0, 10, 10)
            line = Line("l", box, [Word("x", box, script=s, style_id="s0") for s in scripts])
            page = Page(0, 100, 100, 300, PageImages("m", "c"), regions=[Region("r", RegionType.TEXT, box, [line])])
            return Book("b", "b.pdf", "0", pages=[page])
        self.assertTrue(_is_mostly_fraktur(book(["Latf", "Latf", None]), TextStyle("s0")))
        self.assertFalse(_is_mostly_fraktur(book(["Latf", None, None]), TextStyle("s0")))
        self.assertFalse(_is_mostly_fraktur(book(["Latf"]), TextStyle("s1")))


if __name__ == "__main__":
    unittest.main()
