"""Print that the page read left out (shared/engines/unread_print.py)."""

import unittest

import numpy as np

from cassiodorus.shared.engines.unread_print import (
    add_lines,
    keep_confident_lines,
    measure_line_height,
    find_unread_areas,
)
from cassiodorus.shared.model import Box, Line, RegionType, Word


def _print(ink: np.ndarray, x: int, y: int, words: int) -> Line:
    """A line of words of five letters, each 20 px high and 12 px wide, 18 px apart."""
    for i in range(words):
        for k in range(5):
            ink[y:y + 20, x + 100 * i + 18 * k:x + 100 * i + 18 * k + 12] = 1
    boxes = [Box(x + 100 * i, y, 84, 20) for i in range(words)]
    return Line(str(y), Box(x, y - 5, 100 * words - 16, 30), [Word("nunnu", b, 0.9) for b in boxes])


def _line(text: str, x: int, y: int, w: int = 0) -> Line:
    box = Box(x, y, w or 15 * len(text), 30)
    return Line(f"{text}-{y}", box, [Word(text, box, 0.9)])


def _texts(blocks) -> list[list[str]]:
    return [[line.text for line in lines] for _, _, lines in blocks]


def _areas(ink: np.ndarray, lines: list[Line], page: list[Line] | None = None):
    return find_unread_areas(ink, lines, measure_line_height(lines, lines if page is None else page))


class UnreadAreasTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((900, 900), np.uint8)
        self.lines = [_print(self.ink, 100, 100 + 40 * i, 6) for i in range(10)]

    def test_a_page_read_whole_has_none(self):
        self.assertEqual(_areas(self.ink, self.lines)[0], [])

    def test_lines_left_out_are_one_area(self):
        areas, other = _areas(self.ink, self.lines[:4] + self.lines[6:])
        self.assertEqual(len(areas), 1)
        self.assertTrue(areas[0].y <= 260 and areas[0].bottom >= 320 and areas[0].h < 80, areas)

    def test_a_word_left_out_of_a_line_is_an_area(self):
        del self.lines[3].words[2]
        areas, other = _areas(self.ink, self.lines)
        self.assertEqual(len(areas), 1)
        self.assertTrue(280 <= areas[0].x <= 300 and 384 <= areas[0].right <= 404, areas)
        self.assertTrue(other[230, 284 - 6 * 18]
                        and not other[230, 305])  # its neighbours are something else, not itself

    def test_a_word_read_in_part_is_no_area(self):
        word = self.lines[3].words[2]
        word.box = Box(word.box.x, word.box.y, 30, word.box.h)  # Tesseract's box ends inside the word
        self.assertEqual(_areas(self.ink, self.lines)[0], [])

    def test_what_is_no_print_is_left_alone(self):
        self.ink[600:700, 100:500] = 1  # a picture
        self.ink[720:722, 100:700] = 1  # a rule
        self.ink[750:890:12, 100:700:12] = 1  # specks
        self.assertEqual(_areas(self.ink, self.lines)[0], [])

    def test_a_strip_in_which_nothing_was_read_goes_by_the_pages_lines(self):
        strip = np.zeros((90, 900), np.uint8)
        _print(strip, 300, 40, 3)  # a running title above the columns
        areas, _ = _areas(strip, [], self.lines)
        self.assertEqual(len(areas), 1)
        self.assertTrue(areas[0].x <= 300 and areas[0].right >= 584 and areas[0].y <= 40 <= 60 <= areas[0].bottom,
                        areas)

    def test_a_page_in_which_nothing_was_read_gives_no_size_to_go_by(self):
        self.assertEqual(_areas(self.ink, [])[0], [])

    def test_a_part_with_few_lines_goes_by_the_page(self):
        large = [Line("title", Box(0, 0, 300, 90), [])]
        self.assertEqual(measure_line_height(large, large + self.lines), 30)
        self.assertEqual(measure_line_height(5 * large, large + self.lines), 90)


class ConfidentTest(unittest.TestCase):
    def test_doubtful_words_and_strokes_go(self):
        words = [Word(t, Box(0, 0, 10, 10), c) for t, c in (("|", 0.9), ("conferátur,", 0.92), ("q", 0.3))]
        self.assertEqual([ln.text for ln in keep_confident_lines([Line("l", Box(0, 0, 10, 10), words)])],
                         ["conferátur,"])

    def test_a_doubtful_word_stays_in_a_clear_line(self):
        words = [Word(t, Box(0, 0, 10, 10), c) for t, c in (("Dominica", 0.32), ("ii.", 0.95), ("Adventus.", 0.94))]
        self.assertEqual([ln.text for ln in keep_confident_lines([Line("l", Box(0, 0, 10, 10), words)])],
                         ["Dominica ii. Adventus."])
        self.assertEqual(keep_confident_lines([Line("l", Box(0, 0, 10, 10), words[:1])]), [])
        title = [Word(t, Box(0, 0, 10, 10), c) for t, c in (("Festa", 0.0), ("Junii.", 0.94))]
        self.assertEqual([ln.text for ln in keep_confident_lines([Line("l", Box(0, 0, 10, 10), title)])],
                         ["Festa Junii."])

    def test_noise_goes_whole(self):
        words = [Word(t, Box(0, 0, 10, 10), c) for t, c in (("Dg", 0.55), ("yii", 0.6), ("OSE", 0.4))]
        self.assertEqual(keep_confident_lines([Line("l", Box(0, 0, 10, 10), words)]), [])

    def test_a_clear_line_among_noise_stays(self):
        lines = [Line(t, Box(0, 0, 10, 10), [Word(t, Box(0, 0, 10, 10), c)])
                 for t, c in (("Adagio", 0.9), ("kltration", 0.1), ("1", 0.9), ("Jr-uſ", 0.5))]
        self.assertEqual([ln.text for ln in keep_confident_lines(lines)], ["Adagio"])


class AddLinesTest(unittest.TestCase):
    def setUp(self):
        self.left = (Box(100, 100, 300, 110), RegionType.TEXT, [_line("eins", 160, 100, 240),
                                                                _line("zwei", 100, 180, 300)])
        self.right = (Box(430, 100, 300, 110), RegionType.TEXT, [_line("drei", 430, 100, 300),
                                                                 _line("vier", 430, 180, 300)])

    def test_a_word_joins_its_line(self):
        got = add_lines([self.left, self.right], [[_line("am", 105, 101)]])
        self.assertEqual(_texts(got), [["am eins", "zwei"], ["drei", "vier"]])
        self.assertEqual(got[0][2][0].box.x, 105)

    def test_lines_above_a_column_come_before_it_not_after_a_block_across_both(self):
        column = (Box(100, 400, 300, 110), RegionType.TEXT, [_line("fünf", 100, 400, 300)])
        across = (Box(110, 60, 620, 500), RegionType.TEXT, [_line("drei", 430, 100, 300), _line("vier", 430, 180, 300)])
        got = add_lines([column, across], [[_line("eins", 60, 100, 100), _line("zwei", 60, 180, 100)]])
        self.assertEqual(_texts(got), [["eins", "zwei"], ["fünf"], ["drei", "vier"]])

    def test_a_gap_in_the_next_blocks_first_line_comes_before_the_end_of_a_block(self):
        gap = _line("ria", 100, 230, 50)
        gap.words.append(Word("amáre", Box(330, 230, 70, 30), 0.9))
        below = (Box(100, 230, 300, 30), RegionType.TEXT, [gap])
        got = add_lines([self.left, below], [[_line("discit", 160, 231, 150)]])
        self.assertEqual(_texts(got), [["eins", "zwei"], ["ria discit amáre"]])

    def test_leftovers_of_a_read_word_are_no_words(self):
        specks = Line("s", Box(170, 105, 180, 12), [
            Word("T", Box(170, 105, 9, 10), 0.8), Word("1r", Box(330, 105, 20, 12), 0.8)])
        got = add_lines([self.left, self.right], [[specks]])
        self.assertEqual(_texts(got), [["eins", "zwei"], ["drei", "vier"]])

    def test_a_word_goes_into_a_gap_of_its_line(self):
        gap = _line("eins", 100, 100, 300)
        gap.words = [Word("eins", Box(100, 100, 80, 30), 0.9), Word("acht", Box(320, 100, 80, 30), 0.9)]
        got = add_lines([(self.left[0], RegionType.TEXT, [gap, self.left[2][1]])], [[_line("vier", 200, 101, 90)]])
        self.assertEqual(_texts(got), [["eins vier acht", "zwei"]])

    def test_a_drop_cap_run_together_with_a_word_gives_way_to_the_word(self):
        lines = [_line("eins", 200, 100), _line("zwei", 300, 140), _line("drei", 100, 180), _line("vier", 100, 220)]
        lines[1].words.insert(0, Word("Hodur", Box(100, 95, 190, 80), 0.19))
        block = (Box(100, 95, 400, 160), RegionType.TEXT, lines)
        got = add_lines([block], [[_line("acht", 220, 140)]])
        self.assertEqual(_texts(got), [["eins", "acht zwei", "drei", "vier"]])
        self.assertEqual(_texts(add_lines([block], [[]])), [["eins", "Hodur zwei", "drei", "vier"]])  # nothing better

    def test_a_line_goes_between_the_blocks_lines(self):
        got = add_lines([self.left, self.right], [[_line("mitte", 435, 140, 290)]])
        self.assertEqual(_texts(got), [["eins", "zwei"], ["drei", "mitte", "vier"]])

    def test_a_line_apart_makes_a_block_beside_the_nearest_of_its_column(self):
        got = add_lines([self.left, self.right], [[_line("unten", 120, 290, 200)]])
        self.assertEqual(_texts(got), [["eins", "zwei"], ["unten"], ["drei", "vier"]])
        got = add_lines([self.left, self.right], [[_line("oben", 480, 20, 200)]])
        self.assertEqual(_texts(got), [["eins", "zwei"], ["oben"], ["drei", "vier"]])


if __name__ == "__main__":
    unittest.main()
