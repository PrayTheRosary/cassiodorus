"""Bold is heavier than the book's words are among themselves (font_loop/bold_words.py)."""

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Line, Word
from cassiodorus.stages.font_loop.bold_words import find_bold_words


class Print:
    """A book's lines, each word with the weight it is given."""

    def __init__(self, spread: float = 0.045) -> None:
        self.pages: list[list[Line]] = []
        self.weights: dict[int, float] = {}
        self.sizes: dict[int, int] = {}
        self.random = np.random.default_rng(3)
        self.spread = spread

    def add_plain_page(self, line_count: int = 40, weight: float = 0.17) -> None:
        self.pages.append([])
        for _ in range(line_count):
            self.add_line("eorum adversum lectio versus", weight * self.random.normal(1, self.spread, 4))

    def add_line(self, text: str, weights, size: int = 0) -> Line:
        """A line; words of fewer than three letters are not measured."""
        words = [Word(part, Box(0, 0, 10, 10)) for part in text.split()]
        for word, weight in zip(words, np.broadcast_to(weights, len(words))):
            self.sizes[id(word)] = size
            if len(word.text) >= 3:
                self.weights[id(word)] = float(weight)
        line = Line(f"l{len(self.sizes)}", Box(0, 0, 10, 10), words)
        self.pages[-1].append(line)
        return line

    def find(self, min_words: float = 20) -> set[int]:
        return find_bold_words(self.pages, self.weights, self.sizes, min_words)


def _get_ids(*lines: Line) -> set[int]:
    return {id(word) for line in lines for word in line.words}


class BoldWordsTest(unittest.TestCase):
    def test_a_mild_bold_is_found_with_the_short_words_beside_it(self):
        book = Print()
        for _ in range(6):
            book.add_plain_page()
        heading = book.add_line("Ad Vesperas II.", 0.17 * 1.24)
        name = book.add_line("S. Timothei Episc. et Mart.", [0, 0.17 * 1.26, 0.17, 0, 0.17])
        self.assertEqual(book.find(), _get_ids(heading) | {id(word) for word in name.words[:2]})

    def test_the_same_weight_is_not_bold_in_an_uneven_print(self):
        book = Print(spread=0.09)
        for _ in range(6):
            book.add_plain_page()
        book.add_line("Ad Vesperas II.", 0.17 * 1.24)
        self.assertEqual(book.find(), set())

    def test_a_short_word_alone_is_not_bold(self):
        book = Print()
        for _ in range(3):
            book.add_plain_page()
        book.add_line("eorum quia adversum", [0.17, 0.17 * 1.3, 0.17])
        self.assertEqual(book.find(), set())

    def test_paler_headings_are_bold_where_the_book_has_bold_ones(self):
        for bold_count, is_found in ((30, True), (5, False)):
            book = Print()
            for _ in range(6):
                book.add_plain_page()
            for _ in range(bold_count):
                book.add_line("Matutinum.", 0.17 * 1.26)
            pale = book.add_line("Ad Tertiam.", 0.17 * 1.15)
            self.assertEqual(_get_ids(pale) <= book.find(), is_found)

    def test_a_heavily_inked_page_is_not_bold_but_a_page_of_bold_type_is(self):
        book = Print()
        for _ in range(4):
            book.add_plain_page()
        book.add_plain_page(weight=0.17 * 1.25)
        self.assertEqual(book.find(), set())
        book.add_plain_page(weight=0.17 * 2)
        self.assertEqual(book.find(), _get_ids(*book.pages[-1]))

    def test_each_size_and_kind_of_word_has_its_own_weight(self):
        book = Print()
        book.add_plain_page(100)
        for n in range(40):
            book.add_line("minora verba", 0.17 * (1.45 + 0.01 * (n % 3)), size=1)
            book.add_line("MDCXXXI. CAPITULUM", 0.17 * (1.3 + 0.01 * (n % 3)))
        self.assertEqual(book.find(), set())

    def test_nothing_measured(self):
        self.assertEqual(find_bold_words([[]], {}, {}, 20), set())


if __name__ == "__main__":
    unittest.main()
