"""The book probe's choice between roman type and Fraktur."""

import unittest

from cassiodorus.shared.engines.book_probe import _choose_typeface
from cassiodorus.shared.text.language_identification import LanguageGuess


def guesses(latin: tuple[tuple[str, ...], float], fraktur: tuple[tuple[str, ...], float]) -> dict[str, LanguageGuess]:
    return {"Latin": LanguageGuess(*latin, 500), "Fraktur": LanguageGuess(*fraktur, 500)}


class TypefaceTest(unittest.TestCase):
    def test_the_more_confident_model_when_both_reads_are_language(self):
        both = guesses((("de",), 0.18), (("de",), 0.20))
        self.assertEqual(_choose_typeface(0.22, both), "Fraktur")
        self.assertEqual(_choose_typeface(-0.04, both), "Latin")

    def test_the_only_read_that_is_language(self):
        self.assertEqual(_choose_typeface(0.22, guesses((("fr",), 0.21), ((), 0.05))), "Latin")
        self.assertEqual(_choose_typeface(-0.01, guesses(((), 0.05), (("de",), 0.20))), "Fraktur")

    def test_chance_hits_of_function_words_do_not_decide(self):
        neither = guesses(((), 0.03), ((), 0.04))  # a Vietnamese book: both models drop its stacked marks
        self.assertEqual(_choose_typeface(-0.06, neither), "Latin")
        self.assertEqual(_choose_typeface(0.15, neither), "Fraktur")


if __name__ == "__main__":
    unittest.main()
