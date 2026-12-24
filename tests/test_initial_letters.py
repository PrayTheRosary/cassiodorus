"""Drop caps: which are prints of one design, and what letter they are."""

from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.shared.text.lexicon import fold_word
from cassiodorus.stages.complete_read.initial_letters import (_has_capital_after_caps, _letter_design,
                                                              assign_cap_letters, choose_cap_letter,
                                                              choose_design_letter, find_designs)
from cassiodorus.stages.special_blocks.find_initials import Cap, make_cap_picture

COUNTS = Counter({"quos": 150, "suos": 100, "tuos": 90, "fratres": 110, "deus": 300, "meus": 40, "in": 200,
                  "sequentia": 30})
LEXICONS = [frozenset({"quos", "suos", "tuos", "fratres", "deus", "meus", "nillo", "in", "sequentia"})]


def _print(letter: str, rng: np.random.Generator, beside: str = "") -> np.ndarray:
    """A worn print of a letter, 90 pixels tall, and the letter it may have caught."""
    img = np.zeros((110, 200), np.uint8)
    cv2.putText(img, letter, (10, 100), cv2.FONT_HERSHEY_TRIPLEX, 4.1, 255, 6)
    end = int(np.flatnonzero(img.any(axis=0))[-1])
    if beside:
        cv2.putText(img, beside, (end + 8, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.2, 255, 3)
    ink = (img > 0) & (rng.random(img.shape) > 0.1)
    ys, xs = np.nonzero(ink)
    return ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


class DesignTest(unittest.TestCase):
    def test_worn_prints_of_a_letter_are_one_design(self):
        rng = np.random.default_rng(1)
        letters = "DOPDOPDOPDOP"
        found = find_designs([make_cap_picture(_print(c, rng)) for c in letters], [2.0] * len(letters))
        self.assertEqual(sorted("".join(sorted({letters[i] for i in d.members})) for d in found), ["D", "O", "P"])
        self.assertEqual([len(d.members) for d in found], [4, 4, 4])

    def test_a_letter_in_another_size_is_another_design(self):
        rng = np.random.default_rng(2)
        found = find_designs([make_cap_picture(_print("D", rng)) for _ in range(4)], [2.0, 2.05, 3.5, 3.4])
        self.assertEqual(sorted(sorted(d.members) for d in found), [[0, 1], [2, 3]])

    def test_none(self):
        self.assertEqual(find_designs([], []), [])


class LetterTest(unittest.TestCase):
    def test_cap_letter(self):
        self.assertEqual(choose_cap_letter("Ratres:", (), COUNTS, LEXICONS), "F")  # only one letter makes a word
        self.assertEqual(choose_cap_letter("Eus,", (), COUNTS, LEXICONS), "D")  # far more often than "meus"
        self.assertEqual(choose_cap_letter("Uos", (), COUNTS, LEXICONS), "")  # quos, suos, tuos: too close...
        self.assertEqual(choose_cap_letter("Uos", ("Q",), COUNTS, LEXICONS), "Q")  # ...until the cap is read
        self.assertEqual(choose_cap_letter("illo", (), COUNTS, LEXICONS), "")  # in the word list, never in the book
        self.assertEqual(choose_cap_letter("—", (), COUNTS, LEXICONS), "")

    def test_a_design_is_the_letter_that_fits_all_its_words(self):
        counts = COUNTS + Counter({"quum": 20, "dum": 60, "sum": 60})
        self.assertEqual(choose_design_letter(["Uos", "Uum"], Counter(), 2, counts, LEXICONS), "Q")
        self.assertIsNone(choose_design_letter(["Uos"], Counter(), 2, counts, LEXICONS))

    def test_an_ornament_before_whole_words_is_no_letter(self):
        words = ["Sequentia"] * 20
        self.assertEqual(choose_design_letter(words, Counter({"E": 8, "B": 6, "L": 3}), 20, COUNTS, LEXICONS), "")

    def test_a_mixed_design_is_not_settled(self):
        self.assertIsNone(choose_design_letter(["Ratres", "Eus", "N", "Uos"], Counter({"E": 3, "B": 2}), 12, COUNTS,
                                               LEXICONS))

    def test_a_few_reads_alone_say_nothing(self):
        self.assertIsNone(choose_design_letter([], Counter({"T": 2}), 6, COUNTS, LEXICONS))
        self.assertIsNone(choose_design_letter([], Counter({"Q": 4, "G": 3, "C": 2}), 6, COUNTS, LEXICONS))
        self.assertEqual(choose_design_letter([], Counter({"M": 5}), 6, COUNTS, LEXICONS), "M")

    def test_fold(self):
        self.assertEqual(fold_word("Concéde"), "concede")
        self.assertEqual(fold_word("Chriſtus"), "christus")


class BookTest(unittest.TestCase):
    def test_a_misread_word_gets_the_letter_of_its_design(self):
        rng = np.random.default_rng(3)
        beside = ["Eus", "Eus", "Lus", "illo"]  # the last two lines were misread, or are not the cap's
        text = [Word(w, Box(300, 0, 50, 20)) for w in ["deus"] * 40 + ["meus"] * 5 + ["illo"] * 9]
        lines = [Line(f"l{i}", Box(200, 100 * i, 400, 40), [Word(w, Box(200, 100 * i, 80, 30))])
                 for i, w in enumerate(beside)]
        region = Region("r", RegionType.TEXT, Box(0, 0, 800, 900),
                        lines=[*lines, Line("t", Box(0, 800, 800, 40), text)])
        book = Book("b", "b", "b", pages=[Page(7, 800, 900, 300.0, PageImages("", "", ""), regions=[region])])
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (), 2.2, make_cap_picture(_print("D", rng)))
                for i in range(4)]
        got, done = assign_cap_letters(book,
                                       [*caps, Cap(7, Box(0, 0, 9, 9), None, (), 2.0,
                                                   make_cap_picture(_print("O", rng)))], LEXICONS)
        self.assertEqual([ln.initial for ln in got.pages[0].regions[0].lines], ["D", "D", "D", "D", ""])
        self.assertEqual(done, 4)
        self.assertEqual([(i.letter.text, i.line_id) for i in got.pages[0].initials],
                         [("D", f"l{i}") for i in range(4)])  # the single O stays a picture
        self.assertEqual(len({i.letter.cluster_id for i in got.pages[0].initials}), 1)

    def test_a_letter_read_from_the_initial_too_goes(self):
        rng = np.random.default_rng(3)
        cases = [("PReces", "Reces", "Preces"), ("PRæsta,", "Ræsta,", "Præsta,"),  # not printed elsewhere: two capitals
                 ("Pax", "ax", "Pax"), ("Reces", "Reces", "Preces"), ("Porro", "orro", "Porro"),
                 ("Papa", "Papa", "Ppapa"),  # not known either way: it stays
                 ("Pastor", "astor", "Pastor"),  # in the word list alone
                 *[("Reces", "Reces", "Preces"), ("Ax", "Ax", "Pax")] * 4]
        text = [Word(w, Box(300, 0, 50, 20)) for w in ["preces"] * 9 + ["pax"] * 5 + ["porro"] * 5]
        lines = [Line(f"l{i}", Box(200, 100 * i, 400, 40),
                      [Word(read, Box(200, 100 * i, 10 * len(read), 30),
                            glyphs=[Glyph(c, Box(200 + 10 * k, 100 * i, 10, 30)) for k, c in enumerate(read)])])
                 for i, (read, _, _) in enumerate(cases)]
        region = Region("r", RegionType.TEXT, Box(0, 0, 800, 900),
                        lines=[*lines, Line("t", Box(0, 800, 800, 40), text)])
        book = Book("b", "b", "b", pages=[Page(7, 800, 900, 300.0, PageImages("", "", ""), regions=[region])])
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", ("P",), 2.2, make_cap_picture(_print("P", rng)))
                for i in range(len(cases))]
        got = assign_cap_letters(book, caps, [*LEXICONS, frozenset({"pastor"})])[0].pages[0].regions[0].lines[:-1]
        self.assertEqual([ln.initial for ln in got], ["P"] * len(cases))
        self.assertEqual([(ln.words[0].text, ln.text) for ln in got], [case[1:] for case in cases])
        self.assertEqual("".join(g.text for g in got[0].words[0].glyphs), "Reces")
        self.assertEqual(got[0].words[0].glyphs[0].box, Box(200, 0, 20, 30))  # its ink was the next letter's

    def test_a_cap_read_into_its_word_is_known_without_other_prints(self):
        rng = np.random.default_rng(3)
        words = [Word(text, Box(200, 100 * i, 80, 30), glyphs=[Glyph(c, Box(200 + 20 * k, 100 * i, 20, 30))
                                                               for k, c in enumerate(text)])
                 for i, text in enumerate(("DEus", "Meus"))]
        text = [Word(w, Box(300, 0, 50, 20)) for w in ["deus"] * 9 + ["meus"] * 9]
        region = Region("r", RegionType.TEXT, Box(0, 0, 800, 900),
                        lines=[*(Line(f"l{i}", word.box, [word]) for i, word in enumerate(words)),
                               Line("t", Box(0, 800, 800, 40), text)])
        book = Book("b", "b", "b", pages=[Page(7, 800, 900, 300.0, PageImages("", "", ""), regions=[region])])
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (), 2.2, make_cap_picture(_print(shape, rng)))
                for i, shape in enumerate("DS")]
        got = assign_cap_letters(book, caps, LEXICONS)[0].pages[0].regions[0].lines[:2]
        self.assertEqual([(ln.initial, ln.words[0].text) for ln in got], [("D", "Eus"), ("", "Meus")])

    def test_reads_of_the_cap_that_agree_say_more_than_the_letter_in_the_word(self):
        """ "TRuctávit", which the book prints nowhere else, beside an ornate E."""
        rng = np.random.default_rng(3)
        for hints, lexicon, letter in ((("E", "I", "E"), (), "E"), (("E", "I"), (), "T"), ((), (), "T"),
                                       (("Ə", "Ə"), (), "T"), (("E", "E"), ("tructavit",), "T")):
            box = Box(200, 0, 160, 30)
            word = Word("TRuctávit", box, glyphs=[Glyph(c, Box(200 + 18 * k, 0, 18, 30))
                                                  for k, c in enumerate("TRuctávit")])
            region = Region("r", RegionType.TEXT, Box(0, 0, 800, 900), lines=[Line("l", box, [word])])
            book = Book("b", "b", "b", pages=[Page(7, 800, 900, 300.0, PageImages("", "", ""), regions=[region])])
            cap = Cap(7, Box(100, 0, 80, 90), "l", hints, 2.2, make_cap_picture(_print("E", rng)))
            line = assign_cap_letters(book, [cap], [frozenset(lexicon)])[0].pages[0].regions[0].lines[0]
            self.assertEqual((line.initial, line.words[0].text), (letter, "Ructávit"), hints)

    def test_a_capital_without_ink_in_the_line_is_the_caps(self):
        """The second reader reads the whole word beside a cap, whose letter then gets a sliver or shared ink."""
        rng = np.random.default_rng(3)
        reads = [("Quod", [(200, 1), (201, 20), (221, 20), (241, 20)], "Q", ("Q", "uod")),
                 ("Nunc", [(200, 13), (213, 14), (200, 57), (257, 23)], "N", ("N", "unc")),
                 ("Vix", [(200, 2), (202, 9), (211, 20)], "V", ("V", "ix")),  # not printed elsewhere
                 ("Meus", [(200, 25), (222, 20), (242, 20), (262, 20)], "S", ("", "Meus")),  # it has ink of its own
                 ("ratio", [(200, 1), (201, 10), (211, 10), (221, 10), (231, 20)], "O", ("", "ratio")),
                 ("Cratia", [(200, 1), (201, 10), (211, 10), (221, 10), (231, 10), (241, 20)], "G", ("G", "ratia")),
                 *[("ratia", [(200 + 20 * k, 20) for k in range(5)], "G", ("G", "ratia"))] * 4]
        lines = []
        for i, (text, spans, _, _) in enumerate(reads):
            glyphs = [Glyph(c, Box(x, 100 * i, w, 30)) for c, (x, w) in zip(text, spans)]
            box = Box(200, 100 * i, 90, 30)
            lines.append(Line(f"l{i}", box, [Word(text, box, glyphs=glyphs)]))
        printed = Line("t", Box(0, 990, 800, 40), [Word(w, Box(300, 990, 50, 20))
                                                   for w in "quod nunc meus ratio gratia".split() * 9])
        region = Region("r", RegionType.TEXT, Box(0, 0, 800, 1100), lines=[*lines, printed])
        book = Book("b", "b", "b", pages=[Page(7, 800, 1100, 300.0, PageImages("", "", ""), regions=[region])])
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (), 2.2, make_cap_picture(_print(shape, rng)))
                for i, (_, _, shape, _) in enumerate(reads)]
        got = assign_cap_letters(book, caps, [])[0].pages[0].regions[0].lines[:-1]
        self.assertEqual([(ln.initial, ln.words[0].text) for ln in got], [case[3] for case in reads])

    def test_a_capital_much_narrower_than_the_books_is_the_caps(self):
        """The reader halved the ink of the letter after the cap to give the cap's letter some."""
        rng = np.random.default_rng(3)

        def build_line(line_id: str, y: int, text: str, capital_width: int, height: int = 30) -> Line:
            xs = [200, *(200 + capital_width + 14 * k for k in range(len(text)))]
            glyphs = [Glyph(c, Box(xs[k], y, xs[k + 1] - xs[k], height)) for k, c in enumerate(text)]
            box = Box(200, y, xs[-1] - 200, height)
            return Line(line_id, box, [Word(text, box, glyphs=glyphs)])

        def letter(printed_widths: tuple[int, ...]) -> list[tuple[str, str]]:
            beside = [build_line(f"l{n}", 100 * n, text, width) for n, (text, width) in enumerate(
                (("Dico", 13), ("Dico", 24), ("In", 7), ("Dudum", 13),  # "Dudum" is printed only here
                 *[("ico", 24)] * 3))]
            printed = [build_line(f"t{n}", 700 + 40 * n, text, width) for n, (text, width) in enumerate(
                [("Dico", width) for width in printed_widths] + [("In", 13)] * 9)]
            region = Region("r", RegionType.TEXT, Box(0, 0, 800, 1400), lines=[*beside, *printed])
            book = Book("b", "b", "b", pages=[Page(7, 800, 1400, 300.0, PageImages("", "", ""), regions=[region])])
            caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (), 2.2, make_cap_picture(_print(shape, rng)))
                    for i, shape in enumerate("DSIDMMM")]
            lines = assign_cap_letters(book, caps, [])[0].pages[0].regions[0].lines[:4]
            return [(line.initial, line.words[0].text) for line in lines]

        self.assertEqual(letter((26,) * 9), [("D", "ico"), ("", "Dico"), ("I", "n"), ("D", "udum")])
        self.assertEqual(letter((14,) * 9)[0], ("", "Dico"))  # the book's D is as narrow
        self.assertEqual(letter((26,) * 4)[0], ("", "Dico"))  # too few to know how wide it is

    def test_a_capital_that_shares_the_next_letters_width_or_lies_in_the_cap_is_the_caps(self):
        """Narrow letters: half an "a" is as wide as a "J"."""
        rng = np.random.default_rng(3)

        def build_line(line_id: str, y: int, text: str, x: int, widths: tuple[int, ...]) -> Line:
            glyphs = []
            for letter, width in zip(text, widths):
                glyphs.append(Glyph(letter, Box(x, y, width, 30)))
                x += width
            box = Box(glyphs[0].box.x, y, x - glyphs[0].box.x, 30)
            return Line(line_id, box, [Word(text, box, glyphs=glyphs)])

        def letter(text: str, x: int, widths: tuple[int, ...]) -> tuple[str, str]:
            beside = [build_line("l0", 0, text, x, widths),
                      *(build_line(f"l{n}", 100 * n, "am", 200, (24, 36)) for n in (1, 2, 3))]
            elsewhere = [build_line(f"t{n}", 500 + 40 * n, "Jam", 200, (15, 24, 36)) for n in range(9)]
            region = Region("r", RegionType.TEXT, Box(0, 0, 800, 1000), lines=[*beside, *elsewhere])
            book = Book("b", "b", "b", pages=[Page(7, 800, 1000, 300.0, PageImages("", "", ""), regions=[region])])
            caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (), 2.2, make_cap_picture(_print(shape, rng)))
                    for i, shape in enumerate("JMMM")]
            line = assign_cap_letters(book, caps, [])[0].pages[0].regions[0].lines[0]
            return line.initial, line.words[0].text

        self.assertEqual(letter("Jam", 200, (12, 12, 36)), ("J", "am"))
        self.assertEqual(letter("Jam", 200, (15, 24, 36)), ("", "Jam"))  # both have their own width
        self.assertEqual(letter("Jam", 158, (40, 24, 36)), ("J", "am"))  # drawn in the cap's own box
        self.assertEqual(letter("Jam", 178, (40, 24, 36)), ("", "Jam"))  # it only reaches into it

    def test_a_narrow_capital_is_the_lines_where_the_book_sets_one_after_a_cap(self):
        """ "PRæsta": the cap touched the R and took some of its ink with it."""
        widths = {"R": 0.9}

        def build_book(first_words: list[tuple[str, int]], capital_x: int = 200) -> Book:
            lines = [Line(f"l{i}", Box(200, 100 * i, 90, 30), [Word(text, Box(200, 100 * i, 90, 30), glyphs=[
                Glyph(c, Box(200 + width + 14 * (k - 1) if k else capital_x, 100 * i, 14 if k else width, 30))
                for k, c in enumerate(text)])]) for i, (text, width) in enumerate(first_words)]
            region = Region("r", RegionType.TEXT, Box(0, 0, 800, 900), lines=lines)
            return Book("b", "b", "b", pages=[Page(7, 800, 900, 300.0, PageImages("", "", ""), regions=[region])])

        beside = {(7, f"l{i}"): Box(100, 100 * i, 80, 90) for i in range(4)}
        for first_words, expected in (([("Ræsta", 12), ("Reces", 27), ("Regem", 26)], True),
                                      ([("Regem", 12), ("Rogo", 13), ("eus", 14)], False)):
            self.assertEqual(_has_capital_after_caps(build_book(first_words), beside, widths), expected)
        other_words = [*[("Rogo", 27)] * 5, *[("preces", 14), ("fratres", 14), ("deus", 14)] * 9]
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (), 2.2, make_cap_picture(
            _print(shape, np.random.default_rng(3)))) for i, shape in enumerate("PFD")]
        for r_width, capital_x in ((12, 200), (2, 200), (20, 165)):  # narrow, without ink, in the cap's box
            book = build_book([("Reces", r_width), ("Ratres", 27), ("Eus", 26), *other_words])
            first_line = build_book([("Reces", r_width)], capital_x).pages[0].regions[0].lines[0]
            region = book.pages[0].regions[0]
            book = replace(book, pages=[replace(book.pages[0], regions=[replace(region, lines=[first_line,
                                                                                               *region.lines[1:]])])])
            lines = assign_cap_letters(book, caps, [])[0].pages[0].regions[0].lines[:3]
            self.assertEqual([(ln.initial, ln.words[0].text) for ln in lines],
                             [("P", "Reces"), ("F", "Ratres"), ("D", "Eus")])

    def test_different_letters_in_frames_alike_get_their_own(self):
        """A design of ornate initials holds E, F and P; one misread word, however often it comes, does not make one."""
        words = ["go", "cce", "t", "ratres", "aulus", "etrus", "ilii", "nix"]
        counts = Counter({word: 9 for word in ("ego", "ecce", "et", "fratres", "paulus", "petrus", "filii")})

        def letter(own_letters: list[str] | str, words: list[str]) -> str:
            letters = _letter_design("E", dict(enumerate(own_letters)), words, counts, [])
            return "".join(letters[i] or "-" for i in range(len(words)))

        self.assertEqual(letter(["E", "E", "E", "F", "P", "P", "F", ""], words), "EEEFPPF-")
        self.assertEqual(letter("EEEFFFFF", ["go", "cce", "t", *["ratres"] * 5]), "E" * 8)
        # the reader read the initial with the word
        self.assertEqual(letter("GGGGFPPF", ["Ecce", *["Ego"] * 3, "ratres", "aulus", "etrus", "ilii"]), "EEEEFPPF")

    def test_the_letters_of_a_mixed_design_are_prints_of_different_letters(self):
        rng = np.random.default_rng(3)
        first_words = ["go", "cce", "t", "ratres", "ilii", "elix", "aulus", "etrus"]
        lines = [Line(f"l{i}", Box(200, 100 * i, 90, 30), [Word(text, Box(200, 100 * i, 90, 30))])
                 for i, text in enumerate(first_words)]
        printed = Line("t", Box(0, 990, 800, 40), [Word(w, Box(300, 990, 50, 20)) for w in (
            "ego ecce et fratres filii felix paulus petrus".split() * 9)])
        region = Region("r", RegionType.TEXT, Box(0, 0, 800, 1100), lines=[*lines, printed])
        book = Book("b", "b", "b", pages=[Page(7, 800, 1100, 300.0, PageImages("", "", ""), regions=[region])])
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", ("E",), 2.2, make_cap_picture(_print("E", rng)))
                for i in range(len(first_words))]
        page = assign_cap_letters(book, caps, [])[0].pages[0]
        self.assertEqual("".join(line.initial for line in page.regions[0].lines[:-1]), "EEEFFFPP")
        prints = {(initial.letter.text, initial.letter.cluster_id) for initial in page.initials}
        self.assertEqual({letter for letter, _ in prints}, {"E", "F"})  # of the P there are too few for a font
        self.assertEqual(len({design for _, design in prints}), 2)

    def _letter_lines(self, printed: str, first_words: list[str], lines_above: list[str], letter: str) -> list[Line]:
        """The lines beside prints of one initial, with the words above them, after lettering in a book that prints the
        words of `printed` nine times."""
        rng = np.random.default_rng(3)

        def build_line(line_id: str, y: int, text: str) -> Line:
            glyphs = [Glyph(c, Box(200 + 20 * k, y, 20, 30)) for k, c in enumerate(text)]
            box = Box(200, y, 20 * len(text), 30)
            return Line(line_id, box, [Word(text, box, glyphs=glyphs)])

        lines = [build_line(f"l{i}", 100 * i + 40, text) for i, text in enumerate(first_words)]
        above = [build_line(f"a{i}", 100 * i, text) for i, text in enumerate(lines_above)]
        text = Line("t", Box(0, 990, 800, 40), [Word(w, Box(300, 990, 50, 20)) for w in printed.split() * 9])
        region = Region("r", RegionType.TEXT, Box(0, 0, 800, 1100), lines=[*lines, *above, text])
        book = Book("b", "b", "b", pages=[Page(7, 800, 1100, 300.0, PageImages("", "", ""), regions=[region])])
        caps = [Cap(7, Box(100, 100 * i, 80, 90), f"l{i}", (letter,), 2.2, make_cap_picture(_print(letter, rng)),
                    f"a{i}" if i < len(above) else None) for i in range(len(lines))]
        return assign_cap_letters(book, caps, [])[0].pages[0].regions[0].lines

    def test_a_cap_belongs_to_the_line_above_when_only_that_makes_a_word(self):
        lines = self._letter_lines("sederunt salve sancti introitus adversum",
                                   ["advérsum", "Alve", "Ignótum", "Ancti"], ["Edérunt", "Edérunt", "Intróitus"], "S")
        self.assertEqual({ln.id for ln in lines if ln.initial}, {"a0", "l1", "l2", "l3"})

    def test_a_capital_that_went_with_the_cap_is_restored(self):
        cases = [("dica", "Udica"), ("lléctus,", "Iléctus,"),  # lost; read as a small l
                 ("esu", "esu"), ("Uxor", "Uxor"),  # a small letter that belongs there; a capital that is there
                 ("ta", "ta"),  # too short to tell
                 ("orro", "orro")]  # two capitals would do
        lines = self._letter_lines("judica jilectus jesu jresu jluxor jata jporro jborro",
                                   [read for read, _ in cases], [], "J")
        self.assertEqual([ln.words[0].text for ln in lines[:len(cases)]], [text for _, text in cases])
        restored, replaced = lines[0].words[0], lines[1].words[0]
        self.assertEqual("".join(g.text for g in restored.glyphs), "Udica")
        self.assertEqual((restored.glyphs[0].box, restored.box), (Box(176, 40, 24, 30), Box(176, 40, 104, 30)))
        self.assertEqual(replaced.box, Box(200, 140, 160, 30))


if __name__ == "__main__":
    unittest.main()
