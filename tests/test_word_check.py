"""The word check: which readings are asked about, which wins, and how a word is changed; learning confusions."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cassiodorus.offline.training import count_confusions as learning
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Book, Box, Font, Glyph, Line, Page, PageImages, Reading, Region, RegionType,
                                      TextStyle, Word, find_enclosing_box)
from cassiodorus.stages.font_loop import word_check
from cassiodorus.stages.font_loop.letter_confusions import CONFUSIONS_BY_SCRIPT, list_confusions
from cassiodorus.stages.font_loop.glyph_clusters import build_font_loop_parts
from cassiodorus.stages.font_loop.loop_control import (ClusterChanges, LabelPolicy, LabelChanges, LineMatch,
                                                       FontLoopParts,
                                                        run_font_loop)
from cassiodorus.stages.font_loop.word_check import (FontWordChecker, LikelierReadings, choose_reading,
                                                     can_replace_second, is_first_reading_printed,
                                                          set_word)

EM = 60  # pixels
XHEIGHT = -ImageFont.load_default(200).getbbox("x", anchor="ls")[1] / 200  # of the tests' font; rebuilt ones have 0.46
PAIRS = [("c", "e"), ("c", "c'"), ("a", "si"), ("l", "I")]


def _font_file(folder: str) -> str:
    """Pillow's own font as a file: the tests need one, whichever the machine has."""
    path = Path(folder) / "font.ttf"
    source = ImageFont.load_default(40).path
    path.write_bytes(source.getvalue() if hasattr(source, "getvalue") else Path(source).read_bytes())
    return str(path)


def _word(text: str, x: float, baseline: int, font, confidence: float) -> Word:
    glyphs = []
    for i, c in enumerate(text):
        x0, x1 = x + font.getlength(text[:i]), x + font.getlength(text[:i + 1])
        top = baseline + font.getbbox(c, anchor="ls")[1]
        glyphs.append(Glyph(c, Box(round(x0), top, max(round(x1 - x0), 1), baseline - top), confidence, origin=x0,
                            baseline=baseline))
    return Word(text, find_enclosing_box([g.box for g in glyphs]), confidence, glyphs=glyphs)


class ReadingsTest(unittest.TestCase):
    def readings(self, counts, listed=(), apostrophe="'"):
        return LikelierReadings(Counter(counts), lambda w: w in listed, PAIRS, apostrophe)

    def test_a_word_the_book_prints_far_more_often_is_asked_about(self):
        self.assertEqual(self.readings({"et": 30, "ct": 2}).find_likelier("ct"), (("et", 30, 30.5 / 1.5),))

    def test_a_word_printed_about_as_often_is_not(self):
        self.assertEqual(self.readings({"et": 5, "ct": 4}).find_likelier("ct"), ())

    def test_a_listed_word_stands_against_one_nobody_knows(self):
        self.assertEqual(self.readings({"clef": 1}, {"elef"}).find_likelier("clef"), (("elef", 1, 3.0),))
        self.assertEqual(self.readings({"clef": 1}, {"elef", "clef"}).find_likelier("clef"), ())

    def test_a_letter_by_itself_is_left_alone(self):
        self.assertEqual(self.readings({"si": 50}).find_likelier("a"), ())
        self.assertEqual(self.readings({"si": 50}).find_likelier("a,"), ())

    def test_a_number_stays_a_number_and_a_word_loses_its_digit(self):
        pairs = [("1", "I"), ("1", "i"), ("S", "s")]
        readings = LikelierReadings(Counter({"is": 50, "il": 50}), lambda w: False, pairs)
        self.assertEqual(readings.find_likelier("41S."), ())
        self.assertEqual(readings.find_likelier("1l"), (("Il", 50, 101.0), ("il", 50, 101.0)))

    def test_a_lost_apostrophe_is_the_books_own(self):
        counts = {"c'est": 9, "cest": 1}
        self.assertEqual(self.readings(counts, apostrophe="’").find_likelier("cest"), (("c’est", 9, 19.0),))

    def test_a_change_of_case_alone_is_not_asked_about(self):
        self.assertEqual(self.readings({"il": 50}).find_likelier("ll"), (("Il", 50, 101.0),))
        self.assertEqual(self.readings({"il": 50}).find_likelier("il"), ())


    def test_where_a_hairline_was_lost(self):
        readings = self.readings({}, {"diebus", "tunc", "tune", "cum", "compliment"})
        for text, other, ratio, expected in (
                ("dicbus,", "diebus,", 3.0, True), ("diebus", "dicbus", 90.0, False),  # one of them is a word
                ("Hiekleton", "Hickleton", 5.0, True),  # neither is, but the book has the other one more often
                ("Telesphori", "Tclesphori", 3.0, False),  # each is printed once
                ("tune", "tunc", 90.0, False),  # both are
                ("ct", "et", 90.0, False),  # too short
                ("cumpliment", "compliment", 90.0, False)):  # other letters
            self.assertEqual(readings.is_lost_hairline(text, other, ratio), expected, text)


class ChoiceTest(unittest.TestCase):
    def choose(self, confidence, own, other, likelier=3.0, readings=("ct", "et")):
        return choose_reading(confidence, readings, [own, other], [(20, likelier, False)])

    def test_a_doubtful_word_changes_for_a_clearly_nearer_reading(self):
        self.assertEqual(self.choose(0.7, 0.40, 0.37), 0)
        self.assertIsNone(self.choose(0.7, 0.40, 0.39))

    def test_a_confident_word_needs_more_and_a_certain_one_never_changes(self):
        self.assertIsNone(self.choose(0.92, 0.40, 0.37))
        self.assertEqual(self.choose(0.92, 0.40, 0.35), 0)
        self.assertIsNone(self.choose(0.97, 0.40, 0.10))

    def test_the_likelier_the_reading_the_less_it_needs_but_never_a_worse_fit(self):
        self.assertEqual(self.choose(0.7, 0.40, 0.39, likelier=30.0), 0)
        self.assertIsNone(self.choose(0.7, 0.40, 0.41, likelier=3000.0))

    def test_an_accent_is_not_lightly_taken_away(self):
        self.assertIsNone(self.choose(0.7, 0.40, 0.36, 300.0, ("cêra", "cera")))
        self.assertEqual(self.choose(0.7, 0.40, 0.31, 300.0, ("cêra", "cera")), 0)
        self.assertEqual(self.choose(0.7, 0.40, 0.39, 300.0, ("cera", "cêra")), 0)

    def test_where_a_hairline_was_lost_the_likelier_word_is_taken_however_sure_the_reader_was(self):
        def choose(other_distance, is_lost_hairline=True):
            return choose_reading(0.99, ("Epise", "Episc"), [0.40, other_distance], [(22, 4.0, is_lost_hairline)])

        self.assertEqual(choose(0.43), 0)
        self.assertIsNone(choose(0.46))
        self.assertIsNone(choose(0.39, is_lost_hairline=False))

    def test_between_two_near_readings_the_commoner_wins(self):
        self.assertEqual(choose_reading(0.7, ("tut", "tat", "tot"), [0.40, 0.30, 0.31],
                                        [(2, 3.0, False), (200, 300.0, False)]), 1)


class FirstReaderTest(unittest.TestCase):
    """The first reader's word against the second's: distances begin with the second's."""

    def prefers(self, first: str, second: str, nearer: float, listed=()) -> bool:
        return is_first_reading_printed(first, second, [0.2, 0.2 * (1 - nearer)], lambda w: w in listed)

    def test_an_accent_or_a_figure_that_the_ink_shows(self):
        for first, second in (("venç", "venc"), ("l'éther", "l'êther"), ("Łut,", "Lut,"), ("1.", "l."), ("4", "A")):
            self.assertTrue(self.prefers(first, second, 0.2), first)
            self.assertFalse(self.prefers(first, second, 0.02), first)
        self.assertFalse(self.prefers("venc", "venç", 0.2))  # the first reader loses accents more often still

    def test_other_letters_need_the_word_lists(self):
        listed = {"cloaks", "the", "tie"}
        self.assertTrue(self.prefers("cloaks,", "eloaks,", -0.05, listed))
        self.assertFalse(self.prefers("cloaks,", "eloaks,", -0.3, listed))
        self.assertFalse(self.prefers("tie", "the", 0.3, listed))
        self.assertFalse(self.prefers("npon", "npou", 0.3, listed))
        self.assertFalse(self.prefers("end.", "end,", 0.5, {"end"}))

    def test_only_a_sure_and_whole_word_is_asked_about(self):
        glyphs = [Glyph(c, Box(10 * i, 0, 10, 20)) for i, c in enumerate("eloaks")]
        word = Word("eloaks", Box(0, 0, 60, 20), glyphs=glyphs)
        self.assertTrue(can_replace_second(Reading("cloaks", 0.9), word))
        for text, confidence in (("cloaks", 0.5), ("clo aks", 0.9), ("oaks", 0.9)):
            self.assertFalse(can_replace_second(Reading(text, confidence), word), text)


class SetWordTest(unittest.TestCase):
    def setUp(self):
        self.font = ImageFont.load_default(EM)

    def change(self, before, after):
        word = _word(before, 100, 200, self.font, 0.8)
        kept = {id(g) for g in word.glyphs}
        done = set_word(word, after, lambda t: self.font.getlength(t) / EM, EM)
        return word, kept, done

    def test_letters_take_the_place_of_those_they_replace(self):
        word, kept, done = self.change("wom", "worn")
        self.assertTrue(done)
        self.assertEqual((word.text, "".join(g.text for g in word.glyphs)), ("worn", "worn"))
        self.assertEqual([id(g) in kept for g in word.glyphs], [True, True, False, False])
        r, n = word.glyphs[2:]
        self.assertEqual(r.box.right, n.box.x)
        self.assertLess(r.box.w, n.box.w)
        for i, g in enumerate(word.glyphs):
            self.assertAlmostEqual(g.origin, 100 + self.font.getlength("worn"[:i]), delta=1.5)

    def test_a_letter_can_be_put_in_or_taken_out(self):
        for before, after in (("cest", "c'est"), ("est", "l'est"), ("cette", "cett"), ("ab", "abc")):
            word, _, done = self.change(before, after)
            self.assertTrue(done, after)
            self.assertEqual("".join(g.text for g in word.glyphs), after)
            self.assertEqual(sorted(g.origin for g in word.glyphs), [g.origin for g in word.glyphs])

    def test_a_word_its_glyphs_do_not_spell_is_left_alone(self):
        word = _word("ct", 0, 100, self.font, 0.8)
        word.text = "cts"
        self.assertFalse(set_word(word, "ets", lambda t: 1.0, EM))
        self.assertEqual(word.text, "cts")


class CheckTest(unittest.TestCase):
    def run_check(self, printed: list[str], read: list[str], confidence: float = 0.7, pages: int = 1, workers: int = 1,
                  first: dict[int, str] | None = None):
        """A page printed with some words and read as others, some of them otherwise by the first reader; returns the
        text after the check, and the checker."""
        with tempfile.TemporaryDirectory() as folder:
            path = _font_file(folder)
            font = ImageFont.truetype(path, EM)
            made = []
            for n in range(pages):
                image = Image.new("L", (1600, 80 * (len(printed) // 8 + 2)), 235)
                draw, lines = ImageDraw.Draw(image), []
                for k in range(0, len(printed), 8):
                    baseline, x, found = 80 + 10 * k, 60, []
                    for p, r in zip(printed[k:k + 8], read[k:k + 8]):
                        draw.text((x, baseline), p, font=font, fill=30, anchor="ls")
                        found.append(_word(r, x, baseline, font, confidence if p != r else 0.99))
                        if (n_word := k + len(found) - 1) in (first or {}):
                            found[-1].first = Reading(first[n_word], 0.9)
                        x += font.getlength(p) + 25
                    lines.append(Line(f"l{k}", find_enclosing_box([w.box for w in found]), found))
                noise = np.random.default_rng(n).normal(0, 6, (image.height, image.width))
                gray = np.clip(cv2.GaussianBlur(np.asarray(image, np.float32), (0, 0), 1.2) + noise, 0, 255)
                cv2.imwrite(f"{folder}/{n}.png", gray.astype(np.uint8))
                made.append(Page(n, image.width, image.height, 300, PageImages("", f"{n}.png"), regions=[
                    Region("r", RegionType.TEXT, Box(0, 0, image.width, image.height), lines)]))
            book = Book("b", "x.pdf", "0", pages=made, styles=[TextStyle("s0", font_id="f")])
            checker = FontWordChecker(workers)
            with (mock.patch.object(word_check, "list_confusions", lambda script: PAIRS),
                  mock.patch.object(word_check, "XHEIGHT_EM", XHEIGHT)):
                checker.check(book, [Font("f", "x", "s0", path="font.ttf")], Workspace(Path(folder)))
            return [w.text for p in book.pages for r in p.regions for ln in r.lines for w in ln.words], checker

    def test_a_misread_word_is_put_right(self):
        text = ["et", "le", "roi", "et", "la", "reine", "et", "nous"] * 2
        after, checker = self.run_check(text, ["ct", *text[1:]])
        self.assertEqual(after, text)
        self.assertEqual(checker.changes, [(0, "ct", "et")])

    def test_a_sure_word_is_asked_about_only_for_a_lost_hairline(self):
        text = ["reine", "le", "roi", "reine", "la", "reine", "et", "nous"] * 2
        read = ["reinc", *text[1:]]  # a printed e that nearly looks like a c
        for listed, expected in (({"reine", "le"}, text), ({"le"}, text), ({"reinc"}, read),
                                 ({"reine", "reinc"}, read)):
            is_listed = mock.Mock(return_value=listed.__contains__)
            with (mock.patch.object(word_check, "_build_word_list_check", is_listed),
                  mock.patch.object(word_check, "MIN_SURE_CONFIDENCE", 0.6)):
                self.assertEqual(self.run_check(text, read)[0], expected, listed)

    def test_the_first_readers_word_returns_where_the_ink_is_for_it(self):
        text = ["et", "le", "1852", "et", "la", "reine", "et", "1849"]
        read = ["et", "le", "I8S2", *text[3:]]
        after, checker = self.run_check(text, read, 0.99, first={2: "1852", 5: "re1ne", 7: "18A9"})
        self.assertEqual(after, text)
        self.assertEqual(checker.changes, [(0, "I8S2", "1852")])

    def test_ink_of_other_lines_and_words_is_left_out(self):
        ink = np.zeros((60, 100), np.float32)
        ink[20:40, 30:70] = 1  # the word
        ink[10:14, 45:49] = 1  # its accent, off the x-height rows but clear of the edges
        ink[0:12, 72:80] = 1  # a letter reaching down from the line above
        ink[:, 95:97] = 1  # a rule of the page
        ink[25:40, 0:5] = 1  # the end of the word before
        own = word_check._remove_foreign_ink(ink, (28, 72), (20, 40))
        self.assertEqual(float(own.sum()), 20 * 40 + 4 * 4)
        self.assertEqual(word_check._trim_columns(own).shape, (60, 40))

    def test_a_rare_word_that_is_printed_so_stays(self):
        text = ["et", "le", "roi", "et", "la", "reine", "et", "nous"] * 2
        printed = ["ct", *text[1:]]
        with mock.patch.object(word_check, "MIN_SURE_CONFIDENCE", 1.1), mock.patch.object(
            word_check, "MIN_LEAD_SHARES_BY_CONFIDENCE", ((1.1, 0.05),)
        ):
            after, checker = self.run_check(printed, printed)
        self.assertEqual(after, printed)
        self.assertEqual(checker.changes, [])

    def test_the_parts_of_a_word_split_at_a_lines_end_are_left_alone(self):
        words = ["le", "roi", "et", "la", "reine", "et", "nous", "et-", "et", "le", "roi", "et", "la", "reine", "et"]
        read = [*words[:7], "ct-", "ct", *words[9:]]
        self.assertEqual(self.run_check(words, read)[0], read)

    def test_processes_give_the_same_answer(self):
        text = ["et", "le", "roi", "et", "la", "reine", "et", "nous"] * 2
        with mock.patch.object(word_check, "MIN_PAGES_FOR_PROCESS_POOL", 2):
            after, checker = self.run_check(text, ["ct", *text[1:]], pages=3, workers=2)
        self.assertEqual(after, text * 3)
        self.assertEqual([c[0] for c in checker.changes], [0, 1, 2])

    def test_without_font_files_nothing_is_done(self):
        book = Book("b", "x.pdf", "0", pages=[], styles=[TextStyle("s0", font_id="f")])
        self.assertEqual(FontWordChecker().check(book, [Font("f", "placeholder")], Workspace(Path("."))), 0)


class WiringTest(unittest.TestCase):
    def test_the_check_comes_with_the_fonts_unless_turned_off(self):
        self.assertIsInstance(build_font_loop_parts(has_fonts=True, workers=3).words, FontWordChecker)
        self.assertIsNone(build_font_loop_parts(has_fonts=True, has_word_check=False).words)
        self.assertIsNone(build_font_loop_parts(has_fonts=False).words)

    def test_the_loop_runs_it_once_on_the_last_fonts(self):
        built, checked = [], []

        def build(book, style, iteration, workspace):
            built.append(Font(f"{style.id}-pass{iteration}", "x", style.id, iteration=iteration))
            return built[-1]

        def check(book, fonts, workspace):
            checked.append([f.id for f in fonts])
            return 7

        line = Line("l", Box(0, 0, 10, 10), [Word("et", Box(0, 0, 10, 10))])
        book = Book("b", "x.pdf", "0", pages=[Page(0, 10, 10, 300, PageImages(""), regions=[
            Region("r", RegionType.TEXT, Box(0, 0, 10, 10), [line])])])
        for each_pass in (True, False):
            checked.clear()
            parts = FontLoopParts(
                labeler=SimpleNamespace(assign=lambda *a: LabelChanges([TextStyle("s0")], 0, [])),
                glyphs=SimpleNamespace(refine=lambda *a: ClusterChanges(1, moved=1)),
                fonts=SimpleNamespace(build=build),
                comparer=SimpleNamespace(compare=lambda *a: LineMatch("l", 0.5)),
                corrector=SimpleNamespace(correct=lambda *a: 0), fonts_each_pass=each_pass,
                words=SimpleNamespace(check=check))
            report = run_font_loop(book, Workspace(Path(".")), parts, 5, 0.01, LabelPolicy(0.1, 1))
            self.assertEqual(len(report.passes), 2)
            self.assertEqual(checked, [["s0-pass2"]])
            self.assertEqual(report.words_changed, 7)


class LearnTest(unittest.TestCase):
    def test_one_place_where_two_words_differ(self):
        for read, printed, expected in (("ct", "et", ("c", "e")), ("cest", "c'est", ("c", "c'")),
                                        ("Pun", "l'un", ("P", "l'")), ("modem", "modern", ("m", "rn")),
                                        ("rernarque", "remarque", ("rn", "m")), ("1l", "Il", ("1", "I")),
                                        ("les", "le", ("es", "e")), ("un", "lun", ("u", "lu"))):
            self.assertEqual(learning.find_confusion(read, printed), expected, (read, printed))

    def test_what_is_no_confusion_of_letters(self):
        for read, printed in (("est", "eſt"), ("mot", "mot,"), ("Le", "le"), ("abcd", "xbcy"), ("a", "12"),
                              ("fine.", "fine"), ("oraş", "oraș")):
            self.assertIsNone(learning.find_confusion(read, printed), (read, printed))

    def test_counting_a_page(self):
        page = ("# gold body\nle roi et la reine c’est\n\n# hypothesis body\nle roi ct la reine cest\n\n"
                "# gold furniture\n\n\n# hypothesis furniture\n\n")
        self.assertEqual(learning.count_page_confusions(page), Counter({("c", "e"): 1, ("c", "c'"): 1}))
        self.assertEqual(learning.count_page_confusions(page, "Latf"), Counter())  # no long s in the transcription

    def test_only_train_books_are_learned_from(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "books.txt").write_text("a-dev-book\n")
            with mock.patch("cassiodorus.offline.evaluation.benchmark.find_books", return_value=[]):
                with self.assertRaises(ValueError):
                    learning.learn_confusions(Path(d), Path(d), Path(d) / "out.py")

    def test_the_table_is_of_pairs(self):
        for script in CONFUSIONS_BY_SCRIPT:
            self.assertTrue(all(len(p) == 2 and all(p) for p in list_confusions(script)))
        self.assertEqual(list_confusions("Zzzz"), list_confusions("Latn"))


if __name__ == "__main__":
    unittest.main()
