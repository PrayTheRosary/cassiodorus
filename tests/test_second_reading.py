"""The second reading: another reader's text in the places of the first one's letters, and fête's kept reads."""

from __future__ import annotations

import json
import tempfile
import unicodedata
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines import fete_reader
from cassiodorus.shared.engines.helper_process import JsonWorker
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Table, Word
from cassiodorus.stages.complete_read.unread_ink import LooseInk
from cassiodorus.stages.complete_read.second_reading import (
    _drop_phantom_lines,
    _is_whole_words,
    _match_letters,
    read_again,
    fit_second_reading,
    trim_to_entry,
    drop_looped_words,
    drop_neighbor_words,
)

ECHO = """import json, sys
print(json.dumps({"ready": True}), flush=True)
for raw in sys.stdin:
    job = json.loads(raw)
    print(json.dumps({"error": "bad page"} if job.get("bad") else {"said": job["say"]}), flush=True)
"""


def _word(text: str, x: int, confidence: float = 0.8) -> Word:
    """A word of letters 10 pixels wide."""
    glyphs = [Glyph(c, Box(x + 10 * i, 100, 10, 30), confidence) for i, c in enumerate(text)]
    return Word(text, Box(x, 100, 10 * len(text), 30), confidence, glyphs=glyphs, script="Latn")


def _line(*words: tuple[str, int]) -> Line:
    placed = [_word(t, x) for t, x in words]
    return Line("l0", Box(placed[0].box.x, 100, placed[-1].box.right - placed[0].box.x, 30), placed)


def _read(line: Line, text: str, confidence: float = 0.99) -> Line | None:
    return fit_second_reading(line, text, [confidence] * len(text))


class SecondReadingTest(unittest.TestCase):
    def test_a_letter_read_for_another_takes_its_place(self):
        got = _read(_line(("avail", 0), ("pris", 70)), "avait pris")
        self.assertEqual(got.text, "avait pris")
        self.assertEqual([g.box for g in got.words[0].glyphs], [Box(10 * i, 100, 10, 30) for i in range(5)])
        self.assertEqual(got.words[0].box, Box(0, 100, 50, 30))
        self.assertAlmostEqual(got.words[0].confidence, 0.99)
        self.assertEqual(got.words[1].script, "Latn")

    def test_letters_read_for_fewer_share_their_place(self):
        got = _read(_line(("Bedingmg", 0), ("ist", 100)), "Bedingung ist")
        boxes = [g.box for g in got.words[0].glyphs]
        self.assertEqual(boxes[5:8], [Box(50, 100, 10, 30), Box(60, 100, 5, 30), Box(65, 100, 5, 30)])
        self.assertEqual(boxes[8].right, 80)

    def test_a_letter_seen_in_the_drop_caps_picture_leaves_no_room(self):
        """The first reading had a wide "P" on the picture before "acra"; one as wide as a letter may be print."""
        for cap_width, left in ((70, 70), (12, 0)):
            line = _line(("acra", cap_width), ("Rituum", 150))
            word = line.words[0]
            word.text, word.box = "Pacra", Box(0, 100, cap_width + 40, 30)
            word.glyphs.insert(0, Glyph("P", Box(0, 100, cap_width, 30), 0.4))
            got = _read(line, "acra Rituum")
            self.assertEqual((got.text, got.words[0].box.x, got.words[0].box.right),
                             ("acra Rituum", left, cap_width + 40))

    def test_a_lost_first_letter_stands_before_the_word(self):
        line = _line(("die", 0), ("entralprovinzen", 60))
        got = _read(line, "die Centralprovinzen")
        first = got.words[1].glyphs[0]
        self.assertEqual((first.text, first.box.right <= 60, first.box.x >= 30), ("C", True, True))
        self.assertEqual(got.words[1].box.right, line.words[1].box.right)

    def test_a_lost_letter_without_room_shares_its_neighbours(self):
        got = _read(_line(("gedrckt", 0), ("wird", 90)), "gedruckt wird")
        glyphs = got.words[0].glyphs
        self.assertEqual("".join(g.text for g in glyphs), "gedruckt")
        self.assertEqual([g.box.x for g in glyphs], sorted(g.box.x for g in glyphs))
        self.assertTrue(all(g.box.w >= 5 for g in glyphs))
        self.assertEqual(got.words[0].box, Box(0, 100, 70, 30))

    def _on_ink(self, line: Line, text: str, *ink: tuple[int, int]) -> Line:
        """The line read as text, on a page with ink from and to these columns outside its letters."""
        page = np.zeros((200, 500), bool)
        for a, b in ink:
            page[105:125, a:b] = True
        held = [g.box for w in line.words for g in w.glyphs]
        return fit_second_reading(line, text, [0.99] * len(text), LooseInk(page, held))

    def test_letters_the_line_lacked_stand_on_their_ink(self):
        got = self._on_ink(_line(("ícibus", 100), ("nostris", 180)), "supplícibus nostris",
                           (20, 28), (48, 57), (59, 68), (70, 79), (81, 90), (92, 99))
        self.assertEqual(got.text, "supplícibus nostris")
        word = got.words[0]
        self.assertEqual((word.box.x, word.box.right), (48, 160))  # not the ink farther off
        self.assertTrue(all(g.box.w >= 9 for g in word.glyphs[1:]))
        got = self._on_ink(_line(("ab", 0), ("cdefg", 60)), "ab cdefghi", (112, 120), (123, 130), (180, 190))
        self.assertEqual((got.words[1].box.x, got.words[1].box.right), (60, 130))

    def test_a_letter_read_for_several_takes_the_ink_beside_it(self):
        got = self._on_ink(_line(("xscibus", 100), ("nostris", 180)), "Praescibus nostris",
                           (60, 68), (71, 80), (82, 99))
        self.assertEqual((got.text, got.words[0].box.x), ("Praescibus nostris", 60))

    def test_letters_between_two_words_stand_on_their_ink(self):
        got = self._on_ink(_line(("ab", 0), ("cd", 100)), "ab ef cd", (50, 58), (62, 70))
        self.assertEqual([(w.text, w.box.x, w.box.right) for w in got.words],
                         [("ab", 0, 20), ("ef", 50, 70), ("cd", 100, 120)])

    def test_added_words_are_kept_whole(self):
        for first, second, added in (("Psal. Deus", "Psal. 71. Deus", "71."), ("in aa bb", "in ab aa bb", "ab"),
                                     ("sint", "sintnt", "nt"), ("mea eo", "mea ea eo", "ea"),
                                     ("ab cd ef", "abxyz cd ef", "xyz"), ("ab cd ef gh", "ab cd exyzf gh", "xyz")):
            operations = _match_letters(list(first), list(second))
            self.assertEqual([second[j0:j1].strip() for operation, _, _, j0, j1 in operations if operation != "equal"],
                             [added])
            self.assertEqual("".join(second[j0:j1] for *_, j0, j1 in operations), second)
            self.assertTrue(all(first[i0:i1] == second[j0:j1] for operation, i0, i1, j0, j1 in operations
                                if operation == "equal"), operations)
            self.assertEqual([(a[2], a[4]) for a in operations[:-1]], [(b[1], b[3]) for b in operations[1:]])
        places = (2, 6), (3, 7), (2, 5), (4, 7)
        self.assertEqual([_is_whole_words(list("ab cde fg"), start, end) for start, end in places],
                         [True, True, False, False])

    def test_a_misread_beginning_has_room_up_to_the_next_word(self):
        got = self._on_ink(_line(("`", 100), ("Gloria", 200)), "Vers. Gloria", (120, 130), (133, 143), (146, 170))
        self.assertEqual([(w.text, w.box.x, w.box.right) for w in got.words],
                         [("Vers.", 100, 170), ("Gloria", 200, 260)])
        got = self._on_ink(_line(("Gloria", 100), ("`", 250)), "Gloria Patri", (180, 190), (193, 203), (206, 240))
        self.assertEqual([(w.text, w.box.x, w.box.right) for w in got.words],
                         [("Gloria", 100, 160), ("Patri", 180, 260)])

    def test_a_number_between_two_words_stands_on_its_ink(self):
        got = self._on_ink(_line(("Psal.", 100), ("Deus", 220)), "Psal. 71. Deus", (160, 170), (173, 183), (186, 189))
        self.assertEqual([(w.text, w.box.x, w.box.right) for w in got.words],
                         [("Psal.", 100, 150), ("71.", 160, 189), ("Deus", 220, 260)])

    def test_letters_the_line_lacked_are_found_among_the_decoration(self):
        line = _line(("hodierna", 300))
        # ink in columns, x and width: three letters, and a leaf too far off
        letters, vine = [(258, 10), (272, 10), (286, 10), (212, 10)], [(210, 14), (246, 40)]

        def fit(text: str, height: int = 20, letters: list[tuple[int, int]] = letters) -> tuple[list[int], set[int]]:
            page, decoration = np.zeros((2, 200, 500), bool)
            for x, w in letters:
                decoration[line.box.y:line.box.y + height, x:x + w] = True
            for x, w in vine:
                decoration[line.box.bottom + 5:line.box.bottom + 25, x:x + w] = True
            loose = LooseInk(page, [w.box for w in line.words], decoration, 20)
            fitted = fit_second_reading(line, text, [0.99] * len(text), loose)
            return [g.box.x for g in fitted.words[0].glyphs], loose.letters_in_decoration

        xs, taken = fit("nos hodierna")
        self.assertEqual((xs[0], len(taken)), (258, 3))
        self.assertEqual(fit("n hodierna")[1], set())  # one letter may be the drop cap
        self.assertEqual(fit("nos hodierna", height=60)[1], set())  # no letters of this line's
        self.assertEqual(fit("nos hodierna", letters=[(294, 5)])[1], set())  # too narrow for three
        specks = [(x, 2) for x in range(230, 256, 6)]  # of a drop cap or a picture; one among the letters is theirs
        xs, taken = fit("nos hodierna", 3, [*letters, *specks, (269, 2)])
        self.assertEqual((xs[0], len(taken)), (258, 4))
        self.assertEqual(fit("hodierna")[1], set())

    def test_decoration_inside_a_word_is_its_letters(self):
        decoration = np.zeros((100, 300), bool)
        decoration[20:40, 100:110] = decoration[20:40, 130:138] = True  # in the word
        decoration[20:60, 118:124] = decoration[20:40, 160:170] = True  # a stem that hangs from it, a leaf after it
        for text, confidence, count in (("cedente", 0.95, 2), ("cedente", 0.5, 0), ("c", 0.95, 0)):
            loose = LooseInk(np.zeros_like(decoration), [], decoration, 20)
            loose.claim_letters_of_words([Word(text, Box(95, 18, 60, 24), confidence)])
            self.assertEqual(len(loose.letters_in_decoration), count, (text, confidence))

    def test_letters_found_among_the_decoration_leave_its_image(self):
        with tempfile.TemporaryDirectory() as folder:
            layer = np.zeros((50, 200, 4), np.uint8)
            layer[10:30, 20:40] = layer[10:30, 100:119] = layer[10:50, 119:130] = (0, 0, 0, 255)
            cv2.imwrite(f"{folder}/layer.png", layer)
            decoration = np.zeros((100, 300), bool)
            # its ink, of which the image shows a pixel more: two letters, and a stem of the vine close to one
            decoration[21:39, 71:89] = decoration[21:39, 151:168] = decoration[21:60, 169:179] = True
            loose = LooseInk(np.zeros_like(decoration), [], decoration, 20)
            span, piece_idxs = loose.find_decoration_beside(Box(180, 20, 50, 20), 180, True, 20, 20, True, 10)
            self.assertEqual(span, (151, 180))
            loose.letters_in_decoration.update(piece_idxs)
            loose.clear_letters_from(Region("p0-decoration", RegionType.FIGURE, Box(50, 10, 200, 50),
                                            fallback_image="layer.png"), Path(folder))
            shown = cv2.imread(f"{folder}/layer.png", cv2.IMREAD_UNCHANGED)[..., 3] > 0
        self.assertEqual([int(part.sum()) for part in (shown[:, :60], shown[:, 60:119], shown[11:50, 119:129])],
                         [400, 0, 390])

    def test_words_are_parted_and_joined(self):
        got = _read(_line(("DieDiener", 0), ("wa", 100), ("ren", 121)), "Die Diener waren")
        self.assertEqual([w.text for w in got.words], ["Die", "Diener", "waren"])
        self.assertEqual([w.box for w in got.words], [Box(0, 100, 30, 30), Box(30, 100, 60, 30), Box(100, 100, 51, 30)])

    def test_the_first_readers_word_is_kept_where_it_differs(self):
        got = _read(_line(("eloaks", 0), ("ist", 100), ("DieDiener", 200), ("wa", 300), ("ren", 321)),
                    "cloaks ist Die Diener waren")
        self.assertEqual([w.first and w.first.text for w in got.words], ["eloaks", None, None, None, "wa ren"])

    def test_another_line_is_not_taken(self):
        self.assertIsNone(_read(_line(("Erstes", 0), ("Kapitel", 80)), "und so weiter bis zum Ende"))
        self.assertIsNone(_read(_line(("Erstes", 0)), ""))

    def test_marks_stay_with_their_letters_and_hyphens_are_ours(self):
        sure = [0.9, 0.9, 0.5, 0.9, 1, 1, 1, 1, 1]
        got = fit_second_reading(_line(("Mu\u0308h", 0), ("cou-", 60)), "Mu\u0308h cou\u00ac", sure)
        self.assertEqual(got.text, "M\u00fch cou-")
        self.assertEqual([g.confidence for g in got.words[0].glyphs], [0.9, 0.5, 0.9])

    def test_a_page_number_far_from_its_title_stays(self):
        got = _read(_line(("DE", 0), ("LA", 30), ("KASBAH", 60), ("5", 400)), "DE LA KASBAH")
        self.assertEqual(got.text, "DE LA KASBAH 5")
        got = _read(_line(("DE", 0), ("LA", 30), ("KASBAH", 60), ("5", 125)), "DE LA KASBAH")
        self.assertEqual(got.text, "DE LA KASBAH")


    def test_a_word_takes_no_letters_from_the_next_column(self):
        got = _read(_line(("Ottawa.", 0), ("Brome.", 300), ("Wolfe", 600)), "Ottawa. Wolfe")
        self.assertEqual(got.text, "Ottawa. Brome. Wolfe")
        self.assertLessEqual(got.words[0].box.right, 90)


class NeighbourTest(unittest.TestCase):
    def _kept(self, text: str, own: str, left: str = "", right: str = "") -> str:
        got, sure = drop_neighbor_words(text, [n / 100 for n in range(len(text))], own.split(),
                                        [left.split()] if left else [], [right.split()] if right else [])
        self.assertEqual(sure, [n / 100 for n in range(text.index(got), text.index(got) + len(got))])
        return got

    def test_a_page_number_that_is_a_line_of_its_own_goes(self):
        self.assertEqual(self._kept("Die Racen . . 88", "Die Racen", right="88."), "Die Racen . .")
        self.assertEqual(self._kept("Die Racen . . 88", "Die Racen", right="89"), "Die Racen . . 88")

    def test_the_beginning_of_the_next_column_goes(self):
        self.assertEqual(self._kept("ends here and then", "ends here", right="and then it goes on"), "ends here")
        self.assertEqual(self._kept("12 ends here", "ends here", left="line 12"), "ends here")

    def test_what_the_line_itself_has_stays(self):
        self.assertEqual(self._kept("from 88 to 88", "from 88 to 88", right="88"), "from 88 to 88")
        self.assertEqual(self._kept("88", "8", right="88"), "88")

    def test_words_parted_otherwise_are_the_same(self):
        self.assertEqual(self._kept("1.—3. Monat. 4.—9.", "1. —3. Monat.", right="4. —9. Monat."), "1.—3. Monat.")
        self.assertEqual(self._kept("1.—3. Monat. 4.—9. Monat.", "4. —9. Monat.", left="Alter: 1. —3. Monat."),
                         "4.—9. Monat.")
        self.assertEqual(self._kept("Leicester . . 14.25 „", "Leicester . .", right="14.25 83.3 u"), "Leicester . .")

    def test_the_other_half_of_a_torn_line_goes_though_a_letter_differs(self):
        self.assertEqual(self._kept("No to jedź już, jedź — rzekł, ażebyś mi tylko", "rzeki, ażebysš mi tylko",
                                    left="No to jedź już, jedźr"), "— rzekł, ażebyś mi tylko")
        self.assertEqual(self._kept("from 8 to 88", "from 8", right="87"), "from 8 to 88")

    def test_accents_coded_as_signs_of_their_own(self):
        """The second reader writes "ź" as z and an accent, the first one as one letter."""
        said = unicodedata.normalize("NFD", "to jedź już, jedź — rzekł, — ażebyś")
        self.assertEqual(self._kept(said, "— rzeki, — ażebys", left="— to jedź już, jedź"),
                         unicodedata.normalize("NFD", "— rzekł, — ażebyś"))
        self.assertEqual(self._kept(said, "to jedź już, jedź", right="— rzekł, — ażebyś"),
                         unicodedata.normalize("NFD", "to jedź już, jedź —"))

    def test_words_that_only_the_neighbours_second_reading_nearly_has_stay(self):
        text = "from the belly side. 1/2 nat. size. After Versluys and"
        beside = [["size.", "After", "V.", "and"], ["1/1", "nat.", "size.", "After", "Versluys", "and"]]
        self.assertEqual(drop_neighbor_words(text, [1.0] * len(text), "from the belly side. 14".split(), [], beside)[0],
                         text)

    def test_an_entry_of_a_table_ends_where_its_print_does(self):
        def kept(text: str, own: str) -> str:
            return trim_to_entry(text, [1.0] * len(text), own.split())[0]

        self.assertEqual(kept("Mineralstoffe . . . 3.9", "Mineralstoffe . . ."), "Mineralstoffe . . .")
        self.assertEqual(kept("In Futter + 16.8", "In Futter"), "In Futter")
        self.assertEqual(kept("½ — ¾ Jahr, S. 85", "1, Jahr, S. 85"), "½ — ¾ Jahr, S. 85")
        self.assertEqual(kept("Procent", "Procen"), "Procent")


class LoopTest(unittest.TestCase):
    def drop(self, line: Line, text: str) -> str:
        got, sure = drop_looped_words(line, text, [n / 100 for n in range(len(text))])
        self.assertEqual(len(got), len(sure))
        return got

    def test_words_said_over_and_over_without_room_for_them_go(self):
        line = _line(("35", 0), ("u.", 30), ("ff.", 60), ("in", 100), ("Wien", 130))
        self.assertEqual(self.drop(line, "35 u. ff. i. ff. i. ff. u. ff. in Wien"), "35 u. ff. in Wien")
        self.assertEqual(self.drop(line, "35 u. ff. in Wien i. ff. i. ff."), "35 u. ff. in Wien")
        for text in ("35 u. ff. im zweiten Bande neu in Wien", "35 u. ff. ff. ff. in Wien", "35 u. ff. in Wien"):
            self.assertEqual(self.drop(line, text), text)  # different words, only two, none

    def test_repeated_words_that_are_printed_stay(self):
        line = _line(("dixit:", 0), ("amen.", 460))  # the first reader left out what stands between
        text = "dixit: alleluja, alleluja, alleluja, alleluja, amen."
        self.assertEqual(self.drop(line, text), text)

    def test_confidences_stay_with_their_letters(self):
        line = _line(("ab", 0), ("cd", 30))
        text = "ab x x x x cd"
        got, sure = drop_looped_words(line, text, [n / 100 for n in range(len(text))])
        self.assertEqual((got, sure), ("ab cd", [0.0, 0.01, 0.02, 0.11, 0.12]))


class SignTest(unittest.TestCase):
    def test_signs_known_by_their_shape_stay(self):
        line = _line(("+", 0), ("16.8", 40), (".", 200))
        line.words[0].confidence = line.words[2].confidence = 1.0
        self.assertEqual(_read(line, "† 16.9").text, "+ 16.9 .")

    def test_a_number_behind_a_leader_stays(self):
        self.assertEqual(_read(_line(("Agentien", 0), (".", 200), (".", 260), ("32", 320)), "Agentien . .").text,
                         "Agentien . . 32")

    def test_leaders_do_not_make_it_another_line(self):
        self.assertEqual(_read(_line(("eographie", 0), ("..", 200)), "Geographie . . . . . . . . . .").text,
                         "Geographie . . . . . . . . . .")


class Reader:
    name, kind = "reader", BackendKind.LOCAL

    def __init__(self, said: dict[str, str]):
        self.said, self.asked, self.closed = said, [], 0

    def read_lines(self, page, lines, languages, workspace, threads=1):
        self.asked += [ln.id for ln in lines]
        return {i: (t, [0.99] * len(t)) for i, t in self.said.items()}

    def close(self) -> None:
        self.closed += 1


class ReadAgainTest(unittest.TestCase):
    def test_only_text_in_scripts_it_reads(self):
        def region(n: int, script: str | None, image: str | None = None) -> Region:
            line = Line(f"l{n}", Box(0, 100, 50, 30), [_word("avail", 0)])
            return Region(f"r{n}", RegionType.TEXT, line.box, [line], n, script=script, fallback_image=image)

        page = Page(0, 500, 500, 300.0, PageImages("m.png"),
                    regions=[region(0, "Latn"), region(1, "Grek"), region(2, None, "x.png"), region(3, "Latf")])
        reader = Reader({"l0": "avait", "l3": "quite another"})
        book, flags = read_again(Book("b", "", "", pages=[page]), reader, Workspace(Path("/nowhere")), 1)
        self.assertEqual((reader.asked, reader.closed), (["l0", "l3"], 1))
        self.assertEqual([r.lines[0].text for r in book.pages[0].regions], ["avait", "avail", "avail", "avail"])
        self.assertIn("1 of 2 lines read otherwise and taken, 1 read as something else", flags[0].reason)
        self.assertEqual(page.regions[0].lines[0].text, "avail")


    def test_a_line_read_out_of_specks_goes(self):
        def build_line(line_id: str, text: str, letter_width: float, turned: int = 0) -> Line:
            words, x = [], 0
            for word in text.split():
                width = max(round(letter_width * len(word)), 1)
                words.append(Word(word, Box(x, 100, width, 30), 0.9, glyphs=[
                    Glyph(c, Box(round(x + letter_width * k), 100, max(round(letter_width), 1), 30))
                    for k, c in enumerate(word)], script="Latn"))
                x += 100
            return Line(line_id, Box(0, 100, x, 30), words, turned=turned)

        def build_region(name: str, *lines: Line, table: Table | None = None, image: str | None = None) -> Region:
            return Region(name, RegionType.TEXT, Box(0, 100, 300, 30), list(lines), 0, script="Latn", table=table,
                          fallback_image=image)

        specks = "Deus in ætérnum."
        text = [build_line(f"t{n}", "hodierna die", 10) for n in range(9)]
        read = [build_region("text", *text, build_line("l1", specks, 0.7)),
                build_region("foot", build_line("l2", specks, 0.7)),
                build_region("narrow", build_line("l3", specks, 2.0)),
                build_region("short", build_line("l4", "in", 0.5)),
                build_region("head", build_line("l5", specks, 0.7, turned=90)),
                build_region("table", build_line("l6", specks, 0.7), table=Table([0, 300], [100, 130])),
                build_region("picture", build_line("l7", specks, 0.7))]
        images = [*read[:-1], build_region("picture", image="")]
        kept = _drop_phantom_lines(read, images)
        self.assertEqual([(r.id, [ln.id for ln in r.lines]) for r in kept],
                         [("text", [ln.id for ln in text]), ("narrow", ["l3"]), ("short", ["l4"]), ("head", ["l5"]), ("table", ["l6"]),
                          ("picture", [])])
        self.assertIs(kept[-1], images[-1])
        self.assertEqual(_drop_phantom_lines(read[3:4], read[3:4]), read[3:4])
        page = Page(0, 500, 500, 300.0, PageImages("m.png"), regions=read[:2])
        reader = Reader({**{ln.id: ln.text for ln in text}, "l1": specks, "l2": specks})
        book, _ = read_again(Book("b", "", "", pages=[page]), reader, Workspace(Path("/nowhere")), 1)
        self.assertEqual([len(r.lines) for r in book.pages[0].regions], [9])

    def test_letters_in_the_decoration_move_to_the_text(self):
        line = _line(("hodierna", 300))
        with tempfile.TemporaryDirectory() as folder:
            bilevel, layer = np.full((400, 500), 255, np.uint8), np.zeros((400, 500, 4), np.uint8)
            for x in (258, 272, 286):
                bilevel[100:120, x:x + 10], layer[100:120, x:x + 10] = 0, (0, 0, 0, 255)
            bilevel[200:300, 50:150], layer[200:300, 50:150] = 0, (0, 0, 0, 255)
            cv2.imwrite(f"{folder}/bilevel.png", bilevel)
            cv2.imwrite(f"{folder}/layer.png", layer)
            regions = [Region("r", RegionType.TEXT, line.box, lines=[line]),
                       Region("p0-decoration", RegionType.FIGURE, Box(0, 0, 500, 400), fallback_image="layer.png")]
            page = Page(0, 500, 400, 300.0, PageImages("", "", "bilevel.png"), regions=regions)
            book, _ = read_again(Book("b", "b", "b", pages=[page]), Reader({line.id: "nos hodierna"}),
                                 Workspace(Path(folder)), 1)
            shown = cv2.imread(f"{folder}/layer.png", cv2.IMREAD_UNCHANGED)[..., 3] > 0
        self.assertEqual(book.pages[0].regions[0].lines[0].words[0].box.x, 258)
        self.assertEqual((int(shown[:150].sum()), int(shown[150:].sum())), (0, 10000))

    def test_letters_that_both_have_leave_the_decoration(self):
        line = _line(("hodierna", 300))
        with tempfile.TemporaryDirectory() as folder:
            bilevel, layer = np.full((400, 500), 255, np.uint8), np.zeros((400, 500, 4), np.uint8)
            bilevel[102:120, 300:308], layer[102:120, 300:308] = 0, (0, 0, 0, 255)
            bilevel[200:300, 50:150], layer[200:300, 50:150] = 0, (0, 0, 0, 255)
            cv2.imwrite(f"{folder}/bilevel.png", bilevel)
            cv2.imwrite(f"{folder}/layer.png", layer)
            regions = [Region("r", RegionType.TEXT, line.box, lines=[line]),
                       Region("p0-decoration", RegionType.FIGURE, Box(0, 0, 500, 400), fallback_image="layer.png")]
            page = Page(0, 500, 400, 300.0, PageImages("", "", "bilevel.png"), regions=regions)
            read_again(Book("b", "b", "b", pages=[page]), Reader({line.id: "hodierna"}), Workspace(Path(folder)), 1)
            shown = cv2.imread(f"{folder}/layer.png", cv2.IMREAD_UNCHANGED)[..., 3] > 0
        self.assertEqual((int(shown[:150].sum()), int(shown[150:].sum())), (0, 10000))

    def test_words_of_the_line_beside_are_not_read_twice(self):
        entry = Line("l0", Box(0, 100, 100, 30), [_word("Racen", 0)])
        number = Line("l1", Box(400, 104, 20, 26), [_word("88", 400)])
        page = Page(0, 500, 500, 300.0, PageImages("m.png"),
                    regions=[Region(f"r{n}", RegionType.TEXT, ln.box, [ln], n, script="Latn")
                             for n, ln in enumerate((entry, number))])
        reader = Reader({"l0": "Racen . 88", "l1": "88"})
        book, _ = read_again(Book("b", "", "", pages=[page]), reader, Workspace(Path("/nowhere")), 1)
        self.assertEqual([r.lines[0].text for r in book.pages[0].regions], ["Racen .", "88"])

    def test_frakturs_hyphen(self):
        for script, text in (("Latf", "Steppen-Racen"), ("Latn", "Steppen=Racen")):
            line = Line("l0", Box(0, 100, 260, 30), [_word("Steppen-Racen", 0)])
            page = Page(0, 500, 500, 300.0, PageImages("m.png"),
                        regions=[Region("r", RegionType.TEXT, line.box, [line], 0, script=script)])
            book, _ = read_again(Book("b", "", "", pages=[page]), Reader({"l0": "Steppen=Racen"}),
                                 Workspace(Path("/nowhere")), 1)
            self.assertEqual(book.pages[0].regions[0].lines[0].text, text)

    def test_the_numbers_of_a_list_are_no_rows_of_their_own(self):
        lines = [Line(f"l{n}", Box(150, 100 + 50 * n, 300, 30), [_word("hodierna", 150)]) for n in range(2)]
        asked = []
        for text_x in (90, 150):  # the lines' block goes around the numbers, or it stands beside them
            with tempfile.TemporaryDirectory() as folder:
                bilevel = np.full((400, 500), 255, np.uint8)
                for y in (100, 150):
                    bilevel[y:y + 25, 104:112] = bilevel[y:y + 25, 116:124] = 0
                cv2.imwrite(f"{folder}/bilevel.png", bilevel)
                page = Page(0, 500, 400, 300.0, PageImages("", "", "bilevel.png"), regions=[
                    Region("r", RegionType.TEXT, Box(text_x, 100, 450 - text_x, 80), lines, 0),
                    Region("n", RegionType.TEXT, Box(100, 98, 30, 80), [], 1, fallback_image="")])
                reader = Reader({})
                read_again(Book("b", "", "", pages=[page]), reader, Workspace(Path(folder)), 1)
                asked.append([line_id for line_id in reader.asked if "row" in line_id])
        self.assertEqual(asked, [[], ["n-l0-row0", "n-l0-row1"]])

    def test_a_heading_printed_sideways_is_not_asked_for(self):
        line = Line("l0", Box(0, 100, 30, 200), [_word("avail", 0)], turned=90)
        page = Page(0, 500, 500, 300.0, PageImages("m.png"),
                    regions=[Region("r", RegionType.TEXT, line.box, [line], 0, script="Latn")])
        reader = Reader({})
        read_again(Book("b", "", "", pages=[page]), reader, Workspace(Path("/nowhere")), 1)
        self.assertEqual(reader.asked, [])

    def test_a_book_goes_on_when_the_reader_fails(self):
        pages = [Page(n, 500, 500, 300.0, PageImages("m.png"), regions=[
            Region("r0", RegionType.TEXT, Box(0, 100, 50, 30), [Line("l0", Box(0, 100, 50, 30), [_word("avail", 0)])],
                   0, script="Latn")]) for n in range(6)]
        reader = Reader({"l0": "avait"})
        good, calls = reader.read_lines, []

        def read_lines(page, *rest):
            calls.append(page.index)
            if page.index != 1:
                raise RuntimeError("out of memory")
            return good(page, *rest)

        reader.read_lines = read_lines
        with self.assertLogs("cassiodorus", "WARNING"):
            book, flags = read_again(Book("b", "", "", pages=pages), reader, Workspace(Path("/nowhere")), 1)
        self.assertEqual([p.regions[0].lines[0].text for p in book.pages], ["avail", "avait", *["avail"] * 4])
        self.assertEqual(calls, [0, 1, 2, 3, 4])
        self.assertEqual([f.page for f in flags], [-1, 0, 2, 3, 4, 5])


class FeteReaderTest(unittest.TestCase):
    def test_a_line_is_read_once(self):
        asked = []

        class Worker:
            def ask(self, job: dict) -> dict:
                asked.append(job)
                return {"lines": {ln["id"]: {"text": "avait", "confidences": [0.9] * 5} for ln in job["lines"]}}

        with tempfile.TemporaryDirectory() as folder:
            workspace, models = Workspace(Path(folder)), Path(folder) / "models"
            models.mkdir()
            (models / fete_reader.FETE_MODEL_FILE).write_bytes(b"weights")
            cv2.imwrite(str(workspace.make_page_folder(0) / "gray.png"), np.full((50, 50), 255, np.uint8))
            page = Page(0, 50, 50, 300.0, PageImages("m.png", "pages/0000/gray.png"))
            pool = fete_reader.FetePool()
            pool.get_worker = lambda device, threads: Worker()
            with mock.patch.object(fete_reader, "KRAKEN_MODELS_DIR", models):
                reader = fete_reader.FeteReader(pool=pool)
                for languages in (["de", "la"], ["de"], ["xx"]):
                    got = reader.read_lines(page, [_line(("avail", 0))], languages, workspace)
                    self.assertEqual(got, {"l0": ("avait", [0.9] * 5)})
                # the layout has changed: one line is new, and the other has another name
                same, new = replace(_line(("avail", 0)), id="l7"), replace(_line(("les", 100)), id="l8")
                got = reader.read_lines(page, [new, same], ["xx"], workspace)
                self.assertEqual(got, {i: ("avait", [0.9] * 5) for i in ("l7", "l8")})
        self.assertEqual([job["language"] for job in asked], ["deu", "und", "und"])
        self.assertEqual(asked[0]["lines"], [{"id": "l0", "box": [0, 100, 50, 130]}])
        self.assertEqual([ln["id"] for ln in asked[2]["lines"]], ["l8"])

    def test_languages_it_reads_badly_are_left_to_the_first_reader(self):
        reader = fete_reader.FeteReader()
        self.assertTrue(reader.reads(["de", "la"]))
        self.assertFalse(reader.reads(["vi"]))
        self.assertFalse(reader.is_available())


class JsonWorkerTest(unittest.TestCase):
    def test_it_answers_and_starts_again_after_it_was_closed(self):
        import sys
        worker = JsonWorker("echo", [sys.executable, "-I", "-c", ECHO], {})
        self.assertEqual(worker.ask({"say": "ja"}), {"said": "ja"})
        with self.assertRaisesRegex(RuntimeError, "bad page"):
            worker.ask({"bad": True})
        worker.close()
        self.assertEqual(worker.ask({"say": "nein"}), {"said": "nein"})
        worker.close()

    def test_a_worker_that_does_not_start_says_why(self):
        import sys
        worker = JsonWorker("broken", [sys.executable, "-I", "-c", "print('{\"error\": \"no model\"}')"], {})
        with self.assertRaisesRegex(RuntimeError, "broken worker did not start: no model"):
            worker.ask({})


if __name__ == "__main__":
    unittest.main()
