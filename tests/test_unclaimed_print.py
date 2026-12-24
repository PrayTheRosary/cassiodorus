"""All of a page's ink is in its text or its images: who holds it, what stage 5 does with the rest, the last check."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.run_profiles import BackendKind, get_profile
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Book, Box, Cell, Glyph, Initial, Line, Page, PageImages, Region, RegionType,
                                      Table, Word, build_book_from_dict, convert_book_to_dict)
from cassiodorus.shared.model.ink_claims import find_crowded_words, find_page_pieces, list_text_words
from cassiodorus.stages.emit.ink_check import check_ink
from cassiodorus.stages.complete_read.unclaimed_print import claim_leftovers, flag_leftovers
from cassiodorus.stages.first_read.reader_routing import Router

W, H, ROW = 1000, 1000, 60  # the page, and the distance between its lines, in pixels


class Reader:
    """Reads a stretch alone as what the test says is printed at its height (or nothing), and never a whole region."""

    name, kind = "reader", BackendKind.LOCAL
    region_types, scripts = frozenset({RegionType.TEXT}), frozenset({"Latn"})

    def __init__(self, said: dict[int, list[Word]] | None = None):
        self.said, self.asked = said or {}, []

    def is_available(self) -> bool:
        return True

    def read_alone(self, page, image, area, name, workspace) -> list[Line]:
        self.asked.append(area)
        row = (area.y + area.h // 2 - 50) // ROW
        words = [w for w in self.said.get(row, []) if w.box.x < area.right and w.box.right > area.x]
        return [Line(name, area, words)] if words else []


def _word(text: str, x: int, row: int, confidence: float = 0.95) -> Word:
    """A word of letters 20 pixels apart."""
    y = 50 + ROW * row
    glyphs = [Glyph(c, Box(x + 20 * i, y, 16, 30)) for i, c in enumerate(text)]
    return Word(text, Box(x, y, 20 * len(text) - 4, 30), confidence, glyphs=glyphs)


class _Page:
    """A page of block letters: rows of words, and what else is drawn on it."""

    def __init__(self, test: unittest.TestCase, rows: list[list[tuple[str, int]]]):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.ws = Workspace(Path(folder.name))
        self.image = np.full((H, W), 250, np.uint8)
        for n, row in enumerate(rows):
            for text, x in row:
                self.letters(text, x, n)
        lines = [Line(f"l{n}", Box(100, 45 + ROW * n, 800, 40), [_word(t, x, n) for t, x in row])
                 for n, row in enumerate(rows)]
        self.lines = lines

    def letters(self, text: str, x: int, row: int) -> None:
        for i in range(len(text)):
            self.image[50 + ROW * row:80 + ROW * row, x + 20 * i:x + 20 * i + 14] = 30

    def page(self) -> Page:
        folder = self.ws.make_page_folder(0)
        cv2.imwrite(str(folder / "gray.png"), self.image)
        cv2.imwrite(str(folder / "bilevel.png"), np.where(self.image < 170, 0, 255).astype(np.uint8))
        images = PageImages("pages/0000/gray.png", "pages/0000/gray.png", "pages/0000/bilevel.png")
        region = Region("r0", RegionType.TEXT, Box(100, 40, 800, H - 80), self.lines, 0, script="Latn")
        return Page(0, W, H, 300.0, images, regions=[region])

    def claim(self, reader: Reader, page: Page | None = None):
        router = Router([reader], get_profile("local"))
        return claim_leftovers(page or self.page(), 40.0, router, self.ws)


ROWS = [[("lorem", 100), ("ipsum", 300), ("dolor", 500), ("amet", 700)] for _ in range(12)]


def _texts(page: Page) -> list[str]:
    return [line.text for r in page.regions if r.type == RegionType.TEXT for line in r.lines]


class PiecesTest(unittest.TestCase):
    def test_who_holds_the_ink(self):
        drawn = _Page(self, ROWS)
        drawn.image[900:905, 100:300] = 30  # a rule, a letter the layer shows, a speck
        drawn.image[900:930, 500:514] = 30
        drawn.image[950:953, 600:603] = 30
        page = drawn.page()
        layer = np.zeros((40, 40, 4), np.uint8)
        layer[:, 20:] = 255
        cv2.imwrite(str(drawn.ws.root / "layer.png"), layer)
        page.regions.append(Region("d", RegionType.FIGURE, Box(490, 895, 40, 40), fallback_image="layer.png"))
        pieces = find_page_pieces(page, drawn.ws.root, 40)
        self.assertEqual([tuple(map(int, pieces.stats[i, :4])) for i in np.flatnonzero(pieces.free(40))],
                         [(100, 900, 200, 5), (500, 900, 14, 30)])  # the layer shows a third of the letter
        self.assertEqual((pieces.image[1:].sum(), pieces.specks(40)[1:].sum()), (0, 1))
        layer[:, 5:] = 255
        cv2.imwrite(str(drawn.ws.root / "layer.png"), layer)
        self.assertEqual(find_page_pieces(page, drawn.ws.root, 40).image[1:].sum(), 1)

    def test_a_part_that_an_image_does_not_show_is_not_held_with_the_rest(self):
        drawn = _Page(self, ROWS)
        drawn.image[5:H - 5, 5:15] = drawn.image[5:15, 5:W - 5] = 30  # a frame's corner...
        drawn.image[H - 15:H - 5, 5:500] = 30  # ...and a rule that joins it
        page = drawn.page()
        shown = np.zeros((H, W, 4), np.uint8)
        shown[:H - 15, :, 3] = 255 * (drawn.image[:H - 15] < 100)
        cv2.imwrite(str(drawn.ws.root / "frame.png"), shown)
        frame = Region("d", RegionType.FIGURE, Box(0, 0, W, H), fallback_image="frame.png")
        page = replace(page, regions=[*page.regions, frame])
        pieces = find_page_pieces(page, drawn.ws.root, 40)
        [free] = np.flatnonzero(pieces.free(40))
        self.assertAlmostEqual(pieces.stats[free, 2], 495, delta=8)
        self.assertEqual(pieces.stats[1:, 4].sum(), np.count_nonzero(drawn.image < 170))
        shown[..., 3] = 255
        cv2.imwrite(str(drawn.ws.root / "frame.png"), shown)
        self.assertFalse(find_page_pieces(page, drawn.ws.root, 40).free(40).any())

    def test_a_large_piece_that_words_touch_is_not_theirs(self):
        drawn = _Page(self, ROWS)
        y = 50 + 4 * ROW
        drawn.image[y - 5:y + 95, 268:310] = 30  # a drop cap, a quarter of it under the boxes of two words
        pieces = find_page_pieces(drawn.page(), drawn.ws.root, 40.0)
        cap = pieces.labels[y, 270]
        self.assertTrue(pieces.partly[cap] and pieces.free(40.0)[cap])

    def test_an_image_still_to_be_cut_counts_until_the_book_is_finished(self):
        drawn = _Page(self, ROWS)
        page = drawn.page()
        page.regions[0].fallback_image = ""
        self.assertFalse(find_page_pieces(page, drawn.ws.root, 40).free(40).any())
        self.assertTrue(find_page_pieces(page, drawn.ws.root, 40, is_finished=True).free(40).any())

    def test_a_word_over_others_is_crowded(self):
        drawn = _Page(self, ROWS)
        page = drawn.page()
        line = page.regions[0].lines[3]
        line.words = [Word("lorem", line.words[0].box.union(line.words[2].box))]
        self.assertEqual([w.text for w in find_crowded_words(find_page_pieces(page, drawn.ws.root, 40),
                                                             list_text_words(page), 40)], ["lorem"])


class LeftoversTest(unittest.TestCase):
    def _all_held(self, drawn: _Page, page: Page) -> None:
        self.assertFalse(find_page_pieces(page, drawn.ws.root, 40).free(40).any())

    def test_a_page_with_nothing_left_is_unchanged(self):
        drawn, reader = _Page(self, ROWS), Reader()
        page = drawn.page()
        got, done = drawn.claim(reader, page)
        self.assertIs(got, page)
        self.assertEqual((reader.asked, done.words), ([], 0))

    def test_a_word_that_lost_its_first_letter_is_read_again(self):
        drawn = _Page(self, ROWS)
        drawn.lines[4].words[1] = _word("psum", 320, 4)
        got, done = drawn.claim(Reader({4: [_word("ipsum", 300, 4, 0.9)]}))
        self.assertEqual(_texts(got)[4], "lorem ipsum dolor amet")
        self.assertEqual((done.words, done.images), (1, 0))
        self._all_held(drawn, got)

    def test_a_word_whose_box_was_short_keeps_its_text(self):
        drawn = _Page(self, ROWS)
        drawn.lines[4].words[1] = Word("ipsum", _word("psum", 320, 4).box, 0.95)
        got, done = drawn.claim(Reader({4: [_word("ipfum", 300, 4, 0.9)]}))
        self.assertEqual(_texts(got)[4], "lorem ipsum dolor amet")
        self.assertEqual((done.words, done.boxes, got.regions[0].lines[4].words[1].box.x), (0, 1, 300))
        self._all_held(drawn, got)

    def test_a_word_stretched_over_others_is_read_again(self):
        drawn = _Page(self, ROWS)
        words = drawn.lines[4].words
        drawn.lines[4].words = [replace_box(words[0], words[0].box.union(words[2].box)), words[3]]
        got, done = drawn.claim(Reader({4: words[:3]}))
        self.assertEqual(_texts(got)[4], "lorem ipsum dolor amet")
        got, done = drawn.claim(Reader())
        self.assertEqual(done.crowded, ["lorem"])
        drawn.lines[4].words = [replace_box(words[0], words[0].box.union(words[2].box)), *words[1:]]
        got, done = drawn.claim(Reader())  # the others were read: nothing is missing
        self.assertEqual((_texts(got)[4], done.crowded), ("lorem ipsum dolor amet", []))

    def test_a_letter_the_new_word_does_not_cover_is_not_lost(self):
        """A word over far more print than it says is read anew, and the new word's box is a letter short."""
        rows = [*ROWS[:5], [("lorem", 100), ("ipsum", 300), ("consectetur", 500)], *ROWS[6:]]
        drawn = _Page(self, rows)
        line, new = drawn.lines[5], _word("consectetur", 500, 5)
        line.words = [*line.words[:2], Word("do", new.box, 0.4)]
        short = replace_box(new, Box(520, new.box.y, new.box.w - 20, new.box.h))
        got, _ = drawn.claim(Reader({5: [short]}))
        self.assertEqual(_texts(got)[5], "lorem ipsum consectetur")
        self.assertEqual(got.regions[0].lines[5].words[2].box.x, 500)
        self._all_held(drawn, got)

    def test_words_nobody_read_join_their_line_or_make_one(self):
        drawn = _Page(self, ROWS)
        drawn.lines[4].words.pop()  # the end of a line
        drawn.lines[7].words.clear()  # a line between two others
        drawn.lines = [ln for ln in drawn.lines if ln.words]
        said = {4: [_word("amet", 700, 4)], 7: [_word(t, x, 7) for t, x in ROWS[7]]}
        got, done = drawn.claim(Reader(said))
        self.assertEqual(_texts(got), ["lorem ipsum dolor amet"] * 12)
        self.assertEqual(done.words, 5)
        self._all_held(drawn, got)

    def test_an_entry_of_a_table_is_not_read_again(self):
        drawn = _Page(self, [[("abcd", 100)], [("15", 120)]])
        drawn.letters("1", 100, 1)  # the end of a rule
        page, read = drawn.page(), {1: [_word("115", 100, 1)]}
        found, _ = drawn.claim(Reader(read), page)
        self.assertEqual(_texts(found), ["abcd", "115"])
        table = replace(page.regions[0], type=RegionType.TABLE,
                        table=Table([100, 900], [40, 100, 160], 0, [Cell(0, 0, ["l0"]), Cell(1, 0, ["l1"])]))
        page = replace(page, regions=[table])
        found, _ = drawn.claim(Reader(read), page)
        self.assertEqual([line.text for line in found.regions[0].lines], ["abcd", "15"])
        self._all_held(drawn, found)  # as an image

    def test_print_lost_from_a_tables_head_joins_the_heading_it_stands_in(self):
        """Rules part headings: neither the one beside it in its row, nor one printed sideways, takes it in."""
        rows = [[("cyclus", 110), ("dies", 310), ("mensis", 500)], [("epact", 110)]] + [
            [("ab", 110), ("cd", 310), ("efgh", 500)] for _ in range(8)]
        drawn = _Page(self, rows)
        page = drawn.page()
        lines = [replace(ln, id=f"l{row}-{column}", words=[word], box=word.box)
                 for row, ln in enumerate(page.regions[0].lines) for column, word in enumerate(ln.words)]
        cells = [Cell(0, column, ["l0-2"] if column == 2 else ["l1-0"] if column == 0 else ["side"])
                 for column in range(3)]
        cells += [Cell(row - 1, column, [f"l{row}-{column}"]) for row in range(2, 10) for column in range(3)]
        side = Line("side", Box(410, 52, 28, 85), [Word("L.", Box(410, 52, 28, 40)), Word("D.", Box(410, 97, 28, 40))],
                    turned=270)
        said = {0: [_word("cyclus", 110, 0), _word("dies", 310, 0)]}
        for is_sideways_there in (True, False):
            kept = [ln for ln in lines if ln.id not in ("l0-0", "l0-1")] + [side] * is_sideways_there
            table = Table([100, 290, 490, 900], [40, *range(160, 650, 60)], 1,
                          [c for c in cells if is_sideways_there or c.line_ids != ["side"]])
            region = replace(page.regions[0], type=RegionType.TABLE, lines=kept, table=table)
            found, _ = drawn.claim(Reader(said), replace(page, regions=[region]))
            region, = (r for r in found.regions if r.table)
            text = {ln.id: ln.text for ln in region.lines}
            head = {c.column: [text[i] for i in c.line_ids] for c in region.table.cells if c.row == 0}
            self.assertEqual(head, {0: ["cyclus", "epact"], 1: ["dies", "L. D."] if is_sideways_there else ["dies"],
                                    2: ["mensis"]})
            self.assertEqual(sum(len(c.line_ids) for c in region.table.cells), len(region.lines))

    def test_a_loop_that_broke_off_its_letter_belongs_to_the_word(self):
        drawn = _Page(self, ROWS)
        y = 50 + 4 * ROW
        drawn.image[y + 24:y + 26, 300:314] = 250  # the first letter's lower part stands apart, and out of the box
        drawn.image[y + 26:y + 42, 300:314] = 30
        got, done = drawn.claim(Reader())
        self.assertEqual((_texts(got)[4], done.images, done.boxes), ("lorem ipsum dolor amet", 0, 1))
        self.assertEqual(got.regions[0].lines[4].words[1].box, Box(300, y, 96, 42))
        self._all_held(drawn, got)

    def test_touching_letters_of_two_rows_belong_to_both_words(self):
        drawn = _Page(self, ROWS)
        y = 50 + 4 * ROW
        drawn.image[y:y + ROW + 30, 300:314] = 30
        for n in (4, 5):
            drawn.lines[n].words[1] = Word("ipsum", _word("psum", 320, n).box, 0.95)
        got, done = drawn.claim(Reader())
        for n in (4, 5):
            self.assertEqual(got.regions[0].lines[n].words[1].box, _word("ipsum", 300, n).box)
        self.assertEqual((done.images, done.words), (0, 0))
        self._all_held(drawn, got)

    def test_an_initial_that_touches_a_word_is_kept_without_its_letter(self):
        drawn = _Page(self, ROWS)
        y = 50 + 4 * ROW
        drawn.image[y - 5:y + 95, 212:290] = 30  # a drop cap of two rows, up against the first word of each
        drawn.image[y + 10:y + 14, 290:300] = 30  # and touching one
        got, done = drawn.claim(Reader())
        layer = got.regions[-1]
        shown = cv2.imread(str(drawn.ws.root / layer.fallback_image), cv2.IMREAD_UNCHANGED)[..., 3] > 0
        self.assertEqual((layer.id, done.images, layer.box.x, layer.box.y), ("p0000-leftover", 1, 212, y - 5))
        self.assertTrue(shown[:100, :78].all())
        self.assertFalse(shown[:, 300 - layer.box.x:].any())  # the word's own letter
        self._all_held(drawn, got)

    def test_what_cannot_be_read_is_kept_as_an_image_with_rules_between_the_texts_sides(self):
        drawn = _Page(self, ROWS)
        drawn.lines[4].words.pop()
        drawn.image[850:854, 300:500] = 30  # a short rule
        got, done = drawn.claim(Reader({4: [_word("omet", 700, 4, 0.4)]}))
        layer = got.regions[-1]
        self.assertEqual((layer.id, layer.type, done.images), ("p0000-leftover", RegionType.FIGURE, 5))
        shown = cv2.imread(str(drawn.ws.root / layer.fallback_image), cv2.IMREAD_UNCHANGED)[..., 3] > 0
        self.assertTrue(shown[850 - layer.box.y:854 - layer.box.y, 300 - layer.box.x:500 - layer.box.x].all())
        self.assertFalse(shown[60 + 5 * ROW - layer.box.y].any())  # a line of text is not in it
        self._all_held(drawn, got)
        self.assertEqual(build_book_from_dict(convert_book_to_dict(Book("b", "", "", pages=[got]))).pages[0], got)

    def test_a_plate_on_a_leaf_without_text_is_a_picture(self):
        drawn = _Page(self, [])
        for y in range(150, H - 150, 10):  # hatching, and a stroke in it that touches no other
            drawn.image[y:y + 4, 120:W - 120] = 30
        drawn.image[H - 60:H - 40, :] = 30  # the edge of the leaf
        scrap = Region("r0", RegionType.TEXT, Box(300, 400, 80, 60), fallback_image="")  # hatching taken for text
        got, done = drawn.claim(Reader(), replace(drawn.page(), regions=[scrap]))
        self.assertEqual([(r.id, r.type, r.fallback_image) for r in got.regions],
                         [("p0000-plate0", RegionType.FIGURE, None)])
        self.assertEqual(got.regions[0].box, Box(0, 0, W, H))  # with whatever is printed around it
        self.assertEqual((done.plates, done.dirt), (1, 0))
        self.assertIn("picture", " ".join(f.reason for f in flag_leftovers([got], [done]) if f.page == 0))

    def test_a_frame_that_runs_off_the_scan_is_shown_around_the_text(self):
        drawn = _Page(self, ROWS)
        drawn.image[20:24, 60:] = drawn.image[H - 24:H - 20, 60:] = 30
        for y in range(20, H - 24, 8):
            drawn.image[y:y + 5, 930:] = 30  # its right side, up to the scan's edge
        got, done = drawn.claim(Reader())
        self.assertEqual((done.plates, done.dirt), (0, 0))
        layer = got.regions[-1]
        shown = cv2.imread(str(drawn.ws.root / layer.fallback_image), cv2.IMREAD_UNCHANGED)[..., 3] > 0
        self.assertEqual((layer.id, layer.box.x, layer.box.right), ("p0000-leftover", 60, W))
        self.assertFalse(shown[50 - layer.box.y:900 - layer.box.y, 100 - layer.box.x:900 - layer.box.x].any())
        self._all_held(drawn, got)

    def test_shadows_are_dirt(self):
        drawn = _Page(self, ROWS)
        drawn.image[200:240, 960:970] = 30  # beside the text, as the gutter's shadow is
        drawn.image[850:890, 300:320] = 160  # paler than print, as a stain is
        got, done = drawn.claim(Reader({2: [_word("|", 960, 2)]}))
        self.assertEqual((done.dirt, done.images, len(got.regions)), (2, 0, 1))
        self.assertEqual(np.count_nonzero(cv2.imread(str(drawn.ws.root / got.images.dirt), 0)), 40 * 10 + 40 * 20)
        self._all_held(drawn, got)

    def test_a_script_we_do_not_read_stays_a_picture(self):
        drawn, reader = _Page(self, ROWS), Reader()
        drawn.image[850:880, 300:314] = 30
        page = drawn.page()
        page.regions[0].script, page.regions[0].fallback_image, page.regions[0].lines = "Grek", "", []
        page.regions[0].box = Box(100, 40, 800, 760)
        got, done = drawn.claim(reader, page)
        self.assertEqual((reader.asked, done.images, len(got.regions)), ([], 1, 2))


class InkCheckTest(unittest.TestCase):
    def test_a_whole_book_and_one_with_ink_missing(self):
        drawn = _Page(self, ROWS)
        drawn.image[850:940, 100:160] = 30  # a drop cap
        page = drawn.page()
        page.initials = [Initial(Glyph("I", Box(98, 848, 64, 94), style_id="initials0"))]
        whole = check_ink(Book("b", "", "", pages=[page]), drawn.ws)
        self.assertTrue(whole["complete"])
        self.assertEqual((whole["shares"]["text"], whole["missing"]), (1.0, []))
        page.initials[0].letter.style_id = None  # it has no font, and no image shows it
        page.regions[0].lines[4].words.pop()
        bad = check_ink(Book("b", "", "", pages=[page]), drawn.ws)
        self.assertFalse(bad["complete"])
        self.assertEqual([(m["page"], m["pieces"], m["largest"][0]) for m in bad["missing"]],
                         [(0, 5, [100, 850, 60, 90])])

    def test_what_stage_3_took_for_dirt_is_not_missing(self):
        drawn = _Page(self, ROWS)
        drawn.image[200:240, 960:970] = 30
        got, _ = drawn.claim(Reader())
        ink = check_ink(Book("b", "", "", pages=[got]), drawn.ws)
        self.assertTrue(ink["complete"])
        self.assertGreater(ink["shares"]["dirt"], 0)


def replace_box(word: Word, box: Box) -> Word:
    return Word(word.text, box, word.confidence, glyphs=word.glyphs)


if __name__ == "__main__":
    unittest.main()
