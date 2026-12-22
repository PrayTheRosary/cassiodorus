"""Printed decoration: rules and drop caps found in the ink, a cap's letter put back, the cropper."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Line, Page, PageImages, Provenance, Region, RegionType, Word, with_initial
from cassiodorus.stages.assets.opencv import OpenCvCropper
from cassiodorus.stages.recognize.decorate import (_beside, _filled, _letters, _misread_cap, cap_letter,
                                                   decorate_page, fold)
from cassiodorus.stages.recognize.ornaments import find_decoration

LH = 40  # line height of the synthetic page


def _page() -> tuple[np.ndarray, list[tuple[Box, str, float]]]:
    """A framed page: a drop cap two lines tall, three lines of "text" beside and under it."""
    img = np.full((1200, 900), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (860, 1160), 0, 8)  # the frame
    words = []
    cv2.rectangle(img, (100, 200), (175, 290), 0, -1)  # the cap: a solid block 2.25 lines tall
    cv2.rectangle(img, (120, 220), (155, 270), 255, -1)
    for row, (x0, y0) in enumerate([(190, 205), (190, 250), (100, 300)]):
        for k in range(4):  # words: rows of small blobs, 0.7 line heights tall
            x = x0 + k * 140
            for c in range(5):
                cv2.rectangle(img, (x + c * 22, y0 + 4), (x + c * 22 + 14, y0 + 30), 0, -1)
            words.append((Box(x, y0, 110, 32), "verba", 0.95))
    return img, words


class DecorationTest(unittest.TestCase):
    def test_frame_and_cap(self):
        img, words = _page()
        deco = find_decoration(img, LH, words, [])
        self.assertGreaterEqual(len(deco.rules), 4)  # the frame's four sides
        self.assertEqual(len(deco.caps), 1)
        cap = deco.caps[0]
        self.assertTrue(abs(cap.x - 100) <= 2 and abs(cap.y - 200) <= 2)
        self.assertFalse(deco.ornaments)
        for box, _, _ in words:  # no text ink is taken for decoration
            self.assertEqual(int(np.count_nonzero(deco.mask[box.y:box.bottom, box.x:box.right])), 0)

    def test_text_is_not_decoration(self):
        img, words = _page()
        img[200:291, 100:176] = 255  # no cap: the first two rows simply start further right
        deco = find_decoration(img, LH, words, [])
        self.assertFalse(deco.caps)
        self.assertFalse(deco.ornaments)


    def test_an_ornament_read_as_a_word_is_still_shown_with_its_ends(self):
        img, words = _page()
        cv2.ellipse(img, (450, 500), (150, 32), 0, 0, 360, 0, 6)  # an ornament between paragraphs...
        cv2.ellipse(img, (640, 500), (32, 16), 0, 0, 360, 0, 5)  # ...and its end, broken off
        strip = Box(296, 464, 384, 72)
        deco = find_decoration(img, LH, [*words, (strip, "SAEIA", 0.33)], [(strip, 1)])
        self.assertEqual(len(deco.ornaments), 1)
        self.assertGreaterEqual(deco.ornaments[0].right, 672)
        ink = img[464:536, 290:680] < 128
        self.assertTrue((deco.mask[464:536, 290:680][ink] > 0).all())

    def test_a_rubric_beside_an_ornament_stays_text(self):
        img, words = _page()
        cv2.ellipse(img, (450, 500), (150, 32), 0, 0, 360, 0, 6)
        rubric = Box(610, 480, 110, 32)
        for c in range(5):
            cv2.rectangle(img, (610 + c * 22, 484), (624 + c * 22, 510), 0, -1)
        deco = find_decoration(img, LH, [*words, (rubric, "verba", 0.35)], [])
        self.assertFalse(deco.mask[rubric.y:rubric.bottom, rubric.x:rubric.right].any())

    def test_the_dark_around_a_photographed_page_is_not_decoration(self):
        img, words = _page()
        img[:, :30] = img[1170:, :] = img[:, 870:] = 0  # the table under the book, on three sides
        words[5] = (words[5][0], "v3rb4", 0.1)  # a word hardly read
        deco = find_decoration(img, LH, words, [])
        self.assertFalse(deco.ornaments)
        self.assertEqual(int(deco.mask[1180:, 100:800].max()), 0)
        b = words[5][0]
        self.assertEqual(int(deco.mask[b.y:b.bottom, b.x:b.right].max()), 0)

    def test_broad_strokes_are_filled_but_not_counters_or_words(self):
        gray = np.full((400, 400), 235, np.uint8)
        gray[100:200, 100:140] = 110  # a broad stem, its inside white in the black-and-white image
        cv2.circle(gray, (220, 150), 40, 110, 8)  # a bowl with paper inside
        gray[150:170, 146:156] = 90  # a word's letter close by
        mask = np.where(gray == 110, 255, 0).astype(np.uint8)
        mask[110:190, 108:132] = 0
        filled = _filled(mask, gray, [Box(144, 145, 20, 30)], LH)
        self.assertTrue((filled[100:200, 100:140] > 0).all())
        self.assertEqual(int(filled[140:160, 210:230].max()), 0)
        self.assertEqual(int(filled[150:170, 146:156].max()), 0)


class BesideTest(unittest.TestCase):
    """A running title in one region with a head band, which the layer shows without the title."""

    def setUp(self):
        self.free = np.zeros((400, 900), bool)
        for c in range(11):
            self.free[104:130, 300 + 22 * c:314 + 22 * c] = True
        self.region = Region("r1", RegionType.TEXT, Box(40, 20, 820, 160), fallback_image="", fallback_reason="unsure")
        self.page = Page(0, 900, 400, 300.0, PageImages("x"))

    def _regions(self, confidence: float) -> list[Region]:
        def read(page, region, workspace, at_least):
            line = Line("l", region.box, [Word("Dominica", region.box, confidence)])
            return SimpleNamespace(read=SimpleNamespace(lines=[line], confidence=confidence,
                                                        provenance=Provenance("recognize", "fake")))

        return _beside(SimpleNamespace(read=read), self.page, self.region, self.free, LH, None)

    def test_a_title_beside_a_head_band_is_text(self):
        (title,) = self._regions(0.9)
        self.assertEqual([ln.text for ln in title.lines], ["Dominica"])
        self.assertIsNone(title.fallback_image)
        self.assertTrue(title.box.x <= 300 and title.box.right >= 534 and title.box.h < 60, title.box)

    def test_one_that_cannot_be_read_stays_an_image(self):
        (title,) = self._regions(0.2)
        self.assertEqual((title.lines, title.fallback_image), ([], ""))
        self.assertTrue(title.box.h < 60)

    def test_letters_the_layer_shows_are_none(self):
        self.assertEqual(len(_letters(self.free, self.region.box, LH)), 1)
        self.assertEqual(_letters(self.free & ~self.free, self.region.box, LH), [])

    def test_a_title_under_a_band_is_not_lost_with_its_region(self):
        img, words = _page()
        cv2.rectangle(img, (100, 80), (800, 130), 0, -1)  # a head band, and under it a title
        for c in range(9):
            cv2.rectangle(img, (350 + 22 * c, 150), (364 + 22 * c, 176), 0, -1)
        lines = [Line(f"l{y}", Box(100, y, 700, 32), [Word(t, b, c) for b, t, c in words if b.y == y])
                 for y in sorted({b.y for b, _, _ in words})]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 32), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(3)]
        head = Region("head", RegionType.TEXT, Box(90, 70, 720, 115), fallback_image="", fallback_reason="unsure")
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(tmp) / name), img)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[head, Region("text", RegionType.TEXT, Box(100, 200, 700, 620), lines=lines)])
            router = SimpleNamespace(read=lambda *_: None, candidates=lambda _: [])
            got, _, _ = decorate_page(page, LH, router, Workspace(Path(tmp)))
        (title,) = [r for r in got.regions if r.id.startswith("head")]
        self.assertTrue(140 <= title.box.y <= 150 and 176 <= title.box.bottom <= 185, title.box)
        self.assertEqual(title.fallback_image, "")

    def test_specks_are_nothing(self):
        self.free[:] = False
        self.free[100:104, 300:304] = True
        self.assertEqual(self._regions(0.9), [])


class MisreadCapTest(unittest.TestCase):
    def test_only_words_at_the_cap_are_misreads_of_it(self):
        cap = Box(100, 200, 80, 90)
        self.assertTrue(_misread_cap(Word("Rl", Box(105, 205, 60, 80), 0.4), cap))
        self.assertTrue(_misread_cap(Word("REpleti", Box(102, 240, 200, 32), 0.3), cap))  # with the word beside it
        self.assertFalse(_misread_cap(Word("Quæsumus", Box(110, 700, 200, 40), 0.07), cap))  # far below, in its column
        self.assertFalse(_misread_cap(Word("Jerosólymis", Box(155, 260, 300, 40), 0.03), cap))  # beside it, touching

    def test_a_well_read_word_stays(self):
        self.assertFalse(_misread_cap(Word("Oratio", Box(100, 190, 150, 40), 0.95), Box(100, 200, 80, 90)))


class InitialTest(unittest.TestCase):
    def test_with_initial(self):
        self.assertEqual(with_initial("Q", "Uos"), "Quos")
        self.assertEqual(with_initial("I", "N"), "In")
        self.assertEqual(with_initial("F", "RATRES"), "FRATRES")
        self.assertEqual(with_initial("A", "Doráte:"), "Adoráte:")

    def test_line_text_reads_whole(self):
        line = Line("l", Box(0, 0, 10, 10), [Word("Uos", Box(0, 0, 5, 5)), Word("tantis,", Box(6, 0, 4, 5))],
                    initial="Q")
        self.assertEqual(line.text, "Quos tantis,")

    def test_cap_letter(self):
        counts = Counter({"quos": 150, "suos": 100, "tuos": 90, "fratres": 110, "deus": 300, "meus": 40})
        lexicons = [frozenset({"quos", "suos", "tuos", "fratres", "deus", "meus", "nillo"})]
        self.assertEqual(cap_letter("Ratres:", (), counts, lexicons), "F")  # only one letter makes a word
        self.assertEqual(cap_letter("Eus,", (), counts, lexicons), "D")  # far more often than "meus"
        self.assertEqual(cap_letter("Uos", (), counts, lexicons), "")  # quos, suos, tuos: too close...
        self.assertEqual(cap_letter("Uos", ("Q",), counts, lexicons), "Q")  # ...until the cap is read
        self.assertEqual(cap_letter("illo", (), counts, lexicons), "")  # in the word list, never in the book
        self.assertEqual(cap_letter("—", (), counts, lexicons), "")

    def test_fold(self):
        self.assertEqual(fold("Concéde"), "concede")
        self.assertEqual(fold("Chriſtus"), "christus")


class CropperTest(unittest.TestCase):
    def test_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((100, 80), 200, np.uint8)
            img[10:30, 20:50] = 0
            cv2.imwrite(str(root / "gray.png"), img)
            page = Page(0, 80, 100, 300.0, PageImages(master="gray.png", gray="gray.png"))
            out = OpenCvCropper().crop(page, (20, 10, 30, 20), root / "out" / "r.png", Workspace(root))
            crop = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(crop.shape, (20, 30))
            self.assertEqual(int(crop.max()), 0)


if __name__ == "__main__":
    unittest.main()
