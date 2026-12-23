"""Printed decoration: rules and drop caps found in the ink, a cap's letter put back, the cropper."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Line, Page, PageImages, Provenance, Region, RegionType, Word, prepend_initial
from cassiodorus.stages.assets.crop_assets import AssetCropper
from cassiodorus.stages.first_read.page_decoration import (_read_letters_beside, _fill_broad_strokes, _build_layer,
                                                           _find_letter_areas, _is_misread_cap, _build_picture_regions,
                                                   _find_shading, decorate_page)
from cassiodorus.stages.first_read.ornaments import Decoration, find_decoration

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

    def test_an_ornament_read_into_the_line_beside_it_is_no_letter_of_it(self):
        for tall, letter in ((140, False),
                             (100, True)):  # the frame's corner beside the page's title; a primer's capital
            with self.subTest(tall=tall):
                img, words = _page()
                cv2.ellipse(img, (150, 120), (45, tall // 2), 0, 0, 360, 0, 6)
                blob = Box(105, 120 - tall // 2, 90, tall)
                title = [(Box(x, 104, 110, 32), "Festa", 0.95) for x in (300, 440, 580)]
                line = Box(105, blob.y, 585, tall)
                deco = find_decoration(img, LH, [*words, (blob, "C", 0.3), *title], [(line, 4)])
                self.assertEqual(any(b.x < 200 and b.y < 180 for b in deco.ornaments), not letter)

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

    def test_a_picture_is_shown_whole(self):
        img, words = _page()
        cv2.ellipse(img, (500, 700), (200, 160), 0, 0, 360, 0, 5)  # a dark body: only its outline is ink
        rng = np.random.default_rng(1)
        for x, y in rng.integers((285, 525), (330, 875), (400, 2)):
            img[y:y + 2, x:x + 2] = 0  # dots beside it, too small to count
        shading = (Box(420, 650, 90, 32), "wii", 0.4)
        img[655:675, 425:500] = 0
        deco = find_decoration(img, LH, [*words, shading], [])
        (picture,) = deco.pictures
        self.assertTrue(picture.x <= 290 and picture.right >= 700, picture)
        self.assertTrue(picture.y <= 540 and picture.bottom >= 860, picture)
        self.assertTrue((deco.mask[655:675, 425:500] > 0).all())  # so the misread word goes
        self.assertTrue(all(not deco.mask[b.y:b.bottom, b.x:b.right].any() for b, _, _ in words))

    def test_a_picture_ends_where_the_text_around_it_begins(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        cv2.ellipse(img, (500, 600), (200, 160), 0, 0, 360, 0, 5)
        for x in range(120, 860, 12):  # dots up to the caption and between its words
            img[765:830, x:x + 2] = 0
        caption = [(Box(280 + 140 * k, 800, 110, 32), "verba", 0.9) for k in range(4)]
        deco = find_decoration(img, LH, [*words, *caption], [(Box(280, 800, 530, 32), 4)])
        (picture,) = deco.pictures
        self.assertTrue(765 < picture.bottom <= 800 and picture.x < 200, picture)
        caption = [(Box(280, 800, 110, 32), "Fig.", 0.9), (Box(420, 800, 390, 32), "1A.", 0.2)]  # one word is enough
        (picture,) = find_decoration(img, LH, [*words, *caption], [(Box(280, 800, 530, 32), 2)]).pictures
        self.assertTrue(765 < picture.bottom <= 800, picture)

    def test_shading_is_no_word_but_a_label_is(self):
        gray = np.full((400, 400), 220, np.uint8)
        gray[50:200, 50:350] = 80
        gray[305:325, 155:205] = 40
        shading, label = Box(150, 100, 60, 30), Box(150, 300, 60, 30)
        words = [(shading, "wii", 0.7), (label, "Fig.", 0.7), (shading, "WEIN", 0.95)]
        self.assertEqual(_find_shading(words, gray, LH), [True, False, False])
        shadowed = np.rint(gray * np.linspace(1, 0.6, 400)).astype(np.uint8)
        self.assertEqual(_find_shading([(Box(330, 300, 60, 30), "Ende", 0.7)], shadowed, LH), [False])

    def test_dark_parts_of_a_picture_beside_text_are_no_caps(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        cv2.ellipse(img, (240, 520), (120, 90), 0, 0, 360, 0, 5)  # a picture, its lower part like a cap...
        cv2.rectangle(img, (100, 612), (330, 780), 0, 5)
        cv2.line(img, (240, 605), (240, 615), 0, 5)
        for n in range(4):  # ...with the caption's lines beside it, and text of its column under it
            words += [(Box(400 + 140 * k, 615 + 45 * n, 110, 32), "verba", 0.95) for k in range(3)]
            words.append((Box(100, 820 + 45 * n, 110, 32), "verba", 0.95))
        for b, _, _ in words[12:]:
            for c in range(5):
                cv2.rectangle(img, (b.x + c * 22, b.y + 4), (b.x + c * 22 + 14, b.y + 30), 0, -1)
        deco = find_decoration(img, LH, words, [])
        self.assertEqual((deco.caps, len(deco.pictures)), ([], 1))
        self.assertTrue(deco.pictures[0].y <= 432 and deco.pictures[0].bottom >= 778, deco.pictures)

    def test_a_corner_of_the_page_frame_is_no_picture_but_one_beside_a_column_rule_is(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        h, w = img.shape
        cv2.line(img, (60, 240), (60, h - 60), 0, 5)  # the frame's lines, up to its corner
        cv2.line(img, (255, 60), (w - 60, 60), 0, 5)
        cv2.ellipse(img, (150, 140), (100, 90), 0, 0, 360, 0, 5)
        cv2.line(img, (w // 2, 100), (w // 2, h - 60), 0, 5)  # the rule between the columns
        cv2.ellipse(img, (w // 2 + 160, 600), (120, 100), 0, 0, 360, 0, 5)
        deco = find_decoration(img, LH, [], [])
        self.assertEqual(len(deco.pictures), 1, deco.pictures)
        self.assertGreater(deco.pictures[0].x, w // 2)
        # without level lines (this one and the page's own) the upright one is the edge of the scan, beside a picture
        img[55:66, 255:] = 255
        img[30:46] = 255
        self.assertEqual(len(find_decoration(img, LH, [], []).pictures), 2)

    def test_a_framed_notice_and_a_shadow_at_the_edge_are_no_pictures(self):
        img, words = _page()
        cv2.ellipse(img, (450, 700), (300, 200), 0, 0, 360, 0, 6)
        notice = [(Box(300 + 130 * k, 640 + 50 * n, 110, 32), "verba", 0.9) for k in range(3) for n in range(3)]
        for b, _, _ in notice:
            for c in range(5):
                cv2.rectangle(img, (b.x + c * 22, b.y + 4), (b.x + c * 22 + 14, b.y + 30), 0, -1)
        self.assertEqual(find_decoration(img, LH, [*words, *notice], []).pictures, [])
        img, words = _page()
        img[:, :60] = 255
        cv2.ellipse(img, (105, 700), (100, 150), 0, 0, 360, 0, 6)  # 5 pixels from the edge of the scan
        self.assertEqual(find_decoration(img, LH, words, []).pictures, [])

    def test_broad_strokes_are_filled_but_not_counters_or_words(self):
        gray = np.full((400, 400), 235, np.uint8)
        gray[100:200, 100:140] = 110  # a broad stem, its inside white in the black-and-white image
        cv2.circle(gray, (220, 150), 40, 110, 8)  # a bowl with paper inside
        gray[150:170, 146:156] = 90  # a word's letter close by
        mask = np.where(gray == 110, 255, 0).astype(np.uint8)
        mask[110:190, 108:132] = 0
        filled = _fill_broad_strokes(mask, gray, [Box(144, 145, 20, 30)], LH)
        self.assertTrue((filled[100:200, 100:140] > 0).all())
        self.assertEqual(int(filled[140:160, 210:230].max()), 0)
        self.assertEqual(int(filled[150:170, 146:156].max()), 0)


class PictureTest(unittest.TestCase):
    def test_a_picture_is_a_region_of_its_own_without_the_words_in_it(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            gray = np.full((1200, 900), 200, np.uint8)
            gray[300:700, 200:700] = 90
            cv2.imwrite(str(workspace.make_page_folder(0) / "gray.png"), gray)
            word = Word("Fig.", Box(220, 640, 60, 40), 0.9)
            page = Page(0, 900, 1200, 300.0,
                        PageImages("m", gray=workspace.to_relative(workspace.make_page_folder(0) / "gray.png")),
                        regions=[Region("r", RegionType.TEXT, word.box, [Line("l", word.box, [word])])])
            mask = np.zeros((1200, 900), np.uint8)
            mask[300:304, 200:700] = mask[40:44, 100:800] = 255  # the picture's outline, and a rule
            deco = Decoration(rules=[Box(100, 40, 700, 4)], pictures=[Box(180, 280, 540, 440)], mask=mask)
            (region,) = _build_picture_regions(page, deco, workspace)
            self.assertEqual((region.type, region.box), (RegionType.FIGURE, deco.pictures[0]))
            image = cv2.imread(str(workspace.to_absolute(region.fallback_image)), cv2.IMREAD_UNCHANGED)
            self.assertEqual((int(image[5, 5, 0]), int(image[5, 5, 3])), (255, 255))  # white paper
            self.assertTrue(100 < image[200, 200, 0] < 130)  # the dark inside, though it is no ink
            self.assertEqual(int(image[365:395, 45:95, 3].max()), 0)  # the word stays text
            layer, shown = _build_layer(page, deco.mask, deco, workspace, LH)
            self.assertTrue(layer.box.bottom < 60 and not shown[280:720].any())  # and nothing is shown twice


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
                                                        provenance=Provenance("first_read", "fake")))

        return _read_letters_beside(SimpleNamespace(read=read), self.page, self.region, self.free, LH, None)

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
        self.assertEqual(len(_find_letter_areas(self.free, self.region.box, LH)), 1)
        self.assertEqual(_find_letter_areas(self.free & ~self.free, self.region.box, LH), [])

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


class SwallowedCapTest(unittest.TestCase):
    """A word beside a drop cap whose box, as it was read, reaches over the cap."""

    def _decorated(self, text: str, box: Box) -> tuple[list[Word], int]:
        img, words = _page()
        words = [(box, text, 0.95) if b == Box(190, 250, 110, 32) else (b, t, c) for b, t, c in words]
        lines = [Line(f"l{y}", Box(100, y, 700, 32), [Word(t, b, c) for b, t, c in words if abs(b.bottom - y - 32) < 9])
                 for y in (205, 250, 300)]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 32), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(tmp) / name), img)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[Region("text", RegionType.TEXT, Box(100, 200, 700, 620), lines=lines)])
            got, caps, _ = decorate_page(page, LH, SimpleNamespace(read=lambda *_: None, candidates=lambda _: []),
                                         Workspace(Path(tmp)))
        return got.regions[0].lines[1].words, len(caps)

    def test_the_word_ends_where_the_cap_does(self):
        words, caps = self._decorated("verba", Box(98, 198, 202, 92))
        self.assertEqual(caps, 1)
        self.assertEqual((words[0].text, words[0].box), ("verba", Box(190, 254, 103, 27)))
        self.assertEqual(words[1].box, Box(330, 250, 110, 32))

    def test_a_large_letter_that_the_word_needs_is_its_own(self):
        box = Box(98, 198, 202, 92)
        words, caps = self._decorated("Deverbales", box)
        self.assertEqual((words[0].box, caps), (box, 0))


class MisreadCapTest(unittest.TestCase):
    def test_only_words_at_the_cap_are_misreads_of_it(self):
        cap = Box(100, 200, 80, 90)
        self.assertTrue(_is_misread_cap(Word("Rl", Box(105, 205, 60, 80), 0.4), cap))
        self.assertTrue(_is_misread_cap(Word("REpleti", Box(102, 240, 200, 32), 0.3), cap))  # with the word beside it
        self.assertFalse(_is_misread_cap(Word("Quæsumus", Box(110, 700, 200, 40), 0.07),
                                         cap))  # far below, in its column
        self.assertFalse(_is_misread_cap(Word("Jerosólymis", Box(155, 260, 300, 40), 0.03), cap))  # beside it, touching

    def test_a_well_read_word_stays(self):
        self.assertFalse(_is_misread_cap(Word("Oratio", Box(100, 190, 150, 40), 0.95), Box(100, 200, 80, 90)))


class InitialTest(unittest.TestCase):
    def test_with_initial(self):
        self.assertEqual(prepend_initial("Q", "Uos"), "Quos")
        self.assertEqual(prepend_initial("I", "N"), "In")
        self.assertEqual(prepend_initial("F", "RATRES"), "FRATRES")
        self.assertEqual(prepend_initial("A", "Doráte:"), "Adoráte:")

    def test_line_text_reads_whole(self):
        line = Line("l", Box(0, 0, 10, 10), [Word("Uos", Box(0, 0, 5, 5)), Word("tantis,", Box(6, 0, 4, 5))],
                    initial="Q")
        self.assertEqual(line.text, "Quos tantis,")


class CropperTest(unittest.TestCase):
    def test_a_picture_of_a_toned_gray_scan_stands_on_white(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            page = np.full((1600, 1200), 175, np.uint8)
            cv2.circle(page, (600, 800), 200, 40, 12)
            cv2.imwrite(str(root / "g.png"), page)
            scan = Page(0, 1200, 1600, 300.0, PageImages("g.png", gray="g.png"))
            out = AssetCropper().crop(scan, (300, 500, 600, 600), root / "r.png", Workspace(root))
            crop = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            self.assertGreaterEqual(int(crop[0].min()), 250)
            self.assertLess(int(crop.min()), 80)

    def test_a_gray_page_that_is_white_already_is_cut_as_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            page = np.full((1600, 1200), 254, np.uint8)
            page[500:1100, 300:900] = np.random.default_rng(2).integers(60, 235, (600, 600), np.uint8)
            cv2.imwrite(str(root / "g.png"), page)
            scan = Page(0, 1200, 1600, 300.0, PageImages("g.png", gray="g.png"))
            out = AssetCropper().crop(scan, (250, 450, 700, 700), root / "r.png", Workspace(root))
            self.assertTrue(np.array_equal(cv2.imread(str(out), cv2.IMREAD_GRAYSCALE), page[450:1150, 250:950]))

    def test_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((100, 80), 200, np.uint8)
            img[10:30, 20:50] = 0
            cv2.imwrite(str(root / "gray.png"), img)
            page = Page(0, 80, 100, 300.0, PageImages(master="gray.png", gray="gray.png"))
            out = AssetCropper().crop(page, (20, 10, 30, 20), root / "out" / "r.png", Workspace(root))
            crop = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(crop.shape, (20, 30))
            self.assertEqual(int(crop.max()), 0)


if __name__ == "__main__":
    unittest.main()
