"""Captions printed beside other text, found and put into blocks of their own."""

import unittest

import numpy as np

from cassiodorus.shared.engines.side_captions import find_side_captions, split_off_captions
from cassiodorus.shared.model import Box, Line, RegionType, Word, find_enclosing_box

SIZE, PITCH = 20, 30  # a line's height and the distance to the next


def _words(y: int, x0: int, x1: int, shift: int = 0) -> list[Word]:
    """Words of 60 pixels and spaces of 6 from x0 to x1, the first one shorter by shift."""
    out, x, width = [], x0, 60 - shift
    while x < x1:
        w = min(width, x1 - x)
        out.append(Word("word", Box(x, y, w, SIZE)))
        x, width = x + w + 6, 60
    return out


def _line(n: int, words: list[Word]) -> Line:
    return Line(f"l{n}", find_enclosing_box([w.box for w in words]), words)


def _page(lines: list[Line], pictures: list[Box]) -> np.ndarray:
    ink = np.zeros((900, 1000), np.uint8)
    for w in (w for line in lines for w in line.words):
        ink[w.box.y:w.box.bottom, w.box.x:w.box.right] = 1
    for p in pictures:
        ink[p.y:p.bottom:3, p.x:p.right:2] = 1
    return ink


def _around_a_picture() -> tuple[list[Line], list[Box]]:
    """Two full lines, ten beside a picture, three read across it and its caption, one beside, and a full one."""
    rows = [_words(140 + PITCH * i, 50, 950, 7 * i) for i in range(2)]
    rows += [_words(200 + PITCH * i, 430, 950, 5 * i) for i in range(10)]
    rows += [_words(500 + PITCH * i, 50, 400, 9 * i) + _words(500 + PITCH * i, 430, 950, 5 * i) for i in range(3)]
    rows += [_words(590, 430, 950), _words(620, 50, 950, 20)]
    return [_line(n, words) for n, words in enumerate(rows)], [Box(50, 200, 350, 294)]


class CaptionTest(unittest.TestCase):
    def test_a_caption_beside_text_that_runs_around_its_picture(self):
        lines, pictures = _around_a_picture()
        found = find_side_captions(_page(lines, pictures), [(Box(50, 140, 900, 500), RegionType.TEXT, lines)], SIZE)
        self.assertEqual([f.captions for f in found], [(True, False)])
        left, right = found[0].left, found[0].right
        self.assertEqual((left.x, left.y, right.right, right.bottom), (50, 500, 950, 610))
        self.assertTrue(400 <= left.right <= 430)

    def test_without_a_picture_over_it_it_is_no_caption(self):
        lines, _ = _around_a_picture()
        block = Box(50, 140, 900, 500), RegionType.TEXT, lines
        self.assertEqual(find_side_captions(_page(lines, []), [block], SIZE), [])

    def test_the_captions_of_two_pictures_side_by_side(self):
        rows = [_words(500 + PITCH * i, 50, 450, 9 * i) + _words(500 + PITCH * i, 550, 950, 5 * i) for i in range(3)]
        lines = [_line(n, words) for n, words in enumerate(rows)]
        pictures = [Box(50, 200, 400, 290), Box(550, 200, 400, 290)]
        found = find_side_captions(_page(lines, pictures), [(Box(50, 500, 900, 80), RegionType.TEXT, lines)], SIZE)
        self.assertEqual([f.captions for f in found], [(True, True)])

    def test_the_strip_ends_where_text_goes_on_under_both(self):
        rows = [_words(500 + PITCH * i, 50, 450, 9 * i) + _words(500 + PITCH * i, 490, 950, 5 * i) for i in range(3)]
        rows += [_words(620 + PITCH * i, 50, 460) + _words(620 + PITCH * i, 476, 950) for i in range(2)]
        lines = [_line(n, words) for n, words in enumerate(rows)]
        pictures = [Box(50, 200, 400, 290), Box(490, 200, 460, 290)]
        found = find_side_captions(_page(lines, pictures), [(Box(50, 500, 900, 170), RegionType.TEXT, lines)], SIZE)
        self.assertEqual([(f.captions, f.left.bottom) for f in found], [((True, True), 580)])

    def test_text_that_goes_on_in_full_width_under_a_picture(self):
        rows = [_words(200 + PITCH * i, 430, 950, 5 * i) for i in range(10)]
        rows += [_words(500, 50, 400) + _words(500, 414, 950), _words(530, 50, 402) + _words(530, 416, 950)]
        lines = [_line(n, words) for n, words in enumerate(rows)]
        ink = _page(lines, [Box(50, 200, 350, 294)])
        self.assertEqual(find_side_captions(ink, [(Box(50, 200, 900, 350), RegionType.TEXT, lines)], SIZE), [])

    def test_strokes_of_the_picture_read_as_dashes_are_no_caption(self):
        rows = [_words(200 + PITCH * i, 430, 950) for i in range(12)]
        lines = [_line(n, words) for n, words in enumerate(rows)]
        for line in lines[9:]:
            line.words.insert(0, Word("—", Box(60, line.box.y, 60, SIZE)))
        lines = [_line(n, line.words) for n, line in enumerate(lines)]
        ink = _page(lines, [Box(50, 200, 350, 350)])
        self.assertEqual(find_side_captions(ink, [(Box(50, 200, 900, 350), RegionType.TEXT, lines)], SIZE), [])

    def test_spaces_that_stand_under_each_other_do_not_part_one_caption(self):
        rows = [_words(500 + PITCH * i, 50, 450) + _words(500 + PITCH * i, 460, 950) for i in range(3)]
        lines = [_line(n, words) for n, words in enumerate(rows)]
        ink = _page(lines, [Box(50, 200, 900, 290)])
        self.assertEqual(find_side_captions(ink, [(Box(50, 500, 900, 80), RegionType.TEXT, lines)], SIZE), [])

    def test_each_side_goes_where_it_belongs(self):
        lines, pictures = _around_a_picture()
        block = Box(50, 140, 900, 500), RegionType.TEXT, lines
        found = find_side_captions(_page(lines, pictures), [block], SIZE)[0]
        caption = [_line(100 + i, _words(500 + PITCH * i, 50, 400)) for i in range(3)]
        text = [_line(200 + i, _words(500 + PITCH * i, 430, 950)) for i in range(4)]
        after = Box(50, 700, 900, 20), RegionType.TEXT, [_line(300, _words(700, 50, 950))]
        blocks = split_off_captions([block, after], [(found, caption, text)])
        self.assertEqual([kind for _, kind, _ in blocks], [RegionType.TEXT, RegionType.CAPTION, RegionType.TEXT])
        self.assertEqual([ln.id for ln in blocks[0][2]],
                         [*(f"l{i}" for i in range(12)), "l200", "l201", "l202", "l203", "l16"])
        self.assertEqual([ln.id for ln in blocks[1][2]], ["l100", "l101", "l102"])


if __name__ == "__main__":
    unittest.main()
