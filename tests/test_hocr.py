import unittest

from cassiodorus.shared.engines.hocr import within
from cassiodorus.shared.model import Box, Glyph, Line, RegionType, Word


def _word(text: str, x: int, w: int) -> Word:
    size = w // len(text)
    return Word(text, Box(x, 20, w, 30), 0.9, glyphs=[Glyph(c, Box(x + i * size, 20, size, 30), 0.9)
                                                      for i, c in enumerate(text)])


class WithinTest(unittest.TestCase):
    def test_boxes_end_at_the_area_and_marks_beyond_it_go(self):
        words = [_word("|", 92, 10), _word("Wort", 96, 80), _word("Ende", 340, 64)]
        blocks = [(Box(92, 20, 312, 30), RegionType.TEXT, [Line("l", Box(92, 20, 312, 30), words, None)]),
                  (Box(90, 60, 9, 30), RegionType.TEXT, [Line("m", Box(90, 60, 9, 30), [_word("i", 90, 9)], None)])]
        (box, _, lines), = within(blocks, Box(100, 0, 300, 200))
        self.assertEqual(box, Box(100, 20, 300, 30))
        self.assertEqual([w.text for w in lines[0].words], ["Wort", "Ende"])
        for b in [lines[0].box] + [x.box for w in lines[0].words for x in (w, *w.glyphs)]:
            self.assertTrue(b.x >= 100 and b.right <= 400 and b.w > 0, b)


if __name__ == "__main__":
    unittest.main()
