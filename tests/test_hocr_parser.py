import unittest

from cassiodorus.shared.engines.hocr_parser import parse_hocr, clip_blocks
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
        (box, _, lines), = clip_blocks(blocks, Box(100, 0, 300, 200))
        self.assertEqual(box, Box(100, 20, 300, 30))
        self.assertEqual([w.text for w in lines[0].words], ["Wort", "Ende"])
        for b in [lines[0].box] + [x.box for w in lines[0].words for x in (w, *w.glyphs)]:
            self.assertTrue(b.x >= 100 and b.right <= 400 and b.w > 0, b)


def _hocr(*words: list[tuple[str, int, int]]) -> str:
    """A page of one line, 40 pixels high; each word is a list of its letters with their left and right edges."""
    spans = "".join(
        f'<span class="ocrx_word" title="bbox {word[0][1]} 0 {max(b for _, _, b in word)} 40; x_wconf 90">'
        + "".join(f'<span class="ocrx_cinfo" title="x_bboxes {a} 0 {b} 40; x_conf 90">{c}</span>' for c, a, b in word)
        + "</span>" for word in words)
    line = f'<span class="ocr_line" title="bbox 0 0 400 40">{spans}</span>'
    return ('<html xmlns="http://www.w3.org/1999/xhtml"><body><div class="ocr_carea" title="bbox 0 0 400 40">'
            f"{line}</div></body></html>")


class LineTest(unittest.TestCase):
    def test_a_word_ends_where_the_next_begins(self):
        stray = [("t", 10, 30), ("e", 32, 390)]  # its last letter's box runs on to the end of the line
        slanted = [("d", 60, 80), ("f", 82, 113)]  # reaches a little into the next word, as printed
        (_, _, (line,)), = parse_hocr(_hocr(stray, slanted, [("a", 110, 130)]), "p")
        self.assertEqual([(w.box.x, w.box.right) for w in line.words], [(10, 60), (60, 113), (110, 130)])
        self.assertEqual([g.box.right for w in line.words for g in w.glyphs], [30, 60, 80, 113, 130])


if __name__ == "__main__":
    unittest.main()
