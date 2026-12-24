"""Blocks of text as LaTeX boxes: plain text, which TeX justifies (stages/emit/latex_blocks.py)."""

from __future__ import annotations

import copy
import re
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.model import (Book, Box, Font, Glyph, Initial, Line, Page, PageImages, Region, RegionType,
                                      TextStyle)
from cassiodorus.stages.emit import latex_words
from cassiodorus.stages.emit.latex_blocks import (_build_row, _find_word_letterspacing, _LetterStep,
                                                     _measure_letterspacings, measure_type_sizes)
from cassiodorus.stages.emit.latex_fonts import Faces
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.emit.latex_words import FontCommands
from test_latex_fonts import DPI, SIZE, TOOLS, WIDE, line, write_font

K = DPI / 72  # pixels a point


class BlocksTest(unittest.TestCase):
    """A column from 20 to 120 points, its lines 12 points apart."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        write_font(self.root / "s0.otf")

    def book(self, *lines: Line, initials: tuple[Initial, ...] = ()) -> Book:
        region = Region("r", RegionType.TEXT, Box(200, 300, 1000, 1200), list(lines), 0)
        page = Page(0, 2000, 2000, DPI, PageImages("m.png"), regions=[region], initials=list(initials))
        return Book("b", "", "", pages=[page], styles=[TextStyle("s0", "f0"), TextStyle("initials0", "f0", 30.0)],
                    fonts=[Font("f0", "", path="s0.otf")])

    def tex(self, *lines: Line, initials: tuple[Initial, ...] = ()) -> str:
        """What stands in the page's boxes."""
        out = convert_book_to_latex(self.book(*lines, initials=initials), self.root)
        return out.split("\\begin{document}")[1].split("(0.00,0.00)", 1)[1].split("\\end{picture}")[0].strip()

    def full(self, n: int, text: str = "annos dominorum mensi", x: float = 20) -> Line:
        return line(f"l{n}", text, x, 40 + 12 * n, 120)

    def test_images_are_named_from_the_documents_folder(self):
        picture = Region("p", RegionType.FIGURE, Box(0, 0, 100, 100), fallback_image="out/images/p.png")
        page = Page(0, 2000, 2000, DPI, PageImages("m.png"), regions=[picture])
        tex = convert_book_to_latex(Book("b", "", "", pages=[page]), self.root, self.root / "out" / "latex" / "fonts")
        self.assertIn("{../images/p.png}", tex)
        self.assertNotIn(str(self.root), tex)
        self.assertIn(f"{{{self.root.resolve()}/out/images/p.png}}",
                      convert_book_to_latex(Book("b", "", "", pages=[page]), self.root))

    def test_a_block_is_one_box_of_plain_text(self):
        tex = self.tex(self.full(0), self.full(1), line("l2", "mensi annos", 20, 64))
        self.assertEqual(tex.count("\\put"), 1)
        box = re.search(r"\\put\(([\d.]+),([\d.]+)\)\{\\cefontA\\cebox\{([\d.]+)\}\{([\d.]+)\}\{([\d.]+)\}", tex)
        left, up, width, size, leading = map(float, box.groups())
        self.assertAlmostEqual(left, 20, delta=0.1)
        self.assertAlmostEqual(up, 200 - 40, delta=0.1)
        self.assertAlmostEqual(width, 100, delta=1)
        self.assertAlmostEqual(size, SIZE, delta=0.1)
        self.assertAlmostEqual(leading, 12, delta=0.05)
        self.assertEqual(tex.split("%\n")[1],
                         "annos dominorum mensi\\cebr\nannos dominorum mensi\\cebr\nmensi annos\\par}}")

    def test_paragraphs_begin_with_their_indent(self):
        tex = self.tex(self.full(0), line("l1", "mensi", 20, 52), self.full(2, "mensi annos matrum", 28), self.full(3))
        self.assertRegex(tex, r"mensi\\par\n\\ceindent\{(7\.9|8\.0|8\.1)\}mensi annos matrum\\cebr\nannos dominorum")

    def test_centered_and_right_lines(self):
        middle, right = line("l2", "mensi", 57, 64), line("l4", "annos", 95, 88)
        tex = self.tex(self.full(0), self.full(1), middle, self.full(3), right)
        self.assertIn("{\\centering mensi\\par}", tex)
        self.assertIn("{\\raggedleft annos\\par}", tex)

    def test_lines_about_one_middle_are_centered_whatever_their_widths(self):
        """The second and the fourth happen to end at one place, which is not the block's edge."""
        ends = [(20, 120), (40, 100), (55, 85), (39, 101), (48, 92), (30, 110)]
        rows = [line(f"l{n}", "annos rex" if right - left < 50 else "annos dominorum mensi", left, 40 + 12 * n, right)
                for n, (left, right) in enumerate(ends)]
        tex = self.tex(*rows)
        self.assertEqual(tex.count("\\centering"), 6)
        self.assertNotIn("\\raggedleft", tex)
        self.assertNotIn("\\cehang", tex)
        (left, _, right), = self.boxes(tex)
        self.assertAlmostEqual(left, 20, delta=0.2)
        self.assertAlmostEqual(right, 120, delta=1)

    def test_a_justified_block_is_not_centered(self):
        tex = self.tex(*(self.full(n) for n in range(4)), line("l4", "mensi", 55, 88, 85))
        self.assertEqual(tex.count("\\centering"), 1)

    def test_a_drop_cap_has_room_beside_its_lines_alone(self):
        letter = Glyph("d", Box(200, 330, 200, 190), origin=200.0, baseline=520.0, style_id="initials0")
        tex = self.tex(self.full(0, "nnos matrum mens", 45), self.full(1, "nnos matrum mens", 45), self.full(2),
                       self.full(3), initials=(Initial(letter, "l0"),))
        self.assertRegex(tex, r"%\n\\cehang\{(24\.9|25\.0|25\.1)\}\{2\}\\cedrop\{-[\d.]+\}\{12\.0\}\{.*d\}nnos ")
        self.assertEqual(tex.count("\\put"), 1)

    def test_a_first_line_measured_into_its_drop_cap_begins_beside_it(self):
        letter = Glyph("d", Box(200, 330, 200, 190), origin=200.0, baseline=520.0, style_id="initials0")
        tex = self.tex(self.full(0, "nnos matrum mens", 37), self.full(1, "nnos matrum mens", 45), self.full(2),
                       self.full(3), initials=(Initial(letter, "l0"),))
        self.assertIn("\\cehang", tex)
        self.assertNotIn("\\ceindent", tex)

    def boxes(self, tex: str) -> list[tuple[float, float, float]]:
        """Of each box its left edge, its first baseline (down from the page's top) and its right edge."""
        found = re.findall(r"\\put\(([\d.]+),(-?[\d.]+)\)\{[^%\n]*?\\cebox\{([\d.]+)\}", tex)
        return [(float(x), 2000 / K - float(y), float(x) + float(w)) for x, y, w in found]

    def test_a_first_line_measured_a_little_off_does_not_move_its_column(self):
        rows = [self.full(n) for n in range(6)]
        off = line("l0", "annos dominorum mensi", 20, 40.6, 120)
        (_, there, _), = self.boxes(self.tex(*rows))
        (_, here, _), = self.boxes(self.tex(off, *rows[1:]))
        self.assertAlmostEqual(here, there, delta=0.1)

    def test_a_step_that_was_printed_stays(self):
        rows = [self.full(n) for n in range(3)] + [self.full(n + 0.5) for n in range(3, 6)]
        self.assertIn("\\vskip6.0bp", self.tex(*rows))

    def test_columns_above_each_other_share_their_edges(self):
        above = [self.full(n) for n in range(6)]
        below = [line(f"m{n}", "annos dominorum mensi", 21.2, 200 + 12 * n, 118.9) for n in range(4)]
        first, second = self.boxes(self.tex(*above, *below))
        self.assertAlmostEqual(first[0], second[0], delta=0.01)
        self.assertAlmostEqual(first[2], second[2], delta=0.06)

    def test_a_full_line_makes_its_column_as_wide_as_the_one_above(self):
        """Its two short lines end, or begin, at one place by chance."""
        above = [self.full(n) for n in range(6)]
        for name, begin, end in (("short at the right", 20, 62), ("short at the left", 78, 120)):
            with self.subTest(name):
                below = [line("m0", "annos dominorum mensi", 20, 200, 120), line("m1", "annos", begin, 212, end),
                         line("m2", "mensi", begin + 0.3, 224, end + 0.3)]
                tex = self.tex(*above, *below)
                first, second = self.boxes(tex)
                self.assertAlmostEqual(first[0], second[0], delta=0.01)
                self.assertAlmostEqual(first[2], second[2], delta=0.06)
                self.assertNotIn("\\cefit", tex)

    def test_a_verse_set_far_in_keeps_its_place_before_lines_set_in_less(self):
        """The second line of a hymn, beside the foot of a wide drop cap."""
        rows = [self.full(0), self.full(1), self.full(2, "nnos matrum men", 49), self.full(3, "nnos matrum mens", 29),
                self.full(4, "nnos matrum mens", 29), self.full(5)]
        tex = self.tex(*rows)
        self.assertRegex(tex, r"\\cehang\{(8\.9|9\.0|9\.1)\}\{3\}\\ceindent\{(19\.9|20\.0|20\.1)\}nnos matrum men\\")

    def test_a_line_too_long_makes_no_column_wider(self):
        rows = [self.full(n) for n in range(6)] + [line("l6", "annos dominorum mensi", 20, 112, 127)]
        (_, _, right), = self.boxes(self.tex(*rows))
        self.assertAlmostEqual(right, 120, delta=1)

    def test_a_centered_column_stays_about_its_middle(self):
        above = [self.full(n) for n in range(14)]
        half_widths = (24, 31, 38, 27, 35, 22, 40, 29, 33, 25, 37)
        rows = [line(f"m{n}", "annos dominorum", 60 - half, 240 + 12 * n, 60 + half)
                for n, half in enumerate(half_widths)] + [line("m11", "annos dominorum mensi", 25, 372, 120)]
        _, (left, _, right) = self.boxes(self.tex(*above, *rows))
        self.assertAlmostEqual((left + right) / 2, 60, delta=2)

    def test_a_column_set_in_keeps_its_own_edges(self):
        above = [self.full(n) for n in range(6)]
        inset = [line(f"m{n}", "annos dominorum mensi", 26, 200 + 12 * n, 114) for n in range(4)]
        first, second = self.boxes(self.tex(*above, *inset))
        self.assertAlmostEqual(second[0] - first[0], 6, delta=0.3)
        self.assertAlmostEqual(first[2] - second[2], 6, delta=0.3)

    def test_most_lines_may_stand_beside_a_picture(self):
        beside = [self.full(n, "nnos matrum mens", 45) for n in range(1, 6)]
        tex = self.tex(line("l0", "mensi", 57, 40), *beside, self.full(6), self.full(7))
        self.assertIn("\\cebox{99.5}", tex)
        self.assertIn("{\\centering mensi\\par}", tex)
        self.assertRegex(tex, r"\\cehang\{2[45]\.\d\}\{5\}nnos")

    def test_dirt_beside_a_line_does_not_move_it(self):
        dirty = self.full(1)
        word = dirty.words[0]
        word.box = Box(word.box.x - 150, word.box.y, word.box.w + 150, word.box.h)
        clean = self.tex(self.full(0), self.full(1), self.full(2))
        self.assertEqual(self.tex(self.full(0), dirty, self.full(2)), clean)
        word.glyphs[0].origin -= 150  # measured wrong too, in one line alone
        self.assertNotIn("indent", self.tex(self.full(0), dirty, self.full(2)))

    def test_a_wide_gap_in_a_line(self):
        def parted(n: int, *parts: Line) -> Line:
            box = Box(parts[0].box.x, parts[0].box.y, parts[-1].box.right - parts[0].box.x, parts[0].box.h)
            return Line(f"l{n}", box, [w for p in parts for w in p.words], x_height=parts[0].x_height)

        full = parted(1, line("a", "annos rex", 20, 52), line("b", "mensi", 95, 52))
        last = parted(2, line("c", "annos", 20, 64), line("d", "mensi", 70, 64))
        tex = self.tex(self.full(0), full, last)
        self.assertIn("annos rex\\hfill mensi\\cebr", tex)
        self.assertRegex(tex, r"annos\\hspace\{2[456]\.\dbp\}mensi\\par")
        few = parted(1, line("a", "annos", 20, 52), line("b", "rex", 62.5, 52), line("c", "mensi", 95, 52))
        self.assertIn("annos rex mensi\\cebr", self.tex(self.full(0), few, self.full(2)))  # justified

    def test_syllables_stand_under_their_notes(self):
        parts, x = [], 20.0
        for text, gap in (("te", 4), ("cti", 12), ("o", 3), ("ne", 3), ("cu", 0)):
            parts.append(line("p", text, x, 64))
            x += 5 * len(text) + gap
        chant = Line("l2", Box(200, parts[0].box.y, parts[-1].box.right - 200, 46), [p.words[0] for p in parts],
                     x_height=parts[0].x_height)
        self.assertRegex(self.tex(self.full(0), self.full(1), chant), r"te cti\\hspace\{1[12]\.\dbp\}o ne cu\\par")

    def test_a_title_over_both_columns_does_not_make_the_first_as_wide(self):
        left = [self.full(n) for n in range(12)]
        left[0] = line("l0", "annos dominorum mensi annos", 45, 40, 188)
        beside = [line(f"r{n}", "annos mensi", 130, 40 + 12 * n, 190) for n in range(1, 12)]
        last = line("r12", "nono", 135, 40 + 12 * 12)
        for lines in ([*left, *beside, last], [*beside, *left, last]):
            boxes = self.tex(*lines).split("\\put(")[1:]
            self.assertEqual([box[:3] for box in boxes if "nono" in box], ["130"])

    def test_a_line_that_fits_two_columns_stands_under_its_own(self):
        title = line("t", "annos dominorum mensi annos", 25, 40, 188)
        left = [self.full(n) for n in range(1, 8)]
        beside = [line(f"r{n}", "annos mensi", 130, 40 + 12 * n, 190) for n in range(1, 8)]
        beside[2] = line("r3", "nono", 145, 40 + 12 * 3)  # a heading: the first column has a line there further on
        boxes = self.tex(title, *left[:2], *beside, *left[2:]).split("\\put(")[1:]
        self.assertEqual([box[:3] for box in boxes if "nono" in box], ["130"])

    def test_a_heading_under_a_short_line_stays_in_its_column(self):
        tex = self.tex(self.full(0), self.full(1), line("l2", "et", 20, 64), line("l3", "nono", 60, 76), self.full(4))
        self.assertEqual(len(self.boxes(tex)), 1)

    def test_a_title_over_both_columns_has_its_own_width(self):
        title = line("t", "annos dominorum mensi annos", 45, 40, 188)
        left = [self.full(n) for n in range(1, 8)]
        beside = [line(f"r{n}", "annos mensi", 130, 40 + 12 * n, 190) for n in range(1, 8)]
        for lines in ([title, *left, *beside], [*beside, title, *left]):
            tex = self.tex(*lines)
            self.assertNotIn("\\cefit", tex)
            self.assertIn((45, 40, 188), [tuple(map(round, box)) for box in self.boxes(tex)])
        lower_title = line("u", "annos dominorum mensi nono", 45, 136, 188)  # and one between two pairs of columns
        lower_left = [self.full(n) for n in range(9, 14)]
        lower_beside = [line(f"s{n}", "annos mensi", 130, 40 + 12 * n, 190) for n in range(9, 14)]
        for lines in ([title, *left, lower_title, *lower_left, *beside, *lower_beside],
                      [*beside, *lower_beside, title, *left, lower_title, *lower_left]):
            boxes = [tuple(map(round, box)) for box in self.boxes(self.tex(*lines))]
            self.assertIn((45, 40, 188), boxes)
            self.assertIn((45, 136, 188), boxes)
        alone = self.boxes(self.tex(title, *left))  # no column beside: a long line of the same one
        self.assertEqual(len(alone), 1)

    def test_a_line_read_too_wide_beside_another_column_stays_in_its_own(self):
        left = [self.full(n) for n in range(12)]
        left[0] = line("l0", "annos dominorum mensi annos", 20, 40, 160)  # over the first letters of the line beside
        beside = [line(f"r{n}", "annos mensi", 130, 40 + 12 * n, 190) for n in range(12)]
        self.assertEqual(len(self.boxes(self.tex(*left, *beside))), 2)

    def test_a_line_above_a_drop_cap_keeps_its_place(self):
        letter = Glyph("d", Box(200, 450, 200, 190), origin=200.0, baseline=640.0, style_id="initials0")
        above = self.full(1, "annos matrum mensi", 31)
        tex = self.tex(self.full(0), above, self.full(2, "nnos matrum mens", 45), self.full(3, "nnos matrum mens", 45),
                       self.full(4), initials=(Initial(letter, "l2"),))
        self.assertRegex(tex, r"\\ceindent\{1[01]\.\d\}annos matrum mensi\\cefull\n\\cehang\{2[45]\.\d\}\{2\}\\cedrop")

    def test_a_drop_caps_line_read_too_far_left_keeps_its_room(self):
        letter = Glyph("d", Box(200, 330, 200, 190), origin=200.0, baseline=520.0, style_id="initials0")
        tex = self.tex(self.full(0, "annos matrum mens", 36), self.full(1, "nnos matrum mens", 45), self.full(2),
                       initials=(Initial(letter, "l0"),))
        self.assertRegex(tex, r"%\n\\cehang\{2[45]\.\d\}\{2\}\\cedrop")

    def test_a_block_beside_a_picture_is_justified_not_set_right(self):
        beside = [line(f"b{n}", "annos rex", 70, 40 + 12 * n, 120) for n in range(1, 5)]
        tex = self.tex(self.full(0), *beside, self.full(5), self.full(6))
        self.assertNotIn("raggedleft", tex)
        self.assertRegex(tex, r"\\cehang\{(49|50)\.\d\}\{4\}annos rex\\cebr\n(annos rex\\cebr\n){3}annos dominorum")

    def test_a_paragraph_may_begin_beside_a_picture(self):
        beside = [line(f"b{n}", "annos rex", x, 40 + 12 * n, 120) for n, x in ((1, 65), (2, 65), (3, 74), (4, 65))]
        tex = self.tex(self.full(0), *beside, self.full(5), self.full(6))
        self.assertRegex(tex, r"\\cehang\{4[45]\.\d\}\{2\}annos rex\\cebr\nannos rex\\cefull\n"
                              r"\\cehang\{4[45]\.\d\}\{2\}\\ceindent\{(8\.9|9\.\d)\}annos rex\\cebr\nannos rex\\cebr")

    def test_a_line_centered_beside_a_picture_stays_there(self):
        tex = self.tex(self.full(0), self.full(1), line("l2", "mensi", 64, 64), self.full(3))
        self.assertRegex(tex, r"\{\\centering\\cehang\{1[2-5]\.\d\}\{1\} mensi\\par\}")
        tex = self.tex(self.full(0), self.full(1), line("l2", "mensi", 50, 64), self.full(3))
        self.assertRegex(tex, r"\{\\centering\\cehang\{-1[2-6]\.\d\}\{1\} mensi\\par\}")

    def test_a_line_printed_outside_its_column_stays_there(self):
        rest = [self.full(n) for n in range(1, 6)]
        wide = line("l0", "annos dominorum mensi ann", 0.5, 40, 120)
        self.assertRegex(self.tex(wide, *rest), r"%\n\\ceindent\{-(19|20)\.\d\}annos")

    def test_small_steps_between_paragraphs_do_not_add_up(self):
        rows = [line(f"l{n}", "annos dominorum mensi", 20, 40 + 12 * n + 3 * (n > 1) + 3 * (n > 3), 120)
                for n in range(6)]
        self.assertEqual(self.tex(*rows).count("\\vskip3.0bp"), 2)

    def test_a_line_measured_off_its_place_is_put_right(self):
        rows = [line(f"l{n}", "annos dominorum mensi", 20, 40 + 12 * n + 3 * (n == 3), 120) for n in range(7)]
        self.assertNotIn("vskip", self.tex(*rows))

    def test_each_type_has_its_own_leading(self):
        small = [line(f"s{n}", "annos dominorum mensi annos dom", 20, 40 + 9 * n, 120) for n in range(4)]
        for row in small:
            row.x_height = small[0].x_height * 0.7
        rows = [*small, *(line(f"l{n}", "annos dominorum mensi", 20, 85 + 12 * n, 120) for n in range(5))]
        tex = self.tex(*rows)
        self.assertRegex(tex, r"\\cebox\{[\d.]+\}\{[\d.]+\}\{12\.\d+\}")
        self.assertRegex(tex, r"\\cesize\{[\d.]+\}\{9\.0\d\}")
        self.assertEqual(tex.count("vskip"), 1)

    def test_a_reference_at_the_end_of_a_line_with_few_words(self):
        first, last = line("a", "annos", 20, 52), line("b", "rex", 102.5, 52)
        middle = line("c", "dominorum", 47, 52)
        parted = Line("l1", Box(200, first.box.y, 1000, 46), [first.words[0], middle.words[0], last.words[0]],
                      x_height=first.x_height)
        self.assertIn("\\hfill", self.tex(self.full(0), parted, self.full(2)))

    def test_a_double_space_after_a_sentence(self):
        printed = self.full(1, "annos ro. mensi matr")  # its letters are 85 points wide
        word = printed.words[1]
        word.box = Box(word.box.x - 25, word.box.y, word.box.w, word.box.h)
        self.assertIn("annos ro.\\cegap mensi matr\\cebr", self.tex(self.full(0), printed, self.full(2)))

    def test_small_print_keeps_its_leading(self):
        small = [line(f"s{n}", "annos dominorum mensi annos", 20, 64 + 8 * n, 120) for n in range(3)]
        for ln in small:
            ln.x_height *= 0.6
            for word in ln.words:
                for i, g in enumerate(word.glyphs):  # as wide as letters of 6 points
                    g.origin = word.glyphs[0].origin + 3 * K * i
        tex = self.tex(self.full(0), self.full(1), *small, *(self.full(n, x=20) for n in range(4, 9)))
        self.assertRegex(tex, r"\{\\cesize\{6\.\d\d\}\{8\.00\}annos dominorum mensi annos\\cebr")
        self.assertNotRegex(tex.split("cesize")[1].split("}\n")[0], "vskip")

    def test_verse_keeps_its_word_space(self):
        """Its words stand 6 points apart, those of the test's justified lines 2.5."""
        texts = "annos rex mensi", "annos dominorum mensi rex", "annos matrum rex", "mensi matrum dominorum"
        verse = [line(f"l{n}", text, 20, 40 + 12 * n, 20 + 5 * len(text.replace(" ", "")) + 6 * text.count(" "))
                 for n, text in enumerate(texts * 2)]
        space = re.search(r"\\cespace\{([\d.]+)\}\\cebox", self.tex(*verse))
        self.assertAlmostEqual(float(space[1]), 0.6, delta=0.06)
        self.assertNotIn("cespace", self.tex(*verse[:3]))  # too few to tell

    def test_a_larger_step_begins_a_paragraph(self):
        below = [line(f"l{n}", "annos dominorum mensi", 20, 48 + 12 * n, 120) for n in range(2, 5)]
        tex = self.tex(self.full(0), self.full(1), *below)
        self.assertEqual(tex.count("\\cefull"), 2)
        self.assertIn("\\vskip8.0bp", tex)

    def test_a_bracket_is_no_option_of_the_font(self):
        self.assertIn("{[}", latex_words.escape_tex("[Enter"))

    def test_a_line_by_itself_has_the_words_as_far_apart_as_the_book(self):
        letters = 95.0  # points of "annos dominorum mensi"
        for gap, expected in ((8.0, "{\\spaceskip=8.0bp\\relax annos dominorum mensi}"), (3.5, "annos dominorum mensi"),
                              (1.6, "{\\spaceskip=1.6bp\\relax annos dominorum mensi}")):
            tex = self.tex(line("l0", "annos dominorum mensi", 20, 40, 20 + letters + 2 * gap))
            self.assertIn(expected, tex)
            self.assertEqual("spaceskip" in tex, "spaceskip" in expected)
        uneven = line("l0", "annos dominorum mensi", 20, 40, 20 + letters + 16)
        for glyph in uneven.words[1].glyphs:
            glyph.origin, glyph.box = glyph.origin - 4 * K, replace(glyph.box, x=round(glyph.box.x - 4 * K))
        uneven.words[1].box = replace(uneven.words[1].box, x=round(uneven.words[1].box.x - 4 * K))
        self.assertNotIn("spaceskip", self.tex(uneven))
        self.assertNotIn("spaceskip", self.tex(self.full(0), self.full(1), self.full(2)))  # justified lines
        cut_short = line("l0", "annos dominorum mensi", 20, 40, 20 + letters + 16)  # the line's width tells better
        for word in cut_short.words[:2]:
            word.box = replace(word.box, w=round(word.box.w - 1.5 * K))
        self.assertIn("{\\spaceskip=8.0bp\\relax annos dominorum mensi}", self.tex(cut_short))
        with_dirt = line("l0", "annos dominorum mensi", 20, 40, 20 + letters + 16)
        with_dirt.box = replace(with_dirt.box, w=round(with_dirt.box.w + 30 * K))  # specks after the last word
        last_word = with_dirt.words[-1]
        last_word.box = replace(last_word.box, w=round(last_word.box.w + 30 * K))
        self.assertIn("{\\spaceskip=8.0bp\\relax annos dominorum mensi}", self.tex(with_dirt))

    def test_letterspaced_words_have_a_wider_face(self):
        spaced = line("l1", "dominorum", 20, 52)
        for i, g in enumerate(spaced.words[0].glyphs):
            g.origin, g.box = g.origin + 1.5 * K * i, Box(round(g.box.x + 1.5 * K * i), g.box.y, g.box.w, g.box.h)
        word = spaced.words[0]
        word.box = spaced.box = Box(word.box.x, word.box.y, word.glyphs[-1].box.right - word.box.x, word.box.h)
        book = self.book(self.full(0), spaced, self.full(2))
        tex = convert_book_to_latex(book, self.root, self.root / "fonts")
        face = re.search(r"\{(\\cefontAwide[A-Z]+) dominorum\}", tex)
        self.assertTrue(face, tex[-600:])
        self.assertIn(f"\\newfontfamily{face[1]}", tex)

    def test_letters_that_do_not_all_stand_apart_alike_are_not_letterspaced(self):
        """Gaps between the syllables under chant, or a letter measured in a drop cap, are no letterspacing."""
        def is_spaced(text: str, gaps: list[float]) -> bool:
            spaced = line("l1", text, 20, 52)
            shift = 0.0
            for glyph, gap in zip(spaced.words[0].glyphs, [0.0, *gaps]):
                shift += gap * SIZE * K
                glyph.origin, glyph.box = glyph.origin + shift, Box(round(glyph.box.x + shift), glyph.box.y,
                                                                    glyph.box.w, glyph.box.h)
            word = spaced.words[0]
            word.box = spaced.box = Box(word.box.x, word.box.y, word.glyphs[-1].box.right - word.box.x, word.box.h)
            return "wide" in self.tex(self.full(0), spaced, self.full(2))

        self.assertTrue(is_spaced("mensium", [0.13, 0.11, 0.13, 0.15, 0.14, 0.12]))
        self.assertTrue(is_spaced("annos", [0.13, 0.11, 0.13, 0.15]))
        self.assertFalse(is_spaced("mensium", [0.0, 0.0, 0.22, 0.12, 0.23, 0.25]))
        self.assertFalse(is_spaced("annos", [0.69, 0.11, 0.02, 0.12]))
        self.assertFalse(is_spaced("annos", [1.0, 1.0, 1.0, 1.0]))  # a piece of a frame

    def test_a_heading_in_capitals_may_measure_unevenly(self):
        uneven_gaps = [0.1, 0.3, 0.02, 0.2, 0.35, 0.19]
        steps = [_LetterStep(10.0 * (0.5 + gap), 0.5, True) for gap in uneven_gaps]
        self.assertAlmostEqual(_measure_letterspacings([steps[:3], steps[3:]], [10.0] * 2, True)[0], 0.195)
        self.assertEqual(_measure_letterspacings([steps[:3], steps[3:]], [10.0] * 2, False)[0], 0.0)

    def test_letters_that_all_stand_apart_are_spaced_though_their_font_is_uneven(self):
        self.assertAlmostEqual(_find_word_letterspacing([0.37, 0.12, 0.14, 0.29, 0.34, 0.48]), 0.315)
        self.assertAlmostEqual(_find_word_letterspacing([0.37, 0.02, 0.14, 0.29, 0.34, 0.48]), 0.315)
        self.assertEqual(_find_word_letterspacing([0.02, 0.2, 0.0, 0.1, 0.25, 0.25]), 0.0)  # syllables under chant
        self.assertEqual(_find_word_letterspacing([0.69, 0.62, 0.11, 0.11, 0.3]), 0.0)  # begins in a drop cap
        self.assertEqual(_find_word_letterspacing([0.1, 0.45, 0.2]), 0.0)

    def test_a_period_close_to_a_spaced_word_does_not_hide_the_spacing(self):
        def steps(*gaps: float) -> list[_LetterStep]:  # the last is a punctuation mark's
            return [_LetterStep(10.0 * (0.5 + gap), 0.5, idx < len(gaps) - 1) for idx, gap in enumerate(gaps)]

        self.assertAlmostEqual(_measure_letterspacings([steps(0.15, 0.13, 0.0)], [10.0], False)[0], 0.14)
        self.assertAlmostEqual(_measure_letterspacings([steps(0.22, 0.21, 0.04, 0.21, 0.0)], [10.0], False)[0], 0.21)
        self.assertEqual(_measure_letterspacings([steps(0.02, 0.23, 0.0, 0.22, 0.0)], [10.0], False), [0.0])

    def test_a_spaced_word_takes_its_width_in_the_line(self):
        widths = []
        for shift in (0.0, 1.5 * K):
            spaced = line("l1", "dominorum", 20, 52)
            for glyph_idx, glyph in enumerate(spaced.words[0].glyphs):
                glyph.origin += shift * glyph_idx
            book = self.book(spaced)
            row = _build_row(book.pages[0], spaced, SIZE, FontCommands(book, self.root, Faces()),
                             {style.id: style for style in book.styles})
            widths.append(row.letters)
        self.assertAlmostEqual(widths[1] - widths[0], 1.5 * len("dominorum"), delta=0.3)

    def test_two_letters_are_spaced_as_the_word_beside_them(self):
        spaced, ordinary = [_LetterStep(6.5, 0.5, True)] * 3, [_LetterStep(5.0, 0.5, True)] * 5
        for gap, expected in ((6.4, 0.15), (5.1, 0.0)):
            pair = [_LetterStep(gap, 0.5, True)]
            found = _measure_letterspacings([ordinary, ordinary, pair, spaced], [10.0] * 4, False)
            self.assertAlmostEqual(found[2], expected)
            self.assertAlmostEqual(found[3], 0.15)
            self.assertEqual(_measure_letterspacings([ordinary, ordinary, pair, ordinary], [10.0] * 4, False)[2], 0.0)

    def test_a_line_too_wide_for_its_box_is_scaled(self):
        tight = self.full(1, "annos dominorum mensium")  # 105 points of letters
        tex = self.tex(self.full(0), tight, self.full(2))
        self.assertRegex(tex, r"\\cefit\{[\d.]+\}\{annos dominorum mensium\}\\cebr")

    def test_the_width_of_words_tells_the_size_of_the_type(self):
        """Smudged letters are higher than they were cast; their distances stay."""
        book = self.book(*(self.full(n) for n in range(6)))
        for ln in book.pages[0].regions[0].lines:
            ln.x_height *= 1.05
        styles = {s.id: s for s in book.styles}
        sizes = measure_type_sizes(book, FontCommands(book, self.root, Faces()), styles)
        for size in sizes.values():
            self.assertAlmostEqual(size, SIZE, delta=0.05)

    def test_a_page_photographed_from_nearer_has_larger_type(self):
        book = self.book(*(self.full(n) for n in range(8)))
        near = copy.deepcopy(book.pages[0])
        near.index = 2
        for ln in near.regions[0].lines:
            for g in (g for w in ln.words for g in w.glyphs):
                g.origin *= 1.04
            ln.x_height *= 1.04
        book.pages += [replace(copy.deepcopy(book.pages[0]), index=1), near]
        styles = {s.id: s for s in book.styles}
        sizes = measure_type_sizes(book, FontCommands(book, self.root, Faces()), styles)
        for (page, _), size in sizes.items():
            self.assertAlmostEqual(size, SIZE * (1.04 if page == 2 else 1.0), delta=0.05)

    @unittest.skipUnless(TOOLS, "needs lualatex and poppler")
    def test_lines_end_where_the_books_do(self):
        """Also beside a drop cap and below it, and in lines that begin with a word TeX takes for a keyword."""
        letter = Glyph("d", Box(200, 330, 200, 190), origin=200.0, baseline=520.0, style_id="initials0")
        first = "nnos matrum mens"
        lines = [self.full(0, first, 45), self.full(1, first, 45), self.full(2, "minus dominorum annos"), self.full(3),
                 self.full(4, "plus dominorum mensi"), self.full(5, "annos dominorum mensium"), self.full(6)]
        book = self.book(*lines, initials=(Initial(letter, "l0"),))
        (self.root / "book.tex").write_text(convert_book_to_latex(book, self.root, self.root / "fonts"))
        subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=self.root, capture_output=True)
        self.assertNotIn("Overfull", (self.root / "book.log").read_text(errors="replace"))
        text = subprocess.run(["pdftotext", "-bbox-layout", "book.pdf", "-"], cwd=self.root, capture_output=True,
                              text=True).stdout
        found = [(float(x), round(float(y)), w) for x, y, w in
                 re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>([^<]+)</word>', text) if w != "d"]
        rows = [" ".join(w for _, _, w in sorted(v for v in found if v[1] == y))
                for y in sorted({y for _, y, _ in found})]
        self.assertEqual(rows, [" ".join(w.text for w in ln.words) for ln in lines])


if __name__ == "__main__":
    unittest.main()
