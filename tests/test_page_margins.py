"""One size of page and even margins."""

import random
import unittest
from pathlib import Path

from cassiodorus.shared.model import Baseline, Book, Box, Line, Page, PageImages, Region, RegionType, Rule
from cassiodorus.stages.emit.latex_page import convert_book_to_latex
from cassiodorus.stages.emit.page_margins import Sheet, plan_sheets

DPI = 360  # five pixels in a point
WIDTH, HEIGHT, LEADING = 2000, 3000, 60
LEFT = 300, 400  # where the text of left and right pages begins
TOP = 400


def line(name: str, x: int, foot: int, width: int) -> Line:
    return Line(name, Box(x, foot - 40, width, 50), baseline=Baseline(((x, foot), (x + width, foot))))


def page(index: int, right: int = 0, down: int = 0, lines: int = 35, begins: int = 0, header: bool = True,
         wider: int = 0) -> Page:
    """A page of text whose print lies this many pixels off its place. begins: how many lines lower its text begins."""
    x = LEFT[index % 2] + right
    text = [line(f"{index}-{n}", x, TOP + down + n * LEADING, 1200) for n in range(begins, lines)]
    regions = [Region(f"{index}t", RegionType.TEXT, Box(x, TOP + down, 1200, 2000), text)]
    if header:
        top = TOP + down - 150
        regions.append(Region(f"{index}h", RegionType.RUNNING_HEADER, Box(x, top - 40, 500, 50),
                              [line(f"{index}-h", x + 300, top, 500)]))
    return Page(index, WIDTH + wider, HEIGHT, DPI, PageImages(f"{index}.png"), regions=regions)


def book(pages: list[Page]) -> Book:
    return Book("b", "b.pdf", "", pages=pages)


class MarginTest(unittest.TestCase):
    def setUp(self):
        dice = random.Random(1)
        self.off = {i: (dice.randint(-25, 25), dice.randint(-15, 15)) for i in range(40)}

    def assertStraight(self, pages: list[Page], found: dict[int, Sheet], within: float = 0.6):
        """The print of every page of a side stands in one place, up to `within` points."""
        for side in (0, 1):
            own = [i for i in (p.index for p in pages) if i % 2 == side]
            for axis in (0, 1):
                at = [self.off[i][axis] / 5 + (found[i].right, found[i].down)[axis] for i in own]
                self.assertLess(max(at) - min(at), within * 2, f"side {side}, axis {axis}")

    def test_pages_that_lie_askew_on_their_scans_are_brought_into_place(self):
        pages = [page(i, *off) for i, off in self.off.items()]
        self.assertStraight(pages, plan_sheets(book(pages)))

    def test_left_and_right_pages_keep_margins_of_their_own(self):
        found = plan_sheets(book([page(i) for i in range(40)]))
        self.assertEqual({(s.right, s.down) for s in found.values()}, {(0.0, 0.0)})

    def test_pages_become_one_size_but_a_folded_plate_stays_large(self):
        pages = [page(i, wider=10 * (i % 3)) for i in range(40)]
        pages[20] = page(20, wider=1500)
        found = plan_sheets(book(pages))
        self.assertEqual({s.width for i, s in found.items() if i != 20}, {402.0})
        self.assertEqual(found[20], Sheet(700.0, 600.0))

    def test_a_chapter_that_begins_low_is_not_drawn_up(self):
        pages = [page(i, *off) for i, off in self.off.items()]
        for i in (9, 16):
            pages[i] = page(i, *self.off[i], begins=8, header=False)
        self.assertStraight([p for p in pages if p.index not in (9, 16)], plan_sheets(book(pages)))
        found = plan_sheets(book(pages))
        for i in (9, 16):
            self.assertLess(abs(found[i].down), 4)
            self.assertAlmostEqual(self.off[i][0] / 5 + found[i].right, self.off[i - 2][0] / 5 + found[i - 2].right,
                                   delta=0.8)

    def test_a_page_a_line_short_does_not_move_by_a_line(self):
        pages = [page(i, header=False) for i in range(40)]
        pages[12] = page(12, header=False, lines=34)
        pages[14] = page(14, header=False, begins=1)
        found = plan_sheets(book(pages))
        self.assertEqual((found[12].down, found[14].down), (0.0, 0.0))

    def test_a_plate_moves_as_its_neighbors_do(self):
        shift = {i: (20, 0) if i < 20 else (-20, 0) for i in range(40)}
        pages = [page(i, *off) for i, off in shift.items()]
        for i in (5, 30):
            pages[i] = Page(i, WIDTH, HEIGHT, DPI, PageImages("p.png"),
                            regions=[Region("f", RegionType.FIGURE, Box(500, 500, 900, 1500))])
        found = plan_sheets(book(pages))
        for i in (5, 30):
            self.assertAlmostEqual(found[i].right, found[i + 2].right, delta=0.3)

    def test_frames_stand_in_one_place_with_nothing_in_common_but_their_rules(self):
        pages = []
        for i, (right, down) in self.off.items():
            sides = [Rule(x + right, 300 + down, x + right, 2700, 3) for x in (200, 215, 1790, 1805)]
            ends = [Rule(200 + right, 300 + down, 1805 + right, 300 + down, 3),
                    Rule(200 + right, 2650 + down + i % 7 * 8, 1805 + right, 2650 + down + i % 7 * 8, 3)]
            pages.append(Page(i, WIDTH, HEIGHT, DPI, PageImages("p.png"), rules=sides + ends))
        self.assertStraight(pages, plan_sheets(book(pages)))

    def framed(self, i: int, head: bool = True, foot: int = 2650, down: int = 0) -> Page:
        """A page with a frame, and its text `down` pixels lower in it."""
        ends = [Rule(200, y, 1805, y, 3) for y in ([300, 315] if head else []) + [foot]]
        found = page(i, down=down, header=False)
        found.rules = [Rule(x, 300, x, foot, 3) for x in (200, 1805)] + ends
        return found

    def test_a_page_whose_text_and_foot_stand_a_line_lower_stays_under_its_head(self):
        pages = [self.framed(i) for i in range(40)]
        pages[12] = self.framed(12, foot=2650 + LEADING, down=LEADING)
        self.assertEqual(plan_sheets(book(pages))[12].down, 0.0)

    def test_the_foot_of_a_frame_alone_moves_no_page(self):
        pages = [self.framed(i) for i in range(40)]
        pages[12] = self.framed(12, head=False, foot=2670)
        pages[12].regions = []
        self.assertEqual(plan_sheets(book(pages))[12].down, 0.0)

    def test_a_short_book_is_left_alone(self):
        self.assertEqual({(s.right, s.down) for s in plan_sheets(book([page(i, 9 * i) for i in range(8)])).values()},
                         {(0.0, 0.0)})

    def test_the_latex_moves_the_whole_page(self):
        one = book([page(0)])
        self.assertIn("(400.00,600.00)(0.00,0.00)", convert_book_to_latex(one, Path(".")))
        tex = convert_book_to_latex(one, Path("."), sheets={0: Sheet(410.0, 620.0, right=5.0, down=8.0)})
        self.assertIn("\\pagewidth=410.00bp \\pageheight=620.00bp", tex)
        # a thing 100 points from the top of its page (y = 500 from its foot) is 108 from the top of the sheet
        self.assertIn("\\begin{picture}(410.00,620.00)(-5.00,-12.00)", tex)


if __name__ == "__main__":
    unittest.main()
