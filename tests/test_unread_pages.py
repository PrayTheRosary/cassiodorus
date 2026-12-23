"""Pages kept whole as images because most of their print could not be read (stages/first_read/unread_pages.py)."""

import unittest

from cassiodorus.shared.model import (Book, Box, Glyph, Initial, Line, Page, PageImages, Region, RegionType, Rule,
                                      Word)
from cassiodorus.stages.first_read.unread_pages import (LOW_CONFIDENCE_REASON, keep_unread_pages_whole,
                                                        measure_unread_share)


def _read_block(height: int) -> Region:
    box = Box(100, 1000, 500, height)
    return Region("read", RegionType.TEXT, box, lines=[Line("l", box, [Word("Festa", box, 0.99)])])


def _unread_block(height: int, reason: str = LOW_CONFIDENCE_REASON) -> Region:
    return Region("unread", RegionType.TEXT, Box(100, 100, 500, height), fallback_image="", fallback_reason=reason)


def _build_page(*regions: Region) -> Page:
    return Page(3, 800, 2000, 300.0, PageImages("", "", ""), regions=list(regions),
                rules=[Rule(50, 50, 50, 1900, 3.0)], initials=[Initial(Glyph("A", Box(1, 1, 50, 50)), None)])


class UnreadPagesTest(unittest.TestCase):
    def _keep(self, page: Page) -> tuple[Page, list]:
        book, flags = keep_unread_pages_whole(Book("b", "b", "b", pages=[page]))
        return book.pages[0], flags

    def test_a_page_that_is_mostly_unread_is_one_image(self):
        page, flags = self._keep(_build_page(_unread_block(800), _read_block(50)))
        self.assertEqual([(r.type, r.box, r.fallback_image) for r in page.regions],
                         [(RegionType.FIGURE, Box(0, 0, 800, 2000), "")])
        self.assertEqual((page.rules, page.initials), ([], []))  # they are in the image
        self.assertEqual([(f.page, "94%" in f.reason) for f in flags], [(3, True)])

    def test_a_page_with_an_unread_block_keeps_its_text(self):
        page = _build_page(_unread_block(300), _read_block(400))
        kept_page, flags = self._keep(page)
        self.assertEqual((kept_page, flags), (page, []))

    def test_a_block_in_a_script_without_a_reader_does_not_count(self):
        page = _build_page(_unread_block(800, "script Grek is none"), _read_block(400))
        self.assertEqual(measure_unread_share(page), 0.0)
        self.assertEqual(self._keep(page)[0], page)

    def test_pictures_and_empty_pages_do_not_count(self):
        picture = Region("f", RegionType.FIGURE, Box(0, 0, 800, 900), fallback_image="picture.png",
                         fallback_reason=LOW_CONFIDENCE_REASON)
        self.assertEqual(measure_unread_share(_build_page(picture, _read_block(50))), 0.0)
        self.assertEqual(measure_unread_share(_build_page()), 0.0)


if __name__ == "__main__":
    unittest.main()
