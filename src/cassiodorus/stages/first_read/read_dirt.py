"""Specks of dirt that were read as letters or marks, each a line of its own.

A speck five pixels wide was set as a large "A" at the foot of a page. The smallest letters and figures that stand alone
are the raised figures of sheet marks ("e²"), 0.27 lines high.

All sizes are in units of the page's text line height.
"""

from __future__ import annotations

from dataclasses import replace
from statistics import median

from cassiodorus.shared.model import Book, Line, Page, Region

# a line of one word with letters or digits is dirt when its print is this low and narrow...
MAX_LETTER_SPECK_HEIGHT_LINE_HEIGHTS, MAX_LETTER_SPECK_WIDTH_LINE_HEIGHTS = 0.22, 0.6
MAX_MARK_SPECK_SIZE_LINE_HEIGHTS = 0.12  # ...and one of marks alone when it is smaller than a full stop
MIN_LINES_FOR_USUAL_HEIGHT = 5  # pages with fewer lines do not tell how high a line is


def drop_read_dirt(book: Book) -> Book:
    """The book without the lines that were read out of specks of dirt."""
    return replace(book, pages=[_drop_from_page(page) for page in book.pages])


def _drop_from_page(page: Page) -> Page:
    heights = [line.box.h for region in page.regions if _has_loose_text(region) for line in region.lines]
    if len(heights) < MIN_LINES_FOR_USUAL_HEIGHT:
        return page
    line_height = median(heights)
    regions = []
    for region in page.regions:
        if _has_loose_text(region):
            kept_lines = [line for line in region.lines if not _is_dirt(line, line_height)]
            if len(kept_lines) < len(region.lines):
                region = replace(region, lines=kept_lines)
                if not kept_lines:
                    continue
        regions.append(region)
    return replace(page, regions=regions)


def _is_dirt(line: Line, line_height: float) -> bool:
    if len(line.words) != 1:
        return False
    box = line.words[0].box
    if any(c.isalnum() for c in line.text):
        return (box.h < MAX_LETTER_SPECK_HEIGHT_LINE_HEIGHTS * line_height
                and box.w < MAX_LETTER_SPECK_WIDTH_LINE_HEIGHTS * line_height)
    return max(box.w, box.h) < MAX_MARK_SPECK_SIZE_LINE_HEIGHTS * line_height


def _has_loose_text(region: Region) -> bool:
    return region.fallback_image is None and region.table is None and bool(region.lines)
