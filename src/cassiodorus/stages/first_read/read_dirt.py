"""Specks of dirt that were read as letters or marks: a line of their own, or a mark at the end of a line.

A speck five pixels wide was set as a large "A" at the foot of a page. The smallest letters and figures that stand alone
are the raised figures of sheet marks ("e²"), 0.27 lines high.

All sizes are in units of the page's text line height.
"""

from __future__ import annotations

from dataclasses import replace
from statistics import median

from cassiodorus.shared.model import Book, Line, Page, Region, Word, find_enclosing_box

# a line of one word with letters or digits is dirt when its print is this low and narrow...
MAX_LETTER_SPECK_HEIGHT_LINE_HEIGHTS, MAX_LETTER_SPECK_WIDTH_LINE_HEIGHTS = 0.22, 0.6
MAX_MARK_SPECK_SIZE_LINE_HEIGHTS = 0.12  # ...and one of marks alone when it is smaller than a full stop
MAX_STRIP_HEIGHT_LINE_HEIGHTS = 0.1  # a letter or a tall mark as low as this is a scrap of a rule, however wide
FULL_STOPS = ".…·"
TALL_MARKS = "|¦/\\()[]{}!?&§"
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
            trimmed_lines = [_trim_ends(line, line_height) for line in region.lines]
            kept_lines = [line for line in trimmed_lines if not _is_dirt(line, line_height)]
            if not kept_lines:
                continue
            region = replace(region, lines=kept_lines)
        regions.append(region)
    return replace(page, regions=regions)


def _trim_ends(line: Line, line_height: float) -> Line:
    """The line without specks and strips before its first word or after its last. One there kept a drop cap from being
    the line's, and the second reader's first word got its place. Inside a line, and as full stops, they are a leader's
    dots."""
    words = line.words
    while len(words) > 1 and _is_speck_at_end(words[0], line_height):
        words = words[1:]
    while len(words) > 1 and _is_speck_at_end(words[-1], line_height):
        words = words[:-1]
    if len(words) == len(line.words):
        return line
    return replace(line, words=words, box=find_enclosing_box([word.box for word in words]))


def _is_speck_at_end(word: Word, line_height: float) -> bool:
    return _is_strip(word, line_height) or (not any(c.isalnum() or c in FULL_STOPS for c in word.text)
                                            and max(word.box.w, word.box.h)
                                            < MAX_MARK_SPECK_SIZE_LINE_HEIGHTS * line_height)


def _is_dirt(line: Line, line_height: float) -> bool:
    if len(line.words) != 1:
        return False
    if _is_strip(line.words[0], line_height):
        return True
    box = line.words[0].box
    if any(c.isalnum() for c in line.text):
        return (box.h < MAX_LETTER_SPECK_HEIGHT_LINE_HEIGHTS * line_height
                and box.w < MAX_LETTER_SPECK_WIDTH_LINE_HEIGHTS * line_height)
    return max(box.w, box.h) < MAX_MARK_SPECK_SIZE_LINE_HEIGHTS * line_height


def _is_strip(word: Word, line_height: float) -> bool:
    return (word.box.h < MAX_STRIP_HEIGHT_LINE_HEIGHTS * line_height
            and any(c.isalnum() or c in TALL_MARKS for c in word.text))


def _has_loose_text(region: Region) -> bool:
    return region.fallback_image is None and region.table is None and bool(region.lines)
