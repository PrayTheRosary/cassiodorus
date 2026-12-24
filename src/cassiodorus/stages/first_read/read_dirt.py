"""Specks of dirt that were read as letters or marks: a line of their own, or a mark at the end of a line.

A speck five pixels wide was set as a large "A" at the foot of a page. The smallest letters and figures that stand alone
are the raised figures of sheet marks ("e²"), 0.27 lines high. A word's box may also have shrunk to a strip of its
letters: then it is as low as a scrap of a rule, but letters run through it in the scan.

All sizes are in units of the page's text line height.
"""

from __future__ import annotations

from dataclasses import replace
from statistics import median

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Line, Page, Region, Word, find_enclosing_box

# a line of one word with letters or digits is dirt when its print is this low and narrow...
MAX_LETTER_SPECK_HEIGHT_LINE_HEIGHTS, MAX_LETTER_SPECK_WIDTH_LINE_HEIGHTS = 0.22, 0.6
MAX_MARK_SPECK_SIZE_LINE_HEIGHTS = 0.12  # ...and one of marks alone when it is smaller than a full stop
MAX_STRIP_HEIGHT_LINE_HEIGHTS = 0.1  # a letter or a tall mark as low as this is a scrap of a rule, however wide...
# ...unless pieces of ink of a letter's size run through it (through a rule there are the uprights that it meets)
MIN_LETTER_HEIGHT_LINE_HEIGHTS, MAX_LETTER_SIZE_LINE_HEIGHTS = 0.3, 1.5
MIN_LETTER_PIECES, MIN_LETTER_PIECES_PER_LETTER = 2, 0.5  # so many of them in all, and for each letter of the word
FULL_STOPS = ".…·"
TALL_MARKS = "|¦/\\()[]{}!?&§"
MIN_LINES_FOR_USUAL_HEIGHT = 5  # pages with fewer lines do not tell how high a line is


def drop_read_dirt(book: Book, workspace: Workspace) -> Book:
    """The book without the lines that were read out of specks of dirt."""
    return replace(book, pages=[_drop_from_page(page, workspace) for page in book.pages])


def _drop_from_page(page: Page, workspace: Workspace) -> Page:
    heights = [line.box.h for region in page.regions if _has_loose_text(region) for line in region.lines]
    if len(heights) < MIN_LINES_FOR_USUAL_HEIGHT:
        return page
    line_height = median(heights)
    scraps = _find_scraps(page, line_height, workspace)
    regions = []
    for region in page.regions:
        if _has_loose_text(region):
            trimmed_lines = [_trim_ends(line, line_height, scraps) for line in region.lines]
            kept_lines = [line for line in trimmed_lines if not _is_dirt(line, line_height, scraps)]
            if not kept_lines:
                continue
            region = replace(region, lines=kept_lines)
        regions.append(region)
    return replace(page, regions=regions)


def _find_scraps(page: Page, line_height: float, workspace: Workspace) -> list[Box]:
    """The places of letters and tall marks that are scraps of a rule."""
    strips = [word for region in page.regions if _has_loose_text(region) for line in region.lines
              for word in line.words if _is_strip(word, line_height)]
    if not strips or not page.images.bilevel:
        return [word.box for word in strips]
    bilevel = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
    return [word.box for word in strips if not _has_letters_through(bilevel, word, line_height)]


def _has_letters_through(bilevel: np.ndarray, word: Word, line_height: float) -> bool:
    """Whether the word's strip is cut out of letters: pieces of ink of a letter's size run through it."""
    box, reach = word.box, round(MAX_LETTER_SIZE_LINE_HEIGHTS * line_height)
    top = max(box.y - reach, 0)
    ink = (bilevel[top:box.y + box.h + reach, box.x:box.x + box.w] == 0).astype(np.uint8)
    _, labels, sizes, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    piece_ids = np.unique(labels[box.y - top:box.y - top + box.h])
    max_size = MAX_LETTER_SIZE_LINE_HEIGHTS * line_height
    letter_pieces = [i for i in piece_ids if i
                     and MIN_LETTER_HEIGHT_LINE_HEIGHTS * line_height <= sizes[i, cv2.CC_STAT_HEIGHT] <= max_size
                     and sizes[i, cv2.CC_STAT_WIDTH] <= max_size]
    letter_count = sum(c.isalnum() for c in word.text)
    return len(letter_pieces) >= max(MIN_LETTER_PIECES, MIN_LETTER_PIECES_PER_LETTER * letter_count)


def _trim_ends(line: Line, line_height: float, scraps: list[Box]) -> Line:
    """The line without specks and strips before its first word or after its last. One there kept a drop cap from being
    the line's, and the second reader's first word got its place. Inside a line, and as full stops, they are a leader's
    dots."""
    words = line.words
    while len(words) > 1 and _is_speck_at_end(words[0], line_height, scraps):
        words = words[1:]
    while len(words) > 1 and _is_speck_at_end(words[-1], line_height, scraps):
        words = words[:-1]
    if len(words) == len(line.words):
        return line
    return replace(line, words=words, box=find_enclosing_box([word.box for word in words]))


def _is_speck_at_end(word: Word, line_height: float, scraps: list[Box]) -> bool:
    return word.box in scraps or (not any(c.isalnum() or c in FULL_STOPS for c in word.text)
                                     and max(word.box.w, word.box.h)
                                     < MAX_MARK_SPECK_SIZE_LINE_HEIGHTS * line_height)


def _is_dirt(line: Line, line_height: float, scraps: list[Box]) -> bool:
    if len(line.words) != 1:
        return False
    if line.words[0].box in scraps:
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
