"""The sizes of type a book is set in.

Metal type is cast in fixed sizes, each cut as a design of its own: small print has other proportions than the text. The
Missale's "P" is 1.46 x-heights wide in its text and 1.0 in its small print. So each size needs a font of
its own, and all lines of a size have the same height; what one line's letters measure (whole pixels, a few letters)
differs by up to 4% from its neighbour's.

Headings in capitals come in founts of their own, told apart in the same way by the height of their capitals and then by
their width, against the same capitals in the text: the Missale has narrow ones ("EADEM DIE", "DIE XXVIII.") and wide
ones of the same height.

A line is measured by the mean height of its small letters. The book's letters, counted by that height, stand in heaps:
at 14, 16.7, 19.7, 23.6 and 37 pixels in the Missale. Heaps are told apart where hardly a letter stands between them; a
book whose scans differ in scale (Kafka, 1925: 25 to 31 pixels) has one wide heap, and one size.
"""

from __future__ import annotations

import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Book, Glyph, Line, Word

SMALL_LETTERS = frozenset("acemnorsuvwxzı")  # letters without ascender or descender
TALL_LETTERS = frozenset("bdfhklABCDEFGHIKLMNOPRSTUVWXYZ")
MIN_TALL_TO_SMALL_RATIO = 1.2  # times as high as the small letters they are at least
# with those that have an accent: they make a word higher than its small letters
EXTENDER_LETTERS = TALL_LETTERS | frozenset("gijpqtyſ")
# share of such a word's height from which a small letter's box is the word's, not the letter's
MIN_WORD_BOX_HEIGHT_SHARE = 0.85
MIN_SHARED_OUT_LETTERS = 3  # letters of the same width and height that show a word's box shared out among them
MIN_SMALL_LETTERS = 6  # small letters a line needs to be measured by them
MAX_HEIGHT_DEVIATION_SHARE = 0.12  # share of their median by which the heights of a line's small letters may differ...
HEIGHT_DEVIATION_FLOOR_PX = 1.5  # ...and pixels, for small print
HEIGHT_BIN_LOG = 0.005  # of the logarithm of the height: how finely the letters are counted by it
HEIGHT_SPREAD_LOG = 0.012  # ...and how widely each line's measurement is spread for that
MAX_VALLEY_SHARE = 0.1  # between two sizes the letters are at most this share of the lower heap's
MIN_LETTERS_PER_SIZE = 1500  # letters a size needs
MAX_SIZE_DIFFERENCE_SHARE = 0.12  # share by which a few small letters may measure off a size to be of it
# letters that show a line to be of a larger size than its block, or a smaller
MIN_LETTERS_FOR_LARGER_SIZE, MIN_LETTERS_FOR_SMALLER_SIZE = 3, 2
MAX_HEADING_DIFFERENCE_SHARE = 0.06  # share by which a heading may measure off its fount's height to be set at it
# logarithm of a line's height over its block's size within which its letters' widths decide
MAX_DOUBTFUL_HEIGHT_LOG = 0.25
MAX_SAMPLED_PRINTS = 500  # prints of a letter in a size that tell its usual width
MIN_LETTERS_FOR_PAGE_SCALE = 200  # letters of a size that a page needs for its own scale
CAPITALS_WITHOUT_TAILS = frozenset("ABCDEFGHIKLMNOPRSTUVWXYZ")  # as high as each other: J and Q may go below the line
MIN_HEADING_CAPITALS = 3  # capitals a line without small letters needs to be measured by them
MIN_FOUNT_CAPITALS = 60  # capitals that a fount of capitals needs for a font of its own
# height of capitals from which one print shows its letter well, and how many a fount needs then: a title's line
MIN_DISPLAY_CAPITAL_HEIGHT_PX, MIN_DISPLAY_CAPITALS = 60, 8
# shares by which the capitals of a heading may differ in height and width from the text's to be its own
MAX_TEXT_FOUNT_DIFFERENCE_SHARE = 0.06
MIN_PRINTS_FOR_USUAL_SIZE = 20  # capitals of a letter in the text that tell its usual width
XHEIGHT_TO_CAP_HEIGHT_RATIO = 0.66  # the x-height as a share of the capitals' height, where a book does not show it


# a line in capitals, their median height, and each capital with its height and width
_Heading = tuple[Line, float, list[tuple[str, float, float]]]


@dataclass(frozen=True)
class TypeSize:
    """One of the book's sizes: its x-height in page pixels, the measured heights that belong to it, its letters."""

    height: float
    low: float
    high: float
    letters: int


def set_capitals(book: Book, sizes: list[TypeSize], size_by_line: dict[int, int]) -> tuple[dict[int, int], set[int]]:
    """The founts of capitals that the book's headings are printed in: each such line's fount, numbered from 0, by the
    line's id(); and those founts that have few prints of each letter, but large ones. Every heading in capitals gets
    the x-height that goes with their height (Line.x_height), in place. A heading in the capitals of the text, or in a
    fount the book has few letters of, is in none."""
    headings: list[_Heading] = []
    text_capitals: dict[str,
                        list[tuple[float,
                                   float]]] = defaultdict(list)  # capitals of the commonest size among small letters
    for page in book.pages:
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                capitals = _measure_capitals(line)
                if (size_by_line.get(id(line)) == 0 and line.x_height and any(c.islower() for w in line.words
                                                                              for c in w.text)):
                    for letter, height, width in capitals:
                        text_capitals[letter].append((height / line.x_height, width))
                elif _is_heading(line):
                    headings.append((line, statistics.median(h for _, h, _ in capitals), capitals))
    rises = [rise for prints in text_capitals.values() for rise, _ in prints]
    rise = statistics.median(rises) if len(rises) >= MIN_PRINTS_FOR_USUAL_SIZE else 1 / XHEIGHT_TO_CAP_HEIGHT_RATIO
    usual_widths = {c: statistics.median(w for _, w in prints) for c, prints in text_capitals.items()
                    if len(prints) >= MIN_PRINTS_FOR_USUAL_SIZE and c != "I"}
    if not headings:
        return {}, set()
    relative_widths: dict[int, float] = {}
    for line, height, capitals in headings:
        line.x_height = height / rise
        ratios = [width / usual_widths[c] for c, _, width in capitals if c in usual_widths]
        if ratios:
            relative_widths[id(line)] = statistics.median(ratios)
    fount_by_line: dict[int, int] = {}
    display_founts: set[int] = set()
    for min_capitals in (MIN_FOUNT_CAPITALS, MIN_DISPLAY_CAPITALS):
        is_display = min_capitals == MIN_DISPLAY_CAPITALS
        headings_left = [(line, h, c) for line, h, c in headings if id(line) not in fount_by_line
                         and (h >= MIN_DISPLAY_CAPITAL_HEIGHT_PX or not is_display)]
        for fount_headings, height, width in _find_founts(headings_left, relative_widths, min_capitals):
            is_text_fount = (bool(sizes) and abs(height / rise / sizes[0].height - 1) <= MAX_TEXT_FOUNT_DIFFERENCE_SHARE
                             and abs(width - 1) <= MAX_TEXT_FOUNT_DIFFERENCE_SHARE)
            has_font = not is_text_fount and sum(len(c) for *_, c in fount_headings) >= min_capitals
            fount_number = len(set(fount_by_line.values()))
            for line, heading_height, _ in fount_headings:
                # large capitals tell their line's height to 2%, and titles 5% apart are two sizes of type
                if not is_display and abs(heading_height / height - 1) <= MAX_HEADING_DIFFERENCE_SHARE:
                    line.x_height = height / rise
                if has_font:
                    fount_by_line[id(line)] = fount_number
            if has_font and is_display:
                display_founts.add(fount_number)
    return fount_by_line, display_founts


def set_sizes(book: Book) -> tuple[list[TypeSize], dict[int, int]]:
    """Finds the book's sizes and gives every line of small letters its x-height (Line.x_height), in place: its size's,
    in the scale of its page. Returns the sizes, the commonest first, and each such line's size by the line's id().
    A line of a height the book hardly has keeps its own (the words of consecration in the Missale). One of a few small
    letters, or of uneven ones, is of the size that most of them are about as high as, and so is one of figures or a few
    capitals; one whose letters' boxes tell nothing is of its block's, or its page's."""
    blocks = [(page.index, region.lines) for page in book.pages for region in page.regions
              if region.type in TEXT_REGIONS and region.fallback_image is None]
    measured = {id(line): measure_small_height(line) for _, lines in blocks for line in lines}
    sizes = find_sizes([m for m in measured.values() if m[1]])
    first_sizes = {line: size for line, (height, _) in measured.items()
                   if (size := _find_size(height, sizes)) is not None}
    widths = _LetterWidths([line for _, lines in blocks for line in lines], first_sizes)
    size_by_line: dict[int, int] = {}
    heights_by_page_size: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
    for page_idx, lines in blocks:
        known_sizes = [first_sizes[id(line)] for line in lines if id(line) in first_sizes]
        block_size = _find_commonest(known_sizes)
        if block_size is not None and 2 * known_sizes.count(block_size) <= len(known_sizes):
            block_size = None
        for line in lines:
            height, letter_count = measured[id(line)]
            if id(line) in first_sizes:
                size_by_line[id(line)] = size = _settle_size(line, first_sizes[id(line)], block_size, sizes, widths,
                                                             height)
                if size == first_sizes[id(line)]:
                    heights_by_page_size[page_idx, size].append((height, letter_count))
            else:
                line.x_height = height or None
    xheight_by_page_size = {}  # a size on a page_idx: scans are shrunk a little unevenly
    for (page_idx, size), members in heights_by_page_size.items():
        heights, letter_count = (np.array(column) for column in zip(*members))
        xheight_by_page_size[page_idx, size] = (_compute_weighted_median(heights, letter_count)
                                                if letter_count.sum() >= MIN_LETTERS_FOR_PAGE_SCALE
                                                else sizes[size].height)
    usual_size_by_page = {page: _find_commonest([size for (p, size), members in heights_by_page_size.items()
                                                 if p == page for _ in members])
                          for page in {page for page, _ in blocks}}
    rises = _measure_rises([line for _, lines in blocks for line in lines], sizes, size_by_line)
    page_number_heights = _measure_page_numbers(blocks, rises)
    unsized_heights = {id(line): height for _, lines in blocks for line in lines
                       if id(line) not in size_by_line and (height := measured[id(line)][0])
                       and _is_of_rare_size(line, height, sizes, widths)}
    rare_sizes_by_page = _find_rare_sizes(blocks, unsized_heights, measured, sizes)
    for page_idx, lines in blocks:
        page_sizes = sizes + rare_sizes_by_page.get(page_idx, [])
        rare_lines = {id(line): _find_near_size(unsized_heights[id(line)], page_sizes) for line in lines
                      if id(line) in unsized_heights}
        # figures and capitals tell their size as well: a table may have little else
        measured_sizes = size_by_line | rare_lines
        known_sizes = [measured_sizes[id(line)] if id(line) in measured_sizes
                       else _estimate_size(line, rises, page_sizes) if len(lines) > 1 else None for line in lines]
        block_size = _find_commonest([size for size in known_sizes if size is not None], usual_size_by_page[page_idx])
        for line in lines:
            if id(line) in rare_lines:
                line.x_height = page_sizes[rare_lines[id(line)]].height
                continue
            if id(line) not in size_by_line:
                if not line.x_height and _is_heading(line):
                    continue
                small_heights, size = _find_small_letter_heights(line), block_size
                if not any(g.text in SMALL_LETTERS for w in line.words for g in w.glyphs):
                    height = page_number_heights.get(id(line)) or _estimate_xheight(line, rises)
                    size, line.x_height = _find_nearest_size([height] * MIN_LETTERS_FOR_LARGER_SIZE if height else [],
                                                             block_size, page_sizes), height or None
                elif small_heights:
                    size = _find_nearest_size(small_heights, block_size, page_sizes)
                if size is None:
                    continue
                if size >= len(sizes):
                    line.x_height = page_sizes[size].height
                    continue
                size_by_line[id(line)] = size
            line.x_height = xheight_by_page_size.get((page_idx, size_by_line[id(line)]),
                                                     sizes[size_by_line[id(line)]].height)
    return sizes, size_by_line


def measure_small_height(line: Line) -> tuple[float, int]:
    """The mean height of a line's small letters in page pixels, finer than one, and how many they are; 0 when they are
    too few."""
    heights = np.array(_find_small_letter_heights(line), float)
    if len(heights) < MIN_SMALL_LETTERS:
        return 0.0, 0
    middle = float(np.median(heights))
    heights = heights[np.abs(heights - middle) <= max(MAX_HEIGHT_DEVIATION_SHARE * middle,
                                                      HEIGHT_DEVIATION_FLOOR_PX)]  # not those cut with other ink
    return (float(heights.mean()), len(heights)) if len(heights) >= MIN_SMALL_LETTERS else (0.0, 0)


def find_sizes(measured: list[tuple[float, int]], min_letters: int = MIN_LETTERS_PER_SIZE) -> list[TypeSize]:
    """The sizes that lines of these heights and numbers of letters are set in, the commonest first: those with at least
    so many letters, or the only one."""
    if not measured:
        return []
    heights, letter_counts = (np.array(column, float) for column in zip(*measured))
    heaps = _find_heaps(heights.tolist(), letter_counts.tolist())
    sizes = []
    for low, high in heaps:
        is_in_heap = (np.log(heights) >= low) & (np.log(heights) < high)
        if is_in_heap.any() and (letter_counts[is_in_heap].sum() >= min_letters or len(heaps) == 1):
            sizes.append(TypeSize(_compute_weighted_median(heights[is_in_heap], letter_counts[is_in_heap]),
                                  float(np.exp(low)), float(np.exp(high)),
                                  int(letter_counts[is_in_heap].sum())))
    return sorted(sizes, key=lambda s: -s.letters)


def _find_founts(headings: list[_Heading], relative_widths: dict[int, float], min_capitals: int
                 ) -> Iterator[tuple[list[_Heading], float, float]]:
    """The headings of each height and width that has a heap of its own, with the usual height of their capitals and
    their usual width against the text's. min_capitals: how many a height needs."""
    for size in find_sizes([(h, len(c)) for _, h, c in headings], min_capitals):
        headings_of_size = [(line, h, c) for line, h, c in headings if size.low <= h < size.high
                            and id(line) in relative_widths]
        if not headings_of_size:
            continue
        widths = [relative_widths[id(line)] for line, *_ in headings_of_size]
        for low, high in _find_heaps(widths, [len(c) for *_, c in headings_of_size], 2 * HEIGHT_SPREAD_LOG):
            in_heap = [(heading, w) for heading, w in zip(headings_of_size, widths) if low <= np.log(w) < high]
            capital_counts = np.array([len(heading[2]) for heading, _ in in_heap])
            if not capital_counts.sum():
                continue
            yield ([heading for heading, _ in in_heap],
                   _compute_weighted_median(np.array([heading[1] for heading, _ in in_heap]), capital_counts),
                   _compute_weighted_median(np.array([w for _, w in in_heap]), capital_counts))


def _measure_page_numbers(blocks: list[tuple[int, list[Line]]], rises: dict[str, float]) -> dict[int, float]:
    """The x-height of the book's page numbers, by the line's id(): one for all, since they are of one type, and what
    two or three figures tell lies between two sizes often enough. Not of one that is much higher or lower."""
    lines_by_page: dict[int, list[Line]] = defaultdict(list)
    for page_idx, lines in blocks:
        lines_by_page[page_idx] += lines
    heights = {}
    for lines in lines_by_page.values():
        for line in {id(line): line for line in (min(lines, key=lambda line: line.box.y, default=None),
                                                 max(lines, key=lambda line: line.box.bottom, default=None))
                     if line is not None}.values():
            if line.text.strip().isdecimal() and (height := _estimate_xheight(line, rises)):
                heights[id(line)] = height
    middle = statistics.median(heights.values()) if heights else 0.0
    return {line_id: middle for line_id, height in heights.items()
            if abs(height / middle - 1) <= MAX_SIZE_DIFFERENCE_SHARE}


def _is_of_rare_size(line: Line, height: float, sizes: list[TypeSize], widths: _LetterWidths) -> bool:
    """Whether a line is as high as none of the book's sizes, and its letters are as wide as that height asks for: more
    than halfway from those of the nearest size. (Smudged letters measure higher, but no wider.)"""
    if not sizes or _find_near_size(height, sizes) is not None:
        return False
    nearest = min(range(len(sizes)), key=lambda i: abs(np.log(height / sizes[i].height)))
    return widths.off(line, nearest) / np.log(height / sizes[nearest].height) > 0.5


def _find_rare_sizes(blocks: list[tuple[int, list[Line]]], unsized_heights: dict[int, float],
                     measured: dict[int, tuple[float, int]], sizes: list[TypeSize]) -> dict[int, list[TypeSize]]:
    """The sizes on each page that the book has too few letters of to be among its sizes, by the heights of its lines
    that are of none of those; the best measured first."""
    rare_sizes: dict[int, list[TypeSize]] = defaultdict(list)
    for page_idx, lines in blocks:
        for line in sorted((line for line in lines if id(line) in unsized_heights),
                           key=lambda line: -measured[id(line)][1]):
            height, letter_count = unsized_heights[id(line)], measured[id(line)][1]
            if _find_near_size(height, rare_sizes[page_idx]) is None:
                rare_sizes[page_idx].append(TypeSize(height, height, height, letter_count))
    return rare_sizes


def _estimate_size(line: Line, rises: dict[str, float], sizes: list[TypeSize]) -> int | None:
    """The size that the figures and capitals of a line without small letters show; None when they are of none."""
    if any(g.text in SMALL_LETTERS for w in line.words for g in w.glyphs):
        return None
    height = _estimate_xheight(line, rises)
    return _find_nearest_size([height] * MIN_LETTERS_FOR_LARGER_SIZE, None, sizes) if height else None


def _find_near_size(height: float, sizes: list[TypeSize]) -> int | None:
    """The size nearest to a height, if it is as near as a line's height can be measured."""
    distances = [abs(height / size.height - 1) for size in sizes]
    nearest = min(range(len(sizes)), key=distances.__getitem__, default=None)
    return nearest if nearest is not None and distances[nearest] <= MAX_SIZE_DIFFERENCE_SHARE else None


class _LetterWidths:
    """How wide each small letter is in each size, to tell the size of a line whose heights were measured wrongly."""

    def __init__(self, lines: list[Line], size_by_line: dict[int, int]) -> None:
        widths: dict[tuple[int, str], list[int]] = defaultdict(list)
        for line in lines:
            if id(line) in size_by_line:
                for word in line.words:
                    for glyph in word.glyphs:
                        if (glyph.text in SMALL_LETTERS and glyph.box.w > 0
                            and len(widths[size_by_line[id(line)], glyph.text]) < MAX_SAMPLED_PRINTS):
                            widths[size_by_line[id(line)], glyph.text].append(glyph.box.w)
        self.usual_widths = {key: statistics.median(ws) for key, ws in widths.items()
                             if len(ws) >= MIN_PRINTS_FOR_USUAL_SIZE}

    def off(self, line: Line, size: int) -> float:
        """How much wider than usual for a size a line's letters are, as a logarithm; NaN when they do not tell."""
        ratios = [g.box.w / usual for w in line.words for g in w.glyphs
                  if g.box.w > 0 and (usual := self.usual_widths.get((size, g.text)))]
        return float(np.log(statistics.median(ratios))) if len(ratios) >= MIN_SMALL_LETTERS else float("nan")


def _find_small_letter_heights(line: Line) -> list[int]:
    """The heights of a line's small letters in page pixels; none when its tall letters are hardly taller: then the
    boxes are not the letters' but the line's."""
    glyphs = [g for w in line.words for g in _select_own_boxes(w)]
    small_heights = [g.box.h for g in glyphs if g.text in SMALL_LETTERS]
    tall_heights = [g.box.h for g in glyphs if g.text in TALL_LETTERS]
    return (small_heights if small_heights
            and (not tall_heights
                 or statistics.median(tall_heights) >= MIN_TALL_TO_SMALL_RATIO * statistics.median(small_heights))
            else [])


def _select_own_boxes(word: Word) -> list[Glyph]:
    """A word's letters without the small ones whose box is as high as the word, though it has higher letters, or as a
    higher letter beside them: the reader gave them that box. (The Missale's "spícias" was measured so at 1.5 times its
    height, just that of another of its sizes.) None of a word whose box was shared out evenly among its letters."""
    glyphs = [g for g in word.glyphs if g.box.h > 0]
    if _is_shared_out(glyphs):
        return []
    is_high = [g.text in EXTENDER_LETTERS or len(unicodedata.normalize("NFD", g.text)) > 1 for g in glyphs]
    if not any(is_high):
        return glyphs
    word_height = max(g.box.bottom for g in glyphs) - min(g.box.y for g in glyphs)
    own_glyphs = []
    for glyph_idx, glyph in enumerate(glyphs):
        neighbor_heights = [glyphs[k].box.h for k in (glyph_idx - 1, glyph_idx + 1) if 0 <= k < len(glyphs)
                            and is_high[k] and glyphs[k].text != "t"]
        if (glyph.text not in SMALL_LETTERS
            or glyph.box.h < MIN_WORD_BOX_HEIGHT_SHARE * min([word_height, *neighbor_heights])):
            own_glyphs.append(glyph)
    return own_glyphs


def _is_shared_out(glyphs: list[Glyph]) -> bool:
    """Whether a word's letters all have the same height and width: they are parts of its box, not measured."""
    widths = [g.box.w for g in glyphs]
    return (len(glyphs) >= MIN_SHARED_OUT_LETTERS and max(widths) - min(widths) <= 1
            and len({(g.box.y, g.box.h) for g in glyphs}) == 1)


def _find_heaps(values: list[float], letter_counts: list[int],
                spread: float = HEIGHT_SPREAD_LOG) -> list[tuple[float, float]]:
    """The heaps these values stand in, as logarithms from and to, by the letters each counts for."""
    logs, weights = np.log(np.array(values, float)), np.array(letter_counts, float)
    edges = np.arange(logs.min() - 0.1, logs.max() + 0.1 + HEIGHT_BIN_LOG, HEIGHT_BIN_LOG)
    counts, _ = np.histogram(logs, edges, weights=weights)
    kernel_reach = int(np.ceil(4 * spread / HEIGHT_BIN_LOG))
    kernel = np.exp(-0.5 * (np.arange(-kernel_reach, kernel_reach + 1) * HEIGHT_BIN_LOG / spread) ** 2)
    density = np.convolve(counts, kernel / kernel.sum(), mode="same")
    tops = [i for i in range(1, len(density) - 1) if density[i] > density[i - 1] and density[i] >= density[i + 1]]
    cuts: list[int] = []  # where one heap ends and the next begins
    last_top = tops[0]
    for top in tops[1:]:
        valley = last_top + int(np.argmin(density[last_top:top + 1]))
        if density[valley] <= MAX_VALLEY_SHARE * min(density[last_top], density[top]):
            cuts.append(valley)
            last_top = top
        elif density[top] > density[last_top]:
            last_top = top
    bounds = [float(edges[0]), *(float(edges[c]) + HEIGHT_BIN_LOG / 2 for c in cuts), float(edges[-1])]
    return list(zip(bounds, bounds[1:]))


def _settle_size(line: Line, own_size: int, block_size: int | None, sizes: list[TypeSize], widths: _LetterWidths,
                 height: float) -> int:
    """The size of a line that measures as `own_size` in a block of another: the block's, when its letters are as wide
    as those. Smudges and pale ink change letters' heights, and less often their widths too."""
    if block_size is None or block_size == own_size:
        return own_size
    own_deviation, block_deviation = widths.off(line, own_size), widths.off(line, block_size)
    if own_deviation != own_deviation or block_deviation != block_deviation:
        return own_size
    is_near = abs(np.log(height / sizes[block_size].height)) <= MAX_DOUBTFUL_HEIGHT_LOG
    return block_size if is_near and abs(block_deviation) < abs(own_deviation) else own_size


def _measure_rises(lines: list[Line], sizes: list[TypeSize], size_by_line: dict[int, int]) -> dict[str, float]:
    """How high the capitals and each figure are in x-heights, over all sizes."""
    rises: dict[str, list[float]] = defaultdict(list)
    for line in lines:
        if id(line) in size_by_line:
            for word in line.words:
                for glyph in word.glyphs:
                    if (glyph.box.h > 0 and (letter := _find_height_class(glyph.text))
                        and len(rises[letter]) < MAX_SAMPLED_PRINTS):
                        rises[letter].append(glyph.box.h / sizes[size_by_line[id(line)]].height)
    return {letter: statistics.median(found) for letter, found in rises.items()
            if len(found) >= MIN_PRINTS_FOR_USUAL_SIZE}


def _find_nearest_size(heights: list[float], block_size: int | None, sizes: list[TypeSize]) -> int | None:
    """The size of a line whose few letters measure this: the one that most of them, and a third at least, are about as
    high as; between equals its block's, then the nearest. Another than its block's takes MIN_LETTERS_FOR_LARGER_SIZE
    letters, a smaller one
    MIN_LETTERS_FOR_SMALLER_SIZE: a letter's box can hold more than it, hardly less. (So their median does not tell.)"""
    fit_counts = [sum(abs(h / s.height - 1) <= MAX_SIZE_DIFFERENCE_SHARE for h in heights) for s in sizes]
    middle = statistics.median(heights or [0.0])
    best_size = max(range(len(sizes)), key=lambda i: (fit_counts[i], i == block_size,
                                                      -abs(middle / sizes[i].height - 1)), default=None)
    if best_size is None:
        return block_size
    if (block_size is not None and fit_counts[best_size] < (MIN_LETTERS_FOR_SMALLER_SIZE
                                                            if sizes[best_size].height < sizes[block_size].height
                                                            else MIN_LETTERS_FOR_LARGER_SIZE)):
        return block_size
    return best_size if 3 * fit_counts[best_size] >= len(heights) else None


def _measure_capitals(line: Line) -> list[tuple[str, float, float]]:
    """Letter, height and width over height of a line's capitals."""
    return [(g.text, float(g.box.h), g.box.w / g.box.h) for w in line.words for g in w.glyphs
            if g.text in CAPITALS_WITHOUT_TAILS and g.box.h > 0]


def _compute_weighted_median(values: np.ndarray, letter_counts: np.ndarray) -> float:
    """The median, each value counted by its letters."""
    order = np.argsort(values)
    return float(values[order][np.searchsorted(np.cumsum(letter_counts[order]), letter_counts.sum() / 2)])


def _find_size(height: float, sizes: list[TypeSize]) -> int | None:
    """Which size a height belongs to: the one whose heap holds it, near its height."""
    return next((i for i, s in enumerate(sizes) if s.low <= height < s.high), None) if height > 0 else None


def _find_commonest(numbers: list[int], default: int | None = None) -> int | None:
    return max(set(numbers), key=numbers.count) if numbers else default


def _is_heading(line: Line) -> bool:
    """Whether a line is one in capitals, long enough to be measured by them."""
    return (sum(g.text in CAPITALS_WITHOUT_TAILS and g.box.h > 0 for w in line.words
                for g in w.glyphs) >= MIN_HEADING_CAPITALS
            and not any(c.islower() for w in line.words for c in w.text))


def _estimate_xheight(line: Line, rises: dict[str, float]) -> float:
    """The x-height that goes with the figures and capitals of a line without small letters; 0 when they do not tell."""
    xheights = [g.box.h / rises[letter] for word in line.words for g in word.glyphs
                if g.box.h > 0 and (letter := _find_height_class(g.text)) in rises]
    return statistics.median(xheights) if xheights else 0.0


def _find_height_class(letter: str) -> str:
    """What stands for a letter among those a line without small letters is measured by: capitals are as high as each
    other, but old-style figures are not. Nothing for other letters."""
    return "A" if letter in CAPITALS_WITHOUT_TAILS else letter if letter.isdecimal() and letter.isascii() else ""
