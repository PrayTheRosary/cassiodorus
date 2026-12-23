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
from dataclasses import dataclass

import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Book, Glyph, Line, Word

SMALL = frozenset("acemnorsuvwxzı")  # letters without ascender or descender
TALL = frozenset("bdfhklABCDEFGHIKLMNOPRSTUVWXYZ")
TALLER = 1.2  # times as high as the small letters they are at least
REACHING = TALL | frozenset("gijpqtyſ")  # with those that have an accent: they make a word higher than its small letters
WHOLE = 0.85  # share of such a word's height from which a small letter's box is the word's, not the letter's
MIN_SMALL = 6  # small letters a line needs to be measured by them
ALIKE = 0.12  # share of their median by which the heights of a line's small letters may differ...
ALIKE_LEAST = 1.5  # ...and pixels, for small print
STEP = 0.005  # of the logarithm of the height: how finely the letters are counted by it
SPREAD = 0.012  # ...and how widely each line's measurement is spread for that
VALLEY = 0.1  # between two sizes the letters are at most this share of the lower heap's
MIN_LETTERS = 1500  # letters a size needs
NEAR = 0.12  # share by which a few small letters may measure off a size to be of it
FEW, FEWER = 3, 2  # letters that show a line to be of a larger size than its block, or a smaller
OWN = 0.06  # share by which a heading may measure off its fount's height to be set at it
DOUBTFUL = 0.25  # logarithm of a line's height over its block's size within which its letters' widths decide
SAMPLED = 500  # prints of a letter in a size that tell its usual width
PAGE_LETTERS = 200  # letters of a size that a page needs for its own scale
CAPITALS = frozenset("ABCDEFGHIKLMNOPRSTUVWXYZ")  # as high as each other: J and Q may go below the line
MIN_CAPITALS = 3  # capitals a line without small letters needs to be measured by them
MIN_FOUNT = 60  # capitals that a fount of capitals needs for a font of its own
SAME = 0.06  # shares by which the capitals of a heading may differ in height and width from the text's to be its own
USUAL = 20  # capitals of a letter in the text that tell its usual width
XHEIGHT_OF_CAPITALS = 0.66  # the x-height as a share of the capitals' height, where a book does not show it


@dataclass(frozen=True)
class TypeSize:
    """One of the book's sizes: its x-height in page pixels, the measured heights that belong to it, its letters."""

    height: float
    low: float
    high: float
    letters: int


def _own_boxes(word: Word) -> list[Glyph]:
    """A word's letters without the small ones whose box is as high as the word, though it has higher letters, or as a
    higher letter beside them: the reader gave them that box. (The Missale's "spícias" was measured so at 1.5 times its
    height, just that of another of its sizes.)"""
    glyphs = [g for g in word.glyphs if g.box.h > 0]
    high = [g.text in REACHING or len(unicodedata.normalize("NFD", g.text)) > 1 for g in glyphs]
    if not any(high):
        return glyphs
    whole = max(g.box.bottom for g in glyphs) - min(g.box.y for g in glyphs)
    out = []
    for i, g in enumerate(glyphs):
        beside = [glyphs[k].box.h for k in (i - 1, i + 1) if 0 <= k < len(glyphs) and high[k] and glyphs[k].text != "t"]
        if g.text not in SMALL or g.box.h < WHOLE * min([whole, *beside]):
            out.append(g)
    return out


def _small_heights(line: Line) -> list[int]:
    """The heights of a line's small letters in page pixels; none when its tall letters are hardly taller: then the
    boxes are not the letters' but the line's."""
    glyphs = [g for w in line.words for g in _own_boxes(w)]
    small, tall = [g.box.h for g in glyphs if g.text in SMALL], [g.box.h for g in glyphs if g.text in TALL]
    return small if small and (not tall or statistics.median(tall) >= TALLER * statistics.median(small)) else []


def small_height(line: Line) -> tuple[float, int]:
    """The mean height of a line's small letters in page pixels, finer than one, and how many they are; 0 when they are
    too few."""
    heights = np.array(_small_heights(line), float)
    if len(heights) < MIN_SMALL:
        return 0.0, 0
    middle = float(np.median(heights))
    heights = heights[np.abs(heights - middle) <= max(ALIKE * middle, ALIKE_LEAST)]  # not those cut with other ink
    return (float(heights.mean()), len(heights)) if len(heights) >= MIN_SMALL else (0.0, 0)


def _heaps(values: list[float], letters: list[int], spread: float = SPREAD) -> list[tuple[float, float]]:
    """The heaps these values stand in, as logarithms from and to, by the letters each counts for."""
    at, n = np.log(np.array(values, float)), np.array(letters, float)
    edges = np.arange(at.min() - 0.1, at.max() + 0.1 + STEP, STEP)
    counts, _ = np.histogram(at, edges, weights=n)
    reach = int(np.ceil(4 * spread / STEP))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) * STEP / spread) ** 2)
    density = np.convolve(counts, kernel / kernel.sum(), mode="same")
    tops = [i for i in range(1, len(density) - 1) if density[i] > density[i - 1] and density[i] >= density[i + 1]]
    cuts: list[int] = []  # where one heap ends and the next begins
    last = tops[0]
    for top in tops[1:]:
        low = last + int(np.argmin(density[last:top + 1]))
        if density[low] <= VALLEY * min(density[last], density[top]):
            cuts.append(low)
            last = top
        elif density[top] > density[last]:
            last = top
    bounds = [float(edges[0]), *(float(edges[c]) + STEP / 2 for c in cuts), float(edges[-1])]
    return list(zip(bounds, bounds[1:]))


def _middle(values: np.ndarray, letters: np.ndarray) -> float:
    """The median, each value counted by its letters."""
    order = np.argsort(values)
    return float(values[order][np.searchsorted(np.cumsum(letters[order]), letters.sum() / 2)])


def find_sizes(measured: list[tuple[float, int]], least: int = MIN_LETTERS) -> list[TypeSize]:
    """The sizes that lines of these heights and numbers of letters are set in, the commonest first: those with at least
    so many letters, or the only one."""
    if not measured:
        return []
    heights, letters = (np.array(column, float) for column in zip(*measured))
    heaps = _heaps(heights.tolist(), letters.tolist())
    sizes = []
    for low, high in heaps:
        held = (np.log(heights) >= low) & (np.log(heights) < high)
        if held.any() and (letters[held].sum() >= least or len(heaps) == 1):
            sizes.append(TypeSize(_middle(heights[held], letters[held]), float(np.exp(low)), float(np.exp(high)),
                                  int(letters[held].sum())))
    return sorted(sizes, key=lambda s: -s.letters)


def _size_of(height: float, sizes: list[TypeSize]) -> int | None:
    """Which size a height belongs to: the one whose heap holds it, near its height."""
    return next((i for i, s in enumerate(sizes) if s.low <= height < s.high), None) if height > 0 else None


def _commonest(numbers: list[int], other: int | None = None) -> int | None:
    return max(set(numbers), key=numbers.count) if numbers else other


class _Widths:
    """How wide each small letter is in each size, to tell the size of a line whose heights were measured wrongly."""

    def __init__(self, lines: list[Line], of: dict[int, int]) -> None:
        widths: dict[tuple[int, str], list[int]] = defaultdict(list)
        for line in lines:
            if id(line) in of:
                for word in line.words:
                    for g in word.glyphs:
                        if g.text in SMALL and g.box.w > 0 and len(widths[of[id(line)], g.text]) < SAMPLED:
                            widths[of[id(line)], g.text].append(g.box.w)
        self.usual = {key: statistics.median(ws) for key, ws in widths.items() if len(ws) >= USUAL}

    def off(self, line: Line, size: int) -> float:
        """How much wider than usual for a size a line's letters are, as a logarithm; NaN when they do not tell."""
        ratios = [g.box.w / usual for w in line.words for g in w.glyphs
                  if g.box.w > 0 and (usual := self.usual.get((size, g.text)))]
        return float(np.log(statistics.median(ratios))) if len(ratios) >= MIN_SMALL else float("nan")


def _is_heading(line: Line) -> bool:
    """Whether a line is one in capitals, long enough to be measured by them."""
    return (sum(g.text in CAPITALS and g.box.h > 0 for w in line.words for g in w.glyphs) >= MIN_CAPITALS
            and not any(c.islower() for w in line.words for c in w.text))


def _alike(letter: str) -> str:
    """What stands for a letter among those a line without small letters is measured by: capitals are as high as each
    other, but old-style figures are not. Nothing for other letters."""
    return "A" if letter in CAPITALS else letter if letter.isdecimal() and letter.isascii() else ""


def _rises(lines: list[Line], sizes: list[TypeSize], of: dict[int, int]) -> dict[str, float]:
    """How high the capitals and each figure are in x-heights, over all sizes."""
    rises: dict[str, list[float]] = defaultdict(list)
    for line in lines:
        if id(line) in of:
            for word in line.words:
                for g in word.glyphs:
                    if g.box.h > 0 and (letter := _alike(g.text)) and len(rises[letter]) < SAMPLED:
                        rises[letter].append(g.box.h / sizes[of[id(line)]].height)
    return {letter: statistics.median(found) for letter, found in rises.items() if len(found) >= USUAL}


def _by_tall_letters(line: Line, rises: dict[str, float]) -> float:
    """The x-height that goes with the figures and capitals of a line without small letters; 0 when they do not tell."""
    found = [g.box.h / rises[letter] for word in line.words for g in word.glyphs
             if g.box.h > 0 and (letter := _alike(g.text)) in rises]
    return statistics.median(found) if found else 0.0


def _near(heights: list[float], block: int | None, sizes: list[TypeSize]) -> int | None:
    """The size of a line whose few letters measure this: the one that most of them, and a third at least, are about as
    high as; between equals its block's, then the nearest. Another than its block's takes FEW letters, a smaller one
    FEWER: a letter's box can hold more than it, hardly less. (So their median does not tell.)"""
    fit = [sum(abs(h / s.height - 1) <= NEAR for h in heights) for s in sizes]
    middle = statistics.median(heights or [0.0])
    best = max(range(len(sizes)), key=lambda i: (fit[i], i == block, -abs(middle / sizes[i].height - 1)), default=None)
    if best is None:
        return block
    if block is not None and fit[best] < (FEWER if sizes[best].height < sizes[block].height else FEW):
        return block
    return best if 3 * fit[best] >= len(heights) else None


def _settled(line: Line, own: int, block: int | None, sizes: list[TypeSize], widths: _Widths, height: float) -> int:
    """The size of a line that measures as `own` in a block of another: the block's, when its letters are as wide as
    those. Smudges and pale ink change letters' heights, and less often their widths too."""
    if block is None or block == own:
        return own
    own_off, block_off = widths.off(line, own), widths.off(line, block)
    if own_off != own_off or block_off != block_off:
        return own
    near = abs(np.log(height / sizes[block].height)) <= DOUBTFUL
    return block if near and abs(block_off) < abs(own_off) else own


def set_sizes(book: Book) -> tuple[list[TypeSize], dict[int, int]]:
    """Finds the book's sizes and gives every line of small letters its x-height (Line.x_height), in place: its size's,
    in the scale of its page. Returns the sizes, the commonest first, and each such line's size by the line's id().
    A line of a height the book hardly has keeps its own. One of a few small letters, or of uneven ones, is of the size
    that most of them are about as high as, and so is one of figures or a few capitals; one whose letters' boxes tell
    nothing is of its block's, or its page's."""
    blocks = [(page.index, region.lines) for page in book.pages for region in page.regions
              if region.type in TEXT_REGIONS and region.fallback_image is None]
    measured = {id(line): small_height(line) for _, lines in blocks for line in lines}
    sizes = find_sizes([m for m in measured.values() if m[1]])
    first = {line: size for line, (height, _) in measured.items() if (size := _size_of(height, sizes)) is not None}
    widths = _Widths([line for _, lines in blocks for line in lines], first)
    of: dict[int, int] = {}
    pages: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
    for page, lines in blocks:
        known = [first[id(line)] for line in lines if id(line) in first]
        block = _commonest(known)
        if block is not None and 2 * known.count(block) <= len(known):
            block = None
        for line in lines:
            height, n = measured[id(line)]
            if id(line) in first:
                of[id(line)] = size = _settled(line, first[id(line)], block, sizes, widths, height)
                if size == first[id(line)]:
                    pages[page, size].append((height, n))
            else:
                line.x_height = height or None
    scale = {}  # a size on a page: scans are shrunk a little unevenly
    for (page, size), members in pages.items():
        heights, n = (np.array(column) for column in zip(*members))
        scale[page, size] = _middle(heights, n) if n.sum() >= PAGE_LETTERS else sizes[size].height
    usual = {page: _commonest([size for (p, size), members in pages.items() if p == page for _ in members])
             for page in {page for page, _ in blocks}}
    rises = _rises([line for _, lines in blocks for line in lines], sizes, of)
    for page, lines in blocks:
        block = _commonest([of[id(line)] for line in lines if id(line) in of], usual[page])
        for line in lines:
            if id(line) not in of:
                if not line.x_height and _is_heading(line):
                    continue
                few, size = _small_heights(line), block
                if not any(g.text in SMALL for w in line.words for g in w.glyphs):
                    height = _by_tall_letters(line, rises)
                    size, line.x_height = _near([height] * FEW if height else [], block, sizes), height or None
                elif few:
                    size = _near(few, block, sizes)
                if size is None:
                    continue
                of[id(line)] = size
            line.x_height = scale.get((page, of[id(line)]), sizes[of[id(line)]].height)
    return sizes, of


def _capital_shapes(line: Line) -> list[tuple[str, float, float]]:
    """Letter, height and width over height of a line's capitals."""
    return [(g.text, float(g.box.h), g.box.w / g.box.h) for w in line.words for g in w.glyphs
            if g.text in CAPITALS and g.box.h > 0]


def set_capitals(book: Book, sizes: list[TypeSize], of: dict[int, int]) -> dict[int, int]:
    """The founts of capitals that the book's headings are printed in: each such line's fount, numbered from 0, by the
    line's id(). Every heading in capitals gets the x-height that goes with their height (Line.x_height), in place.
    A heading in the capitals of the text, or in a fount the book has few letters of, is in none."""
    heads: list[tuple[Line, float, list[tuple[str, float, float]]]] = []
    text: dict[str, list[tuple[float, float]]] = defaultdict(list)  # capitals of the commonest size among small letters
    for page in book.pages:
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                capitals = _capital_shapes(line)
                if of.get(id(line)) == 0 and line.x_height and any(c.islower() for w in line.words for c in w.text):
                    for letter, height, width in capitals:
                        text[letter].append((height / line.x_height, width))
                elif _is_heading(line):
                    heads.append((line, statistics.median(h for _, h, _ in capitals), capitals))
    rises = [rise for prints in text.values() for rise, _ in prints]
    rise = statistics.median(rises) if len(rises) >= USUAL else 1 / XHEIGHT_OF_CAPITALS
    usual = {c: statistics.median(w for _, w in prints) for c, prints in text.items()
             if len(prints) >= USUAL and c != "I"}
    if not heads:
        return {}
    widths: dict[int, float] = {}
    for line, height, capitals in heads:
        line.x_height = height / rise
        ratios = [width / usual[c] for c, _, width in capitals if c in usual]
        if ratios:
            widths[id(line)] = statistics.median(ratios)
    founts: dict[int, int] = {}
    number = 0
    for size in find_sizes([(h, len(c)) for _, h, c in heads], MIN_FOUNT):
        held = [(line, h, c) for line, h, c in heads if size.low <= h < size.high and id(line) in widths]
        if not held:
            continue
        across = [widths[id(line)] for line, *_ in held]
        for low, high in _heaps(across, [len(c) for *_, c in held], 2 * SPREAD):
            mine = [(line, h, c) for (line, h, c), w in zip(held, across) if low <= np.log(w) < high]
            count = sum(len(c) for *_, c in mine)
            if not count:
                continue
            height = _middle(np.array([h for _, h, _ in mine]), np.array([len(c) for *_, c in mine]))
            width = _middle(np.array([widths[id(line)] for line, *_ in mine]), np.array([len(c) for *_, c in mine]))
            own = bool(sizes) and abs(height / rise / sizes[0].height - 1) <= SAME and abs(width - 1) <= SAME
            for line, h, _ in mine:
                if abs(h / height - 1) <= OWN:
                    line.x_height = height / rise
                if count >= MIN_FOUNT and not own:
                    founts[id(line)] = number
            number += count >= MIN_FOUNT and not own
    return founts
