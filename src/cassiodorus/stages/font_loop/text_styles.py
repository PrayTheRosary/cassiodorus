"""Text styles of a book's words, for the font loop's labeler.

Italic is told by slant: the horizontal shear that makes a word's strokes most nearly vertical. Roman
and Fraktur words come out at 0° (within a few degrees either way), italic ones at 11° to 23°, whatever
the inking; a font's fit cannot tell italic from heavily inked roman, but slant can. On the English dev
pages every italic word measured 9° or more and 1,505 of 1,592 words 0°; on the French and Fraktur dev
pages, 2 of 4,173 words measured 8° or more.

Bold is told by stroke width against x-height: twice a word's ink over the length of its outline, against the usual for
its size of type and for its page. Words of one face spread by 5 to 7% about that, and bold ones begin at 1.4 times.
Both parts matter. The page, because a heavily inked or badly scanned one is not bold. The outline, because widths
taken from the pixels' distance to the paper come in steps: at 4 pixels a stroke the next is a third heavier, and one
word in five of a plain book (Michelet, La Mer) was "bold".

Each size of type is a design of its own, and so is each fount of capitals that headings are set in (type_sizes.py): they
have styles, and so fonts, of their own.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.worker_processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, Line, TextStyle, Word
from .loop_control import LabelPolicy, Labels
from .average_shapes import _line_xheights
from .type_sizes import set_capitals, set_sizes

log = logging.getLogger(__name__)

SLANTS = np.arange(-10.0, 31.0, 1.0)  # shears tried, in degrees (positive leans right, as italic does)
TANGENTS = np.tan(np.radians(SLANTS))
SLANT_HEIGHT = 40  # pixels: a taller word is measured shrunk to this height
ITALIC_SLANT = 8.0  # degrees: a word slanting this much or more is italic
MIN_LETTERS = 3  # letters a word needs for its slant or weight to be measured
POOL_WORDS = 20_000  # words from which worker processes, slow to start, are worth it
MIN_SIZED = 100  # italic or bold words that a size needs for a style of its own; fewer share the text's
BOLD = 1.4  # a word whose strokes are this much heavier than usual for its size and its page is bold
BOLD_SHARE = 0.002  # share of a book's words that bold needs to be a style: fewer are blots
PAGE_WORDS = 20  # words that tell how heavily a page is inked...
PAGE_WEIGHT = 0.7, 1.3  # ...and how light or heavy, against the book, it can be: beyond that its type is bold
OUTLINE = 0.785  # length of a round outline (π/4), for each pixel edge along it


def word_slant(ink: np.ndarray) -> float:
    """The shear, in degrees, that makes the word's ink columns sharpest (strokes upright): of a binary
    image of the word, 1 for ink. Each ink pixel is moved along its row by the shear (about the bottom
    row) and counted into its column."""
    h, w = ink.shape
    if h == 0 or w == 0:
        return 0.0
    if h > SLANT_HEIGHT:  # slant does not change with scale; a large word has many pixels to move
        w = max(int(round(w * SLANT_HEIGHT / h)), 1)
        ink = cv2.resize(ink.astype(np.float32), (w, SLANT_HEIGHT), interpolation=cv2.INTER_AREA) >= 0.5
        h = SLANT_HEIGHT
    ys, xs = np.nonzero(ink)
    if xs.size == 0:
        return 0.0
    rise = (h - 1 - ys).astype(np.float64)
    cols = np.rint(xs[None, :] - TANGENTS[:, None] * rise[None, :]).astype(np.int64)  # one row per shear
    cols -= cols.min()
    span = int(cols.max()) + 1
    counts = np.bincount((cols + np.arange(len(SLANTS))[:, None] * span).ravel(), minlength=len(SLANTS) * span)
    sharpness = np.square(counts.reshape(len(SLANTS), span).astype(np.float64)).sum(axis=1)
    return float(SLANTS[int(np.argmax(sharpness))])


def word_stroke(ink: np.ndarray) -> float:
    """Stroke width in pixels of a binary image of a word (1 for ink): twice its ink over the length of its outline. 0
    for a box without ink, or solid with it (a smudge): it has no strokes."""
    if ink.size == 0 or not ink.any() or ink.all():
        return 0.0
    framed = np.pad(ink > 0, 1)
    edges = np.count_nonzero(framed[1:] != framed[:-1]) + np.count_nonzero(framed[:, 1:] != framed[:, :-1])
    return 2.0 * np.count_nonzero(framed) / (OUTLINE * edges)


def _measure_page(job: tuple[str, list[Box]]) -> list[tuple[float, float]] | None:
    """Slant and stroke width of the words in these boxes of a black-and-white page. None without the image."""
    path, boxes = job
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    ink = (image < 128).view(np.uint8)
    crops = (ink[max(b.y, 0):b.bottom, max(b.x, 0):b.right] for b in boxes)
    return [(word_slant(crop), word_stroke(crop)) for crop in crops]


def _share_nothing() -> None:
    pass


def _measure(book: Book, workspace: Workspace, workers: int = 1) -> tuple[dict[int, float], dict[int, float]]:
    """Slant, and stroke width over x-height, of every text word with enough letters, by id(). A large book's
    pages are shared among processes: the work is many small steps that hold Python's lock."""
    xheights = _line_xheights(book)
    pages = [(page, [(word, xheights.get(id(line), 0.0)) for region in page.regions
                     if region.type in TEXT_REGIONS and region.fallback_image is None
                     for line in region.lines for word in line.words
                     if sum(ch.isalpha() for ch in word.text) >= MIN_LETTERS])
             for page in book.pages if page.images.bilevel]
    jobs = ((str(workspace.to_absolute(page.images.bilevel)), [word.box for word, _ in words]) for page, words in pages)
    slants: dict[int, float] = {}
    weights: dict[int, float] = {}

    def gather(results: Iterable[list[tuple[float, float]] | None]) -> None:
        for (_, words), measured in zip(pages, results):
            for (word, xh), (slant, stroke) in zip(words, measured or ()):
                slants[id(word)] = slant
                if xh > 0:
                    weights[id(word)] = stroke / xh

    if workers > 1 and sum(len(words) for _, words in pages) >= POOL_WORDS:
        with process_pool(workers, _share_nothing) as pool:
            gather(in_order(pool, _measure_page, jobs, 2 * workers))
    else:
        gather(map(_measure_page, jobs))
    return slants, weights


def _bold_words(weights: dict[int, float], size: dict[int, int], pages: list[list[int]]) -> set[int]:
    """Words whose strokes are heavier than usual for their size of type and their page, by id(): size has each word's,
    pages the words of each page."""
    groups: dict[int, list[float]] = {}
    for wid, w in weights.items():
        groups.setdefault(size.get(wid, 0), []).append(w)
    usual = {k: float(np.median(v)) for k, v in groups.items()}
    out = set()
    for words in pages:
        heavier = {wid: weights[wid] / max(usual[size.get(wid, 0)], 1e-6) for wid in words if wid in weights}
        page = float(np.median(list(heavier.values()))) if len(heavier) >= PAGE_WORDS else 1.0
        page = min(max(page, PAGE_WEIGHT[0]), PAGE_WEIGHT[1])
        out |= {wid for wid, h in heavier.items() if h >= BOLD * page}
    return out


def _with_those_between(book: Book, found: set[int], measured: dict[int, float]) -> set[int]:
    """The words found, and those too short to be measured that stand between two of them (the "de" of an italic
    phrase)."""
    out = set(found)
    for page in book.pages:
        for region in page.regions:
            for line in region.lines:
                words = line.words
                for i, word in enumerate(words):
                    if id(word) in measured or not 0 < i < len(words) - 1:
                        continue
                    if id(words[i - 1]) in out and id(words[i + 1]) in out:
                        out.add(id(word))
    return out


def _text_words(book: Book) -> list[tuple[Line, Word]]:
    return [(line, word) for page in book.pages for region in page.regions if region.type in TEXT_REGIONS
            for line in region.lines for word in line.words]


def _base_and_size(style_id: str) -> tuple[str, int]:
    """The kind of a style (s0, s1, s2) and the number of its size: "s1-2" is italic in the third commonest size."""
    base, _, size = style_id.partition("-")
    return base, int(size or 0)


class SlantStyles:
    """BoundaryLabeler: roman (s0) and, when enough words call for them, italic (s1) and bold (s2); the same for the
    book's other sizes of type, the second commonest first (s0-1, s1-1, s0-2, ...), and a style for each fount of
    capitals its headings are printed in (c0, c1, ...). Decided once, on the first pass, from the words' pixels; later
    passes keep it."""

    def __init__(self, workers: int = 1) -> None:
        self.styles: list[TextStyle] | None = None
        self.workers = workers  # pages measured at once

    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> Labels:
        if self.styles is not None:
            return Labels(self.styles, 0, [])
        sizes, size_of = set_sizes(book)
        founts = set_capitals(book, sizes, size_of)
        log.info("font loop: type of %s pixels, %d founts of capitals for headings",
                 ", ".join(f"{s.height:.1f}" for s in sizes) or "unknown", len(set(founts.values())))
        slants, weights = _measure(book, workspace, self.workers)
        words = _text_words(book)
        heights = _line_xheights(book)

        def nearest(line: Line) -> int:
            """The size whose font a line is set in: its own, or that of the type nearest in height."""
            height = heights.get(id(line), 0.0)
            return size_of[id(line)] if id(line) in size_of else min(
                range(len(sizes)), key=lambda i: abs(np.log(height / sizes[i].height))) if height > 0 and sizes else 0

        size = {id(word): nearest(line) for line, word in words}
        capitals = {id(word): founts[id(line)] for line, word in words if id(line) in founts}
        slanting = {wid for wid, slant in slants.items() if slant >= ITALIC_SLANT}
        italic = _with_those_between(book, slanting, slants) - set(capitals)
        pages = [[id(word) for region in page.regions for line in region.lines for word in line.words]
                 for page in book.pages]
        bold = _with_those_between(book, _bold_words(weights, size, pages) - set(capitals), weights) - italic
        least = {"s1": policy.min_support, "s2": max(policy.min_support, BOLD_SHARE * len(weights))}
        styles = [TextStyle("s0")]
        found: dict[int, str] = {}  # word -> its style
        for style, ids in ((TextStyle("s1", italic=True), italic), (TextStyle("s2", bold=True), bold)):
            if len(ids) >= least[style.id]:
                styles.append(style)
                found.update(dict.fromkeys(ids, style.id))
            log.info("font loop: %d %s words%s", len(ids), "italic" if style.italic else "bold",
                     "" if len(ids) >= least[style.id] else f", under {least[style.id]:.0f}: no style")
        slanted = list(styles)
        for k in range(1, len(sizes)):
            for usual in slanted:
                ids = [wid for wid, s in size.items() if s == k and wid not in capitals
                       and found.get(wid, "s0") == usual.id]
                if len(ids) >= MIN_SIZED:
                    styles.append(replace(usual, id=f"{usual.id}-{k}"))
                    found.update(dict.fromkeys(ids, styles[-1].id))
        for style in styles:
            base, k = _base_and_size(style.id)
            alike = [other for other in styles if other is not style and _base_and_size(other.id)[0] == base]
            style.kin = [other.id for other in sorted(alike, key=lambda other: abs(np.log(
                sizes[_base_and_size(other.id)[1]].height / sizes[k].height)))] if alike else []
        for number in sorted(set(capitals.values())):
            styles.append(TextStyle(f"c{number}", kin=["s0"]))
        found.update({wid: f"c{number}" for wid, number in capitals.items()})
        if len(styles) > 1:
            for _, word in words:
                word.style_id = found.get(id(word), "s0")
        self.styles = styles
        return Labels(self.styles, 0, [])  # the starting labels: nothing changed between passes
