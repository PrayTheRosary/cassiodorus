"""Text styles of a book's words, for the font loop's labeler.

Italic is told by slant: the horizontal shear that makes a word's strokes most nearly vertical. Roman
and Fraktur words come out at 0° (within a few degrees either way), italic ones at 11° to 23°, whatever
the inking; a font's fit cannot tell italic from heavily inked roman, but slant can. On the English dev
pages every italic word measured 9° or more and 1,505 of 1,592 words 0°; on the French and Fraktur dev
pages, 2 of 4,173 words measured 8° or more.

Bold is told by stroke width against x-height: twice the median of the distance transform along the
ink's ridges, over the line's x-height, against the book's median. The Missale's body words measure
0.22 to 0.26, its bold headings 0.30 to 0.50.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import cv2
import numpy as np

from cassiodorus.shared.core.processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, TextStyle, Word
from .loop import LabelPolicy, Labels
from .shapes import _line_xheights

log = logging.getLogger(__name__)

SLANTS = np.arange(-10.0, 31.0, 1.0)  # shears tried, in degrees (positive leans right, as italic does)
TANGENTS = np.tan(np.radians(SLANTS))
SLANT_HEIGHT = 40  # pixels: a taller word is measured shrunk to this height
ITALIC_SLANT = 8.0  # degrees: a word slanting this much or more is italic
MIN_LETTERS = 3  # letters a word needs for its slant or weight to be measured
POOL_WORDS = 20_000  # words from which worker processes, slow to start, are worth it
BOLD = 1.3  # a word whose strokes are this much heavier than the book's median (for its x-height) is bold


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
    """Stroke width in pixels of a binary image of a word (1 for ink): twice the median distance to the
    paper along the ink's ridges. 0 for a box without ink, or solid with it (a smudge): it has no strokes."""
    if ink.size == 0 or not ink.any() or ink.all():
        return 0.0
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (ink > 0)
    return 2.0 * float(np.median(dist[ridge]))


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
    jobs = ((str(workspace.abs(page.images.bilevel)), [word.box for word, _ in words]) for page, words in pages)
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


def _bold_words(weights: dict[int, float]) -> set[int]:
    if not weights:
        return set()
    usual = float(np.median(list(weights.values())))
    return {wid for wid, w in weights.items() if w >= BOLD * usual}


def _italic_words(book: Book, slants: dict[int, float]) -> set[int]:
    """Words that slant, and short words standing between two that do (the "de" of an italic phrase)."""
    italic = {wid for wid, s in slants.items() if s >= ITALIC_SLANT}
    for page in book.pages:
        for region in page.regions:
            for line in region.lines:
                words = line.words
                for i, word in enumerate(words):
                    if id(word) in slants or not 0 < i < len(words) - 1:
                        continue
                    if id(words[i - 1]) in italic and id(words[i + 1]) in italic:
                        italic.add(id(word))
    return italic


def _text_words(book: Book) -> list[Word]:
    return [w for p in book.pages for r in p.regions if r.type in TEXT_REGIONS for ln in r.lines for w in ln.words]


class SlantStyles:
    """BoundaryLabeler: roman (s0) and, when enough words call for them, italic (s1) and bold (s2).
    Decided once, on the first pass, from the words' pixels; later passes keep it."""

    def __init__(self, workers: int = 1) -> None:
        self.styles: list[TextStyle] | None = None
        self.workers = workers  # pages measured at once

    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> Labels:
        if self.styles is not None:
            return Labels(self.styles, 0, [])
        slants, weights = _measure(book, workspace, self.workers)
        italic, bold = _italic_words(book, slants), _bold_words(weights)
        styles = [TextStyle("s0")]
        found = {}
        for style, ids in ((TextStyle("s1", italic=True), italic), (TextStyle("s2", bold=True), bold - italic)):
            if len(ids) >= policy.min_support:
                styles.append(style)
                found[style.id] = ids
            log.info("typography: %d %s words%s", len(ids), "italic" if style.italic else "bold",
                     "" if len(ids) >= policy.min_support else f", under {policy.min_support}: no style")
        if found:
            for word in _text_words(book):
                word.style_id = next((sid for sid, ids in found.items() if id(word) in ids), "s0")
        self.styles = styles
        return Labels(self.styles, 0, [])  # the starting labels: nothing changed between passes
