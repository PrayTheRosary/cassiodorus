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

Each size of type is a design of its own, and so is each fount of capitals that headings are set in (type_sizes.py):
they have styles, and so fonts, of their own.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.worker_processes import run_in_order, create_process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, Line, TextStyle, Word
from .loop_control import LabelPolicy, LabelChanges
from .average_shapes import _measure_line_xheights
from .type_sizes import set_capitals, set_sizes

log = logging.getLogger(__name__)

TRIED_SLANTS_DEG = np.arange(-10.0, 31.0, 1.0)  # shears tried, in degrees (positive leans right, as italic does)
SLANT_TANGENTS = np.tan(np.radians(TRIED_SLANTS_DEG))
MAX_SLANT_HEIGHT_PX = 40  # pixels: a taller word is measured shrunk to this height
MIN_ITALIC_SLANT_DEG = 8.0  # degrees: a word slanting this much or more is italic
MIN_MEASURED_LETTERS = 3  # letters a word needs for its slant or weight to be measured
MIN_WORDS_FOR_PROCESSES = 20_000  # words from which worker processes, slow to start, are worth it
MIN_WORDS_FOR_SIZED_STYLE = 100  # italic or bold words that a size needs for a style of its own; fewer share the text's
MIN_BOLD_STROKE_RATIO = 1.4  # a word whose strokes are this much heavier than usual for its size and its page is bold
MIN_BOLD_WORDS_SHARE = 0.002  # share of a book's words that bold needs to be a style: fewer are blots
MIN_WORDS_FOR_PAGE_WEIGHT = 20  # words that tell how heavily a page is inked...
# ...and how light or heavy, against the book, it can be: beyond that its type is bold
MIN_MAX_PAGE_WEIGHT_RATIO = 0.7, 1.3
OUTLINE_LENGTH_PER_EDGE_PX = 0.785  # length of a round outline (π/4), for each pixel edge along it


class SlantStyles:
    """BoundaryLabeler: roman (s0) and, when enough words call for them, italic (s1) and bold (s2); the same for the
    book's other sizes of type, the second commonest first (s0-1, s1-1, s0-2, ...), and a style for each fount of
    capitals its headings are printed in (c0, c1, ...). Decided once, on the first pass, from the words' pixels; later
    passes keep it."""

    def __init__(self, workers: int = 1) -> None:
        self.styles: list[TextStyle] | None = None
        self.workers = workers  # pages measured at once

    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> LabelChanges:
        if self.styles is not None:
            return LabelChanges(self.styles, 0, [])
        sizes, size_by_line = set_sizes(book)
        fount_by_line = set_capitals(book, sizes, size_by_line)
        log.info("font loop: type of %s pixels, %d founts of capitals for headings",
                 ", ".join(f"{s.height:.1f}" for s in sizes) or "unknown", len(set(fount_by_line.values())))
        slants, weights = _measure_words(book, workspace, self.workers)
        words = _collect_text_words(book)
        xheights = _measure_line_xheights(book)

        def find_nearest_size(line: Line) -> int:
            """The size whose font a line is set in: its own, or that of the type nearest in height."""
            xheight = xheights.get(id(line), 0.0)
            return size_by_line[id(line)] if id(line) in size_by_line else min(
                range(len(sizes)), key=lambda i: abs(np.log(xheight / sizes[i].height))) if xheight > 0 and sizes else 0

        size_by_word = {id(word): find_nearest_size(line) for line, word in words}
        fount_by_word = {id(word): fount_by_line[id(line)] for line, word in words if id(line) in fount_by_line}
        slanting = {wid for wid, slant in slants.items() if slant >= MIN_ITALIC_SLANT_DEG}
        italic = _add_words_between(book, slanting, slants) - set(fount_by_word)
        words_by_page = [[id(word) for region in page.regions for line in region.lines for word in line.words]
                         for page in book.pages]
        bold = _add_words_between(book, _find_bold_words(weights, size_by_word, words_by_page) - set(fount_by_word),
                                  weights) - italic
        min_words = {"s1": policy.min_support, "s2": max(policy.min_support, MIN_BOLD_WORDS_SHARE * len(weights))}
        styles = [TextStyle("s0")]
        style_by_word: dict[int, str] = {}  # word -> its style
        for style, word_ids in ((TextStyle("s1", italic=True), italic), (TextStyle("s2", bold=True), bold)):
            if len(word_ids) >= min_words[style.id]:
                styles.append(style)
                style_by_word.update(dict.fromkeys(word_ids, style.id))
            log.info("font loop: %d %s words%s", len(word_ids), "italic" if style.italic else "bold",
                     "" if len(word_ids) >= min_words[style.id] else f", under {min_words[style.id]:.0f}: no style")
        base_styles = list(styles)
        for size_number in range(1, len(sizes)):
            for base_style in base_styles:
                word_ids = [wid for wid, s in size_by_word.items() if s == size_number and wid not in fount_by_word
                            and style_by_word.get(wid, "s0") == base_style.id]
                if len(word_ids) >= MIN_WORDS_FOR_SIZED_STYLE:
                    styles.append(replace(base_style, id=f"{base_style.id}-{size_number}"))
                    style_by_word.update(dict.fromkeys(word_ids, styles[-1].id))
        for style in styles:
            base, size_number = _split_style_id(style.id)
            same_kind = [other for other in styles if other is not style and _split_style_id(other.id)[0] == base]
            style.kin = [other.id for other in sorted(same_kind, key=lambda other: abs(np.log(
                sizes[_split_style_id(other.id)[1]].height / sizes[size_number].height)))] if same_kind else []
        for fount_number in sorted(set(fount_by_word.values())):
            styles.append(TextStyle(f"c{fount_number}", kin=["s0"]))
        style_by_word.update({wid: f"c{number}" for wid, number in fount_by_word.items()})
        if len(styles) > 1:
            for _, word in words:
                word.style_id = style_by_word.get(id(word), "s0")
        self.styles = styles
        return LabelChanges(self.styles, 0, [])  # the starting labels: nothing changed between passes


def measure_word_stroke(ink: np.ndarray) -> float:
    """Stroke width in pixels of a binary image of a word (1 for ink): twice its ink over the length of its outline. 0
    for a box without ink, or solid with it (a smudge): it has no strokes."""
    if ink.size == 0 or not ink.any() or ink.all():
        return 0.0
    framed = np.pad(ink > 0, 1)
    edge_count = np.count_nonzero(framed[1:] != framed[:-1]) + np.count_nonzero(framed[:, 1:] != framed[:, :-1])
    return 2.0 * np.count_nonzero(framed) / (OUTLINE_LENGTH_PER_EDGE_PX * edge_count)


def measure_word_slant(ink: np.ndarray) -> float:
    """The shear, in degrees, that makes the word's ink columns sharpest (strokes upright): of a binary
    image of the word, 1 for ink. Each ink pixel is moved along its row by the shear (about the bottom
    row) and counted into its column."""
    h, w = ink.shape
    if h == 0 or w == 0:
        return 0.0
    if h > MAX_SLANT_HEIGHT_PX:  # slant does not change with scale; a large word has many pixels to move
        w = max(int(round(w * MAX_SLANT_HEIGHT_PX / h)), 1)
        ink = cv2.resize(ink.astype(np.float32), (w, MAX_SLANT_HEIGHT_PX), interpolation=cv2.INTER_AREA) >= 0.5
        h = MAX_SLANT_HEIGHT_PX
    ys, xs = np.nonzero(ink)
    if xs.size == 0:
        return 0.0
    rise = (h - 1 - ys).astype(np.float64)
    columns = np.rint(xs[None, :] - SLANT_TANGENTS[:, None] * rise[None, :]).astype(np.int64)  # one row per shear
    columns -= columns.min()
    column_count = int(columns.max()) + 1
    counts = np.bincount((columns + np.arange(len(TRIED_SLANTS_DEG))[:, None] * column_count).ravel(),
                         minlength=len(TRIED_SLANTS_DEG) * column_count)
    sharpness = np.square(counts.reshape(len(TRIED_SLANTS_DEG), column_count).astype(np.float64)).sum(axis=1)
    return float(TRIED_SLANTS_DEG[int(np.argmax(sharpness))])


def _measure_words(book: Book, workspace: Workspace, workers: int = 1) -> tuple[dict[int, float], dict[int, float]]:
    """Slant, and stroke width over x-height, of every text word with enough letters, by id(). A large book's
    pages are shared among processes: the work is many small steps that hold Python's lock."""
    xheights = _measure_line_xheights(book)
    pages = [(page, [(word, xheights.get(id(line), 0.0)) for region in page.regions
                     if region.type in TEXT_REGIONS and region.fallback_image is None
                     for line in region.lines for word in line.words
                     if sum(ch.isalpha() for ch in word.text) >= MIN_MEASURED_LETTERS])
             for page in book.pages if page.images.bilevel]
    jobs = ((str(workspace.to_absolute(page.images.bilevel)), [word.box for word, _ in words]) for page, words in pages)
    slants: dict[int, float] = {}
    weights: dict[int, float] = {}

    def gather(results: Iterable[list[tuple[float, float]] | None]) -> None:
        for (_, words), measured in zip(pages, results):
            for (word, xheight), (slant, stroke) in zip(words, measured or ()):
                slants[id(word)] = slant
                if xheight > 0:
                    weights[id(word)] = stroke / xheight

    if workers > 1 and sum(len(words) for _, words in pages) >= MIN_WORDS_FOR_PROCESSES:
        with create_process_pool(workers, _share_nothing) as pool:
            gather(run_in_order(pool, _measure_page, jobs, 2 * workers))
    else:
        gather(map(_measure_page, jobs))
    return slants, weights


def _measure_page(job: tuple[str, list[Box]]) -> list[tuple[float, float]] | None:
    """Slant and stroke width of the words in these boxes of a black-and-white page. None without the image."""
    path, boxes = job
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    ink = (image < 128).view(np.uint8)
    crops = (ink[max(b.y, 0):b.bottom, max(b.x, 0):b.right] for b in boxes)
    return [(measure_word_slant(crop), measure_word_stroke(crop)) for crop in crops]


def _add_words_between(book: Book, found: set[int], measured: dict[int, float]) -> set[int]:
    """The words found, and those too short to be measured that stand between two of them (the "de" of an italic
    phrase)."""
    extended = set(found)
    for page in book.pages:
        for region in page.regions:
            for line in region.lines:
                words = line.words
                for word_idx, word in enumerate(words):
                    if id(word) in measured or not 0 < word_idx < len(words) - 1:
                        continue
                    if id(words[word_idx - 1]) in extended and id(words[word_idx + 1]) in extended:
                        extended.add(id(word))
    return extended


def _find_bold_words(weights: dict[int, float], size_by_word: dict[int, int],
                     words_by_page: list[list[int]]) -> set[int]:
    """Words whose strokes are heavier than usual for their size of type and their page, by id(): size has each word's,
    pages the words of each page."""
    weights_by_size: dict[int, list[float]] = {}
    for word_id, weight in weights.items():
        weights_by_size.setdefault(size_by_word.get(word_id, 0), []).append(weight)
    usual_weights = {k: float(np.median(v)) for k, v in weights_by_size.items()}
    bold_words = set()
    for words in words_by_page:
        relative_weights = {wid: weights[wid] / max(usual_weights[size_by_word.get(wid, 0)], 1e-6)
                            for wid in words if wid in weights}
        page_weight = (float(np.median(list(relative_weights.values())))
                       if len(relative_weights) >= MIN_WORDS_FOR_PAGE_WEIGHT else 1.0)
        page_weight = min(max(page_weight, MIN_MAX_PAGE_WEIGHT_RATIO[0]), MIN_MAX_PAGE_WEIGHT_RATIO[1])
        bold_words |= {wid for wid, h in relative_weights.items() if h >= MIN_BOLD_STROKE_RATIO * page_weight}
    return bold_words


def _share_nothing() -> None:
    pass


def _collect_text_words(book: Book) -> list[tuple[Line, Word]]:
    return [(line, word) for page in book.pages for region in page.regions if region.type in TEXT_REGIONS
            for line in region.lines for word in line.words]


def _split_style_id(style_id: str) -> tuple[str, int]:
    """The kind of a style (s0, s1, s2) and the number of its size: "s1-2" is italic in the third commonest size."""
    base, _, size = style_id.partition("-")
    return base, int(size or 0)
