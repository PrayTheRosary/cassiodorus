"""The dagger, which the recognizers read as a plus sign or as nothing they know.

Liturgical books print † where the priest makes the sign of the cross and before the words of Christ in the Passions.
Of the 224 crosses of the 1852 Missale 187 were read as "+", and more as "«", "**" or "¶". The two signs differ in
shape: the bar of a plus stands in its middle, that of a dagger above it. The book's crosses that stand free decide
together what they are, as many are cut in half or touch a letter. When they are daggers, every "+" is one, unless it
stands free and is not, and so is every sign read with little confidence that looks like their mean."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Line, Page, Word, find_enclosing_box
from cassiodorus.shared.model.line_measures import measure_book_line_height

log = logging.getLogger(__name__)
DAGGER, PLUS = "†", "+"
PUNCTUATION_SIGNS = ".,:;'’-—"  # signs that are read as they are, however unsure
MIN_FOOT_TO_HEAD_RATIO = 1.25  # times as far that a dagger's foot reaches below its bar as its head above it, at least
MIN_HEIGHT_TO_WIDTH_RATIO = 1.2  # times as tall as wide that it is, at least
# crosses measured, and the share of them that are daggers, for the book's to be daggers
MIN_DAGGERS_IN_BOOK, MIN_DAGGER_SHARE = 3, 2 / 3
MAX_UNSURE_CONFIDENCE = 0.6  # confidence below which a sign may be a dagger that was not known
MIN_DAGGER_CORRELATION = 0.76  # correlation with the book's daggers from which such a sign is one (a rule reaches 0.71)
MAX_SIZE_DIFFERENCE_SHARE = 0.1  # share by which daggers differ in height and width at most to be averaged...
MAX_AVERAGED_DAGGERS = 100  # ...and how many are
PICTURE_MARGIN_LINE_HEIGHTS = 0.5  # line heights around a sign that belong to its picture
MAX_PIECE_GAP_LINE_HEIGHTS = 0.075  # line heights between the pieces of one cross
MIN_CROSS_SIZE_LINE_HEIGHTS = 0.4, 0.25  # line heights that a cross is tall and wide
MIN_CONTRAST_GRAY_LEVELS = 40  # gray levels between paper and ink


def read_daggers(book: Book, workspace: Workspace, workers: int = 1) -> Book:
    """The book with its daggers read as such, if that is what its crosses are."""
    line_height = measure_book_line_height(book)
    if (line_height <= 0 or not any(c in w.text for page in book.pages for _, w in _list_words(page)
                                    for c in (PLUS, DAGGER))):
        return book
    crosses = [c for found in map_pages(workers, "crosses", book.pages,
                                        lambda p: _find_crosses(p, workspace, line_height))
               for c in found]
    daggers = [c for c in crosses if c.is_dagger()]
    if len(daggers) < max(MIN_DAGGERS_IN_BOOK, MIN_DAGGER_SHARE * len(crosses)):
        return book
    dagger = _average_daggers(daggers)
    page_results = map_pages(workers, "daggers", book.pages,
                             lambda p: _read_page_daggers(p, dagger, workspace, line_height))
    log.info("first read: %d of %d crosses that stand free are daggers; %d signs read as one", len(daggers),
             len(crosses), sum(n for _, n in page_results))
    return replace(book, pages=[page for page, _ in page_results])


@dataclass(frozen=True)
class _Cross:
    """A cross as it is printed: its picture (1 where it is as dark as ink), cut close, and the row of its bar."""

    picture: np.ndarray
    bar: float

    def is_dagger(self) -> bool:
        height, width = self.picture.shape
        return (height - 1 - self.bar >= MIN_FOOT_TO_HEAD_RATIO * max(self.bar, 1)
                and height >= MIN_HEIGHT_TO_WIDTH_RATIO * width)


def _find_crosses(page: Page, workspace: Workspace, line_height: float) -> list[_Cross]:
    """The page's crosses that were read as such and stand free."""
    places = [_extend_to_line_height(line, g.box) for line, w in _list_words(page)
              for g in w.glyphs if g.text in (PLUS, DAGGER)]
    pictures = _crop_pictures(page, places, workspace, line_height)
    return [cross for p in pictures if p is not None and (cross := _find_cross(p, line_height)) is not None]


def _average_daggers(daggers: list[_Cross]) -> np.ndarray:
    """The book's dagger: the mean of those of the usual size."""
    sizes = np.array([d.picture.shape for d in daggers])
    usual_size = np.median(sizes, axis=0)
    same_size = np.flatnonzero((np.abs(sizes - usual_size) <= MAX_SIZE_DIFFERENCE_SHARE
                                * usual_size).all(axis=1))[:MAX_AVERAGED_DAGGERS]
    size = round(usual_size[1]), round(usual_size[0])
    return np.mean([cv2.resize(daggers[i].picture, size) for i in same_size] or [cv2.resize(daggers[0].picture, size)],
                   axis=0, dtype=np.float32)


def _read_page_daggers(page: Page, dagger: np.ndarray, workspace: Workspace, line_height: float) -> tuple[Page, int]:
    """The page with its daggers read as such, and how many they are."""
    words = _list_words(page)
    signs = [(i, None, _extend_to_line_height(line, w.box)) for i, (line, w) in enumerate(words) if _is_unsure(w)]
    signs += [(i, k, _extend_to_line_height(line, g.box)) for i, (line, w) in enumerate(words)
              if w.text == "".join(g.text for g in w.glyphs) for k, g in enumerate(w.glyphs) if g.text == PLUS]
    pictures = _crop_pictures(page, [place for *_, place in signs], workspace, line_height)
    changed_words = {id(w): w for _, w in words}
    found_signs = [(i, k) for (i, k, _), picture in zip(signs, pictures)
                   if (_has_dagger(picture, dagger) if k is None else not _is_plus(picture, line_height))]
    for word_idx, glyph_idx in found_signs:
        word_id = id(words[word_idx][1])
        word = changed_words[word_id]
        if glyph_idx is None:
            changed_words[word_id] = _to_dagger(word)
        else:
            glyphs = [replace(g, text=DAGGER) if n == glyph_idx else g for n, g in enumerate(word.glyphs)]
            changed_words[word_id] = replace(word, text="".join(g.text for g in glyphs), glyphs=glyphs, first=None)
    if not found_signs:
        return page, 0
    return replace(page, regions=[replace(r, lines=[replace(ln, words=[changed_words.get(id(w), w) for w in ln.words])
                                                    for ln in r.lines]) for r in page.regions]), len(found_signs)


def _crop_pictures(page: Page, places: list[Box], workspace: Workspace, line_height: float) -> list[np.ndarray | None]:
    """What is printed at these places of the page."""
    path = str(workspace.to_absolute(page.images.gray)) if places and page.images.gray else None
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
    return [None if gray is None else _crop_picture(gray, box, line_height) for box in places]


def _crop_picture(gray: np.ndarray, box: Box, line_height: float) -> np.ndarray | None:
    """What is printed at this place of the page and a little around it, from paper (0) to ink (1)."""
    margin, sign_gray = round(PICTURE_MARGIN_LINE_HEIGHTS * line_height), gray[max(box.y,
                                                                                   0):box.bottom, max(box.x,
                                                                                                      0):box.right]
    if not sign_gray.size:
        return None
    picture = gray[max(box.y - margin, 0):box.bottom + margin, max(box.x - margin, 0):box.right + margin]
    # the sign's own ink: a red one is lighter than the letters beside it
    ink_tone, paper_tone = float(np.percentile(sign_gray, 2)), float(np.percentile(picture, 90))
    if paper_tone - ink_tone < MIN_CONTRAST_GRAY_LEVELS:
        return None
    return np.clip((paper_tone - picture.astype(np.float32)) / (paper_tone - ink_tone), 0, 1)


def _is_plus(picture: np.ndarray | None, line_height: float) -> bool:
    """Whether a cross that is no dagger stands free in the picture."""
    cross = None if picture is None else _find_cross(picture, line_height)
    return cross is not None and not cross.is_dagger()


def _find_cross(picture: np.ndarray, line_height: float) -> _Cross | None:
    """The cross in the middle of the picture; None when no print of its size stands free there."""
    ink = (picture > 0.5).astype(np.uint8)
    kernel_size = max(round(MAX_PIECE_GAP_LINE_HEIGHTS * line_height), 1) | 1
    closed = cv2.morphologyEx(np.pad(ink, kernel_size), cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8))
    _, pieces, boxes, centers = cv2.connectedComponentsWithStats(closed[kernel_size:-kernel_size,
                                                                        kernel_size:-kernel_size], connectivity=8)
    x, y, w, h = boxes[:, :4].T
    free = (x > 0) & (y > 0) & (x + w < ink.shape[1]) & (y + h < ink.shape[0])  # what runs off is a letter beside it
    free &= (h >= MIN_CROSS_SIZE_LINE_HEIGHTS[0] * line_height) & (w >= MIN_CROSS_SIZE_LINE_HEIGHTS[1] * line_height)
    free[0] = False  # the paper
    if not free.any():
        return None
    center_distances = np.abs(centers - np.array(ink.shape[::-1]) / 2).sum(axis=1)
    cross_piece = int(np.argmin(np.where(free, center_distances, np.inf)))
    x, y, w, h = boxes[cross_piece, :4].tolist()
    cross_print = np.where(pieces[y:y + h, x:x + w] == cross_piece, picture[y:y + h, x:x + w], 0)
    widths = np.array([np.ptp(np.flatnonzero(row)) + 1 if row.any() else 0 for row in cross_print > 0.5])
    return _Cross(cross_print, float(np.median(np.flatnonzero(widths >= 0.9 * widths.max()))))


def _list_words(page: Page) -> list[tuple[Line, Word]]:
    return [(line, word) for region in page.regions if region.type in TEXT_REGIONS and region.fallback_image is None
            for line in region.lines for word in line.words]


def _extend_to_line_height(line: Line, box: Box) -> Box:
    """Where a sign of the line may stand: over the line's whole height, as the reader's box may hold a piece of it."""
    top, bottom = min(box.y, line.box.y), max(box.bottom, line.box.bottom)
    return Box(box.x, top, box.w, bottom - top)


def _is_unsure(word: Word) -> bool:
    """Whether the word is a sign that its reader did not know."""
    return (word.confidence < MAX_UNSURE_CONFIDENCE and not any(c.isalnum() or c in (PLUS, DAGGER) for c in word.text)
            and not all(c in PUNCTUATION_SIGNS for c in word.text))


def _has_dagger(picture: np.ndarray | None, dagger: np.ndarray) -> bool:
    """Whether a dagger like the book's stands anywhere in the picture."""
    if picture is None or (np.array(picture.shape) < dagger.shape).any():
        return False
    return float(cv2.matchTemplate(picture, dagger, cv2.TM_CCOEFF_NORMED).max()) >= MIN_DAGGER_CORRELATION


def _to_dagger(word: Word) -> Word:
    """The sign as one dagger."""
    glyphs = (word.glyphs and [replace(word.glyphs[0], text=DAGGER,
                                       box=find_enclosing_box([g.box for g in word.glyphs]))])
    return replace(word, text=DAGGER, first=None, glyphs=glyphs)
