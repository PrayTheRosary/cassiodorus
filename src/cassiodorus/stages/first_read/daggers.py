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
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Line, Page, Word, enclosing
from cassiodorus.shared.model.line_measures import book_line_height

log = logging.getLogger(__name__)
DAGGER, PLUS = "†", "+"
POINTS = ".,:;'’-—"  # signs that are read as they are, however unsure
FOOT = 1.25  # times as far that a dagger's foot reaches below its bar as its head above it, at least
TALL = 1.2  # times as tall as wide that it is, at least
FEWEST, MOST = 3, 2 / 3  # crosses measured, and the share of them that are daggers, for the book's to be daggers
UNSURE = 0.6  # confidence below which a sign may be a dagger that was not known
ALIKE = 0.76  # correlation with the book's daggers from which such a sign is one (a rule reaches 0.71)
SAME_SIZE = 0.1  # share by which daggers differ in height and width at most to be averaged...
AVERAGED = 100  # ...and how many are
AROUND = 0.5  # line heights around a sign that belong to its picture
GAP = 0.075  # line heights between the pieces of one cross
LEAST = 0.4, 0.25  # line heights that a cross is tall and wide
MIN_CONTRAST = 40  # gray levels between paper and ink


@dataclass(frozen=True)
class _Cross:
    """A cross as it is printed: its picture (1 where it is as dark as ink), cut close, and the row of its bar."""

    picture: np.ndarray
    bar: float

    def is_dagger(self) -> bool:
        height, width = self.picture.shape
        return height - 1 - self.bar >= FOOT * max(self.bar, 1) and height >= TALL * width


def _picture(gray: np.ndarray, box: Box, line_height: float) -> np.ndarray | None:
    """What is printed at this place of the page and a little around it, from paper (0) to ink (1)."""
    around, own = round(AROUND * line_height), gray[max(box.y, 0):box.bottom, max(box.x, 0):box.right]
    if not own.size:
        return None
    picture = gray[max(box.y - around, 0):box.bottom + around, max(box.x - around, 0):box.right + around]
    # the sign's own ink: a red one is lighter than the letters beside it
    dark, paper = float(np.percentile(own, 2)), float(np.percentile(picture, 90))
    if paper - dark < MIN_CONTRAST:
        return None
    return np.clip((paper - picture.astype(np.float32)) / (paper - dark), 0, 1)


def _cross(picture: np.ndarray, line_height: float) -> _Cross | None:
    """The cross in the middle of the picture; None when no print of its size stands free there."""
    ink = (picture > 0.5).astype(np.uint8)
    size = max(round(GAP * line_height), 1) | 1
    closed = cv2.morphologyEx(np.pad(ink, size), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    _, pieces, boxes, centres = cv2.connectedComponentsWithStats(closed[size:-size, size:-size], connectivity=8)
    x, y, w, h = boxes[:, :4].T
    free = (x > 0) & (y > 0) & (x + w < ink.shape[1]) & (y + h < ink.shape[0])  # what runs off is a letter beside it
    free &= (h >= LEAST[0] * line_height) & (w >= LEAST[1] * line_height)
    free[0] = False  # the paper
    if not free.any():
        return None
    off = np.abs(centres - np.array(ink.shape[::-1]) / 2).sum(axis=1)
    own = int(np.argmin(np.where(free, off, np.inf)))
    x, y, w, h = boxes[own, :4].tolist()
    print_ = np.where(pieces[y:y + h, x:x + w] == own, picture[y:y + h, x:x + w], 0)
    widths = np.array([np.ptp(np.flatnonzero(row)) + 1 if row.any() else 0 for row in print_ > 0.5])
    return _Cross(print_, float(np.median(np.flatnonzero(widths >= 0.9 * widths.max()))))


def _words(page: Page) -> list[tuple[Line, Word]]:
    return [(line, word) for region in page.regions if region.type in TEXT_REGIONS and region.fallback_image is None
            for line in region.lines for word in line.words]


def _place(line: Line, box: Box) -> Box:
    """Where a sign of the line may stand: over the line's whole height, as the reader's box may hold a piece of it."""
    top, bottom = min(box.y, line.box.y), max(box.bottom, line.box.bottom)
    return Box(box.x, top, box.w, bottom - top)


def _is_unsure(word: Word) -> bool:
    """Whether the word is a sign that its reader did not know."""
    return (word.confidence < UNSURE and not any(c.isalnum() or c in (PLUS, DAGGER) for c in word.text)
            and not all(c in POINTS for c in word.text))


def _pictures(page: Page, places: list[Box], workspace: Workspace, line_height: float) -> list[np.ndarray | None]:
    """What is printed at these places of the page."""
    path = str(workspace.to_absolute(page.images.gray)) if places and page.images.gray else None
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
    return [None if gray is None else _picture(gray, box, line_height) for box in places]


def _crosses(page: Page, workspace: Workspace, line_height: float) -> list[_Cross]:
    """The page's crosses that were read as such and stand free."""
    places = [_place(line, g.box) for line, w in _words(page) for g in w.glyphs if g.text in (PLUS, DAGGER)]
    pictures = _pictures(page, places, workspace, line_height)
    return [c for p in pictures if p is not None and (c := _cross(p, line_height)) is not None]


def _mean(daggers: list[_Cross]) -> np.ndarray:
    """The book's dagger: the mean of those of the usual size."""
    sizes = np.array([d.picture.shape for d in daggers])
    usual = np.median(sizes, axis=0)
    alike = np.flatnonzero((np.abs(sizes - usual) <= SAME_SIZE * usual).all(axis=1))[:AVERAGED]
    size = round(usual[1]), round(usual[0])
    return np.mean([cv2.resize(daggers[i].picture, size) for i in alike] or [cv2.resize(daggers[0].picture, size)],
                   axis=0, dtype=np.float32)


def _shows(picture: np.ndarray | None, dagger: np.ndarray) -> bool:
    """Whether a dagger like the book's stands anywhere in the picture."""
    if picture is None or (np.array(picture.shape) < dagger.shape).any():
        return False
    return float(cv2.matchTemplate(picture, dagger, cv2.TM_CCOEFF_NORMED).max()) >= ALIKE


def _is_plus(picture: np.ndarray | None, line_height: float) -> bool:
    """Whether a cross that is no dagger stands free in the picture."""
    cross = None if picture is None else _cross(picture, line_height)
    return cross is not None and not cross.is_dagger()


def _as_dagger(word: Word) -> Word:
    """The sign as one dagger."""
    glyphs = word.glyphs and [replace(word.glyphs[0], text=DAGGER, box=enclosing([g.box for g in word.glyphs]))]
    return replace(word, text=DAGGER, first=None, glyphs=glyphs)


def _with_daggers(page: Page, dagger: np.ndarray, workspace: Workspace, line_height: float) -> tuple[Page, int]:
    """The page with its daggers read as such, and how many they are."""
    words = _words(page)
    signs = [(i, None, _place(line, w.box)) for i, (line, w) in enumerate(words) if _is_unsure(w)]
    signs += [(i, k, _place(line, g.box)) for i, (line, w) in enumerate(words)
              if w.text == "".join(g.text for g in w.glyphs) for k, g in enumerate(w.glyphs) if g.text == PLUS]
    pictures = _pictures(page, [place for *_, place in signs], workspace, line_height)
    changed = {id(w): w for _, w in words}
    found = [(i, k) for (i, k, _), picture in zip(signs, pictures)
             if (_shows(picture, dagger) if k is None else not _is_plus(picture, line_height))]
    for i, k in found:
        key = id(words[i][1])
        word = changed[key]
        if k is None:
            changed[key] = _as_dagger(word)
        else:
            glyphs = [replace(g, text=DAGGER) if n == k else g for n, g in enumerate(word.glyphs)]
            changed[key] = replace(word, text="".join(g.text for g in glyphs), glyphs=glyphs, first=None)
    if not found:
        return page, 0
    return replace(page, regions=[replace(r, lines=[replace(ln, words=[changed.get(id(w), w) for w in ln.words])
                                                    for ln in r.lines]) for r in page.regions]), len(found)


def read_daggers(book: Book, workspace: Workspace, workers: int = 1) -> Book:
    """The book with its daggers read as such, if that is what its crosses are."""
    height = book_line_height(book)
    if height <= 0 or not any(c in w.text for page in book.pages for _, w in _words(page) for c in (PLUS, DAGGER)):
        return book
    crosses = [c for found in map_pages(workers, "crosses", book.pages, lambda p: _crosses(p, workspace, height))
               for c in found]
    daggers = [c for c in crosses if c.is_dagger()]
    if len(daggers) < max(FEWEST, MOST * len(crosses)):
        return book
    dagger = _mean(daggers)
    done = map_pages(workers, "daggers", book.pages, lambda p: _with_daggers(p, dagger, workspace, height))
    log.info("first read: %d of %d crosses that stand free are daggers; %d signs read as one", len(daggers),
             len(crosses), sum(n for _, n in done))
    return replace(book, pages=[page for page, _ in done])
