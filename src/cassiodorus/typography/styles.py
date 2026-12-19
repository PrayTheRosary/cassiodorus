"""Text styles of a book's words, for the font loop's labeler.

Italic is told by slant: the horizontal shear that makes a word's strokes most nearly vertical. Roman
and Fraktur words come out at 0° (within a few degrees either way), italic ones at 11° to 23°, whatever
the inking; a font's fit cannot tell italic from heavily inked roman, but slant can. On the English dev
pages every italic word measured 9° or more and 1,505 of 1,592 words 0°; on the French and Fraktur dev
pages, 2 of 4,173 words measured 8° or more.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from ..core.workspace import Workspace
from ..model import TEXT_REGIONS, Book, Font, TextStyle, Word
from .loop import LabelPolicy, Labels

log = logging.getLogger(__name__)

SLANTS = np.arange(-10.0, 31.0, 1.0)  # shears tried, in degrees (positive leans right, as italic does)
ITALIC_SLANT = 8.0  # degrees: a word slanting this much or more is italic
MIN_LETTERS = 3  # letters a word needs for its slant to be measured


def word_slant(ink: np.ndarray) -> float:
    """The shear, in degrees, that makes the word's ink columns sharpest (strokes upright): of a binary
    image of the word, 1 for ink."""
    h, w = ink.shape
    if h == 0 or w == 0:
        return 0.0
    best, angle = -1.0, 0.0
    for a in SLANTS:
        t = float(np.tan(np.radians(a)))
        m = np.float32([[1, t, -t * h], [0, 1, 0]])  # about the bottom row, so the shear stays in frame
        sheared = cv2.warpAffine(ink, m, (w + int(abs(t) * h) + 2, h))
        sharpness = float(np.square(sheared.sum(axis=0)).sum())
        if sharpness > best:
            best, angle = sharpness, float(a)
    return angle


def _slants(book: Book, workspace: Workspace) -> dict[int, float]:
    """Slant of every text word with enough letters, by id()."""
    out: dict[int, float] = {}
    for page in book.pages:
        if not page.images.bilevel:
            continue
        image = cv2.imread(str(workspace.abs(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        ink = (image < 128).astype(np.float32)
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                for word in line.words:
                    if sum(ch.isalpha() for ch in word.text) < MIN_LETTERS:
                        continue
                    b = word.box
                    out[id(word)] = word_slant(ink[max(b.y, 0):b.bottom, max(b.x, 0):b.right])
    return out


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
    """BoundaryLabeler: roman (s0) and, when enough words slant, italic (s1). Decided once, on the first
    pass, from the words' pixels; later passes keep it."""

    def __init__(self) -> None:
        self.styles: list[TextStyle] | None = None

    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> Labels:
        if self.styles is not None:
            return Labels(self.styles, 0, [])
        roman = TextStyle("s0")
        italic_ids = _italic_words(book, _slants(book, workspace))
        if len(italic_ids) < policy.min_support:
            log.info("typography: %d italic words, under %d: one style", len(italic_ids), policy.min_support)
            self.styles = [roman]
            return Labels(self.styles, 0, [])
        italic = TextStyle("s1", italic=True)
        for word in _text_words(book):
            word.style_id = italic.id if id(word) in italic_ids else roman.id
        log.info("typography: %d italic words", len(italic_ids))
        self.styles = [roman, italic]
        return Labels(self.styles, 0, [])  # the starting labels: nothing changed between passes
