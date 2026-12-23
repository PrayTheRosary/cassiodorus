"""Who holds the ink of a page: its words, its images, the lines drawn for its rules, or nobody.

A finished page shows what its words say, what its images show and its drawn rules. Print that is in none of them is
lost without a trace, so stage 3 looks for ink that nothing holds (first_read/unclaimed_print.py) and stage 7 counts it once
more on the finished book (emit/ink_check.py). Both ask here. Ink is taken in connected pieces: a letter, a rule, an
ornament's part.
Where an image shows only part of a piece, the rest is one of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .document import TEXT_REGIONS, Page, RegionType, Rule, Word

HELD = 0.5  # a word or an image holds a piece of ink when it covers this share of it...
RULE_EDGE = 0.08, 2.0  # a drawn rule holds the ink this many line heights, or pixels, around it: its ragged edges
LOST = 0.4  # square line heights of a piece's ink outside the image that holds it: they are a piece of their own
JOINED = 0.15  # ...and words this share of one too tall for a letter: letters of two rows that touch, if...
BARE = 0.7  # ...no more square line heights of its ink than this lie outside the words (letters: 0.5; initials: from 1)
SPECK_INK, SPECK_SIZE = 0.03, 1.0  # a speck has less ink than this, in square line heights, and is shorter than this
LETTER_HEIGHT = 0.25, 1.3  # a piece of these heights, in line heights...
LETTER_WIDTH = 3.0  # ...and at most this wide may be a letter
CROWDED = 2, 3  # a word has swallowed others when its box holds this many times its letters and this many pieces more


@dataclass
class Pieces:
    """The pieces of a page's ink, by number (0 is the paper)."""

    labels: np.ndarray  # the piece each pixel belongs to
    stats: np.ndarray  # x, y, width, height and ink of each
    centres: np.ndarray
    text: np.ndarray  # which ones a word holds...
    image: np.ndarray  # ...or an image or a drawn rule shows...
    rule: np.ndarray  # ...(those of the rules)...
    dirt: np.ndarray  # ...or stage 3 found to be no print
    partly: np.ndarray  # those of which words cover a share...
    bare: np.ndarray  # ...and the ink of each that they do not

    def specks(self, line_height: float) -> np.ndarray:
        """Pieces too small to say what they are: dust, and also a full stop."""
        return ((self.stats[:, 4] < SPECK_INK * line_height ** 2)
                & (self.stats[:, 2:4].max(axis=1) < SPECK_SIZE * line_height))

    def letters(self, line_height: float) -> np.ndarray:
        """Pieces of the size of a letter."""
        low, high = LETTER_HEIGHT
        w, h, ink = self.stats[:, 2], self.stats[:, 3], self.stats[:, 4]
        out = ((h >= low * line_height) & (h <= high * line_height) & (w <= LETTER_WIDTH * line_height)
               & (ink >= SPECK_INK * line_height ** 2))
        out[0] = False
        return out

    def free(self, line_height: float) -> np.ndarray:
        """Pieces larger than a speck that nobody holds."""
        joined = (self.partly & (self.stats[:, 3] > LETTER_HEIGHT[1] * line_height)
                  & (self.bare <= BARE * line_height ** 2))
        out = ~(self.text | self.image | self.dirt | joined | self.specks(line_height))
        out[0] = False
        return out


def draw_rules(mask: np.ndarray, rules: list[Rule], margin: float = 0.0) -> None:
    """Paint rules into a page-sized mask (uint8, 255), each wider and longer by a margin on every side."""
    for r in rules:
        ux, uy = ((r.x1 - r.x0) / max(r.length, 1e-6), (r.y1 - r.y0) / max(r.length, 1e-6))
        half = r.thickness / 2 + margin
        a = np.array([r.x0 - ux * margin, r.y0 - uy * margin])
        b = np.array([r.x1 + ux * margin, r.y1 + uy * margin])
        side = np.array([-uy, ux]) * half
        corners = np.rint((np.stack([a + side, b + side, b - side, a - side]) - 0.5) * 16).astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 255, cv2.LINE_8, 4)


def rule_edge(line_height: float) -> float:
    """How far around a drawn rule its own ragged edges reach, in pixels."""
    return max(RULE_EDGE[0] * line_height, RULE_EDGE[1])


def text_words(page: Page) -> list[Word]:
    """The words that are set as text."""
    return [w for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None
            for line in r.lines for w in line.words if w.text.strip()]


def shown_by_images(page: Page, root: Path, shape: tuple[int, int], finished: bool) -> np.ndarray:
    """What of the page its images show. While it is not finished, an image that is still to be cut counts."""
    out = np.zeros(shape, bool)
    for region in page.regions:
        if region.fallback_image is None and (finished or region.type != RegionType.FIGURE):
            continue
        b = region.box
        area = out[max(b.y, 0):b.bottom, max(b.x, 0):b.right]
        if not region.fallback_image:
            area[:] = area | (not finished)
            continue
        image = cv2.imread(str(root / region.fallback_image), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        seen = image[..., 3] > 0 if image.ndim == 3 and image.shape[2] == 4 else np.ones(image.shape[:2], bool)
        if seen.shape != (b.h, b.w):
            seen = cv2.resize(seen.astype(np.uint8), (b.w, b.h), interpolation=cv2.INTER_NEAREST) > 0
        area |= seen[max(-b.y, 0):, max(-b.x, 0):][:area.shape[0], :area.shape[1]]
    return out


def _parted(labels: np.ndarray, stats: np.ndarray, centres: np.ndarray, said: np.ndarray, shown: np.ndarray,
            line_height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pieces, with ink cut off from those that images and drawn rules hold where they show it only in part: a rule
    that joins the page's frame is a piece with it, and would be lost unseen."""
    least = max(LOST * line_height ** 2, 1)
    seen = np.bincount(labels[shown], minlength=len(stats))
    part = (seen >= HELD * stats[:, 4]) & (stats[:, 4] - seen >= least)
    part[0] = False
    if not part.any():
        return labels, stats, centres
    k = 2 * round(rule_edge(line_height)) + 1
    around = cv2.dilate((shown | said).view(np.uint8), np.ones((k, k), np.uint8)) > 0
    rest = part[labels] & ~around
    count, own, more, middles = cv2.connectedComponentsWithStats(rest.view(np.uint8), connectivity=8)
    large = np.flatnonzero(more[:, 4] >= least)
    large = large[large > 0]
    if not len(large):
        return labels, stats, centres
    number = np.zeros(count, labels.dtype)
    number[large] = len(stats) + np.arange(len(large))
    new = number[own]
    old = np.bincount(labels[new > 0], minlength=len(stats))
    stats = np.vstack([stats, more[large]])
    stats[:len(old), 4] -= old.astype(stats.dtype)
    return np.where(new > 0, new, labels), stats, np.vstack([centres, middles[large]])


def page_pieces(page: Page, root: Path, line_height: float, finished: bool = False) -> Pieces | None:
    """The page's ink and who holds it; None when it has no black-and-white image. finished: after the last stage, when
    only images that exist count, and only the drop caps that have a font are text."""
    bilevel = cv2.imread(str(root / page.images.bilevel), cv2.IMREAD_GRAYSCALE) if page.images.bilevel else None
    if bilevel is None:
        return None
    ink = bilevel < 128
    count, labels, stats, centres = cv2.connectedComponentsWithStats(ink.view(np.uint8), connectivity=8)
    said = np.zeros(ink.shape, bool)
    boxes = [w.box for w in text_words(page)] + [i.letter.box for i in page.initials if i.letter.style_id is not None]
    for b in boxes:
        said[max(b.y, 0):b.bottom, max(b.x, 0):b.right] = True
    drawn = np.zeros(ink.shape, np.uint8)
    draw_rules(drawn, page.rules, rule_edge(line_height))
    shown = shown_by_images(page, root, ink.shape, finished) | (drawn > 0)

    labels, stats, centres = _parted(labels, stats, centres, said, shown, line_height)
    count = len(stats)

    def held(mask: np.ndarray, share: float = HELD) -> np.ndarray:
        return np.bincount(labels[mask], minlength=count) >= share * stats[:, 4]

    dirt = cv2.imread(str(root / page.images.dirt), cv2.IMREAD_GRAYSCALE) if page.images.dirt else None
    text, image = held(said), held(shown)
    both = held(said | shown) & ~text & ~image  # a piece half in a word and half in an image
    return Pieces(labels, stats, centres, text | both, image, held(drawn > 0) if page.rules else np.zeros(count, bool),
                  held(dirt > 0) if dirt is not None and dirt.shape == ink.shape else np.zeros(count, bool),
                  held(said, JOINED), stats[:, 4] - np.bincount(labels[said], minlength=count))


def own_letters(pieces: Pieces, word: Word, words: list[Word], line_height: float) -> list[int]:
    """The letter-sized pieces in a word's box that stand in no other word's."""
    b = word.box
    x, y = pieces.centres.T
    inside = pieces.letters(line_height) & (x >= b.x) & (x < b.right) & (y >= b.y) & (y < b.bottom)
    for other in (w.box for w in words if w is not word and w.box.x < b.right and w.box.right > b.x
                  and w.box.y < b.bottom and w.box.bottom > b.y):
        inside &= ~((x >= other.x) & (x < other.right) & (y >= other.y) & (y < other.bottom))
    return [int(i) for i in np.flatnonzero(inside)]


def crowded(pieces: Pieces, words: list[Word], line_height: float) -> list[Word]:
    """Words over far more print than they say: their boxes took in others that were not read."""
    times, more = CROWDED
    x, y = pieces.centres[pieces.letters(line_height)].T
    order = np.argsort(y)
    x, y = x[order], y[order]
    out = []
    for w in words:
        enough = times * max(sum(c.isalnum() for c in w.text), 1) + more
        if w.box.w < enough * line_height * LETTER_HEIGHT[0]:
            continue
        near = slice(np.searchsorted(y, w.box.y), np.searchsorted(y, w.box.bottom))
        inside = np.count_nonzero((x[near] >= w.box.x) & (x[near] < w.box.right))
        if inside >= enough and len(own_letters(pieces, w, words, line_height)) >= enough:
            out.append(w)
    return out
