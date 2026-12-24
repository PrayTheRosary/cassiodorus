"""Who holds the ink of a page: its words, its images, the lines drawn for its rules, or nobody.

A finished page shows what its words say, what its images show and its drawn rules. Print that is in none of them is
lost without a trace, so stage 5 looks for ink that nothing holds (complete_read/unclaimed_print.py) and stage 9
counts it once more on the finished book (emit/ink_check.py). Both ask here. Ink is taken in connected pieces: a
letter, a rule, an ornament's part. Where an image shows only part of a piece, the rest is one of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .document import TEXT_REGIONS, Page, RegionType, Rule, Word

MIN_HELD_SHARE = 0.5  # a word or an image holds a piece of ink when it covers this share of it...
# a drawn rule holds the ink this many line heights, or pixels, around it: its ragged edges
RULE_EDGE_LINE_HEIGHTS_AND_PX = 0.08, 2.0
# ...and where the page bends the printed rule, which is drawn straight, the strip of it that lies beside the drawn one:
# at least this long (line heights), as far from it as this many of its thicknesses at most...
MIN_RULE_STRIP_LENGTH_LINE_HEIGHTS, MAX_RULE_BEND_THICKNESSES = 1.0, 1.5
MIN_TOUCHING_LENGTH_SHARE = 0.5  # ...and touching it over this share of its length: a second rule stands apart
# square line heights of a piece's ink outside the image that holds it: they are a piece of their own
MIN_LOST_INK_SQUARE_LINE_HEIGHTS = 0.4
# ...and words this share of one too tall for a letter: letters of two rows that touch, if...
MIN_JOINED_LETTERS_SHARE = 0.15
# ...no more square line heights of its ink than this lie outside the words (letters: 0.5; initials: from 1)
MAX_BARE_INK_SQUARE_LINE_HEIGHTS = 0.7
# a speck has less ink than this, in square line heights, and is shorter than this
MAX_SPECK_INK_SQUARE_LINE_HEIGHTS, MAX_SPECK_SIZE_LINE_HEIGHTS = 0.03, 1.0
MIN_MAX_LETTER_HEIGHT_LINE_HEIGHTS = 0.25, 1.3  # a piece of these heights, in line heights...
MAX_LETTER_WIDTH_LINE_HEIGHTS = 3.0  # ...and at most this wide may be a letter
# a word has swallowed others when its box holds this many times its letters and this many pieces more
CROWDED_FACTOR_AND_EXTRA_PIECES = 2, 3


@dataclass
class InkPieces:
    """The pieces of a page's ink, by number (0 is the paper)."""

    labels: np.ndarray  # the piece each pixel belongs to
    stats: np.ndarray  # x, y, width, height and ink of each
    centers: np.ndarray
    text: np.ndarray  # which ones a word holds...
    image: np.ndarray  # ...or an image or a drawn rule shows...
    rule: np.ndarray  # ...(those of the rules)...
    dirt: np.ndarray  # ...or stage 5 found to be no print
    partly: np.ndarray  # those of which words cover a share...
    bare: np.ndarray  # ...and the ink of each that they do not

    def specks(self, line_height: float) -> np.ndarray:
        """Pieces too small to say what they are: dust, and also a full stop."""
        return ((self.stats[:, 4] < MAX_SPECK_INK_SQUARE_LINE_HEIGHTS * line_height ** 2)
                & (self.stats[:, 2:4].max(axis=1) < MAX_SPECK_SIZE_LINE_HEIGHTS * line_height))

    def letters(self, line_height: float) -> np.ndarray:
        """Pieces of the size of a letter."""
        low, high = MIN_MAX_LETTER_HEIGHT_LINE_HEIGHTS
        w, h, ink = self.stats[:, 2], self.stats[:, 3], self.stats[:, 4]
        is_letter = ((h >= low * line_height) & (h <= high * line_height) & (w <= MAX_LETTER_WIDTH_LINE_HEIGHTS
                                                                             * line_height)
                     & (ink >= MAX_SPECK_INK_SQUARE_LINE_HEIGHTS * line_height ** 2))
        is_letter[0] = False
        return is_letter

    def free(self, line_height: float) -> np.ndarray:
        """Pieces larger than a speck that nobody holds."""
        is_joined = (self.partly & (self.stats[:, 3] > MIN_MAX_LETTER_HEIGHT_LINE_HEIGHTS[1] * line_height)
                     & (self.bare <= MAX_BARE_INK_SQUARE_LINE_HEIGHTS * line_height ** 2))
        is_free = ~(self.text | self.image | self.dirt | is_joined | self.specks(line_height))
        is_free[0] = False
        return is_free


def find_crowded_words(pieces: InkPieces, words: list[Word], line_height: float) -> list[Word]:
    """Words over far more print than they say: their boxes took in others that were not read."""
    factor, extra_pieces = CROWDED_FACTOR_AND_EXTRA_PIECES
    x, y = pieces.centers[pieces.letters(line_height)].T
    order = np.argsort(y)
    x, y = x[order], y[order]
    crowded_words = []
    for word in words:
        min_letters = factor * max(sum(c.isalnum() for c in word.text), 1) + extra_pieces
        if word.box.w < min_letters * line_height * MIN_MAX_LETTER_HEIGHT_LINE_HEIGHTS[0]:
            continue
        same_rows = slice(np.searchsorted(y, word.box.y), np.searchsorted(y, word.box.bottom))
        letter_count = np.count_nonzero((x[same_rows] >= word.box.x) & (x[same_rows] < word.box.right))
        if letter_count >= min_letters and len(find_own_letters(pieces, word, words, line_height)) >= min_letters:
            crowded_words.append(word)
    return crowded_words


def find_own_letters(pieces: InkPieces, word: Word, words: list[Word], line_height: float) -> list[int]:
    """The letter-sized pieces in a word's box that stand in no other word's."""
    word_box = word.box
    x, y = pieces.centers.T
    is_inside = (
        pieces.letters(line_height)
        & (x >= word_box.x)
        & (x < word_box.right)
        & (y >= word_box.y)
        & (y < word_box.bottom)
    )
    for other_box in (w.box for w in words if w is not word and w.box.x < word_box.right and w.box.right > word_box.x
                      and w.box.y < word_box.bottom and w.box.bottom > word_box.y):
        is_inside &= ~((x >= other_box.x) & (x < other_box.right) & (y >= other_box.y) & (y < other_box.bottom))
    return [int(i) for i in np.flatnonzero(is_inside)]


def find_page_pieces(page: Page, root: Path, line_height: float, is_finished: bool = False) -> InkPieces | None:
    """The page's ink and who holds it; None when it has no black-and-white image. is_finished: after the last stage,
    when only images that exist count, and only the drop caps that have a font are text."""
    bilevel = cv2.imread(str(root / page.images.bilevel), cv2.IMREAD_GRAYSCALE) if page.images.bilevel else None
    if bilevel is None:
        return None
    ink = bilevel < 128
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ink.view(np.uint8), connectivity=8)
    word_area = np.zeros(ink.shape, bool)
    boxes = [w.box for w in list_text_words(page)] + [i.letter.box for i in page.initials
                                                      if i.letter.style_id is not None]
    for box in boxes:
        word_area[max(box.y, 0):box.bottom, max(box.x, 0):box.right] = True
    rule_area = find_rule_area(ink, page.rules, line_height)
    shown_area = find_area_shown_by_images(page, root, ink.shape, is_finished) | rule_area

    labels, stats, centers = _split_partly_shown_pieces(labels, stats, centers, word_area, shown_area, line_height)
    count = len(stats)

    def find_held(mask: np.ndarray, share: float = MIN_HELD_SHARE) -> np.ndarray:
        return np.bincount(labels[mask], minlength=count) >= share * stats[:, 4]

    dirt = cv2.imread(str(root / page.images.dirt), cv2.IMREAD_GRAYSCALE) if page.images.dirt else None
    held_by_words, held_by_images = find_held(word_area), find_held(shown_area)
    held_jointly = find_held(word_area
                             # a piece half in a word and half in an image
                             | shown_area) & ~held_by_words & ~held_by_images
    return InkPieces(labels, stats, centers, held_by_words | held_jointly, held_by_images, find_held(rule_area)
                     if page.rules else np.zeros(count, bool),
                     find_held(dirt > 0) if dirt is not None and dirt.shape == ink.shape else np.zeros(count, bool),
                     find_held(word_area, MIN_JOINED_LETTERS_SHARE),
                     stats[:, 4] - np.bincount(labels[word_area], minlength=count))


def list_text_words(page: Page) -> list[Word]:
    """The words that are set as text."""
    return [w for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None
            for line in r.lines for w in line.words if w.text.strip()]


def find_rule_area(ink: np.ndarray, rules: list[Rule], line_height: float) -> np.ndarray:
    """Where the drawn rules hold the page's ink (both page-sized, of booleans): under them, at their ragged edges, and
    in strips beside them, where the page bent their print. What goes on past the end of a rule is no such strip."""
    edge = compute_rule_edge_px(line_height)
    area, beside = np.zeros(ink.shape, np.uint8), np.zeros(ink.shape, np.uint8)
    draw_rules(area, rules, edge)
    for rule in rules:
        draw_rules(beside, [rule], max(MAX_RULE_BEND_THICKNESSES * rule.thickness, edge), edge)
    rest = ink & (area == 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rest.view(np.uint8), connectivity=8)
    length = stats[:, 2:4].max(axis=1)
    is_touching = rest & (cv2.dilate(area, np.ones((3, 3), np.uint8)) > 0)
    is_strip = (length >= MIN_RULE_STRIP_LENGTH_LINE_HEIGHTS * line_height) & (
        np.bincount(labels[rest & (beside == 0)], minlength=count) == 0) & (
        np.bincount(labels[is_touching], minlength=count) >= MIN_TOUCHING_LENGTH_SHARE * length)
    is_strip[0] = False
    return (area > 0) | is_strip[labels]


def draw_rules(mask: np.ndarray, rules: list[Rule], margin: float = 0.0, end_margin: float | None = None) -> None:
    """Paint rules into a page-sized mask (uint8, 255), each wider and longer by a margin on every side, or longer by
    another."""
    end_margin = margin if end_margin is None else end_margin
    for rule in rules:
        unit_x, unit_y = ((rule.x1 - rule.x0) / max(rule.length, 1e-6), (rule.y1 - rule.y0) / max(rule.length, 1e-6))
        half_thickness = rule.thickness / 2 + margin
        start = np.array([rule.x0 - unit_x * end_margin, rule.y0 - unit_y * end_margin])
        end = np.array([rule.x1 + unit_x * end_margin, rule.y1 + unit_y * end_margin])
        side_offset = np.array([-unit_y, unit_x]) * half_thickness
        corners = np.rint((np.stack([start + side_offset, end + side_offset, end - side_offset,
                                     start - side_offset]) - 0.5) * 16).astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 255, cv2.LINE_8, 4)


def compute_rule_edge_px(line_height: float) -> float:
    """How far around a drawn rule its own ragged edges reach, in pixels."""
    return max(RULE_EDGE_LINE_HEIGHTS_AND_PX[0] * line_height, RULE_EDGE_LINE_HEIGHTS_AND_PX[1])


def find_area_shown_by_images(page: Page, root: Path, shape: tuple[int, int], is_finished: bool) -> np.ndarray:
    """What of the page its images show. While it is not finished, an image that is still to be cut counts."""
    shown_area = np.zeros(shape, bool)
    for region in page.regions:
        if region.fallback_image is None and (is_finished or region.type != RegionType.FIGURE):
            continue
        region_box = region.box
        region_area = shown_area[max(region_box.y, 0):region_box.bottom, max(region_box.x, 0):region_box.right]
        if not region.fallback_image:
            region_area[:] = region_area | (not is_finished)
            continue
        image = cv2.imread(str(root / region.fallback_image), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        visible = image[..., 3] > 0 if image.ndim == 3 and image.shape[2] == 4 else np.ones(image.shape[:2], bool)
        if visible.shape != (region_box.h, region_box.w):
            visible = cv2.resize(visible.astype(np.uint8), (region_box.w, region_box.h),
                                 interpolation=cv2.INTER_NEAREST) > 0
        region_area |= visible[max(-region_box.y, 0):, max(-region_box.x, 0):][:region_area.shape[0],
                                                                               :region_area.shape[1]]
    return shown_area


def _split_partly_shown_pieces(labels: np.ndarray, stats: np.ndarray, centers: np.ndarray, word_area: np.ndarray,
                               shown_area: np.ndarray, line_height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pieces, with ink cut off from those that images and drawn rules hold where they show it only in
    is_partly_shown: a rule that joins the page's frame is a piece with it, and would be lost unseen."""
    min_ink = max(MIN_LOST_INK_SQUARE_LINE_HEIGHTS * line_height ** 2, 1)
    shown_ink = np.bincount(labels[shown_area], minlength=len(stats))
    is_partly_shown = (shown_ink >= MIN_HELD_SHARE * stats[:, 4]) & (stats[:, 4] - shown_ink >= min_ink)
    is_partly_shown[0] = False
    if not is_partly_shown.any():
        return labels, stats, centers
    kernel_size = 2 * round(compute_rule_edge_px(line_height)) + 1
    covered_area = cv2.dilate((shown_area | word_area).view(np.uint8),
                              np.ones((kernel_size, kernel_size), np.uint8)) > 0
    rest_ink = is_partly_shown[labels] & ~covered_area
    rest_count, rest_labels, rest_stats, rest_centers = cv2.connectedComponentsWithStats(rest_ink.view(np.uint8),
                                                                                         connectivity=8)
    large_rests = np.flatnonzero(rest_stats[:, 4] >= min_ink)
    large_rests = large_rests[large_rests > 0]
    if not len(large_rests):
        return labels, stats, centers
    new_numbers = np.zeros(rest_count, labels.dtype)
    new_numbers[large_rests] = len(stats) + np.arange(len(large_rests))
    new_labels = new_numbers[rest_labels]
    moved_ink = np.bincount(labels[new_labels > 0], minlength=len(stats))
    stats = np.vstack([stats, rest_stats[large_rests]])
    stats[:len(moved_ink), 4] -= moved_ink.astype(stats.dtype)
    return np.where(new_labels > 0, new_labels, labels), stats, np.vstack([centers, rest_centers[large_rests]])
