"""Printed decoration on a page: rules and frames, ornaments, and drop caps (OpenCV).

Tesseract's layout sees only text. On a decorated page (a missal's framed pages, a chapter's initial)
it reads a frame's edges as "|" or "I", an ornament as a low-confidence block, and a drop cap as a tall
letter, often the wrong one, sometimes swallowing the word beside it. This module finds the decoration
in the page's ink so that stage 3 can make figure regions of it and leave it out of the text.

A large ornament with no text in it is a picture. Its ink does not show it: the black-and-white image leaves broad dark
areas white, and the dots of a stippled drawing are too small to count. So a picture is a box, shown whole.

All sizes are in units of the page's text line height, so the rules hold at any resolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.model import Box
from cassiodorus.stages.first_read.find_dividers import find_dividers

MIN_RULE_LENGTH_SHARE = 0.12  # a rule runs at least this share of the page's width (or height)...
MIN_RULE_LENGTH_LINE_HEIGHTS = 6.0  # ...and at least this many line heights
MAX_RULE_THICKNESS_LINE_HEIGHTS = 0.6  # at most this many line heights thick (a bold rule, two close lines)...
# ...or this share of its length, up to so many line heights: a table's print may be small
MAX_THICKNESS_SHARE_AND_LINE_HEIGHTS = 1 / 80, 1.2
# a blob this many line heights tall (or MIN_BLOB_WIDTH_LINE_HEIGHTS wide) is not body text
MIN_BLOB_HEIGHT_LINE_HEIGHTS = 1.7
MIN_BLOB_WIDTH_LINE_HEIGHTS = 4.0
MAX_MERGE_GAP_LINE_HEIGHTS = 0.0  # blobs closer than this many line heights are one piece of decoration
MAX_CAP_HEIGHT_LINE_HEIGHTS = 9.0  # a drop cap is at most this many line heights tall...
MIN_MAX_CAP_ASPECT_RATIO = (0.35, 2.6)  # ...with a width/height ratio in this range
# line heights above and below a drop cap in which the space between two columns shows, and the lines of each
# that show it
GUTTER_REACH_LINE_HEIGHTS, MIN_GUTTER_LINES = 6.0, 3
# share of its box that a drop cap fills with ink; a vine's loops 0.16 at most (the Missale's drop caps: 0.26 at least)
MIN_CAP_INK_SHARE = 0.2
MIN_ORNAMENT_SIDE_LINE_HEIGHTS = 0.8  # an ornament is at least this many line heights on its longer side
# a large letter in a line is at most this many times as tall as the words beside it (a primer's capitals: 3.2; the
# corners of a page's frame: 4 to 6)
MAX_LARGE_LETTER_HEIGHT_RATIO = 3.6
MIN_RULE_END_DEPTH_SHARE = 0.1  # share of a blob's height by which a rule that ends in it is away from its edge
# a blob thinner than this many line heights is a rule's ragged edge, not an ornament
MIN_BLOB_THICKNESS_LINE_HEIGHTS = 0.25
MAX_TEXT_HEIGHT_LINE_HEIGHTS = 1.5  # a word of two letters is at most this many line heights tall, but in a title...
MIN_LEVEL_HEIGHT_SHARE = 0.8  # ...where this share of the height of the lower of two words lies beside the other
SIGN_PATTERN = re.compile(r"[^\W\d_]\.")  # a letter that stands for a word: who speaks, a verse, a response
MAX_SIGN_GAP_LINE_HEIGHTS = 1.5  # line heights from it to the word after it
MIN_TEXT_INK_SHARE = 0.5  # a blob with this share of its ink inside well-read words is text...
MIN_WHOLE_LETTER_INK_SHARE = 0.8  # ...even if it looks like a drop cap, with this one
MIN_MISREAD_INK_SHARE = 0.6  # a word with this share of its ink in decoration was read out of it
# what lies inside an ornament larger than this share of the page's width and height is the page
MIN_PAGE_FRAME_SHARE = 0.5
MAX_FRAME_CORNER_LINE_HEIGHTS = 1.5  # line heights around the point where two of its lines meet that its corner takes
MAX_FRAME_LINE_GAP_LINE_HEIGHTS = 1.2  # line heights between two of its lines at one side; more has room for text
MAX_LETTER_OVERHANG_LINE_HEIGHTS = 0.15  # line heights that a letter's ink may reach over the box of its word
MIN_WHOLE_WORD_INK_SHARE = 0.5  # share of a word's ink in letters that end with it, or it is part of a larger thing
# a broken-off end of an ornament is this many line heights wide (no letter is)...
MIN_BROKEN_END_WIDTH_LINE_HEIGHTS, MIN_BROKEN_END_HEIGHT_LINE_HEIGHTS = 1.2, 0.5
MAX_BROKEN_END_GAP_LINE_HEIGHTS = 0.3  # ...tall, and this near
MIN_PICTURE_SIDE_LINE_HEIGHTS = 4.0  # an ornament at least this many line heights both ways is a picture...
MAX_PICTURE_WORDS = 1  # ...with at most this many well-read words in it (dev: pictures 0 or 1, framed notices 16 to 90)
MIN_PICTURE_MARGIN_SHARE = 0.02  # ...and this share of the page away from its edges, where shadows of the scan are


@dataclass
class Decoration:
    """The decoration found on one page. Boxes are in page pixels."""

    rules: list[Box] = field(default_factory=list)
    strokes: list[np.ndarray] = field(default_factory=list)  # each rule's own pixels in its box, breaks bridged
    ornaments: list[Box] = field(default_factory=list)
    caps: list[Box] = field(default_factory=list)
    pictures: list[Box] = field(default_factory=list)  # ornaments to be shown whole, with what belongs to them
    mask: np.ndarray | None = None  # ink of all of it, page-sized, uint8 0/255

    def boxes(self) -> list[tuple[str, Box]]:
        return [("rule", b) for b in self.rules] + [("ornament", b) for b in self.ornaments] + \
               [("cap", b) for b in self.caps]


def find_decoration(bilevel: np.ndarray, line_height: float, words: list[tuple[Box, str, float]],
                    lines: list[tuple[Box, int]] = (), broad_strokes: np.ndarray | None = None) -> Decoration:
    """Rules, ornaments and drop caps on a page.

    bilevel: the page in black (0) and white (255); line_height: the median height of its text lines in
    pixels; words: every word read on the page as (box, text, confidence), which tells text from
    decoration: ink mostly inside well-read words is text; lines: every line read as (box, number of
    words): a blob inside a line of three or more words may be a large letter of that line (handwriting);
    broad_strokes: where the page has strokes broader than the text's, of which `bilevel` may lack the inside.
    """
    ink = np.where(bilevel < 128, 255, 0).astype(np.uint8)
    rule_mask, rules, strokes = find_strokes(ink, line_height)
    other_ink = cv2.bitwise_and(ink, cv2.bitwise_not(rule_mask))
    piece_count, labels, stats, _ = cv2.connectedComponentsWithStats(other_ink, connectivity=8)
    corners = _find_frame_corners(rules, ink.shape, line_height)
    corner_boxes = {b for b, _, _ in words if _is_read_out_of_corner(b, corners, line_height, ink, labels, stats)}
    dividers = find_dividers(ink > 0, words, line_height)
    words = [word for word in words if word[0] not in corner_boxes and not any(_is_mostly_in(word[0], divider)
                                                                               for divider in dividers)]
    text_mask = _mask_text(ink.shape, words, line_height)
    large_boxes, large_pieces, caps = [], [], []
    for piece_idx in range(1, piece_count):
        x, y, w, h, area = stats[piece_idx]
        if not (h >= MIN_BLOB_HEIGHT_LINE_HEIGHTS * line_height or (w >= MIN_BLOB_WIDTH_LINE_HEIGHTS * line_height
                                                                    and h >= 1.2 * line_height)):
            continue
        if min(w, h) < MIN_BLOB_THICKNESS_LINE_HEIGHTS * line_height:
            continue
        if x == 0 or y == 0 or x + w == ink.shape[1] or y + h == ink.shape[0]:
            continue  # it runs off the scan: the table under the book, the gutter's shadow
        own_pixels = labels[y:y + h, x:x + w] == piece_idx
        box = _to_box(x, y, w, h)
        text_ink_share = np.count_nonzero(text_mask[y:y + h, x:x + w][own_pixels]) / area
        if text_ink_share >= MIN_TEXT_INK_SHARE:
            # Tesseract may read a drop cap's upper half as letters of the first word ("ÆMWBláta" for "Bláta")
            if (text_ink_share < MIN_WHOLE_LETTER_INK_SHARE and not _is_read_in_two_lines(box, words)
                    and _is_cap(box, line_height, words, other_ink, rule_mask)):
                caps.append(box)
                large_pieces.append(piece_idx)
            continue
        large_boxes.append(box)
        large_pieces.append(piece_idx)
    blobs = _merge_boxes(large_boxes, MAX_MERGE_GAP_LINE_HEIGHTS * line_height)
    ornaments = dividers.copy()
    for blob in blobs:
        if max(blob.w, blob.h) < MIN_ORNAMENT_SIDE_LINE_HEIGHTS * line_height:
            continue
        ornament_above, cap = _split_cap(blob, line_height, words, other_ink, rule_mask)
        pieces = [b for b in large_boxes if _measure_overlap_area(b, blob) == b.w * b.h]
        if cap is None and len(pieces) > 1:  # a vine or the corner of a frame reaches around a drop cap
            pieces_that_are_caps = [b for b in pieces if _is_cap(b, line_height, words, other_ink, rule_mask)
                                    and np.count_nonzero(other_ink[b.y:b.bottom, b.x:b.right])
                                    >= MIN_CAP_INK_SHARE * b.w * b.h and _has_word_beside(b, words, line_height)]
            if pieces_that_are_caps:
                caps += pieces_that_are_caps
                ornaments += _merge_boxes([b for b in pieces if b not in pieces_that_are_caps],
                                          MAX_MERGE_GAP_LINE_HEIGHTS * line_height)
                continue
        if cap is None and any(n >= 3 and _measure_overlap_area(b, blob) >= 0.6 * blob.w * blob.h for b, n in lines) \
                and _is_large_letter(blob, words) and not _has_rule_end(blob, rules):
            continue
        if ornament_above is not None:
            ornaments.append(ornament_above)
        if cap is not None:
            caps.append(cap)
        elif ornament_above is None:
            ornaments.append(blob)
    if broad_strokes is not None:
        caps += _find_broken_caps(other_ink, broad_strokes, caps + ornaments, line_height, words, text_mask, rule_mask)
    shown = np.zeros(piece_count, bool)
    shown[[i for i in large_pieces if any(_is_inside(stats[i], b) for b in caps + ornaments)]] = True
    shown[[i for box in corner_boxes for i in np.unique(labels[box.y:box.bottom, box.x:box.right])
           if i and not _is_in_text(stats[i], text_mask)]] = True
    own_pixels = shown[labels]
    # rubrics are often read with less confidence; but so is an ornament, as a word that would hide it
    real_words = [(b, t, c) for b, t, c in words
                  if np.count_nonzero(own_pixels[b.y:b.bottom, b.x:b.right]) < MIN_MISREAD_INK_SHARE
                  * max(np.count_nonzero(ink[b.y:b.bottom, b.x:b.right]), 1)]
    text_mask = _mask_text(ink.shape, real_words, line_height, min_confidence=0.3)
    ornaments = _merge_boxes([_add_broken_ends(b, stats, text_mask, line_height) for b in ornaments],
                             MAX_MERGE_GAP_LINE_HEIGHTS * line_height)
    for box in caps + ornaments:  # the blob's ink, and small pieces inside it that are not text
        if box.w > MIN_PAGE_FRAME_SHARE * ink.shape[1] and box.h > MIN_PAGE_FRAME_SHARE * ink.shape[0]:
            continue
        for piece_idx in np.unique(labels[box.y:box.bottom, box.x:box.right]):
            if piece_idx and _is_inside(stats[piece_idx], box) and not _is_in_text(stats[piece_idx], text_mask):
                shown[piece_idx] = True
    mask = np.where(shown[labels], 255, rule_mask).astype(np.uint8)
    read_lines = [b for b, n in lines if n >= 2 and (text_mask[b.y:b.bottom, b.x:b.right].mean() > 127
                                                     or _count_well_read_words(real_words, b))]
    pictures = _find_pictures(ornaments, ink, text_mask, real_words, read_lines, rules, line_height)
    caps = [c for c in caps if not any(_measure_overlap_area(c, b) >= 0.5 * c.w * c.h for b in pictures)]
    printed_text = _mask_text(ink.shape, words,
                              line_height) if pictures else text_mask  # shading is read as words too, but badly
    for box in pictures:
        area = slice(box.y, box.bottom), slice(box.x, box.right)
        mask[area] |= cv2.bitwise_and(ink[area], cv2.bitwise_not(printed_text[area]))
    return Decoration(rules=rules, strokes=strokes, ornaments=ornaments, caps=caps, pictures=pictures, mask=mask)


def find_strokes(ink: np.ndarray, line_height: float) -> tuple[np.ndarray, list[Box], list[np.ndarray]]:
    """Long straight horizontal and vertical strokes: the mask of their ink, and each one's box and
    own pixels in it."""
    height, width = ink.shape
    mask = np.zeros_like(ink)
    boxes, stroke_pixels = [], []
    for is_horizontal in (True, False):
        page_span = width if is_horizontal else height
        min_length = max(int(page_span * MIN_RULE_LENGTH_SHARE), int(line_height * MIN_RULE_LENGTH_LINE_HEIGHTS), 20)
        # a short kernel finds strokes even where the scan bends them; length is checked on the pieces
        kernel_length = max(min_length // 4, 10) | 1  # odd: an even kernel moves what it finds
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_length, 1) if is_horizontal else (1, kernel_length))
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        # bridge small breaks along the rule, never across to the next line of text
        bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_length // 2 | 1, 1)
                                           if is_horizontal else (1, kernel_length // 2 | 1))
        joined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, bridge)
        piece_count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for piece_idx in range(1, piece_count):
            x, y, w, h, _ = stats[piece_idx]
            long_side, thickness = (w, h) if is_horizontal else (h, w)
            if long_side >= min_length and thickness <= compute_max_rule_thickness(line_height, long_side):
                boxes.append(_to_box(x, y, w, h))
                stroke_pixels.append(labels[y:y + h, x:x + w] == piece_idx)
                mask[y:y + h, x:x + w][stroke_pixels[-1]] = 255
    # the rule's full stroke: the opened mask loses its rounded ends and ragged edges
    margin = max(2, round(0.12 * line_height))
    grown = cv2.dilate(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    return cv2.bitwise_and(grown, ink), boxes, stroke_pixels


def compute_max_rule_thickness(line_height: float, length: float) -> float:
    """How thick a rule of this length may be, in pixels."""
    max_length_share, max_line_heights = MAX_THICKNESS_SHARE_AND_LINE_HEIGHTS
    return max(line_height * MAX_RULE_THICKNESS_LINE_HEIGHTS, min(max_length_share * length,
                                                                  max_line_heights * line_height), 4)


def _mask_text(shape, words: list[tuple[Box, str, float]], line_height: float,
               min_confidence: float = 0.6) -> np.ndarray:
    """Where the page holds well-read words: two or more letters, and either text height, or three or more letters (a
    title's large type), or a word like that level with them ("IN EPIPHANIA"); and a letter with a full stop right
    before such a word ("V. Glória"). A drop cap misread as one or two tall letters is not among them."""
    mask = np.zeros(shape, np.uint8)
    well_read = [(box, sum(ch.isalpha() for ch in text)) for box, text, confidence in words
                 if confidence >= min_confidence]
    title_boxes = [box for box, letter_count in well_read
                   if letter_count >= 3 and box.h > MAX_TEXT_HEIGHT_LINE_HEIGHTS * line_height]
    max_text_height = MAX_TEXT_HEIGHT_LINE_HEIGHTS * line_height
    text_boxes = [box for box, letter_count in well_read if letter_count >= 2 and box.h <= max_text_height]
    signs = [box for box, text, confidence in words if confidence >= min_confidence and SIGN_PATTERN.fullmatch(text)
             and box.h <= max_text_height]
    for box in signs:
        if any(0 <= other.x - box.right <= MAX_SIGN_GAP_LINE_HEIGHTS * line_height and _is_level_with(box, other)
               for other in text_boxes):
            mask[box.y:box.bottom, box.x:box.right] = 255
    for box, letter_count in well_read:
        if letter_count >= 3 or (letter_count == 2 and (box.h <= MAX_TEXT_HEIGHT_LINE_HEIGHTS * line_height
                                                        or any(_is_level_with(box, title) for title in title_boxes))):
            mask[box.y:box.bottom, box.x:box.right] = 255
    return mask


def _is_level_with(word: Box, title_word: Box) -> bool:
    """Whether a tall word stands in the row of a title's word: most of the lower one's height is in the other's."""
    shared_height = min(word.bottom, title_word.bottom) - max(word.y, title_word.y)
    return shared_height >= MIN_LEVEL_HEIGHT_SHARE * min(word.h, title_word.h)


def _split_cap(blob: Box, line_height: float, words, ink: np.ndarray,
               rule_mask: np.ndarray) -> tuple[Box | None, Box | None]:
    """(ornament above, drop cap) in a blob: a fleuron printed on the line above an initial often
    touches it. The blob is cut at a narrow waist when the part below is a drop cap by itself."""
    row_ink = np.count_nonzero(ink[blob.y:blob.bottom, blob.x:blob.right], axis=1)
    max_cut = min(blob.h - round(MIN_BLOB_HEIGHT_LINE_HEIGHTS * line_height),
                  round(MIN_PICTURE_SIDE_LINE_HEIGHTS * line_height))  # no fleuron is as tall as a picture
    for y in range(round(0.8 * line_height), max_cut + 1):
        if row_ink[y] > 0.08 * blob.w:
            continue
        lower = Box(blob.x, blob.y + y, blob.w, blob.h - y)
        if _is_cap(lower, line_height, words, ink, rule_mask):
            return Box(blob.x, blob.y, blob.w, y), lower
    return None, blob if _is_cap(blob, line_height, words, ink, rule_mask) else None


def _find_broken_caps(ink: np.ndarray, broad_strokes: np.ndarray, found_boxes: list[Box], line_height: float,
                      words: list[tuple[Box, str, float]], text_mask: np.ndarray, rule_mask: np.ndarray) -> list[Box]:
    """Drop caps that are in pieces, none as tall as one, until the inside of their strokes is black too."""
    whole_ink = np.where(broad_strokes, 255, ink).astype(np.uint8)
    piece_count, labels, stats, _ = cv2.connectedComponentsWithStats(whole_ink, connectivity=8)
    caps = []
    for piece_idx in np.flatnonzero(stats[:, cv2.CC_STAT_HEIGHT] >= MIN_BLOB_HEIGHT_LINE_HEIGHTS * line_height):
        x, y, w, h, area = stats[piece_idx]
        box = _to_box(x, y, w, h)
        if piece_idx == 0 or any(_measure_overlap_area(box, b) for b in found_boxes):
            continue
        own_pixels = labels[y:y + h, x:x + w] == piece_idx
        if (np.count_nonzero(text_mask[y:y + h, x:x + w][own_pixels]) < MIN_TEXT_INK_SHARE * area
                and _is_cap(box, line_height, words, whole_ink, rule_mask)):
            caps.append(box)
    return caps


def _is_cap(blob: Box, line_height: float, words: list[tuple[Box, str, float]], ink: np.ndarray,
            rule_mask: np.ndarray) -> bool:
    """A drop cap: a letter-shaped blob two or more lines tall, whose top is level with the first of two
    or more rows of text starting just to its right, with no text to its left in the same column."""
    if not (MIN_BLOB_HEIGHT_LINE_HEIGHTS * line_height <= blob.h <= MAX_CAP_HEIGHT_LINE_HEIGHTS * line_height):
        return False
    if not (MIN_MAX_CAP_ASPECT_RATIO[0] <= blob.w / blob.h <= MIN_MAX_CAP_ASPECT_RATIO[1]):
        return False
    # it stands at the column's edge: a line above or below it starts where it does (an ornament
    # in a frame's corner juts out past the column)
    aligned_boxes = [b for b, t, c in words if abs(b.x - blob.x) <= 0.8 * line_height and b.h <= 1.5 * line_height
                     and any(ch.isalpha() for ch in t) and (blob.y - 4 * line_height <= b.bottom <= blob.y
                                                             or blob.bottom <= b.y <= blob.bottom + 4 * line_height)]
    if not aligned_boxes:
        return False
    rows = _find_rows_beside(blob, line_height, ink)
    if (len(rows) < 2 or rows[0][0] > blob.y + 0.8 * line_height
            or rows[-1][1] - rows[0][0] > blob.h + 1.5 * line_height):
        return False
    boxes_on_left = [b for b, t, c in words if b.y < blob.bottom - 0.3 * line_height
                     and b.bottom > blob.y + 0.3 * line_height
                     and b.right <= blob.x and blob.x - b.right <= line_height and c >= 0.6
                     and sum(ch.isalpha() for ch in t) >= 2 and not _has_rule_on_left(blob, b.right, rule_mask)]
    return not boxes_on_left or (_is_at_gutter(blob, words, line_height) and not _is_read_in_two_lines(blob, words))


def _is_at_gutter(blob: Box, words: list[tuple[Box, str, float]], line_height: float) -> bool:
    """Whether the paper just left of a blob parts two columns that stand close: in the lines above and below, words end
    before it and begin after it, and none lies across."""
    x, reach = blob.x - 0.1 * line_height, GUTTER_REACH_LINE_HEIGHTS * line_height
    near_boxes = [b for b, text, _ in words if any(map(str.isalpha, text))
                  and blob.y - reach <= b.y + b.h / 2 <= blob.bottom + reach]
    return (not any(b.x + 0.2 * line_height < x < b.right - 0.2 * line_height for b in near_boxes)
            and sum(x - 1.5 * line_height <= b.right <= x + 0.2 * line_height for b in near_boxes) >= MIN_GUTTER_LINES
            and sum(x - 0.2 * line_height <= b.x <= x + 0.5 * line_height for b in near_boxes) >= MIN_GUTTER_LINES)


def _is_read_in_two_lines(blob: Box, words: list[tuple[Box, str, float]]) -> bool:
    """Whether words read well hold a blob's left half in its upper and in its lower part: letters of two lines that
    touch."""
    held_middles = [b.y + b.h / 2 < blob.y + blob.h / 2 for b, text, confidence in words
                    if confidence >= 0.6 and any(map(str.isalpha, text)) and b.x < blob.x + blob.w / 4
                    and b.right > blob.x + blob.w / 2 and blob.y <= b.y + b.h / 2 <= blob.bottom]
    return len(set(held_middles)) == 2


def _has_word_beside(blob: Box, words: list[tuple[Box, str, float]], line_height: float) -> bool:
    return any(sum(map(str.isalpha, text)) >= 2 and blob.y - 0.2 * line_height <= b.y + b.h / 2 <= blob.bottom
               and blob.x - 0.5 * line_height <= b.x <= blob.right + 1.5 * line_height
               and b.right > blob.right + 0.5 * line_height for b, text, _ in words)


def _find_rows_beside(blob: Box, line_height: float, ink: np.ndarray) -> list[tuple[int, int]]:
    """Rows of ink just right of a blob, as (top, bottom) in page pixels: the lines of text a drop cap
    stands beside. Read from the ink, not the words: Tesseract often swallows the cap's first word."""
    x0, x1 = blob.right + round(0.15 * line_height), min(blob.right + round(4 * line_height), ink.shape[1])
    y0, y1 = max(blob.y - round(0.4 * line_height), 0), min(blob.bottom + round(0.2 * line_height), ink.shape[0])
    if x1 - x0 < line_height:
        return []
    profile = np.count_nonzero(ink[y0:y1, x0:x1], axis=1).astype(float)
    window = max(1, round(0.1 * line_height))
    profile = np.convolve(profile, np.ones(window) / window, mode="same")
    if profile.max() < 0.05 * (x1 - x0):
        return []
    # a row is where the ink is dense (the letters' bodies); the thin bands between rows, where only
    # ascenders and descenders reach, split them even in close-set text
    inked = profile >= 0.3 * profile.max()
    runs, start = [], None
    for y, has_ink in enumerate([*inked, False]):
        if has_ink and start is None:
            start = y
        elif not has_ink and start is not None:
            if runs and start - runs[-1][1] < 0.1 * line_height:
                runs[-1] = (runs[-1][0], y)
            else:
                runs.append((start, y))
            start = None
    return [(y0 + a, y0 + b) for a, b in runs if b - a >= 0.25 * line_height]


def _add_broken_ends(ornament: Box, stats: np.ndarray, text: np.ndarray, line_height: float) -> Box:
    """The ornament with the pieces of it that thin or broken strokes left apart, level with it."""
    x, y, w, h = stats[1:, 0], stats[1:, 1], stats[1:, 2], stats[1:, 3]
    pieces = stats[1:][(w >= MIN_BROKEN_END_WIDTH_LINE_HEIGHTS * line_height) & (h >= MIN_BROKEN_END_HEIGHT_LINE_HEIGHTS
                                                                                 * line_height)]
    has_changed = True
    while has_changed:
        has_changed = False
        for piece in pieces:
            x, y, w, h, _ = piece
            is_near = (x <= ornament.right + MAX_BROKEN_END_GAP_LINE_HEIGHTS * line_height
                       and x + w >= ornament.x - MAX_BROKEN_END_GAP_LINE_HEIGHTS * line_height)
            is_level = min(y + h, ornament.bottom) - max(y, ornament.y) >= 0.7 * h
            if is_near and is_level and not _is_inside(piece, ornament) and not _is_in_text(piece, text):
                ornament, has_changed = ornament.union(_to_box(x, y, w, h)), True
    return ornament


def _find_pictures(ornaments: list[Box], ink: np.ndarray, text: np.ndarray, words: list[tuple[Box, str, float]],
                   lines: list[Box], rules: list[Box], line_height: float) -> list[Box]:
    """The pictures among the ornaments, each with the dots, lines and frame around it: ink that is no text and
    lies within a line height of the rest, up to the next line of text (`lines`)."""
    ornament_pictures = [b for b in ornaments if _is_picture(b, ink.shape, words, line_height)
                         and not _is_frame_corner(b, rules, ink.shape, line_height)]
    if not ornament_pictures:
        return []
    kernel_size = max(3, round(line_height)) | 1
    free_ink = cv2.bitwise_and(ink, cv2.bitwise_not(text))
    for line in lines:
        if not any(_measure_overlap_area(line, b) for b in ornament_pictures):
            free_ink[line.y:line.bottom, line.x:line.right] = 0
    for rule in rules:  # the frame around the page is no part of a picture in it
        if rule.h > MIN_PAGE_FRAME_SHARE * ink.shape[0]:
            free_ink[rule.y:rule.bottom, rule.x:rule.right] = 0
    grown_ink = cv2.dilate(free_ink, np.ones((kernel_size, kernel_size), np.uint8))  # pieces a line height apart touch
    _, labels, stats, _ = cv2.connectedComponentsWithStats(grown_ink, connectivity=8)
    whole_pictures = []
    for picture in ornament_pictures:
        label_counts = np.bincount(labels[picture.y:picture.bottom, picture.x:picture.right].ravel())
        label_counts[0] = 0
        x, y, w, h, _ = stats[int(label_counts.argmax())]
        whole_picture = picture.union(_to_box(x + kernel_size // 2, y + kernel_size // 2, w - 2 * (kernel_size // 2),
                                              h - 2 * (kernel_size // 2)))
        whole_picture = _trim_to_text_lines(whole_picture, picture, lines)
        whole_pictures.append(whole_picture if _is_picture(whole_picture, ink.shape, words, line_height) else picture)
    return _merge_boxes(whole_pictures, 0)


def _is_picture(ornament: Box, shape: tuple[int, int], words: list[tuple[Box, str, float]], line_height: float) -> bool:
    height, width = shape
    if min(ornament.w, ornament.h) < MIN_PICTURE_SIDE_LINE_HEIGHTS * line_height:
        return False
    if (ornament.x < MIN_PICTURE_MARGIN_SHARE * width or ornament.right > (1 - MIN_PICTURE_MARGIN_SHARE) * width
            or ornament.y < MIN_PICTURE_MARGIN_SHARE * height
        or ornament.bottom > (1 - MIN_PICTURE_MARGIN_SHARE) * height):
        return False
    return _count_well_read_words(words, ornament) <= MAX_PICTURE_WORDS


@dataclass(frozen=True)
class _FrameCorner:
    """Where an upright and a level line of the frame around a page end together."""

    x: float
    y: float
    outward_x: int  # 1 at the frame's right side, -1 at its left
    outward_y: int  # 1 at its foot, -1 at its head


def _find_frame_corners(rules: list[Box], shape: tuple[int, int], line_height: float) -> list[_FrameCorner]:
    """The corners of the frame around the page, one for each pair of its lines: it may have several lines a side."""
    height, width = shape
    max_gap = MAX_FRAME_CORNER_LINE_HEIGHTS * line_height
    uprights = [r for r in rules if r.h > MIN_PAGE_FRAME_SHARE * height]
    levels = [r for r in rules if r.w > MIN_PAGE_FRAME_SHARE * width]
    return [_FrameCorner(upright.x + upright.w / 2, level.y + level.h / 2, outward_x, outward_y)
            for upright in uprights for level in levels
            for outward_x, level_end in ((-1, level.x), (1, level.right))
            for outward_y, upright_end in ((-1, upright.y), (1, upright.bottom))
            if abs(level_end - upright.x) <= max_gap and abs(upright_end - level.y) <= max_gap]


def _is_read_out_of_corner(word: Box, corners: list[_FrameCorner], line_height: float, ink: np.ndarray,
                           labels: np.ndarray, stats: np.ndarray) -> bool:
    """A word was read out of the ornament at a corner of the frame: it is small, at the corner, not inside the frame,
    where the page's text is, and between two lines of the frame or in strokes that run on beyond it. (A folio number
    may stand at the corner too, but its letters are whole.)"""
    x, y = word.x + word.w / 2, word.y + word.h / 2
    max_distance = MAX_FRAME_CORNER_LINE_HEIGHTS * line_height
    if max(word.w, word.h) > 2 * max_distance:
        return False
    corners_inward, corners_outward = [], []  # of the word
    for corner in corners:
        if abs(x - corner.x) <= max_distance and abs(y - corner.y) <= max_distance:
            is_outside = (x - corner.x) * corner.outward_x > 0 or (y - corner.y) * corner.outward_y > 0
            (corners_inward if is_outside else corners_outward).append(corner)
    if not corners_inward:
        return False
    max_line_gap = MAX_FRAME_LINE_GAP_LINE_HEIGHTS * line_height
    if any(abs(a.x - b.x) <= max_line_gap and abs(a.y - b.y) <= max_line_gap
           for a in corners_inward for b in corners_outward):
        return True
    margin = round(MAX_LETTER_OVERHANG_LINE_HEIGHTS * line_height)
    reach = Box(word.x - margin, word.y - margin, word.w + 2 * margin, word.h + 2 * margin)
    word_labels = labels[word.y:word.bottom, word.x:word.right]
    whole_ink = sum(np.count_nonzero(word_labels == piece_idx) for piece_idx in np.unique(word_labels)
                    if piece_idx and _is_inside(stats[piece_idx], reach))
    return whole_ink < MIN_WHOLE_WORD_INK_SHARE * np.count_nonzero(ink[word.y:word.bottom, word.x:word.right])


def _is_frame_corner(ornament: Box, rules: list[Box], shape: tuple[int, int], line_height: float) -> bool:
    """The ornament is a corner of the frame around the page: an upright and a level line of the frame end in it. (A
    line between two columns runs past the pictures in them; the edge of the scan beside a picture is one line.)"""
    margin, (height, width) = line_height, shape
    left = ornament.x - margin
    top = ornament.y - margin
    right = ornament.right + margin
    bottom = ornament.bottom + margin
    has_upright = any(r.h > MIN_PAGE_FRAME_SHARE * height and left <= r.x and r.right <= right
                      and (top <= r.y <= bottom or top <= r.bottom <= bottom) for r in rules)
    has_level = any(r.w > MIN_PAGE_FRAME_SHARE * width and top <= r.y and r.bottom <= bottom
                    and (left <= r.x <= right or left <= r.right <= right) for r in rules)
    return has_upright and has_level


def _trim_to_text_lines(box: Box, core: Box, lines: list[Box]) -> Box:
    """The box, which grew from the picture in it (core), cut back to where the lines of text around the core begin."""
    left, top, right, bottom = box.x, box.y, box.right, box.bottom
    for line in lines:
        if (not _measure_overlap_area(line, Box(left, top, right - left, bottom - top))
            or _measure_overlap_area(line, core)):
            continue
        # of the cuts that leave the line out, the one that takes least of the box
        cuts = []
        if line.bottom <= core.y:
            cuts.append(((line.bottom - top) * (right - left), (left, line.bottom, right, bottom)))
        if line.y >= core.bottom:
            cuts.append(((bottom - line.y) * (right - left), (left, top, right, line.y)))
        if line.right <= core.x:
            cuts.append(((line.right - left) * (bottom - top), (line.right, top, right, bottom)))
        if line.x >= core.right:
            cuts.append(((right - line.x) * (bottom - top), (left, top, line.x, bottom)))
        if cuts:
            left, top, right, bottom = min(cuts)[1]
    return Box(left, top, right - left, bottom - top)


def _merge_boxes(boxes: list[Box], gap: float) -> list[Box]:
    """Boxes that touch or lie within gap of each other, joined until none do."""
    boxes = list(boxes)
    has_changed = True
    while has_changed:
        has_changed = False
        merged_boxes: list[Box] = []
        for box in boxes:
            for merged_idx, merged_box in enumerate(merged_boxes):
                if _is_near(box, merged_box, gap):
                    merged_boxes[merged_idx] = merged_box.union(box)
                    has_changed = True
                    break
            else:
                merged_boxes.append(box)
        boxes = merged_boxes
    return boxes


def _has_rule_on_left(blob: Box, x: int, rule_mask: np.ndarray) -> bool:
    """A vertical rule stands between page column x and the blob, beside most of the blob's height."""
    if blob.x <= x:
        return False
    band = rule_mask[blob.y:blob.bottom, x:blob.x]
    return bool(band.size) and int(np.count_nonzero(band, axis=0).max()) >= 0.6 * blob.h


def _is_large_letter(blob: Box, words: list[tuple[Box, str, float]]) -> bool:
    """Whether a blob in a line of text is a large letter of it, by the words in its row. An ornament that was read as
    letters makes its line as tall as itself; the words beside it are small."""
    row_boxes = [b for b, t, _ in words if sum(map(str.isalpha, t)) >= 2
                 and _measure_overlap_area(b, blob) < 0.5 * b.w * b.h
                 and blob.y <= b.y + b.h / 2 <= blob.bottom]
    return len(row_boxes) >= 2 and blob.h <= MAX_LARGE_LETTER_HEIGHT_RATIO * float(np.median([b.h for b in row_boxes]))


def _has_rule_end(blob: Box, rules: list[Box]) -> bool:
    """Whether a rule comes from outside the blob and ends well within it: the ornament at the end of a rule. A letter
    has none, and one written over a ruled line has that on both sides."""
    margin = MIN_RULE_END_DEPTH_SHARE * blob.h
    for rule in rules:
        if rule.w >= rule.h:
            is_level_inside = blob.y + margin <= rule.y + rule.h / 2 <= blob.bottom - margin
            ends = [blob.x < x < blob.right for x in (rule.x, rule.right)]
        else:
            is_level_inside = blob.x + margin <= rule.x + rule.w / 2 <= blob.right - margin
            ends = [blob.y < y < blob.bottom for y in (rule.y, rule.bottom)]
        if is_level_inside and ends[0] != ends[1]:
            return True
    return False


def _is_inside(stat, box: Box) -> bool:
    x, y, w, h, _ = stat
    return x >= box.x and y >= box.y and x + w <= box.right and y + h <= box.bottom


def _is_mostly_in(word: Box, box: Box) -> bool:
    """Whether a word's middle is in a box: the word is often read taller than the low ornament it was read out of."""
    return box.x <= word.x + word.w / 2 <= box.right and box.y <= word.y + word.h / 2 <= box.bottom


def _is_in_text(stat, text: np.ndarray) -> bool:
    x, y, w, h, _ = stat
    return bool(text[y + h // 2, x + w // 2])


def _count_well_read_words(words: list[tuple[Box, str, float]], box: Box) -> int:
    """How many words read well stand in the box, for the most part."""
    return sum(1 for b, t, c in words if c >= 0.6 and sum(ch.isalpha() for ch in t) >= 2
               and _measure_overlap_area(b, box) >= 0.5 * b.w * b.h)


def _to_box(x, y, w, h) -> Box:
    return Box(int(x), int(y), int(w), int(h))


def _measure_overlap_area(a: Box, b: Box) -> int:
    w = min(a.right, b.right) - max(a.x, b.x)
    h = min(a.bottom, b.bottom) - max(a.y, b.y)
    return w * h if w > 0 and h > 0 else 0


def _is_near(a: Box, b: Box, gap: float) -> bool:
    return (a.x - gap <= b.right and b.x - gap <= a.right and a.y - gap <= b.bottom and b.y - gap <= a.bottom)
