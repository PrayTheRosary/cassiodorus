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

from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.model import Box

RULE_LENGTH = 0.12  # a rule runs at least this share of the page's width (or height)...
RULE_MIN_LINES = 6.0  # ...and at least this many line heights
RULE_THICKNESS = 0.6  # at most this many line heights thick (a bold rule, two close lines)...
RULE_SLENDER = 1 / 80, 1.2  # ...or this share of its length, up to so many line heights: a table's print may be small
BIG = 1.7  # a blob this many line heights tall (or BIG_WIDE wide) is not body text
BIG_WIDE = 4.0
MERGE = 0.0  # blobs closer than this many line heights are one piece of decoration
CAP_MAX = 9.0  # a drop cap is at most this many line heights tall...
CAP_ASPECT = (0.35, 2.6)  # ...with a width/height ratio in this range
CAP_GAP = 1.6  # text starts at most this many line heights right of a drop cap
MIN_ORNAMENT = 0.8  # an ornament is at least this many line heights on its longer side
LARGE_LETTER = 3.6  # a large letter in a line is at most this many times as tall as the words beside it (a primer's
# capitals: 3.2; the corners of a page's frame: 4 to 6)
SLIVER = 0.25  # a blob thinner than this many line heights is a rule's ragged edge, not an ornament
TEXT_SHARE = 0.5  # a blob with this share of its ink inside well-read words is text
MISREAD = 0.6  # a word with this share of its ink in decoration was read out of it
WHOLE = 0.5  # what lies inside an ornament larger than this share of the page's width and height is the page
END_WIDTH, END_HEIGHT = 1.2, 0.5  # a broken-off end of an ornament is this many line heights wide (no letter is)...
END_GAP = 0.3  # ...tall, and this near
PICTURE = 4.0  # an ornament at least this many line heights both ways is a picture...
PICTURE_WORDS = 1  # ...with at most this many well-read words in it (dev: pictures 0 or 1, framed notices 16 to 90)
PICTURE_EDGE = 0.02  # ...and this share of the page away from its edges, where shadows of the scan are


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


def _box(x, y, w, h) -> Box:
    return Box(int(x), int(y), int(w), int(h))


def rule_thickness(line_height: float, length: float) -> float:
    """How thick a rule of this length may be, in pixels."""
    share, most = RULE_SLENDER
    return max(line_height * RULE_THICKNESS, min(share * length, most * line_height), 4)


def find_strokes(ink: np.ndarray, line_height: float) -> tuple[np.ndarray, list[Box], list[np.ndarray]]:
    """Long straight horizontal and vertical strokes: the mask of their ink, and each one's box and
    own pixels in it."""
    height, width = ink.shape
    mask = np.zeros_like(ink)
    boxes, own = [], []
    for horizontal in (True, False):
        span = width if horizontal else height
        length = max(int(span * RULE_LENGTH), int(line_height * RULE_MIN_LINES), 20)
        # a short kernel finds strokes even where the scan bends them; length is checked on the pieces
        k = max(length // 4, 10) | 1  # odd: an even kernel moves what it finds
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1) if horizontal else (1, k))
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        # bridge small breaks along the rule, never across to the next line of text
        bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (k // 2 | 1, 1) if horizontal else (1, k // 2 | 1))
        joined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, bridge)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _ = stats[i]
            long_side, thickness = (w, h) if horizontal else (h, w)
            if long_side >= length and thickness <= rule_thickness(line_height, long_side):
                boxes.append(_box(x, y, w, h))
                own.append(labels[y:y + h, x:x + w] == i)
                mask[y:y + h, x:x + w][own[-1]] = 255
    # the rule's full stroke: the opened mask loses its rounded ends and ragged edges
    r = max(2, round(0.12 * line_height))
    grown = cv2.dilate(mask, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return cv2.bitwise_and(grown, ink), boxes, own


def _overlap(a: Box, b: Box) -> int:
    w = min(a.right, b.right) - max(a.x, b.x)
    h = min(a.bottom, b.bottom) - max(a.y, b.y)
    return w * h if w > 0 and h > 0 else 0


def _near(a: Box, b: Box, gap: float) -> bool:
    return (a.x - gap <= b.right and b.x - gap <= a.right and a.y - gap <= b.bottom and b.y - gap <= a.bottom)


def _merge(boxes: list[Box], gap: float) -> list[Box]:
    """Boxes that touch or lie within gap of each other, joined until none do."""
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[Box] = []
        for b in boxes:
            for i, o in enumerate(out):
                if _near(b, o, gap):
                    out[i] = o.union(b)
                    changed = True
                    break
            else:
                out.append(b)
        boxes = out
    return boxes


def _text_mask(shape, words: list[tuple[Box, str, float]], line_height: float, confidence: float = 0.6) -> np.ndarray:
    """Where the page holds well-read words: two or more letters, and either text height or three or
    more letters (a title's large type). A drop cap misread as one tall letter is not among them."""
    mask = np.zeros(shape, np.uint8)
    for b, t, c in words:
        letters = sum(ch.isalpha() for ch in t)
        if c >= confidence and letters >= 2 and (b.h <= 1.5 * line_height or letters >= 3):
            mask[b.y:b.bottom, b.x:b.right] = 255
    return mask


def _inside(stat, box: Box) -> bool:
    x, y, w, h, _ = stat
    return x >= box.x and y >= box.y and x + w <= box.right and y + h <= box.bottom


def _in_text(stat, text: np.ndarray) -> bool:
    x, y, w, h, _ = stat
    return bool(text[y + h // 2, x + w // 2])


def _with_ends(ornament: Box, stats: np.ndarray, text: np.ndarray, line_height: float) -> Box:
    """The ornament with the pieces of it that thin or broken strokes left apart, level with it."""
    x, y, w, h = stats[1:, 0], stats[1:, 1], stats[1:, 2], stats[1:, 3]
    pieces = stats[1:][(w >= END_WIDTH * line_height) & (h >= END_HEIGHT * line_height)]
    changed = True
    while changed:
        changed = False
        for piece in pieces:
            x, y, w, h, _ = piece
            near = x <= ornament.right + END_GAP * line_height and x + w >= ornament.x - END_GAP * line_height
            level = min(y + h, ornament.bottom) - max(y, ornament.y) >= 0.7 * h
            if near and level and not _inside(piece, ornament) and not _in_text(piece, text):
                ornament, changed = ornament.union(_box(x, y, w, h)), True
    return ornament


def _well_read(words: list[tuple[Box, str, float]], box: Box) -> int:
    """How many words read well stand in the box, for the most part."""
    return sum(1 for b, t, c in words if c >= 0.6 and sum(ch.isalpha() for ch in t) >= 2
               and _overlap(b, box) >= 0.5 * b.w * b.h)


def _is_picture(ornament: Box, shape: tuple[int, int], words: list[tuple[Box, str, float]], line_height: float) -> bool:
    height, width = shape
    if min(ornament.w, ornament.h) < PICTURE * line_height:
        return False
    if (ornament.x < PICTURE_EDGE * width or ornament.right > (1 - PICTURE_EDGE) * width
            or ornament.y < PICTURE_EDGE * height or ornament.bottom > (1 - PICTURE_EDGE) * height):
        return False
    return _well_read(words, ornament) <= PICTURE_WORDS


def _in_frame(ornament: Box, rules: list[Box], shape: tuple[int, int], line_height: float) -> bool:
    """The ornament is a corner of the frame around the page: an upright and a level line of the frame end in it. (A
    line between two columns runs past the pictures in them; the edge of the scan beside a picture is one line.)"""
    m, (height, width) = line_height, shape
    left, top, right, bottom = ornament.x - m, ornament.y - m, ornament.right + m, ornament.bottom + m
    upright = any(r.h > WHOLE * height and left <= r.x and r.right <= right
                  and (top <= r.y <= bottom or top <= r.bottom <= bottom) for r in rules)
    level = any(r.w > WHOLE * width and top <= r.y and r.bottom <= bottom
                and (left <= r.x <= right or left <= r.right <= right) for r in rules)
    return upright and level


def _beside_text(box: Box, core: Box, lines: list[Box]) -> Box:
    """The box, which grew from the picture in it (core), cut back to where the lines of text around the core begin."""
    left, top, right, bottom = box.x, box.y, box.right, box.bottom
    for ln in lines:
        if not _overlap(ln, Box(left, top, right - left, bottom - top)) or _overlap(ln, core):
            continue
        # of the cuts that leave the line out, the one that takes least of the box
        cuts = []
        if ln.bottom <= core.y:
            cuts.append(((ln.bottom - top) * (right - left), (left, ln.bottom, right, bottom)))
        if ln.y >= core.bottom:
            cuts.append(((bottom - ln.y) * (right - left), (left, top, right, ln.y)))
        if ln.right <= core.x:
            cuts.append(((ln.right - left) * (bottom - top), (ln.right, top, right, bottom)))
        if ln.x >= core.right:
            cuts.append(((right - ln.x) * (bottom - top), (left, top, ln.x, bottom)))
        if cuts:
            left, top, right, bottom = min(cuts)[1]
    return Box(left, top, right - left, bottom - top)


def _pictures(ornaments: list[Box], ink: np.ndarray, text: np.ndarray, words: list[tuple[Box, str, float]],
              lines: list[Box], rules: list[Box], line_height: float) -> list[Box]:
    """The pictures among the ornaments, each with the dots, lines and frame around it: ink that is no text and
    lies within a line height of the rest, up to the next line of text (`lines`)."""
    found = [b for b in ornaments if _is_picture(b, ink.shape, words, line_height)
             and not _in_frame(b, rules, ink.shape, line_height)]
    if not found:
        return []
    k = max(3, round(line_height)) | 1
    free = cv2.bitwise_and(ink, cv2.bitwise_not(text))
    for ln in lines:
        if not any(_overlap(ln, b) for b in found):
            free[ln.y:ln.bottom, ln.x:ln.right] = 0
    for r in rules:  # the frame around the page is no part of a picture in it
        if r.h > WHOLE * ink.shape[0]:
            free[r.y:r.bottom, r.x:r.right] = 0
    near = cv2.dilate(free, np.ones((k, k), np.uint8))  # pieces a line height apart touch
    _, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    grown = []
    for b in found:
        own = np.bincount(labels[b.y:b.bottom, b.x:b.right].ravel())
        own[0] = 0
        x, y, w, h, _ = stats[int(own.argmax())]
        whole = b.union(_box(x + k // 2, y + k // 2, w - 2 * (k // 2), h - 2 * (k // 2)))
        whole = _beside_text(whole, b, lines)
        grown.append(whole if _is_picture(whole, ink.shape, words, line_height) else b)
    return _merge(grown, 0)


def _is_letter(blob: Box, words: list[tuple[Box, str, float]]) -> bool:
    """Whether a blob in a line of text is a large letter of it, by the words in its row. An ornament that was read as
    letters makes its line as tall as itself; the words beside it are small."""
    beside = [b for b, t, _ in words if sum(map(str.isalpha, t)) >= 2 and _overlap(b, blob) < 0.5 * b.w * b.h
              and blob.y <= b.y + b.h / 2 <= blob.bottom]
    return len(beside) >= 2 and blob.h <= LARGE_LETTER * float(np.median([b.h for b in beside]))


def find_decoration(bilevel: np.ndarray, line_height: float, words: list[tuple[Box, str, float]],
                    lines: list[tuple[Box, int]] = ()) -> Decoration:
    """Rules, ornaments and drop caps on a page.

    bilevel: the page in black (0) and white (255); line_height: the median height of its text lines in
    pixels; words: every word read on the page as (box, text, confidence), which tells text from
    decoration: ink mostly inside well-read words is text; lines: every line read as (box, number of
    words): a blob inside a line of three or more words may be a large letter of that line (handwriting).
    """
    ink = np.where(bilevel < 128, 255, 0).astype(np.uint8)
    rule_mask, rules, strokes = find_strokes(ink, line_height)
    rest = cv2.bitwise_and(ink, cv2.bitwise_not(rule_mask))
    text = _text_mask(ink.shape, words, line_height)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    big, ids = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (h >= BIG * line_height or (w >= BIG_WIDE * line_height and h >= 1.2 * line_height)):
            continue
        if min(w, h) < SLIVER * line_height:
            continue
        if x == 0 or y == 0 or x + w == ink.shape[1] or y + h == ink.shape[0]:
            continue  # it runs off the scan: the table under the book, the gutter's shadow
        own = labels[y:y + h, x:x + w] == i
        if np.count_nonzero(text[y:y + h, x:x + w][own]) >= TEXT_SHARE * area:
            continue
        big.append(_box(x, y, w, h))
        ids.append(i)
    blobs = _merge(big, MERGE * line_height)
    caps, ornaments = [], []
    for blob in blobs:
        if max(blob.w, blob.h) < MIN_ORNAMENT * line_height:
            continue
        top, cap = _split_cap(blob, line_height, words, rest, rule_mask)
        if cap is None and any(n >= 3 and _overlap(b, blob) >= 0.6 * blob.w * blob.h for b, n in lines) \
                and _is_letter(blob, words):
            continue
        if top is not None:
            ornaments.append(top)
        if cap is not None:
            caps.append(cap)
        elif top is None:
            ornaments.append(blob)
    shown = np.zeros(n, bool)
    shown[[i for i in ids if any(_inside(stats[i], b) for b in caps + ornaments)]] = True
    own = shown[labels]
    # rubrics are often read with less confidence; but so is an ornament, as a word that would hide it
    real = [(b, t, c) for b, t, c in words
            if np.count_nonzero(own[b.y:b.bottom, b.x:b.right]) < MISREAD * max(np.count_nonzero(ink[b.y:b.bottom, b.x:b.right]), 1)]
    text = _text_mask(ink.shape, real, line_height, confidence=0.3)
    ornaments = _merge([_with_ends(b, stats, text, line_height) for b in ornaments], MERGE * line_height)
    for b in caps + ornaments:  # the blob's ink, and small pieces inside it that are not text
        if b.w > WHOLE * ink.shape[1] and b.h > WHOLE * ink.shape[0]:
            continue
        for i in np.unique(labels[b.y:b.bottom, b.x:b.right]):
            if i and _inside(stats[i], b) and not _in_text(stats[i], text):
                shown[i] = True
    mask = np.where(shown[labels], 255, rule_mask).astype(np.uint8)
    read = [b for b, n in lines if n >= 2 and (text[b.y:b.bottom, b.x:b.right].mean() > 127 or _well_read(real, b))]
    pictures = _pictures(ornaments, ink, text, real, read, rules, line_height)
    caps = [c for c in caps if not any(_overlap(c, b) >= 0.5 * c.w * c.h for b in pictures)]
    printed = _text_mask(ink.shape, words, line_height) if pictures else text  # shading is read as words too, but badly
    for b in pictures:
        area = slice(b.y, b.bottom), slice(b.x, b.right)
        mask[area] |= cv2.bitwise_and(ink[area], cv2.bitwise_not(printed[area]))
    return Decoration(rules=rules, strokes=strokes, ornaments=ornaments, caps=caps, pictures=pictures, mask=mask)


def _rows_beside(blob: Box, line_height: float, ink: np.ndarray) -> list[tuple[int, int]]:
    """Rows of ink just right of a blob, as (top, bottom) in page pixels: the lines of text a drop cap
    stands beside. Read from the ink, not the words: Tesseract often swallows the cap's first word."""
    x0, x1 = blob.right + round(0.15 * line_height), min(blob.right + round(4 * line_height), ink.shape[1])
    y0, y1 = max(blob.y - round(0.4 * line_height), 0), min(blob.bottom + round(0.2 * line_height), ink.shape[0])
    if x1 - x0 < line_height:
        return []
    profile = np.count_nonzero(ink[y0:y1, x0:x1], axis=1).astype(float)
    k = max(1, round(0.1 * line_height))
    profile = np.convolve(profile, np.ones(k) / k, mode="same")
    if profile.max() < 0.05 * (x1 - x0):
        return []
    # a row is where the ink is dense (the letters' bodies); the thin bands between rows, where only
    # ascenders and descenders reach, split them even in close-set text
    inked = profile >= 0.3 * profile.max()
    runs, start = [], None
    for y, on in enumerate([*inked, False]):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if runs and start - runs[-1][1] < 0.1 * line_height:
                runs[-1] = (runs[-1][0], y)
            else:
                runs.append((start, y))
            start = None
    return [(y0 + a, y0 + b) for a, b in runs if b - a >= 0.25 * line_height]


def _rule_left(blob: Box, x: int, rule_mask: np.ndarray) -> bool:
    """A vertical rule stands between page column x and the blob, beside most of the blob's height."""
    if blob.x <= x:
        return False
    band = rule_mask[blob.y:blob.bottom, x:blob.x]
    return bool(band.size) and int(np.count_nonzero(band, axis=0).max()) >= 0.6 * blob.h


def _split_cap(blob: Box, line_height: float, words, ink: np.ndarray,
               rule_mask: np.ndarray) -> tuple[Box | None, Box | None]:
    """(ornament above, drop cap) in a blob: a fleuron printed on the line above an initial often
    touches it. The blob is cut at a narrow waist when the part below is a drop cap by itself."""
    rows = np.count_nonzero(ink[blob.y:blob.bottom, blob.x:blob.right], axis=1)
    highest = min(blob.h - round(BIG * line_height), round(PICTURE * line_height))  # no fleuron is as tall as a picture
    for y in range(round(0.8 * line_height), highest + 1):
        if rows[y] > 0.08 * blob.w:
            continue
        lower = Box(blob.x, blob.y + y, blob.w, blob.h - y)
        if _is_cap(lower, line_height, words, ink, rule_mask):
            return Box(blob.x, blob.y, blob.w, y), lower
    return None, blob if _is_cap(blob, line_height, words, ink, rule_mask) else None


def _is_cap(blob: Box, line_height: float, words: list[tuple[Box, str, float]], ink: np.ndarray,
            rule_mask: np.ndarray) -> bool:
    """A drop cap: a letter-shaped blob two or more lines tall, whose top is level with the first of two
    or more rows of text starting just to its right, with no text to its left in the same column."""
    if not (BIG * line_height <= blob.h <= CAP_MAX * line_height):
        return False
    if not (CAP_ASPECT[0] <= blob.w / blob.h <= CAP_ASPECT[1]):
        return False
    # it stands at the column's edge: a line above or below it starts where it does (an ornament
    # in a frame's corner juts out past the column)
    aligned = [b for b, t, c in words if abs(b.x - blob.x) <= 0.8 * line_height and b.h <= 1.5 * line_height
               and any(ch.isalpha() for ch in t) and (blob.y - 4 * line_height <= b.bottom <= blob.y
                                                       or blob.bottom <= b.y <= blob.bottom + 4 * line_height)]
    if not aligned:
        return False
    rows = _rows_beside(blob, line_height, ink)
    if len(rows) < 2 or rows[0][0] > blob.y + 0.8 * line_height or rows[-1][1] - rows[0][0] > blob.h + 1.5 * line_height:
        return False
    left = [b for b, t, c in words if b.y < blob.bottom - 0.3 * line_height and b.bottom > blob.y + 0.3 * line_height
            and b.right <= blob.x and blob.x - b.right <= line_height and c >= 0.6
            and sum(ch.isalpha() for ch in t) >= 2 and not _rule_left(blob, b.right, rule_mask)]
    return not left
