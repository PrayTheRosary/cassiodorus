"""Blocks that only the second reader can read: those that the first one was unsure of, and that are kept as images.

Good print is among them: page numbers between dashes ("— 14 —"), headings in capitals, short running titles. The second
reader sees the whole page and tells print from dirt: on dev, what it reads with a confidence of SURE or more is what
the page says, and ornaments and the edges of leaves stay far below. Its text has no places for the letters, so words
are put where wide gaps of the ink part them and leave each about its width, and letters share their word evenly; stage
4 finds their exact edges.

A block may also be a strip that cuts through another block's letters. The second reader then reads the whole letters,
which that other block has already: a block whose ink goes on beyond it stays an image."""

from __future__ import annotations

import unicodedata
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Box, Glyph, Line, Page, Region, Word
from cassiodorus.shared.text.writing_systems import graphemes

SURE = 0.9  # mean confidence of a block's letters at which it is text (dev: 62 blocks of 179, all print but two)
SURE_ALONE = 0.95  # ...of a single letter, which a speck is easily taken for
LOWEST = 0.75  # ...and of each of its lines
HEIGHT = 0.4, 4.0  # line heights of a block that may be one line, when the first reader found none in it
BEYOND = 0.2  # line heights by which a piece of ink goes on outside a block that cuts through it
CUT = 0.5  # share of a block's ink in such pieces at which it is a strip of something else
SPACE = 0.5  # width of the space between two words, in usual letters
SPACED = 3.0  # how much a gap as wide as a letter speaks for a space, against a word's being wider than its letters
LEFT_OUT = 1.0  # how much ink as wide as a letter behind the last word, which is no word's, speaks against it
SCALES = 1.0, 0.85, 0.72, 0.61, 0.52  # widths of a letter that are tried, as shares of what fills the line
NARROW = 0.22  # line heights that a usual letter takes up at least: a longer reading is of more than the block


def lines_to_ask(region: Region, read: Region | None, line_height: float) -> list[Line]:
    """The lines of a block kept as an image that the second reader is asked for: the first reading's, or else the whole
    block as one."""
    lines = [ln for ln in read.lines if ln.words and not ln.turned] if read is not None else []
    if lines:
        return lines
    low, high = HEIGHT
    if low * line_height <= region.box.h <= high * line_height and region.box.w >= low * line_height:
        return [Line(f"{region.id}-l0", region.box, [])]
    return []


def is_unread(region: Region) -> bool:
    """Whether a block of text is kept as an image because nobody read it, or not with enough confidence."""
    return region.type in TEXT_REGIONS and region.fallback_image == "" and not region.lines


def _cuts_letters(ink: np.ndarray, box: Box, line_height: float) -> bool:
    """Whether most of a block's ink belongs to pieces that go on outside it."""
    margin = max(2, round(line_height))
    x0, y0 = max(box.x - margin, 0), max(box.y - margin, 0)
    around = ink[y0:box.bottom + margin, x0:box.right + margin].astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(around, connectivity=8)
    inside = labels[box.y - y0:box.bottom - y0, box.x - x0:box.right - x0]
    held = np.bincount(inside.ravel(), minlength=len(stats))
    held[0] = 0
    far = BEYOND * line_height
    left, top = stats[:, 0] + x0, stats[:, 1] + y0
    beyond = ((left < box.x - far) | (top < box.y - far) | (left + stats[:, 2] > box.right + far)
              | (top + stats[:, 3] > box.bottom + far))
    return held[beyond].sum() >= CUT * max(held.sum(), 1)


def _width(letters: list[str]) -> float:
    """About how wide a word is, in usual letters."""
    return sum(0.55 if c[0] in "iljftrſ1.,:;!'’-()" else 1.5 if c[0] in "mwæœMWÆŒ" or c[0].isupper() else 1.0
               for c in letters)


def usual_width(text: str) -> float:
    """About how wide a line is, in usual letters."""
    words = [graphemes(w) for w in text.split()]
    return sum(map(_width, words)) + SPACE * (len(words) - 1)


def _parted(gaps: np.ndarray, start: int, end: int, widths: list[float], unit: float
            ) -> tuple[float, list[tuple[int, int]]]:
    """The spans of words of these widths, in usual letters of `unit` pixels, in ink from start to end: parted at gaps
    (rows of their first and last blank column) that are wide and leave each word about its width. Ink after the last
    word may be left out. Also how badly they fit."""
    starts, ends = np.array([start, *gaps[:, 1]], float), np.array([*gaps[:, 0], end], float)  # of the pieces of ink
    prize = np.concatenate([[0.0], SPACED * np.minimum((gaps[:, 1] - gaps[:, 0]) / unit, 1.0)])
    count = len(starts)
    best, came = np.where(np.arange(count) == 0, 0.0, np.inf), []
    for width in widths:
        spans = (ends[None, :] - starts[:, None]) / unit  # from the piece a word starts with to the one it ends with
        cost = best[:, None] - prize[:, None] + (spans - width) ** 2 / width
        cost[np.tril_indices(count, -1)] = np.inf
        came.append(cost.argmin(axis=0))
        total = cost.min(axis=0)
        best = np.concatenate([[np.inf], total[:-1]])  # the next word starts with the piece after
    after = np.cumsum((ends - starts)[::-1])[::-1] - (ends - starts)  # width of the ink behind each piece
    total = total + LEFT_OUT * after / unit
    piece = int(np.argmin(total))
    worst, out = float(total[piece]), []
    if not np.isfinite(worst):
        return worst, []
    for before in reversed(came):
        first = int(before[piece])
        out.append((int(starts[first]), int(ends[piece])))
        piece = first - 1
    return worst, out[::-1]


def _word_boxes(ink: np.ndarray, box: Box, words: list[list[str]]) -> list[Box]:
    """A box for each word, parted at gaps of the ink; by their letters where the ink has too few gaps."""
    part = ink[box.y:box.bottom, box.x:box.right]
    columns = np.flatnonzero(part.any(axis=0))
    if not len(columns):
        return []
    at = np.flatnonzero(np.diff(columns) > 1)
    gaps = np.stack([columns[at] + 1, columns[at + 1]], axis=1)
    spans = []
    if len(gaps) >= len(words) - 1:
        widths, start, end = [_width(w) for w in words], int(columns[0]), int(columns[-1]) + 1
        unit = (end - start) / (sum(widths) + SPACE * (len(widths) - 1))
        ways = [_parted(gaps, start, end, widths, unit * share) for share in SCALES]
        _, spans = min(ways, key=lambda way: way[0])
    if not spans:
        edges = columns[0] + np.cumsum([0, *map(len, words)]) * (columns[-1] + 1 - columns[0]) // sum(map(len, words))
        spans = list(zip(edges[:-1], edges[1:]))
    out = []
    for a, b in ((box.x + a, box.x + b) for a, b in spans):
        rows = np.flatnonzero(ink[box.y:box.bottom, a:b].any(axis=1))
        top, bottom = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, box.h)
        out.append(Box(int(a), box.y + top, max(int(b - a), 1), bottom - top))
    return out


def _is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return all(unicodedata.name(c, "").startswith("LATIN") for c in letters)


def line_alone(line: Line, text: str, confidences: list[float], ink: np.ndarray, line_height: float) -> Line | None:
    """The line with the second reader's words, placed by the ink; None when there is no ink for so many letters."""
    words, sure = [], []
    start = 0
    for word in text.split():
        start = text.index(word, start)
        words.append(graphemes(unicodedata.normalize("NFC", word)))
        sure.append(confidences[start:start + len(word)] or [0.0])
        start += len(word)
    if not words or sum(map(_width, words)) * NARROW * line_height > line.box.w:
        return None
    boxes = _word_boxes(ink, line.box, words)
    if not boxes:
        return None
    out = []
    for letters, own, box in zip(words, sure, boxes):
        confidence = sum(own) / len(own)
        edges = [box.x + box.w * i // len(letters) for i in range(len(letters) + 1)]
        glyphs = [Glyph(c, Box(a, box.y, max(b - a, 1), box.h), confidence)
                  for c, a, b in zip(letters, edges, edges[1:])]
        out.append(Word("".join(letters), box, confidence, glyphs=glyphs))
    return replace(line, words=out)


def is_sure(readings: list[tuple[str, list[float]]]) -> bool:
    """Whether the second reader's lines of a block are print that it knows."""
    text = "".join(t for t, _ in readings)
    each = [c for _, confidences in readings for c in confidences]
    count = sum(c.isalnum() for c in text)
    if not count or not each or not _is_latin(text):
        return False
    return (sum(each) / len(each) >= (SURE if count > 1 else SURE_ALONE)
            and all(confidences and sum(confidences) / len(confidences) >= LOWEST for _, confidences in readings))


def read_alone(region: Region, read: Region | None, lines: list[Line], raw: dict[str, tuple[str, list[float]]],
               ink: np.ndarray, free: np.ndarray, line_height: float, fitted) -> Region | None:
    """The block as text by the second reader's readings of its lines, or None where it stays an image.

    region: the block as the page keeps it; read: as the first reader read it, if it did; lines: those asked for;
    ink: the page's; free: that which nobody holds; fitted(line, text, confidences): the line with the text in the
    first reading's places; None if it is another."""
    readings = [raw.get(ln.id, ("", [])) for ln in lines]
    if not lines or not is_sure(readings) or _cuts_letters(ink, region.box, line_height):
        return None
    out = []
    for line, (text, confidences) in zip(lines, readings):
        new = fitted(line, text, confidences) if line.words else None
        new = new or line_alone(line, text, confidences, free, line_height) or line_alone(line, text, confidences, ink,
                                                                                          line_height)
        if new is None:
            return None
        out.append(new)
    of = [c for _, confidences in readings for c in confidences]
    return replace(read or region, lines=out, fallback_image=None, fallback_reason="", confidence=sum(of) / len(of))
