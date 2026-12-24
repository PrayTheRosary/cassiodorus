"""Blocks that only the second reader can read: those that the first one was unsure of, and that are kept as images.

Good print is among them: page numbers between dashes ("— 14 —"), headings in capitals, short running titles. The second
reader sees the whole page and tells print from dirt: on dev, what it reads with a confidence of MIN_TEXT_CONFIDENCE or
more is what the page says, and ornaments and the edges of leaves stay far below. Its text has no places for the
letters, so words are put where wide gaps of the ink part them and leave each about its width, and letters share their
word evenly; stage
4 finds their exact edges.

The second reader reads one line at a time: of a block of several rows it is asked for each (stacked_rows.py), but for
those that another block has already.

A block may also be a strip that cuts through another block's letters. The second reader then reads the whole letters,
which that other block has already: a block whose ink goes on beyond it stays an image.

So does handwriting, which this reader reads with confidence: a signature below a decree, an engraver's name under a
plate. Its letters are joined, and printed ones stand apart. Of 113 lines of ten letters or more that the second reader
read alone, these two have 0.41 and 0.29 pieces of ink a letter, and print has 0.53 and up."""

from __future__ import annotations

import unicodedata
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Box, Glyph, Line, Region, Word
from cassiodorus.shared.text.writing_systems import split_graphemes

from cassiodorus.stages.special_blocks.stacked_rows import find_stacked_rows

# mean confidence of a block's letters at which it is text (dev: 62 blocks of 179, all print but two)
MIN_TEXT_CONFIDENCE = 0.9
MIN_SINGLE_LETTER_CONFIDENCE = 0.95  # ...of a single letter, which a speck is easily taken for
MIN_LINE_CONFIDENCE = 0.75  # ...and of each of its lines
# line heights of a block that may be one line, when the first reader found none in it
MIN_MAX_BLOCK_HEIGHT_LINE_HEIGHTS = 0.4, 4.0
MIN_FREE_ROW_SHARE = 0.5  # share of a row's ink that nobody holds, for the row to be asked for
MIN_OVERHANG_LINE_HEIGHTS = 0.2  # line heights by which a piece of ink goes on outside a block that cuts through it
MIN_CUT_INK_SHARE = 0.5  # share of a block's ink in such pieces at which it is a strip of something else
# pieces of ink a letter under which a block is handwriting, told by so many letters and more (a few printed ones may
# touch), and the height of a piece that counts: no dot or accent
MAX_JOINED_PIECES_PER_LETTER, MIN_LETTERS_TO_TELL_WRITING, MIN_PIECE_HEIGHT_LINE_HEIGHTS = 0.47, 10, 0.25
WORD_SPACE_LETTER_WIDTHS = 0.5  # width of the space between two words, in usual letters
# how much a gap as wide as a letter speaks for a space, against a word's being wider than its letters
WORD_GAP_WEIGHT = 3.0
# how much ink as wide as a letter behind the last word, which is no word's, speaks against it
LEFT_OUT_INK_WEIGHT = 1.0
# widths of a letter that are tried, as shares of what fills the line
TRIED_LETTER_WIDTH_SHARES = 1.0, 0.85, 0.72, 0.61, 0.52
# line heights that a usual letter takes up at least: a longer reading is of more than the block
MIN_LETTER_WIDTH_LINE_HEIGHTS = 0.22


def fill_unread_block(region: Region, first_reading: Region | None, lines: list[Line],
                      second_readings: dict[str, tuple[str, list[float]]],
                      ink: np.ndarray, free_ink: np.ndarray, line_height: float, fit_line) -> Region | None:
    """The block as text by the second reader's readings of its lines, or None where it stays an image.

    region: the block as the page keeps it; first_reading: as the first reader read it, if it did; lines: those asked
    for;
    ink: the page's; free_ink: that which nobody holds; fitted(line, text, confidences): the line with the text in the
    first reading's places; None if it is another."""
    readings = [second_readings.get(ln.id, ("", [])) for ln in lines]
    if (not lines or not is_sure(readings) or _has_cut_letters(ink, region.box, line_height)
            or _is_joined_writing(lines, readings, ink, line_height)):
        return None
    new_lines = []
    for line, (text, confidences) in zip(lines, readings):
        new_line = fit_line(line, text, confidences) if line.words else None
        new_line = (
            new_line
            or place_words_by_ink(line, text, confidences, free_ink, line_height)
            or place_words_by_ink(line, text, confidences, ink, line_height)
        )
        if new_line is None:
            return None
        new_lines.append(new_line)
    letter_confidences = [c for _, confidences in readings for c in confidences]
    return replace(first_reading or region, lines=new_lines, fallback_image=None, fallback_reason="",
                   confidence=sum(letter_confidences) / len(letter_confidences))


def is_sure(readings: list[tuple[str, list[float]]]) -> bool:
    """Whether the second reader's lines of a block are print that it knows."""
    text = "".join(t for t, _ in readings)
    letter_confidences = [c for _, confidences in readings for c in confidences]
    letter_count = sum(c.isalnum() for c in text)
    if not letter_count or not letter_confidences or not _is_latin(text):
        return False
    return (sum(letter_confidences) / len(letter_confidences) >= (MIN_TEXT_CONFIDENCE
                                                                  if letter_count > 1 else MIN_SINGLE_LETTER_CONFIDENCE)
            and all(confidences and sum(confidences) / len(confidences) >= MIN_LINE_CONFIDENCE
                    for _, confidences in readings))


def place_words_by_ink(line: Line, text: str, confidences: list[float], ink: np.ndarray,
                       line_height: float) -> Line | None:
    """The line with the second reader's words, placed by the ink; None when there is no ink for so many letters."""
    words, word_confidences = [], []
    start = 0
    for word in text.split():
        start = text.index(word, start)
        words.append(split_graphemes(unicodedata.normalize("NFC", word)))
        word_confidences.append(confidences[start:start + len(word)] or [0.0])
        start += len(word)
    if not words or sum(map(_estimate_word_width, words)) * MIN_LETTER_WIDTH_LINE_HEIGHTS * line_height > line.box.w:
        return None
    word_boxes = _find_word_boxes(ink, line.box, words)
    if not word_boxes:
        return None
    placed_words = []
    for letters, letter_confidences, box in zip(words, word_confidences, word_boxes):
        confidence = sum(letter_confidences) / len(letter_confidences)
        edges = [box.x + box.w * i // len(letters) for i in range(len(letters) + 1)]
        glyphs = [Glyph(c, Box(a, box.y, max(b - a, 1), box.h), confidence)
                  for c, a, b in zip(letters, edges, edges[1:])]
        placed_words.append(Word("".join(letters), box, confidence, glyphs=glyphs))
    return replace(line, words=placed_words)


def select_lines_to_ask(region: Region, first_reading: Region | None, line_height: float, ink: np.ndarray | None = None,
                        free_ink: np.ndarray | None = None) -> list[Line]:
    """The lines of a block kept as an image that the second reader is asked for: the first reading's, or else the whole
    block as one; each row by itself where several stand in one line's box.

    ink: the page's; free_ink: that which nobody holds."""
    lines = [ln for ln in first_reading.lines if ln.words and not ln.turned] if first_reading is not None else []
    low, high = MIN_MAX_BLOCK_HEIGHT_LINE_HEIGHTS
    if not lines and low * line_height <= region.box.h <= high * line_height and region.box.w >= low * line_height:
        lines = [Line(f"{region.id}-l0", region.box, [])]
    if ink is None or free_ink is None:
        return lines
    return [row for line in lines for row in _split_into_rows(line, ink, free_ink, line_height)]


def is_unread(region: Region) -> bool:
    """Whether a block of text is kept as an image because nobody read it, or not with enough confidence."""
    return region.type in TEXT_REGIONS and region.fallback_image == "" and not region.lines


def estimate_line_width(text: str) -> float:
    """About how wide a line is, in usual letters."""
    words = [split_graphemes(w) for w in text.split()]
    return sum(map(_estimate_word_width, words)) + WORD_SPACE_LETTER_WIDTHS * (len(words) - 1)


def _split_into_rows(line: Line, ink: np.ndarray, free_ink: np.ndarray, line_height: float) -> list[Line]:
    """The rows of print in a line's box that nobody holds; the line itself if it is a single one."""
    box = line.box
    rows = find_stacked_rows(ink[box.y:box.bottom, box.x:box.right], line_height)
    if len(rows) < 2:
        return [line]
    row_lines = []
    for row_idx, (top, bottom) in enumerate(rows):
        row_area = slice(box.y + top, box.y + bottom), slice(box.x, box.right)
        is_free = free_ink[row_area].sum() >= MIN_FREE_ROW_SHARE * ink[row_area].sum()
        if is_free and bottom - top >= MIN_MAX_BLOCK_HEIGHT_LINE_HEIGHTS[0] * line_height:
            row_lines.append(Line(f"{line.id}-row{row_idx}", Box(box.x, box.y + top, box.w, bottom - top), []))
    return row_lines


def _has_cut_letters(ink: np.ndarray, box: Box, line_height: float) -> bool:
    """Whether most of a block's ink belongs to pieces that go on outside it."""
    margin = max(2, round(line_height))
    x0, y0 = max(box.x - margin, 0), max(box.y - margin, 0)
    around = ink[y0:box.bottom + margin, x0:box.right + margin].astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(around, connectivity=8)
    block_labels = labels[box.y - y0:box.bottom - y0, box.x - x0:box.right - x0]
    ink_counts = np.bincount(block_labels.ravel(), minlength=len(stats))
    ink_counts[0] = 0
    min_overhang = MIN_OVERHANG_LINE_HEIGHTS * line_height
    left, top = stats[:, 0] + x0, stats[:, 1] + y0
    is_beyond = ((left < box.x - min_overhang) | (top < box.y - min_overhang)
                 | (left + stats[:, 2] > box.right + min_overhang)
                 | (top + stats[:, 3] > box.bottom + min_overhang))
    return ink_counts[is_beyond].sum() >= MIN_CUT_INK_SHARE * max(ink_counts.sum(), 1)


def _is_joined_writing(lines: list[Line], readings: list[tuple[str, list[float]]], ink: np.ndarray,
                       line_height: float) -> bool:
    """Whether a block has far fewer pieces of ink than letters, as handwriting does."""
    letter_count = sum(c.isalnum() for text, _ in readings for c in text)
    if letter_count < MIN_LETTERS_TO_TELL_WRITING:
        return False
    piece_count = 0
    for box in (line.box for line in lines):
        line_ink = ink[max(box.y, 0):box.bottom, max(box.x, 0):box.right].astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(line_ink, connectivity=8)
        piece_count += int((stats[1:, cv2.CC_STAT_HEIGHT] >= MIN_PIECE_HEIGHT_LINE_HEIGHTS * line_height).sum())
    return piece_count < MAX_JOINED_PIECES_PER_LETTER * letter_count


def _find_word_boxes(ink: np.ndarray, box: Box, words: list[list[str]]) -> list[Box]:
    """A box for each word, parted at gaps of the ink; by their letters where the ink has too few gaps."""
    block_ink = ink[box.y:box.bottom, box.x:box.right]
    inked_columns = np.flatnonzero(block_ink.any(axis=0))
    if not len(inked_columns):
        return []
    gap_indices = np.flatnonzero(np.diff(inked_columns) > 1)
    gaps = np.stack([inked_columns[gap_indices] + 1, inked_columns[gap_indices + 1]], axis=1)
    spans = []
    if len(gaps) >= len(words) - 1:
        word_widths = [_estimate_word_width(w) for w in words]
        start = int(inked_columns[0])
        end = int(inked_columns[-1]) + 1
        letter_width = (end - start) / (sum(word_widths) + WORD_SPACE_LETTER_WIDTHS * (len(word_widths) - 1))
        fits = [_fit_word_spans(gaps, start, end, word_widths, letter_width * share)
                for share in TRIED_LETTER_WIDTH_SHARES]
        _, spans = min(fits, key=lambda way: way[0])
    if not spans:
        edges = inked_columns[0] + np.cumsum([0,
                                              *map(len, words)]) * (inked_columns[-1] + 1
                                                                    - inked_columns[0]) // sum(map(len, words))
        spans = list(zip(edges[:-1], edges[1:]))
    boxes = []
    for left, right in ((box.x + a, box.x + b) for a, b in spans):
        inked_rows = np.flatnonzero(ink[box.y:box.bottom, left:right].any(axis=1))
        top, bottom = (int(inked_rows[0]), int(inked_rows[-1]) + 1) if len(inked_rows) else (0, box.h)
        boxes.append(Box(int(left), box.y + top, max(int(right - left), 1), bottom - top))
    return boxes


def _fit_word_spans(gaps: np.ndarray, start: int, end: int, word_widths: list[float], letter_width: float
                    ) -> tuple[float, list[tuple[int, int]]]:
    """The spans of words of these widths, in usual letters of `letter_width` pixels, in ink from start to end: parted
    at gaps (rows of their first and last blank column) that are wide and leave each word about its width. Ink after the
    last word may be left out. Also how badly they fit."""
    starts, ends = np.array([start, *gaps[:, 1]], float), np.array([*gaps[:, 0], end], float)  # of the pieces of ink
    gap_prizes = np.concatenate([[0.0], WORD_GAP_WEIGHT * np.minimum((gaps[:, 1] - gaps[:, 0]) / letter_width, 1.0)])
    piece_count = len(starts)
    start_costs, first_pieces_by_word = np.where(np.arange(piece_count) == 0, 0.0, np.inf), []
    for word_width in word_widths:
        span_widths = (ends[None, :] - starts[:,
                                              # from the piece a word starts with to the one it ends with
                                              None]) / letter_width
        costs = start_costs[:, None] - gap_prizes[:, None] + (span_widths - word_width) ** 2 / word_width
        costs[np.tril_indices(piece_count, -1)] = np.inf
        first_pieces_by_word.append(costs.argmin(axis=0))
        end_costs = costs.min(axis=0)
        start_costs = np.concatenate([[np.inf], end_costs[:-1]])  # the next word starts with the piece after
    ink_after = np.cumsum((ends - starts)[::-1])[::-1] - (ends - starts)  # width of the ink behind each piece
    end_costs = end_costs + LEFT_OUT_INK_WEIGHT * ink_after / letter_width
    last_piece = int(np.argmin(end_costs))
    misfit, word_spans = float(end_costs[last_piece]), []
    if not np.isfinite(misfit):
        return misfit, []
    for first_pieces in reversed(first_pieces_by_word):
        first_piece = int(first_pieces[last_piece])
        word_spans.append((int(starts[first_piece]), int(ends[last_piece])))
        last_piece = first_piece - 1
    return misfit, word_spans[::-1]


def _is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return all(unicodedata.name(c, "").startswith("LATIN") for c in letters)


def _estimate_word_width(letters: list[str]) -> float:
    """About how wide a word is, in usual letters."""
    return sum(0.55 if c[0] in "iljftrſ1.,:;!'’-()" else 1.5 if c[0] in "mwæœMWÆŒ" or c[0].isupper() else 1.0
               for c in letters)
