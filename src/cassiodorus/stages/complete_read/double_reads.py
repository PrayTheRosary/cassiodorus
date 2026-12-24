"""Words that were read twice, at one place, so that the book would have them one over the other.

Beside a picture or a drop cap the areas of letters that are read alone overlap, and each reading brings the lines
that both areas have; the second reader finishes a line that a line of its own goes on with. Of two words at one place
that read alike, the one in the longer line stays. Within a line, a word goes when it is an end of the one it stands on
("Dómine," and "e,"). Words that read differently are left alone: they may both be printed, in boxes that are wrong.

Nor is a line kept that was read out of the tops of another line's letters: its area was cut too low, and the ascenders,
accents and dots in it read as "aefa" or ". . . r."."""

from __future__ import annotations

import difflib
from dataclasses import replace
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Line, Page, Region, Word, find_enclosing_box

MIN_SHARED_WIDTH_SHARE = 0.5  # share of the narrower word's width in the other, for them to be at one place...
MAX_ROW_OFFSET_SHARE = 0.35  # ...and share of the lower one's height between their middles, at most
MIN_ALIKE_LETTER_SHARE = 0.6  # share of letters that two reads of one word have in common

MIN_SLIVER_IN_LINE_SHARE = 0.3  # share of a sliver's words that lies in the words of the line it was read out of
MAX_SLIVER_HEIGHT_RATIO = 0.3  # a line this low, beside the page's usual one, is a sliver, for no print is...
MAX_LOW_LINE_HEIGHT_RATIO = 0.75  # ...and one this low, when its ink is of letters that reach out of it:
MIN_SLIVER_INK_SHARE = 0.5  # share of its ink in such letters...
MAX_LETTER_IN_SLIVER_SHARE = 0.6  # ...and share of each one's own ink that lies in the line, at most
MIN_LINES_FOR_USUAL_HEIGHT = 5


def drop_double_reads(book: Book, root: Path) -> tuple[Book, dict[tuple[int, str], str], list[Flag]]:
    """The book with each word once; which line, by page and id, has the words of a line that is gone; and a flag for
    each page that says how many words went. root: the folder that the pages' images are in."""
    pages, flags = [], []
    line_heirs: dict[tuple[int, str], str] = {}
    for page in book.pages:
        doubled_words = _find_doubled_words(page) | _find_slivers(page, root)
        if doubled_words:
            page, page_heirs = _drop_words(page, doubled_words)
            line_heirs.update(((page.index, line_id), heir_id) for line_id, heir_id in page_heirs.items())
            flags.append(Flag(page.index, f"{len(doubled_words)} words read twice, kept once"))
        pages.append(page)
    return replace(book, pages=pages), line_heirs, flags


def _find_doubled_words(page: Page) -> dict[int, str]:
    """The words, by identity, that a longer line has as well, or a longer word of their line; each with that line's
    id."""
    lines = [line for region in page.regions if _has_loose_lines(region) for line in region.lines if not line.turned]
    letter_counts = {id(line): sum(c.isalnum() for c in line.text) for line in lines}
    rows = sorted(((word, line) for line in lines for word in line.words if _to_letters(word)),
                  key=lambda entry: entry[0].box.y)
    doubled_words: dict[int, str] = {}
    for entry_idx, (word, line) in enumerate(rows):
        for other_word, other_line in rows[entry_idx + 1:]:
            if other_word.box.y > word.box.bottom:
                break
            if not _is_read_twice(word, other_word):
                continue
            if other_line is line:
                piece, whole = sorted((word, other_word), key=lambda w: (len(w.text), w.confidence))
                if id(whole) not in doubled_words and (_to_letters(whole).startswith(_to_letters(piece))
                                                       or _to_letters(whole).endswith(_to_letters(piece))):
                    doubled_words[id(piece)] = line.id
                continue
            (shorter_line, lost_word), (longer_line, kept_word) = sorted(
                ((line, word), (other_line, other_word)), key=lambda pair: letter_counts[id(pair[0])])
            if id(kept_word) not in doubled_words:
                doubled_words[id(lost_word)] = longer_line.id
    return doubled_words


def _find_slivers(page: Page, root: Path) -> dict[int, str]:
    """The words, by identity, of lines read out of the tops of another line's letters, each with that line's id."""
    lines = [line for region in page.regions if _has_loose_lines(region) for line in region.lines
             if line.words and not line.turned]
    if len(lines) < MIN_LINES_FOR_USUAL_HEIGHT:
        return {}
    usual_height = median(line.box.h for line in lines)
    slivers, low_lines = [], []
    for line in lines:
        if line.box.h <= MAX_LOW_LINE_HEIGHT_RATIO * usual_height:
            holder = _find_holder(line, lines)
            if holder is not None:
                is_sliver = line.box.h <= MAX_SLIVER_HEIGHT_RATIO * usual_height
                (slivers if is_sliver else low_lines).append((line, holder))
    bilevel = (cv2.imread(str(root / page.images.bilevel), cv2.IMREAD_GRAYSCALE)
               if low_lines and page.images.bilevel else None)
    if bilevel is not None:
        _, labels, stats, _ = cv2.connectedComponentsWithStats((bilevel < 128).view(np.uint8), connectivity=8)
        slivers += [(line, holder) for line, holder in low_lines
                    if _has_ink_of_taller_letters(line, labels, stats[:, cv2.CC_STAT_AREA])]
    return {id(word): holder.id for line, holder in slivers for word in line.words}


def _find_holder(line: Line, lines: list[Line]) -> Line | None:
    """The other line, not lower than this one, whose words hold the most of this one's, if they hold enough."""
    area = sum(word.box.w * word.box.h for word in line.words)
    held_area, holder = max(((sum(_measure_shared_area(word, other_word) for word in line.words
                                  for other_word in other.words), other)
                             for other in lines if other is not line and other.box.h >= line.box.h
                             and other.box.y < line.box.bottom and other.box.bottom > line.box.y),
                            key=lambda pair: pair[0], default=(0, None))
    return holder if held_area >= MIN_SLIVER_IN_LINE_SHARE * max(area, 1) else None


def _has_ink_of_taller_letters(line: Line, labels: np.ndarray, piece_inks: np.ndarray) -> bool:
    """Whether most ink in a line's box belongs to letters that are there with a part of theirs only."""
    box = line.box
    piece_idxs, inks = np.unique(labels[max(box.y, 0):box.bottom, max(box.x, 0):box.right], return_counts=True)
    is_ink = piece_idxs > 0
    piece_idxs, inks = piece_idxs[is_ink], inks[is_ink]
    is_cut = inks <= MAX_LETTER_IN_SLIVER_SHARE * piece_inks[piece_idxs]
    return bool(inks.sum()) and inks[is_cut].sum() >= MIN_SLIVER_INK_SHARE * inks.sum()


def _drop_words(page: Page, doubled_words: dict[int, str]) -> tuple[Page, dict[str, str]]:
    """The page without these words, nor lines and blocks that had no others; the lines that have a lost line's."""
    regions, line_heirs = [], {}
    for region in page.regions:
        lines = []
        for line in region.lines:
            words = [word for word in line.words if id(word) not in doubled_words]
            if len(words) == len(line.words):
                lines.append(line)
            elif words:
                lines.append(replace(line, words=words, box=find_enclosing_box([word.box for word in words])))
            else:
                line_heirs[line.id] = doubled_words[id(line.words[0])]
        if lines or not region.lines:
            regions.append(replace(region, lines=lines))
    return replace(page, regions=regions), line_heirs


def _has_loose_lines(region: Region) -> bool:
    """Whether a block is text whose lines stand for themselves; a table's belong to its cells."""
    return region.type in TEXT_REGIONS and region.fallback_image is None and region.table is None


def _is_read_twice(word: Word, other_word: Word) -> bool:
    """Whether two words are one print: at one place, and alike or one a part of the other."""
    box, other_box = word.box, other_word.box
    shared_width = min(box.right, other_box.right) - max(box.x, other_box.x)
    row_offset = abs(box.y + box.h / 2 - other_box.y - other_box.h / 2)
    if (shared_width < MIN_SHARED_WIDTH_SHARE * min(box.w, other_box.w)
            or row_offset > MAX_ROW_OFFSET_SHARE * min(box.h, other_box.h)):
        return False
    letters, other_letters = _to_letters(word), _to_letters(other_word)
    return (letters in other_letters or other_letters in letters
            or difflib.SequenceMatcher(None, letters, other_letters,
                                       autojunk=False).ratio() >= MIN_ALIKE_LETTER_SHARE)


def _measure_shared_area(word: Word, other_word: Word) -> int:
    box, other_box = word.box, other_word.box
    width = min(box.right, other_box.right) - max(box.x, other_box.x)
    height = min(box.bottom, other_box.bottom) - max(box.y, other_box.y)
    return width * height if width > 0 and height > 0 else 0


def _to_letters(word: Word) -> str:
    return "".join(c for c in word.text.casefold() if c.isalnum())
