"""Words that were read twice, at one place, so that the book would have them one over the other.

Beside a picture or a drop cap the areas of letters that are read alone overlap, and each reading brings the lines
that both areas have; the second reader finishes a line that a line of its own goes on with. Of two words at one place
that read alike, the one in the longer line stays. Within a line, a word goes when it is a piece of the one it stands on
("Dómine," and "e,"). Words that read differently are left alone: they may both be printed, in boxes that are wrong."""

from __future__ import annotations

import difflib
from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Line, Page, Region, Word, find_enclosing_box

MIN_SHARED_WIDTH_SHARE = 0.5  # share of the narrower word's width in the other, for them to be at one place...
MAX_ROW_OFFSET_SHARE = 0.35  # ...and share of the lower one's height between their middles, at most
MIN_ALIKE_LETTER_SHARE = 0.6  # share of letters that two reads of one word have in common


def drop_double_reads(book: Book) -> tuple[Book, dict[tuple[int, str], str], list[Flag]]:
    """The book with each word once; which line, by page and id, has the words of a line that is gone; and a flag for
    each page that says how many words went."""
    pages, flags = [], []
    line_heirs: dict[tuple[int, str], str] = {}
    for page in book.pages:
        doubled_words = _find_doubled_words(page)
        if doubled_words:
            page, page_heirs = _drop_words(page, doubled_words)
            line_heirs.update(((page.index, line_id), heir_id) for line_id, heir_id in page_heirs.items())
            flags.append(Flag(page.index, f"{len(doubled_words)} words read twice, kept once"))
        pages.append(page)
    return replace(book, pages=pages), line_heirs, flags


def _find_doubled_words(page: Page) -> dict[int, str]:
    """The words, by identity, that a longer line has as well, or a longer word of their own; each with that line's id."""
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
                if id(whole) not in doubled_words:
                    doubled_words[id(piece)] = line.id
                continue
            (shorter_line, lost_word), (longer_line, kept_word) = sorted(
                ((line, word), (other_line, other_word)), key=lambda pair: letter_counts[id(pair[0])])
            if id(kept_word) not in doubled_words:
                doubled_words[id(lost_word)] = longer_line.id
    return doubled_words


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


def _to_letters(word: Word) -> str:
    return "".join(c for c in word.text.casefold() if c.isalnum())
