"""The letters that stand alone in a table's column of letters, which both readers take for others.

A calendar has a column of the week's letters, A b c d e f g, one to a row. Without a word around it a "g" of an old
type looks like an "8" or a "B", and a PDF that stores one picture for many letters may show an "e" for a "c"
(stages/ingest/reused_letters.py): on 37 pages of a breviary 68 of about 450 were wrong.

- An "8" that hangs below the line that its row stands on is a "g". A foot below the line alone would not do, for
  figures of the old style stand a little off it in some books (up to 0.23 of their height in 64 training books), nor
  would the column alone.
- Where a column goes through the week, the letters above and below one say which it is. It is changed only for a letter
  that is taken for that one: any other mistake is the printer's, and stays."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import replace

from cassiodorus.shared.model import Book, Line, Region, Word

log = logging.getLogger(__name__)
EIGHT, HANGING_LETTER = "8", "g"
WEEK_LETTERS = "Abcdefg"
WEEK_MISREADINGS = {"c": "e", "e": "c", "g": "8Bp"}  # what the readers make of a letter of the week
MIN_WEEK_ORDER_SHARE = 0.5  # share of a column's neighbours that follow each other in the week for it to go through it
MIN_LETTERS_IN_COLUMN = 5  # entries of one letter that a column of letters has, at least...
MIN_LETTER_ENTRY_SHARE = 0.6  # ...and their share of its entries
MIN_FOOT_BELOW_LINE_SHARE = 0.1  # share of its height by which an "8" that is a "g" hangs below its line
ENTRY_PUNCTUATION = ".,"


def read_letter_columns(book: Book) -> Book:
    """The book with the letters of its tables' columns of letters read as such."""
    pages, changed_count = [], 0
    for page in book.pages:
        letters_by_line = {id(ln): letter for region in page.regions for ln, letter in _find_misread_letters(region)}
        changed_count += len(letters_by_line)
        pages.append(replace(page, regions=[_correct_region(r, letters_by_line) for r in page.regions])
                     if letters_by_line else page)
    if not changed_count:
        return book
    log.info("first read: %d letters corrected in columns of letters", changed_count)
    return replace(book, pages=pages)


def _find_misread_letters(region: Region) -> Iterator[tuple[Line, str]]:
    """The lines of a table that hold another letter than was read, and that letter."""
    if region.table is None:
        return
    lines_by_id = {ln.id: ln for ln in region.lines}
    lines_by_column: dict[int, list[Line]] = {}
    for cell in region.table.cells:
        if cell.columns == 1:
            lines_by_column.setdefault(cell.column, []).extend(
                lines_by_id[i] for i in cell.line_ids if i in lines_by_id and lines_by_id[i].words)
    for lines in lines_by_column.values():
        letter_count = sum(len(entry := _strip_entry(ln)) == 1 and entry.isalpha() for ln in lines)
        if letter_count >= max(MIN_LETTERS_IN_COLUMN, MIN_LETTER_ENTRY_SHARE * len(lines)):
            entries = [_strip_entry(ln) for ln in lines]
            letters = [HANGING_LETTER if entry == EIGHT and _is_hanging(ln) else entry
                       for ln, entry in zip(lines, entries)]
            yield from ((ln, letter) for ln, entry, letter in zip(lines, entries, _follow_week(letters))
                        if letter != entry)


def _follow_week(letters: list[str]) -> list[str]:
    """A column's letters, those that were misread put right by their neighbours if it goes through the week."""
    ordered_count = sum(b == _step_in_week(a, 1) for a, b in zip(letters, letters[1:]))
    if ordered_count < MIN_WEEK_ORDER_SHARE * (len(letters) - 1):
        return letters
    followed = []
    for letter_idx, letter in enumerate(letters):
        expected = {_step_in_week(letters[i], step) for i, step in ((letter_idx - 1, 1), (letter_idx + 1, -1))
                    if 0 <= i < len(letters)} - {None}
        week_letter = expected.pop() if len(expected) == 1 else None
        followed.append(week_letter if week_letter and letter in tuple(WEEK_MISREADINGS.get(week_letter, ""))
                        else letter)
    return followed


def _step_in_week(letter: str, step: int) -> str | None:
    """The letter so many days after this one; None for what is no letter of the week."""
    if len(letter) != 1 or letter not in WEEK_LETTERS:
        return None
    return WEEK_LETTERS[(WEEK_LETTERS.index(letter) + step) % len(WEEK_LETTERS)]


def _correct_region(region: Region, letters_by_line: dict[int, str]) -> Region:
    return replace(region, lines=[replace(ln, words=[_replace_letter(ln.words[0], letters_by_line[id(ln)])])
                                  if id(ln) in letters_by_line else ln for ln in region.lines])


def _replace_letter(word: Word, letter: str) -> Word:
    misread = word.text.strip(ENTRY_PUNCTUATION)
    glyphs = [replace(g, text=g.text.replace(misread, letter)) for g in word.glyphs]
    return replace(word, text=word.text.replace(misread, letter), glyphs=glyphs, first=None)


def _strip_entry(line: Line) -> str:
    return line.words[0].text.strip(ENTRY_PUNCTUATION) if len(line.words) == 1 else ""


def _is_hanging(line: Line) -> bool:
    box = next((g.box for g in line.words[0].glyphs if g.text == EIGHT), line.words[0].box)
    return (line.baseline is not None
            and box.bottom - line.baseline.interpolate_y(box.x) >= MIN_FOOT_BELOW_LINE_SHARE * box.h)
