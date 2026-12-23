"""Blocks read with little confidence: text when their words are words, a picture otherwise.

A recognizer is unsure of good print too, when the type is unlike what it was trained on: headings, rubrics, short
lines. On dev, one letter in five is wrong in such blocks, but the errors are not spread evenly. Where the
book or its languages know most of the words, the text is right; elsewhere a picture serves the reader better."""

from __future__ import annotations

import re
from collections.abc import Container
from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Book, Region
from .find_initials import fold

LEAST = 0.45  # confidence under which a block is a picture whatever was read (dev: a third of the letters wrong or more)
KNOWN = 0.8  # share of a block's letters in known words at which it is text (dev: 20 blocks, one of them bad; 9% of the
# letters wrong. At 0.7: 29 blocks, two bad, 16%. Reading the blocks again with other models brought no more good ones)
LETTERS = 6  # letters a block has at least: a short word is easily found in noise
LONG = 20  # letters from which chance matters less, and speckled print spoils a few words of any paragraph:
KNOWN_LONG = 0.65  # the share for those (dev: none of the blocks it adds is bad; from 0.6 bad ones come in)
STRANGE = 1 / 3  # a line with a smaller share is no text: a staff of music or an ornament, read as letters
STRANGE_LINES = 0.1  # share of a long block's lines that may be so; a block with more stays a picture, music and all
SURE = 0.8  # confidence at which a word read elsewhere in the book counts as one of its words
WORD = re.compile(r"[^\W\d_]{3,}")


def _book_words(book: Book) -> set[str]:
    return {fold(m) for page in book.pages for region in page.regions if region.type in TEXT_REGIONS
            for line in region.lines for w in line.words if w.confidence >= SURE for m in WORD.findall(w.text)}


def is_text(region: Region, known: Container[str]) -> bool:
    """Whether most of the block's letters stand in known words (folded, see initials.fold)."""
    lines = [" ".join(w.text for w in line.words) for line in region.lines]
    letters = [sum(c.isalnum() for c in line) for line in lines]
    found = [sum(len(m) for m in WORD.findall(line) if fold(m) in known) for line in lines]  # letters in known words
    strange = sum(f < STRANGE * n or not n for f, n in zip(found, letters))
    if sum(letters) >= LONG and sum(found) >= KNOWN_LONG * sum(letters) and strange <= STRANGE_LINES * len(lines):
        return True
    return sum(letters) >= LETTERS and sum(found) >= KNOWN * sum(letters)


def settle(book: Book, doubtful: dict[str, Region], lexicons: list[frozenset[str]]) -> tuple[Book, set[str]]:
    """The book with those of the doubtful blocks (by id, as they were read) that are text in the place of their
    pictures, and their ids."""
    if not doubtful:
        return book, set()
    known = _book_words(book).union(*({fold(w) for w in lexicon} for lexicon in lexicons))
    kept = {i for i, region in doubtful.items() if is_text(region, known)}
    pages = [replace(page, regions=[doubtful[r.id] if r.id in kept else r for r in page.regions])
             if any(r.id in kept for r in page.regions) else page for page in book.pages]
    return replace(book, pages=pages), kept
