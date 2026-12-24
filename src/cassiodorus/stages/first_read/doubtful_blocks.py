"""Blocks read with little confidence: text when their words are words, a picture otherwise.

A recognizer is unsure of good print too, when the type is unlike what it was trained on: headings, rubrics, short
lines. On dev, one letter in five is wrong in such blocks, but the errors are not spread evenly. Where the
book or its languages know most of the words, the text is right; elsewhere a picture serves the reader better."""

from __future__ import annotations

import re
from collections.abc import Container
from dataclasses import replace

from cassiodorus.shared.core.stage_sidecar import Sidecar
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Region
from cassiodorus.shared.model.book_json import build_regions_from_json, encode_book_json
from cassiodorus.shared.text.lexicon import fold_word

DOUBTFUL_BLOCKS = Sidecar(3, "first_read", "doubtful_blocks.json")  # what was read of the blocks kept as images
LOW_CONFIDENCE_REASON = "no backend read it with enough confidence"  # why a block that was not read is an image
# confidence under which a block is a picture whatever was read (dev: a third of the letters wrong or more)
MIN_DOUBTFUL_CONFIDENCE = 0.45
# share of a block's letters in known words at which it is text (dev: 20 blocks, one of them bad; 9% of the letters
# wrong. At 0.7: 29 blocks, two bad, 16%. Reading the blocks again with other models brought no more good ones)
MIN_KNOWN_LETTER_SHARE = 0.8
MIN_BLOCK_LETTERS = 6  # letters a block has at least: a short word is easily found in noise
# letters from which chance matters less, and speckled print spoils a few words of any paragraph:
MIN_LONG_BLOCK_LETTERS = 20
# the share for those (dev: none of the blocks it adds is bad; from 0.6 bad ones come in)
MIN_LONG_BLOCK_KNOWN_LETTER_SHARE = 0.65
# a line with a smaller share is no text: a staff of music or an ornament, read as letters
MIN_LINE_KNOWN_LETTER_SHARE = 1 / 3
# share of a long block's lines that may be so; a block with more stays a picture, music and all
MAX_STRANGE_LINE_SHARE = 0.1
MIN_BOOK_WORD_CONFIDENCE = 0.8  # confidence at which a word read elsewhere in the book counts as one of its words
WORD_PATTERN = re.compile(r"[^\W\d_]{3,}")


def settle_doubtful_blocks(book: Book, doubtful: dict[str, Region],
                           lexicons: list[frozenset[str]]) -> tuple[Book, set[str]]:
    """The book with those of the doubtful blocks (by id, as they were read) that are text in the place of their
    pictures, and their ids."""
    if not doubtful:
        return book, set()
    known_words = _collect_book_words(book).union(*({fold_word(w) for w in lexicon} for lexicon in lexicons))
    text_ids = {i for i, region in doubtful.items() if is_text(region, known_words)}
    pages = [replace(page, regions=[doubtful[r.id] if r.id in text_ids else r for r in page.regions])
             if any(r.id in text_ids for r in page.regions) else page for page in book.pages]
    return replace(book, pages=pages), text_ids


def write_doubtful_blocks(workspace: Workspace, doubtful: dict[str, Region]) -> None:
    DOUBTFUL_BLOCKS.write(workspace, encode_book_json(list(doubtful.values())))


def read_doubtful_blocks(workspace: Workspace) -> dict[str, Region]:
    """What the first reader read, too unsure, of the blocks that the book keeps as images, by region id."""
    return {region.id: region for region in build_regions_from_json(DOUBTFUL_BLOCKS.read(workspace))}


def is_text(region: Region, known_words: Container[str]) -> bool:
    """Whether most of the block's letters stand in known words (folded, see fold_word)."""
    line_texts = [" ".join(w.text for w in line.words) for line in region.lines]
    letter_counts = [sum(c.isalnum() for c in line) for line in line_texts]
    known_letter_counts = [sum(len(m) for m in WORD_PATTERN.findall(line) if fold_word(m) in known_words)
                           for line in line_texts]  # letters in known words
    strange_count = sum(f < MIN_LINE_KNOWN_LETTER_SHARE * n or not n
                        for f, n in zip(known_letter_counts, letter_counts))
    if (sum(letter_counts) >= MIN_LONG_BLOCK_LETTERS and sum(known_letter_counts) >= MIN_LONG_BLOCK_KNOWN_LETTER_SHARE
        * sum(letter_counts) and strange_count <= MAX_STRANGE_LINE_SHARE * len(line_texts)):
        return True
    return (sum(letter_counts) >= MIN_BLOCK_LETTERS
            and sum(known_letter_counts) >= MIN_KNOWN_LETTER_SHARE * sum(letter_counts))


def _collect_book_words(book: Book) -> set[str]:
    return {fold_word(m) for page in book.pages for region in page.regions if region.type in TEXT_REGIONS
            for line in region.lines for w in line.words if w.confidence >= MIN_BOOK_WORD_CONFIDENCE
            for m in WORD_PATTERN.findall(w.text)}
