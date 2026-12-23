"""Footnotes under a column, moved behind the page's other columns.

Print sets a footnote under the column that refers to it; the text goes on in the next column. A thin line with
smaller type below it shows where footnotes may begin (ruled_columns.py), but newspapers have such lines between
articles. A footnote also begins with its mark: only then do the blocks below the line move. One that goes on from the
page before has none, but the page's own notes follow it, each with its raised mark at the beginning of a line."""

from __future__ import annotations

import re

from cassiodorus.shared.model import Box, Line, RegionType, find_enclosing_box
from .ruled_columns import PagePart

# A footnote mark: 1, 2), (3), *, **, †, a)
FOOTNOTE_MARK_PATTERN = re.compile(r"[(\[]?(\d{1,2}|[*†‡§¹²³⁴⁵⁶⁷⁸⁹]{1,3})[)\].]?|[(\[]?[a-z][)\]]")
# share of a line's height a short word ends above the words after it: a mark, whatever was read
MIN_MARK_RAISE_SHARE = 0.2
MIN_LETTER_SHARE = 0.6  # share of a footnote's first line that is letters: a table's row holds numbers

Block = tuple[Box, RegionType, list[Line]]


def move_footnotes_last(part_reads: list[tuple[PagePart, list[Block]]]) -> list[Block]:
    """The blocks of a page's parts, in reading order, with the footnotes under columns that stand side by side
    behind the last of these columns."""
    ordered_blocks: list[Block] = []
    waiting_notes: list[Block] = []
    last_part: PagePart | None = None
    for part, blocks in part_reads:
        is_beside_last = last_part is not None and (part.after or part.before) \
            and min(part.box.bottom, last_part.box.bottom) > max(part.box.y, last_part.box.y)
        if not is_beside_last:
            ordered_blocks += waiting_notes
            waiting_notes = []
        text, notes = _split_footnotes(part, blocks)
        ordered_blocks += text
        waiting_notes += notes
        last_part = part
    return ordered_blocks + waiting_notes


def _split_footnotes(part: PagePart, blocks: list[Block]) -> tuple[list[Block], list[Block]]:
    """A column's blocks: its text, and its footnotes."""
    lines = sorted((line for _, _, found in blocks for line in found), key=lambda line: line.box.y)
    for row in part.footnote_rows:
        below = [line for line in lines if line.box.y + line.box.h / 2 > row]
        if (below and (_is_footnote_start(below[0]) or any(_is_footnote_start(line, is_raised_only=True)
                                                           for line in below[1:]))):
            break
    else:
        return blocks, []
    text, notes = [], []
    for box, region_type, block_lines in blocks:
        above = [line for line in block_lines if line.box.y + line.box.h / 2 <= row]
        under = [line for line in block_lines if line.box.y + line.box.h / 2 > row]
        if above and under:
            text.append((find_enclosing_box([line.box for line in above]), region_type, above))
            notes.append((find_enclosing_box([line.box for line in under]), region_type, under))
        else:
            (text if above else notes).append((box, region_type, block_lines))
    return text, notes


def _is_footnote_start(line: Line, is_raised_only: bool = False) -> bool:
    """Whether the line begins with a footnote's mark; is_raised_only: only one that stands higher than the words after
    it."""
    words = [w for w in line.words if w.text.strip()]
    if len(words) < 2:
        return False
    first, rest = words[0], words[1:4]
    is_raised = len(first.text) <= 2 and any(c.isalnum() for c in first.text) \
        and first.box.bottom <= min(w.box.bottom for w in rest) - MIN_MARK_RAISE_SHARE * line.box.h
    text = "".join(w.text for w in words[1:])
    return ((is_raised or not is_raised_only and FOOTNOTE_MARK_PATTERN.fullmatch(first.text) is not None)
            and sum(c.isalpha() for c in text) >= MIN_LETTER_SHARE * len(text))
