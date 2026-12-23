"""Footnotes under a column, moved behind the page's other columns.

Print sets a footnote under the column that refers to it; the text goes on in the next column. A thin line with
smaller type below it shows where footnotes may begin (ruled_columns.py), but newspapers have such lines between
articles. A footnote also begins with its mark: only then do the blocks below the line move. One that goes on from the
page before has none, but the page's own notes follow it, each with its raised mark at the beginning of a line."""

from __future__ import annotations

import re

from cassiodorus.shared.model import Box, Line, RegionType, enclosing
from .ruled_columns import Part

# A footnote mark: 1, 2), (3), *, **, †, a)
MARK = re.compile(r"[(\[]?(\d{1,2}|[*†‡§¹²³⁴⁵⁶⁷⁸⁹]{1,3})[)\].]?|[(\[]?[a-z][)\]]")
RAISED = 0.2  # share of a line's height a short word ends above the words after it: a mark, whatever was read
LETTERS = 0.6  # share of a footnote's first line that is letters: a table's row holds numbers

Block = tuple[Box, RegionType, list[Line]]


def _begins_footnote(line: Line, raised: bool = False) -> bool:
    """Whether the line begins with a footnote's mark; raised: only one that stands higher than the words after it."""
    words = [w for w in line.words if w.text.strip()]
    if len(words) < 2:
        return False
    first, rest = words[0], words[1:4]
    high = len(first.text) <= 2 and any(c.isalnum() for c in first.text) \
        and first.box.bottom <= min(w.box.bottom for w in rest) - RAISED * line.box.h
    text = "".join(w.text for w in words[1:])
    return ((high or not raised and MARK.fullmatch(first.text) is not None)
            and sum(c.isalpha() for c in text) >= LETTERS * len(text))


def _parted(part: Part, blocks: list[Block]) -> tuple[list[Block], list[Block]]:
    """A column's blocks: its text, and its footnotes."""
    lines = sorted((line for _, _, found in blocks for line in found), key=lambda line: line.box.y)
    for row in part.feet:
        below = [line for line in lines if line.box.y + line.box.h / 2 > row]
        if below and (_begins_footnote(below[0]) or any(_begins_footnote(line, raised=True) for line in below[1:])):
            break
    else:
        return blocks, []
    text, notes = [], []
    for box, rtype, found in blocks:
        above = [line for line in found if line.box.y + line.box.h / 2 <= row]
        under = [line for line in found if line.box.y + line.box.h / 2 > row]
        if above and under:
            text.append((enclosing([line.box for line in above]), rtype, above))
            notes.append((enclosing([line.box for line in under]), rtype, under))
        else:
            (text if above else notes).append((box, rtype, found))
    return text, notes


def footnotes_last(read: list[tuple[Part, list[Block]]]) -> list[Block]:
    """The blocks of a page's parts, in reading order, with the footnotes under columns that stand side by side
    behind the last of these columns."""
    out: list[Block] = []
    waiting: list[Block] = []
    last: Part | None = None
    for part, blocks in read:
        beside = last is not None and (part.after or part.before) \
            and min(part.box.bottom, last.box.bottom) > max(part.box.y, last.box.y)
        if not beside:
            out += waiting
            waiting = []
        text, notes = _parted(part, blocks)
        out += text
        waiting += notes
        last = part
    return out + waiting
