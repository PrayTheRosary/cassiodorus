"""Columns that go on past what interrupts them.

Layout reads a page in columns by sections: where a figure cuts one column, it reads what stands above the figure in all
columns, then what stands below. That is right when everything below is new; but often the text of each column just goes
on ("...one of the two parts en-", figure, "ters. One therefore uses..."). The page does not show which it is, the text
does: at a joint of two blocks that belong together a hyphen is followed by a small letter, best by the rest of a word
("Ste-", "fan"), and a full stop is not. So two sections become one, read column by column, when their joints fit
clearly better that way."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise

from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Box, Page, Region

LINES, LETTERS = 2, 40  # a block with this many lines and letters is running text, whose joints count; others are
# headings, captions, and the words in a drawing
SHARED = 0.5  # blocks that share this much of the narrower one's width stand in one column
BESIDE = 0.1  # ...and those that share at most this much stand in two
HYPHENS = "-\u2e17\u00ac="
ENDS = ".!?:"
CLOSING = " \"'\u201c\u201d\u201e\u2018\u2019\u00ab\u00bb\u2039\u203a)]"
WORD_START, WORD_END = re.compile(r"^\W*([^\W\d_]+)"), re.compile(r"[^\W\d_]+$")
GAIN = 2  # by how much the joints of the columns as wholes fit better, at least

Known = Callable[[str], bool]


def _shared(a: Box, b: Box) -> float:
    return (min(a.right, b.right) - max(a.x, b.x)) / max(min(a.w, b.w), 1)


def _is_running(region: Region) -> bool:
    return (region.type in TEXT_REGIONS and region.type not in FURNITURE and region.fallback_image is None
            and region.table is None and len(region.lines) >= LINES
            and sum(c.isalpha() for ln in region.lines for c in ln.text) >= LETTERS)


def _columns(blocks: list[Box]) -> tuple[list[tuple[int, int]], list[Box]]:
    """The page's columns from left to right, and the blocks that run across more than one."""
    across = [b for b in blocks
              if any(_shared(c, d) <= BESIDE and min(_shared(b, c), _shared(b, d)) >= SHARED and b.w > max(c.w, d.w)
                     for c in blocks for d in blocks)]
    columns: list[tuple[int, int]] = []
    for b in sorted((b for b in blocks if b not in across), key=lambda b: -b.w):
        for i, (left, right) in enumerate(columns):
            if _shared(b, Box(left, 0, right - left, 1)) >= SHARED:
                columns[i] = min(left, b.x), max(right, b.right)
                break
        else:
            columns.append((b.x, b.right))
    return sorted(columns), across


def _joint(before: Region, after: Region, known: Known) -> int:
    """How well the text of one block goes on in another."""
    end = before.lines[-1].text.rstrip(CLOSING)
    start = after.lines[0].text
    first = next((c for c in start if c.isalnum()), "")
    if not end or not first:
        return 0
    if end[-1] in HYPHENS:
        if not first.islower():
            return -2
        halves = WORD_END.search(end.rstrip(HYPHENS)), WORD_START.search(start)
        return 3 if all(halves) and known(halves[0][0] + halves[1][1]) else 1
    if end[-1] in ENDS:
        return -1 if first.islower() else 0
    return 1 if first.islower() else 0


def _fit(regions: list[Region], known: Known) -> int:
    return sum(_joint(a, b, known) for a, b in pairwise(r for r in regions if _is_running(r)))


def _sections(regions: list[Region], place: dict[str, int]) -> list[list[Region]]:
    """The blocks in their order, parted where it returns to a column farther left."""
    out: list[list[Region]] = [[]]
    last = -1
    for region in regions:
        if _is_running(region):
            if place[region.id] < last:
                out.append([])
            last = place[region.id]
        out[-1].append(region)
    return out


def _joined(regions: list[Region], place: dict[str, int], known: Known) -> list[Region]:
    """The blocks between two that run across the page, with sections joined where the text goes on."""
    sections = _sections(regions, place)
    while len(sections) > 1:
        now = _fit([r for s in sections for r in s], known)
        best, at, whole = GAIN, None, []
        for i, (a, b) in enumerate(pairwise(sections)):
            both = sorted(a + b, key=lambda r: (place[r.id], r.box.y))
            gain = _fit([r for s in [*sections[:i], both, *sections[i + 2:]] for r in s], known) - now
            if gain >= best and (at is None or gain > best):
                best, at, whole = gain, i, both
        if at is None:
            break
        sections[at:at + 2] = [whole]
    return [r for s in sections for r in s]


def join_columns(page: Page, known: Known = lambda word: False) -> tuple[Page, int]:
    """The page with columns read on past a figure or a heading where their text goes on, and how many blocks moved.
    known: whether a word is one of the book's languages."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    body = [r for r in ordered if r.type not in FURNITURE and r.reading_order is not None]
    columns, across = _columns([r.box for r in body if _is_running(r)])
    if len(columns) < 2:
        return page, 0

    def column(b: Box) -> int:
        shares = [min(right, b.right) - max(left, b.x) for left, right in columns]
        return shares.index(max(shares))

    place = {r.id: column(r.box) for r in body}
    new: list[Region] = []
    part: list[Region] = []
    for region in body:
        if _is_running(region) and region.box in across:
            new += [*_joined(part, place, known), region]
            part = []
        else:
            part.append(region)
    new += _joined(part, place, known)
    moved = sum(a is not b for a, b in zip(body, new))
    if not moved:
        return page, 0
    places = iter(new)
    regions = [next(places) if r.type not in FURNITURE and r.reading_order is not None else r for r in ordered]
    return replace(page, regions=[replace(r, reading_order=i) if r.reading_order is not None else r
                                  for i, r in enumerate(regions)]), moved
