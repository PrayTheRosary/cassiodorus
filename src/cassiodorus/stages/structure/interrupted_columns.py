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

from cassiodorus.shared.model import FURNITURE_REGIONS, TEXT_REGIONS, Box, Page, Region

# a block with this many lines and letters is running text, whose joints count; others are
MIN_RUNNING_TEXT_LINES, MIN_RUNNING_TEXT_LETTERS = 2, 40
# headings, captions, and the words in a drawing
MIN_SAME_COLUMN_SHARE = 0.5  # blocks that share this much of the narrower one's width stand in one column
MAX_OTHER_COLUMN_SHARE = 0.1  # ...and those that share at most this much stand in two
HYPHENS = "-\u2e17\u00ac="
SENTENCE_ENDS = ".!?:"
CLOSING_CHARACTERS = " \"'\u201c\u201d\u201e\u2018\u2019\u00ab\u00bb\u2039\u203a)]"
WORD_START_PATTERN, WORD_END_PATTERN = re.compile(r"^\W*([^\W\d_]+)"), re.compile(r"[^\W\d_]+$")
MIN_FIT_GAIN = 2  # by how much the joints of the columns as wholes fit better, at least

KnownWordTest = Callable[[str], bool]


def join_columns(page: Page, is_known: KnownWordTest = lambda word: False) -> tuple[Page, int]:
    """The page with columns read on past a figure or a heading where their text goes on, and how many blocks moved.
    is_known: whether a word is one of the book's languages."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    body = [r for r in ordered if r.type not in FURNITURE_REGIONS and r.reading_order is not None]
    columns, crossing_blocks = _find_columns([r.box for r in body if _is_running(r)])
    if len(columns) < 2:
        return page, 0

    def find_column(b: Box) -> int:
        shares = [min(right, b.right) - max(left, b.x) for left, right in columns]
        return shares.index(max(shares))

    column_by_id = {r.id: find_column(r.box) for r in body}
    reordered: list[Region] = []
    pending: list[Region] = []
    for region in body:
        if _is_running(region) and region.box in crossing_blocks:
            reordered += [*_join_sections(pending, column_by_id, is_known), region]
            pending = []
        else:
            pending.append(region)
    reordered += _join_sections(pending, column_by_id, is_known)
    moved_count = sum(a is not b for a, b in zip(body, reordered))
    if not moved_count:
        return page, 0
    next_blocks = iter(reordered)
    regions = [next(next_blocks) if r.type not in FURNITURE_REGIONS and r.reading_order is not None else r
               for r in ordered]
    return replace(page, regions=[replace(r, reading_order=i) if r.reading_order is not None else r
                                  for i, r in enumerate(regions)]), moved_count


def _find_columns(blocks: list[Box]) -> tuple[list[tuple[int, int]], list[Box]]:
    """The page's columns from left to right, and the blocks that run across more than one."""
    crossing_blocks = [b for b in blocks
                       if any(_measure_width_overlap(c, d) <= MAX_OTHER_COLUMN_SHARE
                              and min(_measure_width_overlap(b, c),
                                      _measure_width_overlap(b, d)) >= MIN_SAME_COLUMN_SHARE and b.w > max(c.w, d.w)
                              for c in blocks for d in blocks)]
    columns: list[tuple[int, int]] = []
    for block in sorted((b for b in blocks if b not in crossing_blocks), key=lambda b: -b.w):
        for i, (left, right) in enumerate(columns):
            if _measure_width_overlap(block, Box(left, 0, right - left, 1)) >= MIN_SAME_COLUMN_SHARE:
                columns[i] = min(left, block.x), max(right, block.right)
                break
        else:
            columns.append((block.x, block.right))
    return sorted(columns), crossing_blocks


def _join_sections(regions: list[Region], column_by_id: dict[str, int], is_known: KnownWordTest) -> list[Region]:
    """The blocks between two that run across the page, with sections joined where the text goes on."""
    sections = _split_sections(regions, column_by_id)
    while len(sections) > 1:
        current_score = _score_order([r for s in sections for r in s], is_known)
        best_gain, best_idx, best_section = MIN_FIT_GAIN, None, []
        for section_idx, (a, b) in enumerate(pairwise(sections)):
            merged = sorted(a + b, key=lambda r: (column_by_id[r.id], r.box.y))
            gain = _score_order([r for s in [*sections[:section_idx], merged, *sections[section_idx + 2:]] for r in s],
                                is_known) - current_score
            if gain >= best_gain and (best_idx is None or gain > best_gain):
                best_gain, best_idx, best_section = gain, section_idx, merged
        if best_idx is None:
            break
        sections[best_idx:best_idx + 2] = [best_section]
    return [r for s in sections for r in s]


def _split_sections(regions: list[Region], column_by_id: dict[str, int]) -> list[list[Region]]:
    """The blocks in their order, parted where it returns to a column farther left."""
    sections: list[list[Region]] = [[]]
    last_column = -1
    for region in regions:
        if _is_running(region):
            if column_by_id[region.id] < last_column:
                sections.append([])
            last_column = column_by_id[region.id]
        sections[-1].append(region)
    return sections


def _score_order(regions: list[Region], is_known: KnownWordTest) -> int:
    return sum(_score_joint(a, b, is_known) for a, b in pairwise(r for r in regions if _is_running(r)))


def _score_joint(before: Region, after: Region, is_known: KnownWordTest) -> int:
    """How well the text of one block goes on in another."""
    end_text = before.lines[-1].text.rstrip(CLOSING_CHARACTERS)
    start_text = after.lines[0].text
    first_letter = next((c for c in start_text if c.isalnum()), "")
    if not end_text or not first_letter:
        return 0
    if end_text[-1] in HYPHENS:
        if not first_letter.islower():
            return -2
        halves = WORD_END_PATTERN.search(end_text.rstrip(HYPHENS)), WORD_START_PATTERN.search(start_text)
        return 3 if all(halves) and is_known(halves[0][0] + halves[1][1]) else 1
    if end_text[-1] in SENTENCE_ENDS:
        return -1 if first_letter.islower() else 0
    return 1 if first_letter.islower() else 0


def _measure_width_overlap(a: Box, b: Box) -> float:
    return (min(a.right, b.right) - max(a.x, b.x)) / max(min(a.w, b.w), 1)


def _is_running(region: Region) -> bool:
    return (region.type in TEXT_REGIONS and region.type not in FURNITURE_REGIONS and region.fallback_image is None
            and region.table is None and len(region.lines) >= MIN_RUNNING_TEXT_LINES
            and sum(c.isalpha() for ln in region.lines for c in ln.text) >= MIN_RUNNING_TEXT_LETTERS)
