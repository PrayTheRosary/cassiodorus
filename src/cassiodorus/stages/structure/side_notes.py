"""Side notes: short notes printed in the margin beside the paragraph they belong to, as in statutes and histories.

Layout puts them after all of the page's text, or anywhere among it. Each is typed as marginalia and read just before
the paragraph it stands beside, which is where transcriptions put it.
"""

from __future__ import annotations

from dataclasses import replace
from statistics import median

from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Page, Region, RegionType

NARROW = 0.35  # a side note is at most this share of the widest text region's width
WIDE = 0.6  # ...and regions at least this share of it make up the text column
CLEAR = 0.5  # line heights of white between column and note: the torn-off end of a text line stands closer
MIN_LETTERS = 3  # verse numbers and specks are not notes...
LETTERS = 0.6  # ...and this share of a note's characters are letters
MAX_SHARE = 0.4  # notes hold at most this share of the page's text; beyond it, they are a column or a table


def _side_notes(regions: list[Region]) -> list[Region]:
    """The regions that stand wholly beside the text column, level with it."""
    if len(regions) < 2:
        return []
    widest = max(r.box.w for r in regions)
    column = [r for r in regions if r.box.w >= WIDE * widest]
    left, right = min(r.box.x for r in column), max(r.box.right for r in column)
    top, bottom = min(r.box.y for r in column), max(r.box.bottom for r in column)
    gap = CLEAR * median(ln.box.h for r in column for ln in r.lines)
    notes = []
    for r in regions:
        beside = r.box.x >= right + gap or r.box.right <= left - gap
        level = top - gap <= r.box.y < bottom
        printed = [c for ln in r.lines for c in ln.text if not c.isspace()]
        letters = sum(c.isalpha() for c in printed)
        if (r.table is None and beside and level and r.box.w <= NARROW * widest
                and letters >= max(MIN_LETTERS, LETTERS * len(printed))):
            notes.append(r)
    chars = sum(len(ln.text) for r in regions for ln in r.lines)
    return notes if sum(len(ln.text) for r in notes for ln in r.lines) <= MAX_SHARE * chars else []


def _beside(note: Region, others: list[Region]) -> int:
    """The place in `others` (in reading order) of the first region that reaches below the note's first line."""
    middle = note.lines[0].box.y + note.lines[0].box.h // 2
    return next((i for i, r in enumerate(others) if r.box.y <= middle < r.box.bottom),
                next((i for i, r in enumerate(others) if r.box.y > middle), len(others)))


def place_side_notes(page: Page) -> tuple[Page, int]:
    """The page with its side notes typed and in reading order; and how many there are."""
    text = [r for r in page.regions if r.type in TEXT_REGIONS and r.type not in FURNITURE and r.lines
            and r.fallback_image is None]
    notes = _side_notes(text)
    if not notes:
        return page, 0
    ids, wanted = {r.id for r in notes}, {r.id for r in text}
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    others = [r for r in ordered if r.id in wanted and r.id not in ids]
    before: dict[str, list[Region]] = {}
    last: list[Region] = []
    for note in sorted(notes, key=lambda r: r.box.y):
        i = _beside(note, others)
        (before.setdefault(others[i].id, []) if i < len(others) else last).append(replace(note, type=RegionType.MARGINALIA))
    regions = []
    for r in ordered:
        if r.id not in ids:
            regions += [*before.get(r.id, []), r]
    tail = next((i for i, r in enumerate(regions) if r.type in FURNITURE and i > 0 and regions[i - 1].type not in FURNITURE),
                len(regions))
    regions[tail:tail] = last
    return replace(page, regions=[replace(r, reading_order=i) for i, r in enumerate(regions)]), len(notes)
