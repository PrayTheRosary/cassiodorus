"""Side notes: short notes printed in the margin beside the paragraph they belong to, as in statutes and histories.

Layout puts them after all of the page's text, or anywhere among it. Each is typed as marginalia and read just before
the paragraph it stands beside, which is where transcriptions put it. A block of several paragraphs is cut in two
there: else the notes beside it would all be read before its first one.
"""

from __future__ import annotations

from dataclasses import replace
from statistics import median

from cassiodorus.shared.model import FURNITURE_REGIONS, TEXT_REGIONS, Page, Region, RegionType, find_enclosing_box

MAX_NOTE_WIDTH_SHARE = 0.35  # a side note is at most this share of the widest text region's width
MIN_COLUMN_WIDTH_SHARE = 0.6  # ...and regions at least this share of it make up the text column
# line heights of white between column and note: the torn-off end of a text line stands closer
MIN_NOTE_GAP_LINE_HEIGHTS = 0.5
MIN_NOTE_LETTERS = 3  # verse numbers and specks are not notes...
MIN_NOTE_LETTERS_SHARE = 0.6  # ...and this share of a note's characters are letters
MAX_NOTES_TEXT_SHARE = 0.4  # notes hold at most this share of the page's text; beyond it, they are a column or a table
# a line that starts this many line heights to the right of its block's margin begins a paragraph
MIN_INDENT_LINE_HEIGHTS = 0.7


def place_side_notes(page: Page) -> tuple[Page, int]:
    """The page with its side notes typed and in reading order; and how many there are."""
    text_regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.type not in FURNITURE_REGIONS and r.lines
                    and r.fallback_image is None]
    notes = _find_side_notes(text_regions)
    if not notes:
        return page, 0
    note_ids, text_ids = {r.id for r in notes}, {r.id for r in text_regions}
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    others = [r for r in ordered if r.id in text_ids and r.id not in note_ids]
    notes_before: dict[str, list[Region]] = {}
    last_notes: list[Region] = []
    for note in sorted(notes, key=lambda r: r.box.y):
        place = _find_place_beside(note, others)
        if place < len(others) and (line_idx := _find_paragraph_beside(note, others[place])):
            block = others[place]
            others[place:place + 1] = pieces = _cut_block(block, line_idx)
            block_idx = next(i for i, r in enumerate(ordered) if r.id == block.id)
            ordered[block_idx:block_idx + 1] = pieces
            place += 1
        (notes_before.setdefault(others[place].id, [])
         if place < len(others) else last_notes).append(replace(note, type=RegionType.MARGINALIA))
    regions = []
    for region in ordered:
        if region.id not in note_ids:
            regions += [*notes_before.get(region.id, []), region]
    tail_idx = next((i for i, r in enumerate(regions) if r.type in FURNITURE_REGIONS and i > 0
                     and regions[i - 1].type not in FURNITURE_REGIONS),
                    len(regions))
    regions[tail_idx:tail_idx] = last_notes
    return replace(page, regions=[replace(r, reading_order=i) for i, r in enumerate(regions)]), len(notes)


def _find_side_notes(regions: list[Region]) -> list[Region]:
    """The regions that stand wholly beside the text column, level with it."""
    if len(regions) < 2:
        return []
    widest = max(r.box.w for r in regions)
    column_regions = [r for r in regions if r.box.w >= MIN_COLUMN_WIDTH_SHARE * widest]
    left, right = min(r.box.x for r in column_regions), max(r.box.right for r in column_regions)
    top, bottom = min(r.box.y for r in column_regions), max(r.box.bottom for r in column_regions)
    min_gap = MIN_NOTE_GAP_LINE_HEIGHTS * median(ln.box.h for r in column_regions for ln in r.lines)
    notes = []
    for region in regions:
        is_beside = region.box.x >= right + min_gap or region.box.right <= left - min_gap
        is_level = top - min_gap <= region.box.y < bottom
        characters = [c for ln in region.lines for c in ln.text if not c.isspace()]
        letter_count = sum(c.isalpha() for c in characters)
        if (region.table is None and is_beside and is_level and region.box.w <= MAX_NOTE_WIDTH_SHARE * widest
                and letter_count >= max(MIN_NOTE_LETTERS, MIN_NOTE_LETTERS_SHARE * len(characters))):
            notes.append(region)
    character_count = sum(len(ln.text) for r in regions for ln in r.lines)
    return notes if sum(len(ln.text) for r in notes for ln in r.lines) <= MAX_NOTES_TEXT_SHARE * character_count else []


def _find_paragraph_beside(note: Region, block: Region) -> int:
    """The place in the block of the first line of the paragraph the note begins beside; 0 when that is the block's
    first paragraph, or the block is a table."""
    if block.table is not None:
        return 0
    margin = min(ln.box.x for ln in block.lines)  # not where most lines start: a list in the block indents many
    middle = note.lines[0].box.y + note.lines[0].box.h / 2
    starts = [i for i, ln in enumerate(block.lines) if ln.box.x - margin >= MIN_INDENT_LINE_HEIGHTS * ln.box.h
              and ln.box.y <= middle + ln.box.h / 2]  # half a line of play: notes are in smaller type
    return max(starts, default=0)


def _cut_block(block: Region, line_idx: int) -> list[Region]:
    """The block's lines before and from line `line_idx`, as two blocks."""
    return [replace(block, id=region_id, lines=lines, box=find_enclosing_box([ln.box for ln in lines]))
            for region_id, lines in ((block.id, block.lines[:line_idx]),
                                     (f"{block.id}-n{line_idx}", block.lines[line_idx:]))]


def _find_place_beside(note: Region, others: list[Region]) -> int:
    """The place in `others` (in reading order) of the first region that reaches below the note's first line."""
    middle = note.lines[0].box.y + note.lines[0].box.h // 2
    return next((i for i, r in enumerate(others) if r.box.y <= middle < r.box.bottom),
                next((i for i, r in enumerate(others) if r.box.y > middle), len(others)))
