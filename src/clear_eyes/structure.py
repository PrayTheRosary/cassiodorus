"""Stage 5 rules (our own code): page furniture first; headings, paragraphs and hyphens later.

Furniture is what a page prints for navigation or for the binder: running headers, page numbers,
catchwords, signature marks, and verse or line numbers in the margin. They sit above or below the text block, set off by extra space, and
are short. A furniture line that layout put inside a larger region is split into a region of its own,
so every output can keep it apart from the running text.
"""

from __future__ import annotations

import re
from dataclasses import replace
from statistics import median

from .model import FURNITURE, TEXT_REGIONS, Book, Box, Line, Page, Region, RegionType
from .workspace import Workspace

NUMBER = re.compile(r"^[\[\(\-–—*.\s]*(\d{1,4}|[ivxlcdmIVXLCDM]{1,8})[\]\)\-–—*.\s]*$")
# a header carrying its page number (Arabic, or Roman in front matter) at one end
EDGE_NUMBER = re.compile(r"^\S*(\d+|\b[ivxlcIVXLC]{1,7}\b)\S*\s|\s\S*(\d+|\b[ivxlcIVXLC]{1,7}\b)\S*$")
PITCH = 1.25  # furniture sits at least this many normal line pitches from the text block
SHORT = 0.6  # furniture has at most this share of a median line's characters
MAX_TOP, MAX_BOTTOM = 2, 2  # furniture lines considered at each edge
TOP_BAND = 0.12  # running headers start in this top share of the page; chapter openings sit lower
LINE_NUMBER = re.compile(r"^\d{1,4}$")  # a verse or line count printed in the margin
NUMBER_GAP = 2.5  # ...set off from its line's text by at least this many line heights


def _kind_at_top(text: str) -> RegionType | None:
    """Page number, header with a page number, or None: other short top lines may be chapter titles."""
    if NUMBER.match(text):
        return RegionType.PAGE_NUMBER
    return RegionType.RUNNING_HEADER if EDGE_NUMBER.search(text) else None


def _kind_at_bottom(text: str) -> RegionType:
    if NUMBER.match(text):
        return RegionType.PAGE_NUMBER
    words = text.split()
    if len(words) == 1 and any(c.isalpha() for c in text) and not any(c.isdigit() for c in text):
        return RegionType.CATCHWORD
    return RegionType.SIGNATURE_MARK


def _furniture_lines(lines: list[Line], page_height: int) -> dict[str, RegionType]:
    """Line id -> furniture type, for the lines at the page's top and bottom edges.

    At each edge, furniture is the shortest run of short lines (at most MAX_TOP or MAX_BOTTOM) set off
    from the text block by at least PITCH normal line pitches (top to top).
    """
    if len(lines) < 4:
        return {}
    by_y = sorted(lines, key=lambda ln: ln.box.y)
    height = median(ln.box.h for ln in by_y)
    steps = [b.box.y - a.box.y for a, b in zip(by_y, by_y[1:]) if 0.5 * height < b.box.y - a.box.y < 2 * height]
    pitch = median(steps) if steps else 1.2 * height
    chars = median(len(ln.text) for ln in by_y)
    found: dict[str, RegionType] = {}
    for k in range(MAX_TOP):
        run, nxt = by_y[:k + 1], by_y[k + 1]
        if run[0].box.y > TOP_BAND * page_height:
            break
        # a header with its page number at one end may be as long as a text line
        if not all(len(ln.text) <= SHORT * chars or EDGE_NUMBER.search(ln.text) for ln in run):
            break
        if nxt.box.y - max(ln.box.y for ln in run) >= PITCH * pitch:
            kinds = {ln.id: _kind_at_top(ln.text) for ln in run}
            if all(kinds.values()):
                found.update(kinds)
            break
    for k in range(MAX_BOTTOM):
        run, prev = by_y[len(by_y) - 1 - k:], by_y[len(by_y) - 2 - k]
        if any(ln.id in found for ln in run) or not all(len(ln.text) <= SHORT * chars for ln in run):
            break
        if min(ln.box.y for ln in run) - prev.box.y >= PITCH * pitch:
            found.update((ln.id, _kind_at_bottom(ln.text)) for ln in run)
            break
    return found


def _words_box(words: list) -> Box:
    x0, y0 = min(w.box.x for w in words), min(w.box.y for w in words)
    return Box(x0, y0, max(w.box.right for w in words) - x0, max(w.box.bottom for w in words) - y0)


def _split_line_numbers(regions: list[Region], skip: set[str]) -> list[str]:
    """Numbers at either end of a text line (not in skip), set off by at least NUMBER_GAP line heights,
    become lines of their own (in the same region); returns their ids."""
    found = []
    for region in regions:
        out = []
        for ln in region.lines:
            ws = ln.words
            if ln.id in skip:
                out.append(ln)
                continue
            if len(ws) >= 2 and LINE_NUMBER.match(ws[-1].text) and ws[-1].box.x - ws[-2].box.right >= NUMBER_GAP * ln.box.h:
                number, rest = [ws[-1]], ws[:-1]
            elif len(ws) >= 2 and LINE_NUMBER.match(ws[0].text) and ws[1].box.x - ws[0].box.right >= NUMBER_GAP * ln.box.h:
                number, rest = [ws[0]], ws[1:]
            else:
                out.append(ln)
                continue
            num = replace(ln, id=f"{ln.id}-n", box=_words_box(number), words=number, baseline=None)
            out += [replace(ln, box=_words_box(rest), words=rest), num]
            found.append(num.id)
        region.lines = out
    return found


def _margin_numbers(lines: list[Line]) -> list[str]:
    """Lines that are only a number and stand outside the text column (past the right edge most lines
    reach, or before their left edge)."""
    if len(lines) < 4:
        return []
    height = median(ln.box.h for ln in lines)
    right, left = median(ln.box.right for ln in lines), median(ln.box.x for ln in lines)
    return [ln.id for ln in lines if LINE_NUMBER.match(ln.text)
            and (ln.box.x >= right - height or ln.box.right <= left + height)]


def mark_furniture(page: Page) -> int:
    """Move furniture lines into regions of their own, typed; returns how many lines were moved."""
    text_regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None]
    found = _furniture_lines([ln for r in text_regions for ln in r.lines], page.height)
    # line numbers only among the other lines: a header's page number is set off by a wide gap too
    split = _split_line_numbers(text_regions, set(found))
    lines = [ln for r in text_regions for ln in r.lines]
    numbers = split + _margin_numbers([ln for ln in lines if ln.id not in found and ln.id not in split])
    found.update((i, RegionType.LINE_NUMBER) for i in numbers)
    if not found:
        return 0
    new_regions: list[Region] = []
    for region in page.regions:
        moved = [ln for ln in region.lines if ln.id in found]
        if not moved:
            new_regions.append(region)
            continue
        kept = [ln for ln in region.lines if ln.id not in found]
        pieces = [(ln.box.y, Region(f"{region.id}-f{j}", found[ln.id], ln.box, [ln], script=region.script,
                                    confidence=region.confidence, provenance=list(region.provenance)))
                  for j, ln in enumerate(moved)]
        if kept:
            region.lines = kept
            pieces.append((kept[0].box.y, region))
        new_regions.extend(r for _, r in sorted(pieces, key=lambda p: p[0]))
    middle = median(ln.box.y for ln in lines)  # furniture above the text block's middle opens the page
    ordered = sorted(new_regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    top = sorted((r for r in ordered if r.type in FURNITURE and r.box.y < middle), key=lambda r: r.box.y)
    bottom = sorted((r for r in ordered if r.type in FURNITURE and r.box.y >= middle), key=lambda r: r.box.y)
    rest = [r for r in ordered if r.type not in FURNITURE]
    page.regions = top + rest + bottom
    for i, r in enumerate(page.regions):
        r.reading_order = i
    return len(found)


class FurnitureRules:
    """StructureAnalyzer: page furniture only, for now."""

    name = "furniture-rules"

    def analyze(self, book: Book, workspace: Workspace) -> None:
        for page in book.pages:
            mark_furniture(page)
