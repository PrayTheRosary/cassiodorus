"""Stage 5 rules (our own code): page furniture first, then side notes; headings, paragraphs and hyphens later.

Furniture is what a page prints for navigation or for the binder: running headers, page numbers,
catchwords, signature marks, and verse or line numbers in the margin. They sit above or below the text block, set off by extra space, and
are short. A furniture line that layout put inside a larger region is split into a region of its own,
so every output can keep it apart from the running text.
"""

from __future__ import annotations

import re
from dataclasses import replace
from statistics import median

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Book, Box, Line, Page, Region, RegionType
from .sidenotes import place_side_notes

NUMBER = re.compile(r"^[\[\(\-–—*.\s]*(\d{1,4}|[ivxlcdmIVXLCDM]{1,8})[\]\)\-–—*.\s]*$")
# a header carrying its page number (Arabic, or Roman in front matter) at one end
EDGE_NUMBER = re.compile(r"^\S*(\d+|\b[ivxlcIVXLC]{1,7}\b)\S*\s|\s\S*(\d+|\b[ivxlcIVXLC]{1,7}\b)\S*$")
PITCH = 1.25  # furniture sits at least this many normal line pitches from the text block
HEADER_PITCH = 1.05  # ...or this many, for a top run whose every line reads as furniture
SHORT = 0.6  # furniture has at most this share of a median line's characters
MAX_TOP, MAX_BOTTOM = 2, 2  # furniture lines considered at each edge
TOP_BAND = 0.12  # running headers start in this top share of the page; chapter openings sit lower
TOP_SLACK = 0.02  # ...or at most this share of the page below where the book's pages usually begin
CAPITALS = 0.8  # a top line with this share of capital letters is a running header...
CAPITAL_PAGES = 0.3  # ...in a book where such lines head at least this share of the pages
MID_NUMBER = re.compile(r"\w[.,;:)]\s+\d{1,4}\s+\W*\w")  # a page number between two guide words
LINE_NUMBER = re.compile(r"^\d{1,4}$")  # a verse or line count printed in the margin
NUMBER_GAP = 2.5  # ...set off from its line's text by at least this many line heights


def _capitals(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 4 and sum(c.isupper() for c in letters) >= CAPITALS * len(letters)


def _kind_at_top(text: str, capitals: bool = False) -> RegionType | None:
    """Page number; a header with a page number at an end, or between dictionary guide words
    ("Gomorrah. 136 Hagoth."); a header in capitals, in a book whose headers are (capitals); or None:
    other short top lines may be chapter titles."""
    if NUMBER.match(text):
        return RegionType.PAGE_NUMBER
    if EDGE_NUMBER.search(text) or MID_NUMBER.search(text) or (capitals and _capitals(text)):
        return RegionType.RUNNING_HEADER
    return None


def _kind_at_bottom(text: str) -> RegionType:
    if NUMBER.match(text):
        return RegionType.PAGE_NUMBER
    words = text.split()
    if len(words) == 1 and any(c.isalpha() for c in text) and not any(c.isdigit() for c in text):
        return RegionType.CATCHWORD
    return RegionType.SIGNATURE_MARK


def _rows(lines: list[Line]) -> list[list[Line]]:
    """Lines grouped into rows, top to bottom: a line whose middle is above the bottom of a row's first
    line shares that row (a header and its page number, read as two lines at slightly different heights)."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda ln: ln.box.y):
        if rows and ln.box.y + ln.box.h / 2 < rows[-1][0].box.bottom:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return rows


def _furniture_lines(lines: list[Line], page_height: int, book_top: float | None = None,
                     capitals: bool = False) -> dict[str, RegionType]:
    """Line id -> furniture type, for the lines at the page's top and bottom edges.

    At each edge, furniture is the shortest run of rows of short lines (at most MAX_TOP or MAX_BOTTOM
    rows) set off from the text block by at least PITCH normal line pitches (top to top). A top run must
    start in the page's TOP_BAND, or near book_top, where the book's pages usually begin (scans with wide
    margins). capitals: the book's running headers are set in capitals (`_capital_headers`).
    """
    if len(lines) < 4:
        return {}
    rows = _rows(lines)
    if len(rows) < 4:
        return {}
    height = median(ln.box.h for ln in lines)
    ys = [min(ln.box.y for ln in row) for row in rows]
    steps = [b - a for a, b in zip(ys, ys[1:]) if 0.5 * height < b - a < 2 * height]
    pitch = median(steps) if steps else 1.2 * height
    chars = median(len(ln.text) for ln in lines)
    found: dict[str, RegionType] = {}
    top = TOP_BAND * page_height
    if book_top is not None:
        top = max(top, book_top + TOP_SLACK * page_height)
    for k in range(min(MAX_TOP, len(rows) - 1)):
        run = [ln for row in rows[:k + 1] for ln in row]
        if ys[0] > top:
            break
        # a header with its page number at one end may be as long as a text line
        if not all(len(ln.text) <= SHORT * chars or EDGE_NUMBER.search(ln.text) for ln in run):
            break
        gap = ys[k + 1] - ys[k]
        kinds = {ln.id: _kind_at_top(ln.text, capitals) for ln in run}
        if gap >= PITCH * pitch or (gap >= HEADER_PITCH * pitch and all(kinds.values())):
            if all(kinds.values()):
                found.update(kinds)
            break
    for k in range(min(MAX_BOTTOM, len(rows) - 1)):
        run = [ln for row in rows[len(rows) - 1 - k:] for ln in row]
        if any(ln.id in found for ln in run) or not all(len(ln.text) <= SHORT * chars for ln in run):
            break
        if ys[len(rows) - 1 - k] - ys[len(rows) - 2 - k] >= PITCH * pitch:
            found.update((ln.id, _kind_at_bottom(ln.text)) for ln in run)
            break
    return found


def _words_box(words: list) -> Box:
    x0, y0 = min(w.box.x for w in words), min(w.box.y for w in words)
    return Box(x0, y0, max(w.box.right for w in words) - x0, max(w.box.bottom for w in words) - y0)


def _split_line_numbers(regions: list[Region], skip: set[str]) -> tuple[list[Region], list[str]]:
    """Numbers at either end of a text line (not in skip), set off by at least NUMBER_GAP line heights,
    become lines of their own (in the same region); returns the regions and the new lines' ids."""
    found, regions_out = [], []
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
        regions_out.append(replace(region, lines=out) if len(out) != len(region.lines) else region)
    return regions_out, found


def _margin_numbers(lines: list[Line]) -> list[str]:
    """Lines that are only a number and stand outside the text column (past the right edge most lines
    reach, or before their left edge)."""
    if len(lines) < 4:
        return []
    height = median(ln.box.h for ln in lines)
    right, left = median(ln.box.right for ln in lines), median(ln.box.x for ln in lines)
    return [ln.id for ln in lines if LINE_NUMBER.match(ln.text)
            and (ln.box.x >= right - height or ln.box.right <= left + height)]


def _text_lines(page: Page) -> list[Line]:
    return [ln for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None for ln in r.lines]


def book_top(book: Book) -> float | None:
    """Where the book's pages usually begin: the median top of the first line, over pages with text."""
    tops = [min(ln.box.y for ln in lines) for page in book.pages if len(lines := _text_lines(page)) >= 4]
    return median(tops) if len(tops) >= 3 else None


def _capital_headers(book: Book) -> bool:
    """Whether the book sets its running headers in capitals: the first row of at least CAPITAL_PAGES of
    its pages (and two) holds a short line in capitals. A single title in capitals heading a page
    (a section's first page) is then not taken for a header."""
    pages = [page for page in book.pages if len(_text_lines(page)) >= 4]
    hits = 0
    for page in pages:
        lines = _text_lines(page)
        chars = median(len(ln.text) for ln in lines)
        hits += any(_capitals(ln.text) and len(ln.text) <= SHORT * chars for ln in _rows(lines)[0])
    return hits >= max(2, CAPITAL_PAGES * len(pages))


def mark_furniture(page: Page, top: float | None = None, capitals: bool = False) -> tuple[Page, int]:
    """The page with furniture lines moved into regions of their own, typed; and how many lines were moved.
    top: where the book's pages usually begin (`book_top`); capitals: the book's headers are in capitals."""
    text_regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None]
    found = _furniture_lines([ln for r in text_regions for ln in r.lines], page.height, top, capitals)
    # line numbers only among the other lines: a header's page number is set off by a wide gap too
    text_regions, split = _split_line_numbers(text_regions, set(found))
    if split:
        by_id = {r.id: r for r in text_regions}
        page = replace(page, regions=[by_id.get(r.id, r) for r in page.regions])
    lines = [ln for r in text_regions for ln in r.lines]
    numbers = split + _margin_numbers([ln for ln in lines if ln.id not in found and ln.id not in split])
    found.update((i, RegionType.LINE_NUMBER) for i in numbers)
    if not found:
        return page, 0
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
            pieces.append((kept[0].box.y, replace(region, lines=kept)))
        new_regions.extend(r for _, r in sorted(pieces, key=lambda p: p[0]))
    middle = median(ln.box.y for ln in lines)  # furniture above the text block's middle opens the page
    ordered = sorted(new_regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    top = sorted((r for r in ordered if r.type in FURNITURE and r.box.y < middle), key=lambda r: r.box.y)
    bottom = sorted((r for r in ordered if r.type in FURNITURE and r.box.y >= middle), key=lambda r: r.box.y)
    rest = [r for r in ordered if r.type not in FURNITURE]
    regions = [replace(r, reading_order=i) for i, r in enumerate(top + rest + bottom)]
    return replace(page, regions=regions), len(found)


class FurnitureRules:
    """StructureAnalyzer: page furniture and side notes, for now."""

    name = "furniture-rules"

    def analyze(self, book: Book, workspace: Workspace) -> Book:
        top, capitals = book_top(book), _capital_headers(book)
        return replace(book, pages=[place_side_notes(mark_furniture(page, top, capitals)[0])[0] for page in book.pages])
