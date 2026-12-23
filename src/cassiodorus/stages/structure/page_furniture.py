"""Stage 5 rules (our own code): page furniture first, then side notes; headings, paragraphs and hyphens later.

Furniture is what a page prints for navigation or for the binder: running headers, page numbers,
catchwords, signature marks, and verse or line numbers in the margin. They sit above or below the text block, set off by extra space, and
are short. A furniture line that layout put inside a larger region is split into a region of its own,
so every output can keep it apart from the running text.

A column of numbers can also be part of the text: the page numbers of a table of contents, the figures of a table.
Verse and line numbers count lines, so they never stand on neighbouring rows, nor rise faster than the lines between
them. Numbers that do are put into the row they are printed on, which layout often tears apart.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from statistics import median

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Book, Box, Line, Page, Region, RegionType, enclosing
from .interrupted_columns import join_columns
from .reading_order import cut_apart, join_split_lines, order_columns
from .side_notes import place_side_notes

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
HEADED = 0.3  # a top row is a header, whatever was read there, when this share of the pages with a header (and three)
SAME_HEIGHT = 1.0  # ...have theirs at the same height, give or take this many line heights
MID_NUMBER = re.compile(r"\w[.,;:)]\s+\d{1,4}\s+\W*\w")  # a page number between two guide words
# a signature mark ends in the number of its sheet ("Krafft, Lehrb. d. Landw. III. 11", "5*")...
SHEET = re.compile(r"(^|[\s.*\[–—-])\d{1,3}\s?[*°\]\"'”’|]*$")
NOTE = re.compile(r"^\W*(\d{1,2}\W*\s+\W*[^\W\d]|\d{0,2}\s?\))")  # ...which a note may do too ("2 Ibid., p. 88")
SIGNS = 4  # ...or is at most this many characters long ("B 2", "A ij")
LABEL = 0.97  # what ends below this share of the scan's height is a label of the library or of who made the scan
LINE_NUMBER = re.compile(r"^\d{1,4}$")  # a verse or line count printed in the margin
NUMBER_GAP = 2.5  # ...set off from its line's text by at least this many line heights
COLUMN = 3  # numbers under each other that show whether they count lines...
NEIGHBOURS = 1.5  # ...which they do not when they stand this few line pitches apart, on neighbouring rows
SPECK = 0.6  # one or two letters read with less confidence than this, alone on their line, are a mark on the paper
EDGE = 2.0  # line heights by which the starts of the lines to the right of such a column differ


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


def _kind_at_bottom(text: str, label: bool = False) -> RegionType | None:
    """Page number; catchword; signature mark, and whatever stands where labels do (label); or None: the last line of
    the text, a note or a date may be short and set off too."""
    if NUMBER.match(text):
        return RegionType.PAGE_NUMBER
    words = text.split()
    if len(words) == 1 and any(c.isalpha() for c in text) and not any(c.isdigit() for c in text):
        return RegionType.CATCHWORD
    if label or len("".join(words)) <= SIGNS or (SHEET.search(text) and not NOTE.match(text)):
        return RegionType.SIGNATURE_MARK
    return None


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


def _is_speck(line: Line) -> bool:
    """A mark on the paper read as a line: signs without a letter or figure, or one or two letters read badly."""
    text = line.text.strip()
    if len(text) > 2 or NUMBER.match(text):
        return False
    return not any(ch.isalnum() for ch in text) or max((w.confidence for w in line.words), default=0.0) < SPECK


def _row_text(row: list[Line]) -> str:
    return " ".join(ln.text for ln in sorted(row, key=lambda ln: ln.box.x))


def _furniture_lines(lines: list[Line], page_height: int, book_top: float | None = None,
                     capitals: bool = False, headers: list[float] | None = None) -> dict[str, RegionType]:
    """Line id -> furniture type, for the lines at the page's top and bottom edges.

    At each edge, furniture is the shortest run of rows of short lines (at most MAX_TOP or MAX_BOTTOM
    rows) set off from the text block by at least PITCH normal line pitches (top to top). A top run must
    start in the page's TOP_BAND, or near book_top, where the book's pages usually begin (scans with wide
    margins). capitals: the book's running headers are set in capitals (`_capital_headers`). headers: the heights at
    which the book's other pages have theirs (`_header_heights`). At the top, specks count for nothing: one below a
    header would fill the gap that sets it off.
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
    clean = _rows([ln for ln in lines if not _is_speck(ln)])
    starts = [min(ln.box.y for ln in row) for row in clean]
    near = sum(abs(y - starts[0]) <= SAME_HEIGHT * height for y in headers or ()) if clean else 0
    expected = near >= max(3, HEADED * len(headers or ()))
    for k in range(min(MAX_TOP, len(clean) - 1)):
        run = [ln for row in clean[:k + 1] for ln in row]
        if starts[0] > top:
            break
        # a header with its page number at one end may be as long as a text line
        if not (k == 0 and expected) and not all(len(ln.text) <= SHORT * chars or EDGE_NUMBER.search(ln.text)
                                                 for ln in run):
            break
        gap = starts[k + 1] - starts[k]
        kinds = {ln.id: _kind_at_top(ln.text, capitals) for ln in run}
        for row in clean[:k + 1]:  # a header may be read in pieces, its number in one of them
            if any(kinds[ln.id] for ln in row) or _kind_at_top(_row_text(row), capitals):
                kinds.update((ln.id, kinds[ln.id] or RegionType.RUNNING_HEADER) for ln in row)
        if k == 0 and expected and gap >= PITCH * pitch:
            kinds = {i: kind or RegionType.RUNNING_HEADER for i, kind in kinds.items()}
        if gap >= PITCH * pitch or (gap >= HEADER_PITCH * pitch and all(kinds.values())):
            if all(kinds.values()):
                found.update(kinds)
            break
    above_label = False
    for k in range(min(MAX_BOTTOM, len(rows) - 1)):
        run = [ln for row in rows[len(rows) - 1 - k:] for ln in row]
        apart = ys[len(rows) - 1 - k] - ys[len(rows) - 2 - k] >= PITCH * pitch
        if any(ln.id in found for ln in run):
            break
        if not all(len(ln.text) <= SHORT * chars for ln in (rows[-2] if above_label and k == 1 else run)):
            if k == 0 and apart:  # it may be a library's label, with the page's number above it
                above_label = True
                continue
            break
        if apart:
            for row in rows[len(rows) - 1 - k:]:
                label = max(ln.box.bottom for ln in row) >= LABEL * page_height
                whole = _kind_at_bottom(_row_text(row), label)
                kinds = {ln.id: _kind_at_bottom(ln.text, label) or whole for ln in row}  # a mark may be read in pieces
                found.update((i, kind) for i, kind in kinds.items() if kind in (
                    {RegionType.PAGE_NUMBER} if above_label else FURNITURE))
            if k == 0 and not any(ln.id in found for ln in run):
                above_label = True
                continue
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


def _pitch(regions: list[Region]) -> float:
    """The usual distance from a row to the next, inside a block: the rows of two columns may lie between each other."""
    height = median(ln.box.h for r in regions for ln in r.lines)
    steps = []
    for region in regions:
        ys = [min(ln.box.y for ln in row) for row in _rows(region.lines)]
        steps += [b - a for a, b in zip(ys, ys[1:]) if 0.5 * height < b - a < 2 * height]
    return median(steps) if steps else 1.2 * height


def _columns(numbers: list[Line]) -> list[list[Line]]:
    """The numbers that stand under each other, top to bottom; the columns from left to right."""
    columns: list[list[Line]] = []
    for ln in sorted(numbers, key=lambda ln: ln.box.x):
        if columns and ln.box.x < max(n.box.right for n in columns[-1]):
            columns[-1].append(ln)
        else:
            columns.append([ln])
    return [sorted(column, key=lambda ln: ln.box.y) for column in columns]


def _counts_lines(column: list[Line], pitch: float) -> bool:
    """Whether a column's numbers may count the lines beside them: most stand apart and rise no faster than lines."""
    if len(column) < COLUMN:
        return True
    against = 0
    for a, b in zip(column, column[1:]):
        lines = (b.box.y - a.box.y) / pitch
        against += lines < NEIGHBOURS or int(b.text) - int(a.text) > lines + 1
    return 2 * against <= len(column) - 1


def _in_row(number: Line, lines: list[Line]) -> tuple[Line | None, Line | None]:
    """The lines next to a number on its row: to its left and to its right."""
    middle = number.box.y + number.box.h / 2
    row = [ln for ln in lines if ln.id != number.id and ln.box.y <= middle < ln.box.bottom]
    left = [ln for ln in row if ln.box.right <= number.box.x + number.box.w / 2]
    right = [ln for ln in row if ln.box.x >= number.box.x + number.box.w / 2]
    return max(left, key=lambda ln: ln.box.right, default=None), min(right, key=lambda ln: ln.box.x, default=None)


def _join_numbers(regions: list[Region], column: list[Line]) -> list[Region]:
    """The regions with a column's numbers in the lines they are printed beside: all at the end of the lines on
    their left, or all at the start of those on their right, whichever are nearer. A number alone on its row stays."""
    lines = [ln for r in regions for ln in r.lines]
    ids = {number.id for number in column}  # a number may have taken in one from the column to its left by now
    beside = [(ln, *_in_row(ln, lines)) for ln in lines if ln.id in ids]
    to_left = [number.box.x - left.box.right for number, left, _ in beside if left]
    to_right = [right.box.x - number.box.right for number, _, right in beside if right]
    if not to_left and not to_right:
        return regions
    at_end = bool(to_left) and (not to_right or median(to_left) <= median(to_right))
    if not at_end:  # what follows a column starts at one edge; farther off stands another table or column of text
        reach = median(to_right) + EDGE * median(number.box.h for number, _, _ in beside)
        beside = [(n, left, right if right and right.box.x - n.box.right <= reach else None) for n, left, right in beside]
    joins = {(left if at_end else right).id: number for number, left, right in beside if (left if at_end else right)}
    gone = {number.id for number in joins.values()}
    out = []
    for region in regions:
        kept = []
        for ln in region.lines:
            if ln.id in gone:
                continue
            number = joins.get(ln.id)
            if number is not None:
                words = [*ln.words, *number.words] if at_end else [*number.words, *ln.words]
                ln = replace(ln, words=words, box=ln.box.union(number.box))
            kept.append(ln)
        if kept == region.lines:
            out.append(region)
        elif kept:
            out.append(replace(region, lines=kept, box=enclosing([region.box, *(ln.box for ln in kept)])))
    return out


def _text_regions(page: Page) -> list[Region]:
    """The regions furniture may stand in: not tables, whose rows of figures look like it."""
    return [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.table is None]


def _table_rows(page: Page) -> list[Line]:
    """The rows of the page's tables, each as one line: what stands above and below furniture."""
    out = []
    for region in page.regions:
        if region.table is None or region.fallback_image is not None:
            continue
        lines = {ln.id: ln for ln in region.lines}
        rows: dict[int, list[Line]] = {}
        for cell in region.table.cells:
            if cell.rows == 1:
                rows.setdefault(cell.row, []).extend(lines[i] for i in cell.line_ids if i in lines)
        out += [Line(f"{region.id}-row{n}", enclosing([ln.box for ln in row]), [w for ln in row for w in ln.words])
                for n, row in rows.items() if row]
    return out


def _text_lines(page: Page) -> list[Line]:
    return [ln for r in _text_regions(page) for ln in r.lines] + _table_rows(page)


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


def _header_heights(book: Book, top: float | None, capitals: bool) -> tuple[list[float], int]:
    """Where the pages have their running header or page number, on those whose top row reads like one, and the
    place in the book of the first such page: title pages stand before it."""
    heights, first = [], len(book.pages)
    for i, page in enumerate(book.pages):
        lines = _text_lines(page)
        found = _furniture_lines(lines, page.height, top, capitals)
        rows = _rows([ln for ln in lines if not _is_speck(ln)]) if found else []
        if rows and any(ln.id in found for ln in rows[0]):
            heights.append(min(ln.box.y for ln in rows[0]))
            first = min(first, i)
    return heights, first


def mark_furniture(page: Page, top: float | None = None, capitals: bool = False,
                   headers: list[float] | None = None) -> tuple[Page, int]:
    """The page with furniture lines moved into regions of their own, typed; and how many lines were moved.
    top: where the book's pages usually begin (`book_top`); capitals: the book's headers are in capitals; headers:
    the heights at which its pages have them (`_header_heights`)."""
    text_regions = _text_regions(page)
    own = {ln.id for r in text_regions for ln in r.lines}
    found = {i: kind for i, kind in _furniture_lines(_text_lines(page), page.height, top, capitals, headers).items()
             if i in own}
    # line numbers only among the other lines: a header's page number is set off by a wide gap too
    text_regions, split = _split_line_numbers(text_regions, set(found))
    if split:
        by_id = {r.id: r for r in text_regions}
        page = replace(page, regions=[by_id.get(r.id, r) for r in page.regions])
    lines = [ln for r in text_regions for ln in r.lines if ln.id not in found]
    numbers = [ln for ln in lines if ln.id in split or LINE_NUMBER.match(ln.text)]
    pitch = _pitch(text_regions) if numbers else 0.0
    in_text = [column for column in _columns(numbers) if not _counts_lines(column, pitch)]
    joined = text_regions
    for column in in_text:
        joined = _join_numbers(joined, column)
    if in_text:
        by_id = {r.id: r for r in joined}
        ids = {r.id for r in text_regions}
        page = replace(page, regions=[by_id.get(r.id, r) for r in page.regions if r.id in by_id or r.id not in ids])
    skip = {ln.id for column in in_text for ln in column}
    alone = [ln for ln in lines if ln.id not in split and ln.id not in skip]
    marked = [i for i in split if i not in skip] + _margin_numbers(alone)
    found.update((i, RegionType.LINE_NUMBER) for i in marked)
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
            pieces.append((kept[0].box.y, replace(region, lines=kept, box=enclosing([ln.box for ln in kept]))))
        new_regions.extend(r for _, r in sorted(pieces, key=lambda p: p[0]))
    lines += _table_rows(page)
    # furniture above the text block's middle opens the page
    middle = median([ln.box.y for ln in lines] or [page.height / 2])
    ordered = sorted(new_regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    top = sorted((r for r in ordered if r.type in FURNITURE and r.box.y < middle), key=lambda r: r.box.y)
    bottom = sorted((r for r in ordered if r.type in FURNITURE and r.box.y >= middle), key=lambda r: r.box.y)
    rest = [r for r in ordered if r.type not in FURNITURE]
    regions = [replace(r, reading_order=i) for i, r in enumerate(top + rest + bottom)]
    return replace(page, regions=regions), len(found)


def _word_test(book: Book) -> Callable[[str], bool]:
    """Whether a word is one of the book's languages; their word lists are loaded when it is first asked."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import known, lexicon

    def is_known(word: str) -> bool:
        found, count = known(word, [lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages
                                    if lang in LANGUAGE_MODELS])
        return count > 0 and found == count

    return is_known


class FurnitureRules:
    """StructureAnalyzer: page furniture and side notes, for now."""

    name = "furniture-rules"

    def analyze(self, book: Book, workspace: Workspace) -> Book:
        top, capitals = book_top(book), _capital_headers(book)
        headers, first = _header_heights(book, top, capitals)
        marked = (mark_furniture(page, top, capitals, headers if i > first else None)[0]
                  for i, page in enumerate(book.pages))
        is_known = _word_test(book)
        ordered = (join_columns(order_columns(cut_apart(join_split_lines(page)[0]))[0], is_known)[0] for page in marked)
        return replace(book, pages=[place_side_notes(page)[0] for page in ordered])
