"""Stage 5 rules (our own code): page furniture first, then side notes; headings, paragraphs and hyphens later.

Furniture is what a page prints for navigation or for the binder: running headers, page numbers,
catchwords, signature marks, and verse or line numbers in the margin. They sit above or below the text block, set off by
extra space, and are short. A furniture line that layout put inside a larger region is split into a region of its own,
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

from cassiodorus.shared.model import (
    FURNITURE_REGIONS,
    TEXT_REGIONS,
    Book,
    Box,
    Line,
    Page,
    Region,
    RegionType,
    Rule,
    find_enclosing_box,
)
from .interrupted_columns import join_columns
from .reading_order import cut_apart, is_divided, join_split_lines, order_columns
from .side_notes import place_side_notes

PAGE_NUMBER_PATTERN = re.compile(r"^[\[\(\-–—*.\s]*(\d{1,4}|[ivxlcdmIVXLCDM]{1,8})[\]\)\-–—*.\s]*$")
# a header carrying its page number (Arabic, or Roman in front matter) at one end
EDGE_NUMBER_PATTERN = re.compile(r"^\S*(\d+|\b[ivxlcIVXLC]{1,7}\b)\S*\s|\s\S*(\d+|\b[ivxlcIVXLC]{1,7}\b)\S*$")
MIN_FURNITURE_GAP_PITCHES = 1.25  # furniture sits at least this many normal line pitches from the text block
MIN_HEADER_GAP_PITCHES = 1.05  # ...or this many, for a top run whose every line reads as furniture
MAX_FURNITURE_LENGTH_SHARE = 0.6  # furniture has at most this share of a median line's characters
MAX_TOP_FURNITURE_ROWS, MAX_BOTTOM_FURNITURE_ROWS = 2, 2  # furniture lines considered at each edge
HEADER_BAND_HEIGHT_SHARE = 0.12  # running headers start in this top share of the page; chapter openings sit lower
HEADER_BAND_SLACK_SHARE = 0.02  # ...or at most this share of the page below where the book's pages usually begin
MIN_CAPITALS_SHARE = 0.8  # a top line with this share of capital letters is a running header...
MIN_CAPITAL_HEADER_PAGES_SHARE = 0.3  # ...in a book where such lines head at least this share of the pages
# a top row is a header, whatever was read there, when this share of the pages with a header (and three)
MIN_SAME_HEIGHT_HEADERS_SHARE = 0.3
MAX_HEADER_OFFSET_LINE_HEIGHTS = 1.0  # ...have theirs at the same height, give or take this many line heights
MIDDLE_NUMBER_PATTERN = re.compile(r"\w[.,;:)]\s+\d{1,4}\s+\W*\w")  # a page number between two guide words
# a signature mark ends in the number of its sheet ("Krafft, Lehrb. d. Landw. III. 11", "5*")...
SHEET_NUMBER_PATTERN = re.compile(r"(^|[\s.*\[–—-])\d{1,3}\s?[*°\]\"'”’|]*$")
# ...which a note may do too ("2 Ibid., p. 88")
NOTE_START_PATTERN = re.compile(r"^\W*(\d{1,2}\W*\s+\W*[^\W\d]|\d{0,2}\s?\))")
MAX_SIGNATURE_MARK_CHARACTERS = 4  # ...or is at most this many characters long ("B 2", "A ij")
# what ends below this share of the scan's height is a label of the library or of who made the scan
MIN_LABEL_BOTTOM_SHARE = 0.97
LINE_NUMBER_PATTERN = re.compile(r"^\d{1,4}$")  # a verse or line count printed in the margin
MIN_NUMBER_GAP_LINE_HEIGHTS = 2.5  # ...set off from its line's text by at least this many line heights
MIN_NUMBERS_IN_COLUMN = 3  # numbers under each other that show whether they count lines...
# ...which they do not when they stand this few line pitches apart, on neighbouring rows
MIN_LINE_NUMBER_STEP_PITCHES = 1.5
# one or two letters read with less confidence than this, alone on their line, are a mark on the paper
MAX_SPECK_CONFIDENCE = 0.6
# line heights by which the starts of the lines to the right of such a column differ
MAX_ROW_START_SPREAD_LINE_HEIGHTS = 2.0


def arrange_regions(book: Book) -> Book:
    """The book with its page furniture in regions of their own, its columns in order and its side notes placed."""
    usual_top, has_capital_headers = measure_book_top(book), _has_capital_headers(book)
    header_heights, first_header_page = _find_header_heights(book, usual_top, has_capital_headers)
    marked = (mark_furniture(page, usual_top, has_capital_headers,
                             header_heights if i > first_header_page else None)[0]
              for i, page in enumerate(book.pages))
    is_known = _build_word_test(book)
    ordered = (join_columns(order_columns(cut_apart(join_split_lines(page)[0]))[0], is_known)[0] for page in marked)
    return replace(book, pages=[place_side_notes(page)[0] for page in ordered])


def mark_furniture(page: Page, top: float | None = None, has_capital_headers: bool = False,
                   header_heights: list[float] | None = None) -> tuple[Page, int]:
    """The page with furniture lines moved into regions of their own, typed; and how many lines were moved.
    top: where the book's pages usually begin (`measure_book_top`); has_capital_headers: the book's headers are in
    capitals;
    header_heights: the heights at which its pages have them (`_find_header_heights`)."""
    text_regions = _list_text_regions(page)
    text_line_ids = {ln.id for r in text_regions for ln in r.lines}
    found = {i: kind for i, kind in _find_furniture_lines(_list_text_lines(page), page.height, top, has_capital_headers,
                                                          header_heights).items()
             if i in text_line_ids}
    # line numbers only among the other lines: a header's page number is set off by a wide gap too
    text_regions, split_ids = _split_line_numbers(text_regions, set(found))
    if split_ids:
        regions_by_id = {r.id: r for r in text_regions}
        page = replace(page, regions=[regions_by_id.get(r.id, r) for r in page.regions])
    lines = [ln for r in text_regions for ln in r.lines if ln.id not in found]
    numbers = [ln for ln in lines if ln.id in split_ids or LINE_NUMBER_PATTERN.match(ln.text)]
    pitch = _measure_line_pitch(text_regions) if numbers else 0.0
    text_number_columns = [column for column in _group_number_columns(numbers) if not _can_count_lines(column, pitch)]
    joined_regions = text_regions
    for column in text_number_columns:
        joined_regions = _join_numbers(joined_regions, column, page.rules)
    if text_number_columns:
        regions_by_id = {r.id: r for r in joined_regions}
        text_region_ids = {r.id for r in text_regions}
        page = replace(page, regions=[regions_by_id.get(r.id, r) for r in page.regions if r.id in regions_by_id
                                      or r.id not in text_region_ids])
    text_number_ids = {ln.id for column in text_number_columns for ln in column}
    other_lines = [ln for ln in lines if ln.id not in split_ids and ln.id not in text_number_ids]
    line_number_ids = [i for i in split_ids if i not in text_number_ids] + _find_margin_numbers(other_lines)
    found.update((i, RegionType.LINE_NUMBER) for i in line_number_ids)
    if not found:
        return page, 0
    new_regions: list[Region] = []
    for region in page.regions:
        moved_lines = [ln for ln in region.lines if ln.id in found]
        if not moved_lines:
            new_regions.append(region)
            continue
        kept_lines = [ln for ln in region.lines if ln.id not in found]
        pieces = [(ln.box.y, Region(f"{region.id}-f{j}", found[ln.id], ln.box, [ln], script=region.script,
                                    confidence=region.confidence, provenance=list(region.provenance)))
                  for j, ln in enumerate(moved_lines)]
        if kept_lines:
            pieces.append((kept_lines[0].box.y, replace(region, lines=kept_lines,
                                                        box=find_enclosing_box([ln.box for ln in kept_lines]))))
        new_regions.extend(r for _, r in sorted(pieces, key=lambda p: p[0]))
    lines += _build_table_rows(page)
    # furniture above the text block's middle opens the page
    middle = median([ln.box.y for ln in lines] or [page.height / 2])
    ordered = sorted(new_regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    top = sorted((r for r in ordered if r.type in FURNITURE_REGIONS and r.box.y < middle), key=lambda r: r.box.y)
    bottom = sorted((r for r in ordered if r.type in FURNITURE_REGIONS and r.box.y >= middle), key=lambda r: r.box.y)
    rest = [r for r in ordered if r.type not in FURNITURE_REGIONS]
    regions = [replace(r, reading_order=i) for i, r in enumerate(top + rest + bottom)]
    return replace(page, regions=regions), len(found)


def measure_book_top(book: Book) -> float | None:
    """Where the book's pages usually begin: the median top of the first line, over pages with text."""
    tops = [min(ln.box.y for ln in lines) for page in book.pages if len(lines := _list_text_lines(page)) >= 4]
    return median(tops) if len(tops) >= 3 else None


def _has_capital_headers(book: Book) -> bool:
    """Whether the book sets its running headers in capitals: the first row of at least MIN_CAPITAL_HEADER_PAGES_SHARE
    of its pages (and two) holds a short line in capitals. A single title in capitals heading a page
    (a section's first page) is then not taken for a header."""
    pages = [page for page in book.pages if len(_list_text_lines(page)) >= 4]
    capital_page_count = 0
    for page in pages:
        lines = _list_text_lines(page)
        median_length = median(len(ln.text) for ln in lines)
        capital_page_count += any(_is_in_capitals(ln.text)
                                  and len(ln.text) <= MAX_FURNITURE_LENGTH_SHARE * median_length
                                  for ln in _group_rows(lines)[0])
    return capital_page_count >= max(2, MIN_CAPITAL_HEADER_PAGES_SHARE * len(pages))


def _find_header_heights(book: Book, usual_top: float | None, has_capital_headers: bool) -> tuple[list[float], int]:
    """Where the pages have their running header or page number, on those whose top row reads like one, and the
    place in the book of the first such page: title pages stand before it."""
    heights, first_page_idx = [], len(book.pages)
    for page_idx, page in enumerate(book.pages):
        lines = _list_text_lines(page)
        found = _find_furniture_lines(lines, page.height, usual_top, has_capital_headers)
        rows = _group_rows([ln for ln in lines if not _is_speck(ln)]) if found else []
        if rows and any(ln.id in found for ln in rows[0]):
            heights.append(min(ln.box.y for ln in rows[0]))
            first_page_idx = min(first_page_idx, page_idx)
    return heights, first_page_idx


def _find_furniture_lines(lines: list[Line], page_height: int, book_top: float | None = None,
                          has_capital_headers: bool = False,
                          header_heights: list[float] | None = None) -> dict[str, RegionType]:
    """Line id -> furniture type, for the lines at the page's top and bottom edges.

    At each edge, furniture is the shortest run of rows of short lines (at most MAX_TOP_FURNITURE_ROWS or
    MAX_BOTTOM_FURNITURE_ROWS rows) set off from the text block by at least MIN_FURNITURE_GAP_PITCHES normal line
    pitches (top to top). A top run must start in the page's HEADER_BAND_HEIGHT_SHARE, or near `book_top`, where
    the book's pages usually begin (scans with wide margins). has_capital_headers: the book's running headers are set in
    capitals (`_has_capital_headers`). header_heights: the heights at which the book's other pages have theirs
    (`_find_header_heights`). At the top, specks count for nothing: one below a header would fill the gap that sets it
    off.
    """
    if len(lines) < 4:
        return {}
    rows = _group_rows(lines)
    if len(rows) < 4:
        return {}
    line_height = median(ln.box.h for ln in lines)
    row_tops = [min(ln.box.y for ln in row) for row in rows]
    steps = [b - a for a, b in zip(row_tops, row_tops[1:]) if 0.5 * line_height < b - a < 2 * line_height]
    pitch = median(steps) if steps else 1.2 * line_height
    median_length = median(len(ln.text) for ln in lines)
    found: dict[str, RegionType] = {}
    header_limit = HEADER_BAND_HEIGHT_SHARE * page_height
    if book_top is not None:
        header_limit = max(header_limit, book_top + HEADER_BAND_SLACK_SHARE * page_height)
    clean_rows = _group_rows([ln for ln in lines if not _is_speck(ln)])
    clean_row_tops = [min(ln.box.y for ln in row) for row in clean_rows]
    same_height_count = (sum(abs(y - clean_row_tops[0]) <= MAX_HEADER_OFFSET_LINE_HEIGHTS * line_height
                             for y in header_heights or ()) if clean_rows else 0)
    is_header_expected = same_height_count >= max(3, MIN_SAME_HEIGHT_HEADERS_SHARE * len(header_heights or ()))
    for row_idx in range(min(MAX_TOP_FURNITURE_ROWS, len(clean_rows) - 1)):
        edge_lines = [ln for row in clean_rows[:row_idx + 1] for ln in row]
        if clean_row_tops[0] > header_limit:
            break
        # a header with its page number at one end may be as long as a text line
        if not (row_idx == 0 and is_header_expected) and not all(len(ln.text) <= MAX_FURNITURE_LENGTH_SHARE
                                                                 * median_length or EDGE_NUMBER_PATTERN.search(ln.text)
                                                                 for ln in edge_lines):
            break
        gap = clean_row_tops[row_idx + 1] - clean_row_tops[row_idx]
        kinds = {ln.id: _classify_top_line(ln.text, has_capital_headers) for ln in edge_lines}
        for row in clean_rows[:row_idx + 1]:  # a header may be read in pieces, its number in one of them
            if any(kinds[ln.id] for ln in row) or _classify_top_line(_join_row_text(row), has_capital_headers):
                kinds.update((ln.id, kinds[ln.id] or RegionType.RUNNING_HEADER) for ln in row)
        if row_idx == 0 and is_header_expected and gap >= MIN_FURNITURE_GAP_PITCHES * pitch:
            kinds = {i: kind or RegionType.RUNNING_HEADER for i, kind in kinds.items()}
        if gap >= MIN_FURNITURE_GAP_PITCHES * pitch or (gap >= MIN_HEADER_GAP_PITCHES * pitch and all(kinds.values())):
            if all(kinds.values()):
                found.update(kinds)
            break
    is_above_label = False
    for row_idx in range(min(MAX_BOTTOM_FURNITURE_ROWS, len(rows) - 1)):
        edge_lines = [ln for row in rows[len(rows) - 1 - row_idx:] for ln in row]
        is_set_off = row_tops[len(rows) - 1 - row_idx] - row_tops[len(rows) - 2
                                                                  - row_idx] >= MIN_FURNITURE_GAP_PITCHES * pitch
        if any(ln.id in found for ln in edge_lines):
            break
        if not all(len(ln.text) <= MAX_FURNITURE_LENGTH_SHARE * median_length
                   for ln in (rows[-2] if is_above_label and row_idx == 1 else edge_lines)):
            if row_idx == 0 and is_set_off:  # it may be a library's label, with the page's number above it
                is_above_label = True
                continue
            break
        if is_set_off:
            for row in rows[len(rows) - 1 - row_idx:]:
                is_label = max(ln.box.bottom for ln in row) >= MIN_LABEL_BOTTOM_SHARE * page_height
                row_kind = _classify_bottom_line(_join_row_text(row), is_label)
                kinds = {ln.id: _classify_bottom_line(ln.text, is_label) or row_kind
                         for ln in row}  # a mark may be read in pieces
                found.update((i, kind) for i, kind in kinds.items() if kind in (
                    {RegionType.PAGE_NUMBER} if is_above_label else FURNITURE_REGIONS))
            if row_idx == 0 and not any(ln.id in found for ln in edge_lines):
                is_above_label = True
                continue
            break
    return found


def _classify_top_line(text: str, has_capital_headers: bool = False) -> RegionType | None:
    """Page number; a header with a page number at an end, or between dictionary guide words
    ("Gomorrah. 136 Hagoth."); a header in capitals, in a book whose headers are (capitals); or None:
    other short top lines may be chapter titles."""
    if PAGE_NUMBER_PATTERN.match(text):
        return RegionType.PAGE_NUMBER
    if (EDGE_NUMBER_PATTERN.search(text) or MIDDLE_NUMBER_PATTERN.search(text)
        or (has_capital_headers and _is_in_capitals(text))):
        return RegionType.RUNNING_HEADER
    return None


def _classify_bottom_line(text: str, is_label: bool = False) -> RegionType | None:
    """Page number; catchword; signature mark, and whatever stands where labels do (label); or None: the last line of
    the text, a note or a date may be short and set off too."""
    if PAGE_NUMBER_PATTERN.match(text):
        return RegionType.PAGE_NUMBER
    words = text.split()
    if len(words) == 1 and any(c.isalpha() for c in text) and not any(c.isdigit() for c in text):
        return RegionType.CATCHWORD
    if (is_label or len("".join(words)) <= MAX_SIGNATURE_MARK_CHARACTERS or (SHEET_NUMBER_PATTERN.search(text)
                                                                             and not NOTE_START_PATTERN.match(text))):
        return RegionType.SIGNATURE_MARK
    return None


def _list_text_lines(page: Page) -> list[Line]:
    return [ln for r in _list_text_regions(page) for ln in r.lines] + _build_table_rows(page)


def _build_table_rows(page: Page) -> list[Line]:
    """The rows of the page's tables, each as one line: what stands above and below furniture."""
    row_lines = []
    for region in page.regions:
        if region.table is None or region.fallback_image is not None:
            continue
        lines = {ln.id: ln for ln in region.lines}
        rows: dict[int, list[Line]] = {}
        for cell in region.table.cells:
            if cell.rows == 1:
                rows.setdefault(cell.row, []).extend(lines[i] for i in cell.line_ids if i in lines)
        row_lines += [Line(f"{region.id}-row{n}", find_enclosing_box([ln.box for ln in row]),
                           [w for ln in row for w in ln.words])
                      for n, row in rows.items() if row]
    return row_lines


def _split_line_numbers(regions: list[Region], skipped_ids: set[str]) -> tuple[list[Region], list[str]]:
    """Numbers at either end of a text line (not in skip), set off by at least MIN_NUMBER_GAP_LINE_HEIGHTS line heights,
    become lines of their own (in the same region); returns the regions and the new lines' ids."""
    number_line_ids, split_regions = [], []
    for region in regions:
        lines = []
        for line in region.lines:
            words = line.words
            if line.id in skipped_ids:
                lines.append(line)
                continue
            if (len(words) >= 2 and LINE_NUMBER_PATTERN.match(words[-1].text)
                and words[-1].box.x - words[-2].box.right >= MIN_NUMBER_GAP_LINE_HEIGHTS * line.box.h):
                number_words, rest_words = [words[-1]], words[:-1]
            elif (len(words) >= 2 and LINE_NUMBER_PATTERN.match(words[0].text)
                  and words[1].box.x - words[0].box.right >= MIN_NUMBER_GAP_LINE_HEIGHTS * line.box.h):
                number_words, rest_words = [words[0]], words[1:]
            else:
                lines.append(line)
                continue
            number_line = replace(line, id=f"{line.id}-n", box=_enclose_words(number_words), words=number_words,
                                  baseline=None)
            lines += [replace(line, box=_enclose_words(rest_words), words=rest_words), number_line]
            number_line_ids.append(number_line.id)
        split_regions.append(replace(region, lines=lines) if len(lines) != len(region.lines) else region)
    return split_regions, number_line_ids


def _measure_line_pitch(regions: list[Region]) -> float:
    """The usual distance from a row to the next, inside a block: the rows of two columns may lie between each other."""
    line_height = median(ln.box.h for r in regions for ln in r.lines)
    steps = []
    for region in regions:
        row_tops = [min(ln.box.y for ln in row) for row in _group_rows(region.lines)]
        steps += [b - a for a, b in zip(row_tops, row_tops[1:]) if 0.5 * line_height < b - a < 2 * line_height]
    return median(steps) if steps else 1.2 * line_height


def _group_rows(lines: list[Line]) -> list[list[Line]]:
    """Lines grouped into rows, top to bottom: a line whose middle is above the bottom of a row's first
    line shares that row (a header and its page number, read as two lines at slightly different heights)."""
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda ln: ln.box.y):
        if rows and line.box.y + line.box.h / 2 < rows[-1][0].box.bottom:
            rows[-1].append(line)
        else:
            rows.append([line])
    return rows


def _group_number_columns(numbers: list[Line]) -> list[list[Line]]:
    """The numbers that stand under each other, top to bottom; the columns from left to right."""
    columns: list[list[Line]] = []
    for number in sorted(numbers, key=lambda ln: ln.box.x):
        if columns and number.box.x < max(n.box.right for n in columns[-1]):
            columns[-1].append(number)
        else:
            columns.append([number])
    return [sorted(column, key=lambda ln: ln.box.y) for column in columns]


def _can_count_lines(column: list[Line], pitch: float) -> bool:
    """Whether a column's numbers may count the lines beside them: most stand apart and rise no faster than lines."""
    if len(column) < MIN_NUMBERS_IN_COLUMN:
        return True
    mismatch_count = 0
    for a, b in zip(column, column[1:]):
        line_steps = (b.box.y - a.box.y) / pitch
        mismatch_count += line_steps < MIN_LINE_NUMBER_STEP_PITCHES or int(b.text) - int(a.text) > line_steps + 1
    return 2 * mismatch_count <= len(column) - 1


def _join_numbers(regions: list[Region], column: list[Line], rules: list[Rule]) -> list[Region]:
    """The regions with a column's numbers in the lines they are printed neighbors: all at the end of the lines on
    their left, or all at the start of those on their right, whichever are nearer. A number alone on its row stays, and
    a line across a printed rule is no neighbor: it is the next column's."""
    lines = [ln for r in regions for ln in r.lines]
    number_ids = {number.id for number in column}  # a number may have taken in one from the column to its left by now
    neighbors = [(ln, *(other if other and not is_divided(ln.box, other.box, rules) else None
                        for other in _find_row_neighbors(ln, lines))) for ln in lines if ln.id in number_ids]
    to_left = [number.box.x - left.box.right for number, left, _ in neighbors if left]
    to_right = [right.box.x - number.box.right for number, _, right in neighbors if right]
    if not to_left and not to_right:
        return regions
    is_at_end = bool(to_left) and (not to_right or median(to_left) <= median(to_right))
    if not is_at_end:  # what follows a column starts at one edge; farther off stands another table or column of text
        max_distance = median(to_right) + MAX_ROW_START_SPREAD_LINE_HEIGHTS * median(number.box.h
                                                                                     for number, _, _ in neighbors)
        neighbors = [(n, left, right if right and right.box.x - n.box.right <= max_distance else None)
                     for n, left, right in neighbors]
    number_by_line = {(left if is_at_end else right).id: number for number, left, right in neighbors
                      if (left if is_at_end else right)}
    joined_ids = {number.id for number in number_by_line.values()}
    joined_regions = []
    for region in regions:
        kept_lines = []
        for line in region.lines:
            if line.id in joined_ids:
                continue
            number = number_by_line.get(line.id)
            if number is not None:
                words = [*line.words, *number.words] if is_at_end else [*number.words, *line.words]
                line = replace(line, words=words, box=line.box.union(number.box))
            kept_lines.append(line)
        if kept_lines == region.lines:
            joined_regions.append(region)
        elif kept_lines:
            joined_regions.append(replace(region, lines=kept_lines,
                                          box=find_enclosing_box([region.box, *(ln.box for ln in kept_lines)])))
    return joined_regions


def _find_row_neighbors(number: Line, lines: list[Line]) -> tuple[Line | None, Line | None]:
    """The lines next to a number on its row: to its left and to its right."""
    middle = number.box.y + number.box.h / 2
    row = [ln for ln in lines if ln.id != number.id and ln.box.y <= middle < ln.box.bottom]
    left = [ln for ln in row if ln.box.right <= number.box.x + number.box.w / 2]
    right = [ln for ln in row if ln.box.x >= number.box.x + number.box.w / 2]
    return max(left, key=lambda ln: ln.box.right, default=None), min(right, key=lambda ln: ln.box.x, default=None)


def _find_margin_numbers(lines: list[Line]) -> list[str]:
    """Lines that are only a number and stand outside the text column (past the right edge most lines
    reach, or before their left edge)."""
    if len(lines) < 4:
        return []
    line_height = median(ln.box.h for ln in lines)
    right, left = median(ln.box.right for ln in lines), median(ln.box.x for ln in lines)
    return [ln.id for ln in lines if LINE_NUMBER_PATTERN.match(ln.text)
            and (ln.box.x >= right - line_height or ln.box.right <= left + line_height)]


def _build_word_test(book: Book) -> Callable[[str], bool]:
    """Whether a word is one of the book's languages; their word lists are loaded when it is first asked."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import count_known_words, load_lexicon

    def is_known(word: str) -> bool:
        found, count = count_known_words(word, [load_lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages
                                                if lang in LANGUAGE_MODELS])
        return count > 0 and found == count

    return is_known


def _is_speck(line: Line) -> bool:
    """A mark on the paper read as a line: signs without a letter or figure, or one or two letters read badly."""
    text = line.text.strip()
    if len(text) > 2 or PAGE_NUMBER_PATTERN.match(text):
        return False
    return (not any(ch.isalnum() for ch in text) or max((w.confidence for w in line.words),
                                                        default=0.0) < MAX_SPECK_CONFIDENCE)


def _is_in_capitals(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 4 and sum(c.isupper() for c in letters) >= MIN_CAPITALS_SHARE * len(letters)


def _join_row_text(row: list[Line]) -> str:
    return " ".join(ln.text for ln in sorted(row, key=lambda ln: ln.box.x))


def _list_text_regions(page: Page) -> list[Region]:
    """The regions furniture may stand in: not tables, whose rows of figures look like it."""
    return [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.table is None]


def _enclose_words(words: list) -> Box:
    x0, y0 = min(w.box.x for w in words), min(w.box.y for w in words)
    return Box(x0, y0, max(w.box.right for w in words) - x0, max(w.box.bottom for w in words) - y0)
