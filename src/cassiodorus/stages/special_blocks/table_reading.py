"""Stage 4's tables: their entries read one by one, and the table laid out as it is printed.

A page's reader takes a table's rows for lines and its columns for spaces: figures alone in their column are lost, signs
stand with the wrong number, a rule is a letter. table_grid.py finds where the rows and columns run. Here:

- each piece of print goes to the entry it stands in; a sign goes to the number after it;
- dashes, ditto marks, signs and a leader's dots are known by their shape. Any other entry is read from an image of its
  own print alone, in several ways, and what most ways say is taken;
- the figures of a table use one decimal mark: the few with another one get it;
- the head is cut where rules cut it, so that a heading may stand over several columns, in several lines, or be printed
  sideways. Without rules, each row of a head is a row of the table;
- the table becomes a region of its own, a line for each entry's line, with its layout (model.Table), in place of what
  was read there before. Upright rules that were too broken to be found alone are measured and join the page's rules.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.engines.hocr_parser import compute_mean_confidence
from cassiodorus.shared.model import (TEXT_REGIONS, Baseline, Box, Cell, Flag, Glyph, Line, Page, Region, RegionType,
                                      Rule, Table, Word, find_enclosing_box)
from cassiodorus.shared.model.line_measures import measure_page_line_height
from .broken_level_rules import part_broken_level_rules
from cassiodorus.stages.first_read.script_boundaries import label_from_text
from .level_ruled_tables import add_level_ruled_tables
from .table_grid import (
    LEADER_DOT_SIZE_AND_GAP_LINE_HEIGHTS,
    MAX_SIGN_WIDTH_OR_GAP_LINE_HEIGHTS,
    Grid,
    assign_rows,
    find_tables,
    extract_print,
    find_upright_strokes,
    drop_letter_stems,
)
from .rule_measurement import measure_rules

PICTURE_ID_PART = "-picture"  # in the id of a region that page_decoration.py made of a picture
MIN_LINES_FOR_TABLES = 5  # pages with fewer lines read hold no table
DASH_HEIGHT_AND_WIDTH_LINE_HEIGHTS = 0.25, 0.4  # a dash is at most this tall and at least this wide
MIN_MAX_PLUS_SIZE_LINE_HEIGHTS = 0.4, 1.1  # a plus sign is between these sizes
# each stroke of a ditto mark is between these heights and at most this wide
DITTO_STROKE_LIMITS_LINE_HEIGHTS = 0.15, 0.45, 0.35
MIN_SIGN_GAP_LINE_HEIGHTS = 0.15  # space that sets a sign off from what stands before it
ENTRY_PADDING_PX = 14  # pixels of paper around an entry that is read
MIN_HEADING_GAP_LINE_HEIGHTS = 0.52  # space between the headings of one row; words of one stand nearer
# share of a table's figures that may have another decimal mark, for it to be a misreading
MAX_ODD_DECIMAL_MARK_SHARE = 0.15
# words of a heading read with less confidence than this are dirt, or print for unclaimed_print.py
MIN_SIDEWAYS_HEIGHT_LINE_HEIGHTS = 1.5  # a heading higher than wide, and this high, may be printed sideways
# ink of a leader's dot, as a share of the usual full stop's in the same table (leaders: 1 to 1.5, specks: 0.3 to 0.7)
MIN_LEADER_DOT_INK_RATIO, MIN_FULL_STOPS_FOR_USUAL_SIZE = 0.65, 10  # where it has so many
MIN_HEADING_WORD_CONFIDENCE = 0.5
MAX_CRUMB_SIZE_LINE_HEIGHTS = 0.35  # a piece smaller than this and farther than this from a word is dirt
# a piece this narrow and this near an upright rule is a crumb of it
MAX_RULE_CRUMB_WIDTH_LINE_HEIGHTS, MAX_RULE_OFFSET_LINE_HEIGHTS = 0.15, 0.2
MIN_HEAD_CUT_SHARE = 0.7  # share of a head's height or width that a rule runs over to cut it
MIN_HEAD_RULE_LENGTH_LINE_HEIGHTS = 2.5  # line heights that a level rule under a heading is long at least
# line heights from a level rule, or the head's edge, within which an upright rule in the head ends
MAX_RULE_END_GAP_LINE_HEIGHTS = 0.7
MIN_RULE_END_HEIGHT_SHARE = 0.55  # share of a row's height over which the end of an upright rule shows unbroken ink
MIN_KNOWN_RULE_SHARE = 0.5  # share of a rule that is on the page's list already
MIN_LETTER_HEIGHT_LINE_HEIGHTS = 0.5  # letters this tall show where a row's baseline is
TALL_LETTER_PERCENTILE = 90  # of the heights of a table's letters: its capitals and those with a stem
MIN_ROW_PITCH_TO_CUT_LINE_HEIGHTS = 0.6  # letters of two rows this far apart are parted where they touch...
MIN_TOUCHING_HEIGHT_RATIO = 1.3  # ...when they are together this many times as tall as the table's tall letters...
MAX_TOUCH_INK_SHARE = 0.5  # ...in a row of pixels with at most this share of the ink of the fullest one


def build_table_flags(counts: list[int]) -> list[Flag]:
    if not sum(counts):
        return []
    return [Flag(-1, f"tables: {sum(counts)} read entry by entry, on {sum(n > 0 for n in counts)} pages")]


def read_tables(page: Page, book_line_height: float, reader, root: Path,
                unsure_lines: Sequence[Line] = ()) -> tuple[Page, int]:
    """The page with its tables read entry by entry, and how many there are. reader: a recognizer with read_entry;
    unsure_lines: lines read with too little confidence, whose blocks the page keeps as images."""
    text_regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.table is None]
    lines = [*(ln for r in text_regions for ln in r.lines), *unsure_lines]
    if len(lines) < MIN_LINES_FOR_TABLES or not page.images.bilevel or not page.images.gray:
        return page, 0
    line_height = measure_page_line_height(page, book_line_height)
    bilevel, gray = (cv2.imread(str(root / path), cv2.IMREAD_GRAYSCALE)
                     for path in (page.images.bilevel, page.images.gray))
    if bilevel is None or gray is None or gray.shape != bilevel.shape or line_height <= 0:
        return page, 0
    ink = bilevel < 128
    rule_boxes = [r.box for r in page.rules]
    picture_boxes = [r.box for r in page.regions if r.type == RegionType.FIGURE and PICTURE_ID_PART in r.id]
    grids = add_level_ruled_tables(find_tables(ink, lines, rule_boxes, picture_boxes, line_height), ink, lines,
                                   rule_boxes, line_height)
    regions = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    rules, count = list(page.rules), 0
    for table_idx, grid in enumerate(sorted(grids, key=lambda g: g.box.y)):
        script = next((r.script for r in text_regions if r.script), None)
        short_rules = _find_short_rules(ink, grid, lines, line_height)
        grid, remains, broken_rules = part_broken_level_rules(grid, ink, rule_boxes + short_rules, line_height)
        table = _read_table(ink, gray, grid, rule_boxes + remains, short_rules, reader, line_height,
                            f"p{page.index:04d}-table{table_idx}", script)
        if table is not None:
            regions, count = _insert_table(regions, table), count + 1
            rules += _find_missing_rules(ink, grid.strokes + short_rules, rules, line_height) + broken_rules
    if not count:
        return page, 0
    order = iter(range(len(regions)))
    regions = [r if r.reading_order is None and r.type not in TEXT_REGIONS else replace(r, reading_order=next(order))
               for r in regions]
    return replace(page, regions=regions, rules=rules), count


@dataclass
class _TablePrint:
    """The print of a table's area."""

    labels: np.ndarray  # the piece each pixel belongs to
    pieces: np.ndarray  # x, y, w, h and ink of each, on the page
    is_entry: np.ndarray  # whether it is an entry's...
    is_leader_dot: np.ndarray  # ...or a leader's dot
    area: Box

    def find_within(self, x0: float, x1: float, y0: float, y1: float, is_wanted: np.ndarray) -> list[int]:
        """The pieces whose middle is there, from left to right."""
        x, y = self.pieces[:, 0] + self.pieces[:, 2] / 2, self.pieces[:, 1] + self.pieces[:, 3] / 2
        found = np.flatnonzero(is_wanted & (x >= x0) & (x < x1) & (y >= y0) & (y < y1))
        return sorted((int(i) for i in found), key=lambda i: self.pieces[i, 0])

    def box(self, piece_ids: list[int]) -> Box:
        return find_enclosing_box([Box(*map(int, self.pieces[i, :4])) for i in piece_ids])

    def mask(self, piece_id: int) -> np.ndarray:
        x, y, w, h, _ = self.pieces[piece_id]
        return self.labels[y - self.area.y:y + h - self.area.y, x - self.area.x:x + w - self.area.x] == piece_id

    def cut_out(self, gray: np.ndarray, piece_ids: list[int]) -> tuple[np.ndarray, int, int]:
        """A gray image of these pieces on white paper, and where its corner is on the page."""
        box = self.box(piece_ids)
        x0, y0 = max(box.x - 6, self.area.x), max(box.y - 6, self.area.y)
        x1, y1 = min(box.right + 6, self.area.right), min(box.bottom + 6, self.area.bottom)
        labels = self.labels[y0 - self.area.y:y1 - self.area.y, x0 - self.area.x:x1 - self.area.x]
        is_near = cv2.dilate(np.isin(labels, piece_ids).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        image = np.where(is_near, gray[y0:y1, x0:x1], 255).astype(np.uint8)
        return cv2.copyMakeBorder(image, ENTRY_PADDING_PX, ENTRY_PADDING_PX, ENTRY_PADDING_PX, ENTRY_PADDING_PX,
                                  cv2.BORDER_CONSTANT, value=255), x0 - ENTRY_PADDING_PX, y0 - ENTRY_PADDING_PX


def _find_short_rules(ink: np.ndarray, grid: Grid, lines: list[Line], line_height: float) -> list[Box]:
    """Rules too short to be found on a page: those between the headings of a table, upright and level, and the ends of
    upright ones in the rows of its sums."""
    top, left = max(grid.box.y, 0), max(grid.box.x, 0)
    head_ink = ink[top:grid.head, left:grid.box.right]
    if not grid.is_ruled:
        return []
    if head_ink.shape[0] < line_height:
        return _find_rule_ends(ink, grid, line_height)
    level_rules = [Box(b.y, b.x, b.h, b.w) for b in find_upright_strokes(head_ink.T, line_height)
                   if b.h >= MIN_HEAD_RULE_LENGTH_LINE_HEIGHTS * line_height]
    end_ys = [0, head_ink.shape[0],
              *(b.y for b in level_rules)]  # an upright one begins or ends there, letters in two rows do not
    upright_rules = [b for b in find_upright_strokes(head_ink, line_height)
                     if min(abs(e - y) for e in end_ys
                            for y in (b.y, b.bottom)) <= MAX_RULE_END_GAP_LINE_HEIGHTS * line_height]
    short_rules = [Box(b.x + left, b.y + top, b.w, b.h) for b in upright_rules + level_rules]
    return drop_letter_stems(short_rules, lines) + _find_rule_ends(ink, grid, line_height)


def _find_rule_ends(ink: np.ndarray, grid: Grid, line_height: float) -> list[Box]:
    """The ends of the table's upright rules that a level rule cuts off: a row high, and in line with a rule above."""
    rule_ends = []
    for stroke in grid.strokes:
        for y0, y1 in grid.rows:
            y0, y1 = round(y0), round(y1)
            aligned_strokes = [b for b in grid.strokes
                               if abs(b.x + b.w / 2 - stroke.x - stroke.w / 2) <= MAX_RULE_OFFSET_LINE_HEIGHTS
                               * line_height]
            if any(min(b.bottom, y1) - max(b.y, y0) > 0.3 * (y1 - y0) for b in aligned_strokes + rule_ends
                   if abs(b.x + b.w / 2 - stroke.x - stroke.w / 2) <= MAX_RULE_OFFSET_LINE_HEIGHTS
                   * line_height) or abs(y0 - stroke.bottom) > line_height:
                continue
            margin = max(round(MAX_RULE_OFFSET_LINE_HEIGHTS * line_height), 1)
            x0 = max(stroke.x - margin, 0)
            strip_ink = ink[y0:y1, x0:stroke.right + margin].astype(np.uint8)
            tall_ink = cv2.morphologyEx(strip_ink, cv2.MORPH_OPEN,
                                        np.ones((max(round(MIN_RULE_END_HEIGHT_SHARE * (y1 - y0)), 3), 1), np.uint8))
            ys, xs = np.nonzero(tall_ink)
            if len(ys) and np.ptp(xs) + 1 <= stroke.w + margin:
                rule_ends.append(Box(int(x0 + xs.min()), int(y0 + ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1))
    return rule_ends


def _read_table(ink: np.ndarray, gray: np.ndarray, grid: Grid, rules: list[Box], short_rules: list[Box], reader,
                line_height: float, name: str, script: str | None) -> Region | None:
    table_print = _TablePrint(*extract_print(ink, grid.box, grid.strokes, rules + short_rules, line_height), grid.box)
    _drop_specks(table_print, line_height)
    for stroke in grid.strokes:
        x = table_print.pieces[:, 0] + table_print.pieces[:, 2] / 2
        table_print.is_entry &= ~((table_print.pieces[:, 2] <= MAX_RULE_CRUMB_WIDTH_LINE_HEIGHTS * line_height)
                                  & (abs(x - stroke.x - stroke.w / 2) <= MAX_RULE_OFFSET_LINE_HEIGHTS * line_height
                                     + stroke.w / 2))
    level_rules = [r for r in rules + short_rules if r.w > r.h]
    lines, cells, tops = [], [], []
    if grid.head > grid.box.y and grid.is_ruled:
        strokes = grid.strokes + [s for s in short_rules if s.h > s.w]
        lines, cells, tops = _read_ruled_head(table_print, grid, strokes, level_rules, gray, reader, line_height, name)
    elif grid.head > grid.box.y:
        lines, cells, tops = _read_plain_head(table_print, grid, gray, reader, line_height, name)
    body = _read_body(table_print, grid, gray, reader, line_height, name, len(tops))
    lines, cells = lines + body[0], sorted(cells + body[1], key=lambda c: (c.row, c.column))
    if not body[0]:
        return None
    line_by_id = {ln.id: ln for ln in lines}
    lines = [line_by_id[i] for c in cells for i in c.line_ids]
    table = Table(_find_edges(grid.columns, grid.box.x, grid.box.right),
                  [*tops, *_find_edges(grid.rows, grid.head, grid.box.bottom)], len(tops), cells)
    region = Region(name, RegionType.TABLE, find_enclosing_box([grid.box, *(ln.box for ln in lines)]), lines,
                    script=script, table=table, confidence=compute_mean_confidence(lines))
    return label_from_text(region)[0]


def _read_ruled_head(table_print: _TablePrint, grid: Grid, strokes: list[Box], level_rules: list[Box], gray: np.ndarray,
                     reader, line_height: float, name: str) -> tuple[list[Line], list[Cell], list[float]]:
    """The headings between rules; the head's rows begin wherever one of them does."""
    area = Box(grid.box.x, grid.box.y, grid.box.w, grid.head - grid.box.y)
    parts = _split_head(area, strokes, level_rules, line_height)
    tops: list[float] = []
    for y in sorted(b.y for b in parts):
        if not tops or y - tops[-1] > 0.5 * line_height:
            tops.append(y)
    middles = [(a + b) / 2 for a, b in grid.columns]
    lines, cells = [], []
    for part in parts:
        piece_ids = table_print.find_within(part.x, part.right, part.y, part.bottom, table_print.is_entry)
        covered_columns = [n for n, x in enumerate(middles) if part.x <= x < part.right]
        if not piece_ids or not covered_columns:
            continue
        row_idx = max(n for n, y in enumerate(tops) if y <= part.y + 0.5 * line_height)
        row_count = sum(part.y + 0.5 * line_height < y < part.bottom - 0.5 * line_height for y in tops) + 1
        heading_lines = [replace(ln, id=f"{name}-h{row_idx}-c{covered_columns[0]}-l{n}")
                         for n, ln in enumerate(_read_heading(table_print, piece_ids, gray, reader, line_height))]
        if heading_lines:
            lines += heading_lines
            cells.append(Cell(row_idx, covered_columns[0], [ln.id for ln in heading_lines], row_count,
                              len(covered_columns)))
    return lines, cells, tops


def _drop_specks(table_print: _TablePrint, line_height: float) -> None:
    """Without the specks among the leaders' dots: a leader's are as large as the full stops beside the letters."""
    is_dot, ink_sizes = table_print.is_leader_dot, table_print.pieces[:, 4]
    is_small = table_print.pieces[:, 2:4].max(axis=1) <= LEADER_DOT_SIZE_AND_GAP_LINE_HEIGHTS[0] * line_height
    is_full_stop = table_print.is_entry & is_small
    if np.count_nonzero(is_full_stop) >= MIN_FULL_STOPS_FOR_USUAL_SIZE:
        is_dot &= ink_sizes >= MIN_LEADER_DOT_INK_RATIO * np.median(ink_sizes[is_full_stop])


def _split_head(area: Box, strokes: list[Box], level_rules: list[Box], line_height: float) -> list[Box]:
    """A head with rules, cut where one runs all through it (of several, the one that does so most fully), and its parts
    again."""
    margin = 0.5 * line_height
    level_cuts = [((min(r.right, area.right) - max(r.x, area.x)) / area.w, round(r.y + r.h / 2)) for r in level_rules]
    upright_cuts = [((min(s.bottom, area.bottom) - max(s.y, area.y)) / area.h, round(s.x + s.w / 2)) for s in strokes]
    level_cuts = [(share, y) for share, y in level_cuts if share >= MIN_HEAD_CUT_SHARE
                  and area.y + margin < y < area.bottom - margin]
    upright_cuts = [(share, x) for share, x in upright_cuts if share >= MIN_HEAD_CUT_SHARE
                    and area.x + margin < x < area.right - margin]
    if not level_cuts and not upright_cuts:
        return [area]
    if max(upright_cuts, default=(0, 0))[0] >= max(level_cuts, default=(0, 0))[0]:
        x = max(upright_cuts)[1]
        halves = Box(area.x, area.y, x - area.x, area.h), Box(x, area.y, area.right - x, area.h)
    else:
        y = max(level_cuts)[1]
        halves = Box(area.x, area.y, area.w, y - area.y), Box(area.x, y, area.w, area.bottom - y)
    return [part for half in halves for part in _split_head(half, strokes, level_rules, line_height)]


def _read_heading(table_print: _TablePrint, piece_ids: list[int], gray: np.ndarray, reader,
                  line_height: float) -> list[Line]:
    """The lines of a heading, level or printed sideways."""
    image, x0, y0 = table_print.cut_out(gray, piece_ids)
    lines = reader.read_entry(image, x0, y0, block=True)[0]
    box = table_print.box(piece_ids)
    if box.h > max(box.w, MIN_SIDEWAYS_HEIGHT_LINE_HEIGHTS * line_height):
        best_score = _score_letters(lines)
        for degrees in (90, 270):  # against the clock: it reads upwards, or downwards
            turned_lines = reader.read_entry(np.rot90(image, -degrees // 90), 0, 0, block=True)[0]
            score = _score_letters(turned_lines)
            if score > best_score:
                best_score, lines = score, [_turn_back(ln, degrees, image.shape, x0, y0) for ln in turned_lines]
    lines = [ln for ln in lines if ln.words]
    is_sideways = any(ln.turned for ln in lines)
    sure_lines = []
    for line, line_pieces in zip(lines, _share_out_pieces(table_print, piece_ids, [ln.box for ln in lines],
                                                          not is_sideways) if lines else ()):
        words = [w for w in _fit_words(table_print, line_pieces, line.words, line_height, is_sideways)
                 if w.confidence >= MIN_HEADING_WORD_CONFIDENCE and w.text.strip("|")]
        if _join_text([line]).strip("|-—.,'") and words:
            box = find_enclosing_box([w.box for w in words])
            baseline = (None if is_sideways else _fit_row_baseline(table_print, [line_pieces], box, line_height)
                        if line_pieces else line.baseline)
            sure_lines.append(replace(line, words=words, box=box, baseline=baseline))
    return sure_lines


def _turn_back(line: Line, degrees: int, image_shape: tuple[int, ...], x0: int, y0: int) -> Line:
    """A line printed turned by so many degrees against the clock, which was read from the image turned level, where it
    stands on the page. Its letters' places are of no use to later stages, which know level letters."""
    def turn_box(b: Box) -> Box:
        if degrees == 90:
            return Box(x0 + b.y, y0 + image_shape[0] - b.right, b.h, b.w)
        return Box(x0 + image_shape[1] - b.bottom, y0 + b.x, b.h, b.w)

    return replace(line, box=turn_box(line.box), baseline=None, turned=degrees,
                   words=[replace(w, box=turn_box(w.box), glyphs=[]) for w in line.words])


def _read_plain_head(table_print: _TablePrint, grid: Grid, gray: np.ndarray, reader, line_height: float,
                     name: str) -> tuple[list[Line], list[Cell], list[float]]:
    """The headings of a table without rules, row by row."""
    piece_ids = table_print.find_within(grid.box.x, grid.box.right, grid.box.y, grid.head, table_print.is_entry)
    rows: list[list[int]] = []
    letters = [i for i in piece_ids if table_print.pieces[i, 3] >= 0.4 * line_height]
    for piece_id in sorted(letters, key=lambda i: table_print.pieces[i, 1] + table_print.pieces[i, 3] / 2):
        y = table_print.pieces[piece_id, 1] + table_print.pieces[piece_id, 3] / 2
        if (rows and y - np.mean([table_print.pieces[k, 1] + table_print.pieces[k, 3] / 2
                                  for k in rows[-1]]) <= 0.5 * line_height):
            rows[-1].append(piece_id)
        else:
            rows.append([piece_id])
    row_boxes = [table_print.box(row) for row in rows]
    lines, cells, tops, middles = [], [], [], _find_column_middles(table_print, grid)
    for row_idx, box in enumerate(row_boxes):
        top = grid.box.y if row_idx == 0 else round((row_boxes[row_idx - 1].bottom + box.y) / 2)
        bottom = round((box.bottom + row_boxes[row_idx + 1].y) / 2) if row_idx + 1 < len(row_boxes) else grid.head
        tops.append(top)
        row_pieces = table_print.find_within(grid.box.x, grid.box.right, top, bottom, table_print.is_entry)
        for first_column, last_column, entry in _find_headings(table_print, row_pieces, middles, line_height):
            words = _fit_words(table_print, entry,
                               [w for ln in _choose_reading(reader.read_entry(*table_print.cut_out(gray, entry)))
                                                    for w in ln.words], line_height)
            if words:
                line = Line(f"{name}-h{row_idx}-c{first_column}", find_enclosing_box([w.box for w in words]), words,
                            _fit_row_baseline(table_print, [entry], table_print.box(entry), line_height))
                lines.append(line)
                cells.append(Cell(row_idx, first_column, [line.id], 1, last_column - first_column + 1))
    return lines, cells, tops


def _find_column_middles(table_print: _TablePrint, grid: Grid) -> list[float]:
    """The middle of what each column holds below the head."""
    middles = []
    for x0, x1 in grid.columns:
        piece_ids = table_print.find_within(x0, x1, grid.head, grid.box.bottom, table_print.is_entry)
        middles.append((table_print.pieces[piece_ids, 0].min() + (table_print.pieces[piece_ids, 0]
                                                                  + table_print.pieces[piece_ids, 2]).max()) / 2
                       if piece_ids else (x0 + x1) / 2)
    return middles


def _find_headings(table_print: _TablePrint, piece_ids: list[int], middles: list[float],
                   line_height: float) -> list[tuple[int, int, list[int]]]:
    """The headings of a row, and the first and last column each stands covered_columns: those whose middles it covers,
    else the one whose middle is nearest."""
    entries: list[list[int]] = []
    for piece_id in piece_ids:
        if (entries and table_print.pieces[piece_id, 0] - max(table_print.pieces[k, 0] + table_print.pieces[k, 2]
                                                              for k in entries[-1]) < MIN_HEADING_GAP_LINE_HEIGHTS
            * line_height):
            entries[-1].append(piece_id)
        else:
            entries.append([piece_id])
    headings: list[tuple[int, int, list[int]]] = []
    for entry in entries:
        box = table_print.box(entry)
        nearest = min(range(len(middles)), key=lambda c: abs(middles[c] - box.x - box.w / 2))
        covered_columns = [c for c, x in enumerate(middles) if box.x <= x <= box.right] or [nearest]
        if headings and covered_columns[0] <= headings[-1][1]:  # one column cannot have two headings in a row
            headings[-1] = headings[-1][0], max(covered_columns[-1], headings[-1][1]), headings[-1][2] + entry
        else:
            headings.append((covered_columns[0], covered_columns[-1], entry))
    return headings


def _read_body(table_print: _TablePrint, grid: Grid, gray: np.ndarray, reader, line_height: float, name: str,
               first_row: int) -> tuple[list[Line], list[Cell]]:
    """The entries below the head."""
    _cut_letters_between_rows(table_print, grid, line_height)
    entries = _group_pieces_by_entry(table_print, grid, line_height)
    leader_dots = _sort_pieces_into_entries(table_print, grid, line_height, table_print.is_leader_dot)
    rows = [[_read_entry(table_print, own, gray, reader, line_height, n == 0) if own else []
             for n, own in enumerate(row)]
            for row in entries]
    _unify_decimal_marks(rows)
    lines, cells = [], []
    for row_idx, row in enumerate(rows):
        baseline = _fit_row_baseline(table_print, entries[row_idx], grid.box, line_height)
        for column_idx, words in enumerate(row):
            words = sorted(words + [_build_sign_word(".", table_print.box([i]))
                                    for i in leader_dots[row_idx][column_idx]],
                           key=lambda w: w.box.x)
            if words:
                line = Line(f"{name}-r{first_row + row_idx}-c{column_idx}", find_enclosing_box([w.box for w in words]),
                            words, baseline)
                lines.append(line)
                cells.append(Cell(first_row + row_idx, column_idx, [line.id]))
    return lines, cells


def _cut_letters_between_rows(table_print: _TablePrint, grid: Grid, line_height: float) -> None:
    """Part the letters of two rows that touch, a "p" and the "l" under it, where the piece has least ink: whole, it
    would leave one of the rows without its letter."""
    middles = [(top + bottom) / 2 for top, bottom in grid.rows]
    is_in_body = table_print.is_entry & (table_print.pieces[:, 1] >= grid.head)
    is_letter = is_in_body & (table_print.pieces[:, 3] >= MIN_LETTER_HEIGHT_LINE_HEIGHTS * line_height)
    if not is_letter.any():
        return
    min_height = MIN_TOUCHING_HEIGHT_RATIO * np.percentile(table_print.pieces[is_letter, 3], TALL_LETTER_PERCENTILE)
    parts = []
    for piece_id in np.flatnonzero(is_in_body & (table_print.pieces[:, 3] >= min_height)):
        x, y, w, h, _ = (int(value) for value in table_print.pieces[piece_id])
        held_middles = [middle - y for middle in middles if y <= middle < y + h]
        mask = table_print.mask(piece_id)
        row_ink = mask.sum(axis=1)
        cuts = [0]
        for upper, lower in zip(held_middles, held_middles[1:]):
            if lower - upper >= MIN_ROW_PITCH_TO_CUT_LINE_HEIGHTS * line_height:
                between = row_ink[int(upper) + 1:int(lower)]
                thinnest_rows = np.flatnonzero(between == between.min())
                cut = int(upper) + 1 + int(thinnest_rows[len(thinnest_rows) // 2])
                if row_ink[cut] <= MAX_TOUCH_INK_SHARE * row_ink.max():
                    cuts.append(cut)
        for top, bottom in zip(cuts, [*cuts[1:], h]):
            if len(cuts) > 1:
                rows, columns = np.nonzero(mask[top:bottom])
                part_id = piece_id if top == 0 else len(table_print.pieces) + len(parts)
                table_print.labels[y + top + rows - table_print.area.y, x + columns - table_print.area.x] = part_id
                box = [x + columns.min(), y + top + rows.min(), np.ptp(columns) + 1, np.ptp(rows) + 1, len(rows)]
                if top == 0:
                    table_print.pieces[piece_id] = box
                else:
                    parts.append(box)
    if parts:
        table_print.pieces = np.concatenate([table_print.pieces, np.array(parts, table_print.pieces.dtype)])
        table_print.is_entry = np.append(table_print.is_entry, np.ones(len(parts), bool))
        table_print.is_leader_dot = np.append(table_print.is_leader_dot, np.zeros(len(parts), bool))


def _group_pieces_by_entry(table_print: _TablePrint, grid: Grid, line_height: float) -> list[list[list[int]]]:
    """The pieces of each entry of the body, row by row."""
    rows = []
    for row in _sort_pieces_into_entries(table_print, grid, line_height, table_print.is_entry):
        for column_idx, (entry, next_entry) in enumerate(zip(row, row[1:])):
            if (not entry or not next_entry or (column_idx and len(entry) == 1)
                or not _identify_sign(table_print, entry[-1], line_height)):
                continue
            x, _, w, _, _ = table_print.pieces[entry[-1]]
            previous_right = max((table_print.pieces[i, 0] + table_print.pieces[i, 2] for i in entry[:-1]),
                                 default=-line_height)
            if (table_print.pieces[next_entry, 0].min() - (x + w) <= MAX_SIGN_WIDTH_OR_GAP_LINE_HEIGHTS * line_height
                and x - previous_right >= MIN_SIGN_GAP_LINE_HEIGHTS * line_height):
                next_entry.insert(0, entry.pop())
        rows.append(row)
    return rows


def _sort_pieces_into_entries(table_print: _TablePrint, grid: Grid, line_height: float,
                              is_wanted: np.ndarray) -> list[list[list[int]]]:
    """The wanted pieces of each entry of the body from left to right, row by row; none is in two entries."""
    rows: list[list[list[int]]] = [[[] for _ in grid.columns] for _ in grid.rows]
    for column_idx, (x0, x1) in enumerate(grid.columns):
        piece_ids = table_print.find_within(x0, x1, grid.head, grid.box.bottom + 1, is_wanted)
        for piece_id, row_idx in zip(piece_ids, assign_rows(table_print.pieces[piece_ids], grid.rows, line_height)):
            if row_idx >= 0:
                rows[row_idx][column_idx].append(piece_id)
    return rows


def _read_entry(table_print: _TablePrint, piece_ids: list[int], gray: np.ndarray, reader, line_height: float,
                is_first_column: bool) -> list[Word]:
    """The words of an entry; is_first_column: of the table's first column, where a dash is a word's, not a number's."""
    if not is_first_column and (mark := _identify_mark(table_print, piece_ids, line_height)):
        return [_build_sign_word(mark, table_print.box(piece_ids))]
    sign_words = []
    if not is_first_column and len(piece_ids) > 1 and (sign := _identify_sign(table_print, piece_ids[0], line_height)):
        x, _, w, _, _ = table_print.pieces[piece_ids[0]]
        if table_print.pieces[piece_ids[1], 0] - (x + w) >= MIN_SIGN_GAP_LINE_HEIGHTS * line_height:
            sign_words, piece_ids = [_build_sign_word(sign, table_print.box(piece_ids[:1]))], piece_ids[1:]
    lines = _choose_reading(reader.read_entry(*table_print.cut_out(gray, piece_ids)))
    words = [_merge_hyphens(w) for ln in lines for word in ln.words if (w := _drop_bars(word))]
    if not is_first_column:
        words = _drop_stops_before_number(words)
    return sign_words + _fit_words(table_print, piece_ids, words, line_height)


def _identify_mark(table_print: _TablePrint, piece_ids: list[int], line_height: float) -> str:
    """An entry that is a sign alone or a ditto mark; "" for one that has to be read."""
    if len(piece_ids) == 1:
        return _identify_sign(table_print, piece_ids[0], line_height)
    if len(piece_ids) != 2:
        return ""
    first, second = (table_print.pieces[i] / line_height for i in piece_ids)
    has_ditto_strokes = all(DITTO_STROKE_LIMITS_LINE_HEIGHTS[0] <= q[3] <= DITTO_STROKE_LIMITS_LINE_HEIGHTS[1]
                            and q[2] <= DITTO_STROKE_LIMITS_LINE_HEIGHTS[2] for q in (first, second))
    return "„" if has_ditto_strokes and abs(first[1] - second[1]) <= 0.15 and abs(first[0] - second[0]) <= 0.5 else ""


def _identify_sign(table_print: _TablePrint, piece_id: int, line_height: float) -> str:
    """A dash or a plus sign, by its shape; "" for anything else."""
    w, h = table_print.pieces[piece_id, 2:4] / line_height
    if h <= DASH_HEIGHT_AND_WIDTH_LINE_HEIGHTS[0] and w >= DASH_HEIGHT_AND_WIDTH_LINE_HEIGHTS[1]:
        return "—"
    return ("+" if MIN_MAX_PLUS_SIZE_LINE_HEIGHTS[0] <= min(w, h) and max(w, h) <= MIN_MAX_PLUS_SIZE_LINE_HEIGHTS[1]
            and _is_plus_sign(table_print.mask(piece_id)) else "")


def _is_plus_sign(mask: np.ndarray) -> bool:
    """Whether a piece is a plus sign: a level and an upright stroke, and nothing in the corners."""
    h, w = mask.shape
    if min(h, w) < 8 or not 0.6 < w / h < 1.7:
        return False
    corners = sum(float(q.mean()) for q in (mask[:h // 4, :w // 4], mask[:h // 4, -(w // 4):],
                                            mask[-(h // 4):, :w // 4],
                                            mask[-(h // 4):, -(w // 4):]))
    return (corners < 0.15 and mask[h // 3:h - h // 3].any(axis=0).mean() > 0.9
            and mask[:, w // 3:w - w // 3].any(axis=1).mean() > 0.9)


def _choose_reading(readings: list[list[Line]]) -> list[Line]:
    """The reading with the most confidence behind what it says, over all that say the same."""
    trust: Counter[str] = Counter()
    for lines in readings:
        trust[_join_text(lines)] += max(compute_mean_confidence(lines), 0.01)
    readings = [lines for lines in readings if _join_text(lines)]
    return max(readings, key=lambda lines: trust[_join_text(lines)], default=[])


def _merge_hyphens(word: Word) -> Word:
    """The word with a dash for each two hyphens beside each other: Tesseract's name for the dash of a range."""
    if "--" not in word.text or len(word.glyphs) != len(word.text):
        return replace(word, text=word.text.replace("--", "—"))
    letters: list[tuple[str, Glyph]] = []
    for glyph in word.glyphs:
        if glyph.text == "-" and letters and letters[-1][0] == "-":
            letters[-1] = "—", replace(letters[-1][1], text="—", box=letters[-1][1].box.union(glyph.box))
        else:
            letters.append((glyph.text, glyph))
    return _respell(word, letters)


def _fit_words(table_print: _TablePrint, piece_ids: list[int], words: list[Word], line_height: float,
               is_sideways: bool = False) -> list[Word]:
    """The words, each as large as its print: a reader's boxes take in paper, or leave out half a letter. is_sideways:
    they are printed sideways."""
    if not words:
        return []
    pieces_by_word = _share_out_pieces(table_print, piece_ids, [w.box for w in words], is_sideways)
    fitted = []
    axis = 1 if is_sideways else 0
    for word, word_pieces in zip(words, pieces_by_word):
        start, end = (word.box.y, word.box.bottom) if is_sideways else (word.box.x, word.box.right)
        word_pieces = [i for i in word_pieces
                       if table_print.pieces[i, 2:4].max() >= MAX_CRUMB_SIZE_LINE_HEIGHTS * line_height
                       or start - MAX_CRUMB_SIZE_LINE_HEIGHTS * line_height < table_print.pieces[i, axis] < end
                       + MAX_CRUMB_SIZE_LINE_HEIGHTS * line_height]
        if word_pieces:
            box = table_print.box(word_pieces)
            glyphs = [replace(word.glyphs[0], box=box)] if len(word.glyphs) == 1 else [
                _fit_glyph_height(table_print, g, word_pieces) for g in word.glyphs]
            word = replace(word, box=box, glyphs=glyphs)
        fitted.append(word)
    return fitted


def _share_out_pieces(table_print: _TablePrint, piece_ids: list[int], boxes: list[Box],
                      is_stacked: bool) -> list[list[int]]:
    """The pieces of print shared out among boxes beside each other (is_stacked: under each other), each to the
    nearest."""
    shares: list[list[int]] = [[] for _ in boxes]
    axis = 1 if is_stacked else 0
    spans = [(b.y, b.bottom) if is_stacked else (b.x, b.right) for b in boxes]
    for piece_id in piece_ids:
        middle = table_print.pieces[piece_id, axis] + table_print.pieces[piece_id, axis + 2] / 2
        distances = [max(a - middle, middle - b, 0) + 1e-3 * abs(middle - (a + b) / 2) for a, b in spans]
        shares[distances.index(min(distances))].append(piece_id)
    return shares


def _fit_glyph_height(table_print: _TablePrint, glyph: Glyph, piece_ids: list[int]) -> Glyph:
    """A letter as high as its print: some of the reader's boxes are as high as the line."""
    box = glyph.box
    glyph_pieces = [i for i in piece_ids if min(table_print.pieces[i, 0] + table_print.pieces[i, 2],
                                                box.right) - max(table_print.pieces[i, 0], box.x)
                    >= 0.5 * min(table_print.pieces[i, 2], box.w)]
    if not glyph_pieces:
        return glyph
    top, bottom = table_print.box(glyph_pieces).y, table_print.box(glyph_pieces).bottom
    return replace(glyph, box=Box(box.x, top, box.w, bottom - top))


def _unify_decimal_marks(rows: list[list[list[Word]]]) -> None:
    """The decimal mark most of the table's figures have, in all of them."""
    decimal_words = [w for row in rows for words in row[1:] for w in words if len(re.findall(r"\d[.,]\d", w.text)) == 1]
    mark_counts = Counter(re.search(r"\d([.,])\d", w.text)[1] for w in decimal_words)
    if len(mark_counts) < 2 or min(mark_counts.values()) > MAX_ODD_DECIMAL_MARK_SHARE * sum(mark_counts.values()):
        return
    mark = mark_counts.most_common(1)[0][0]
    for row in rows:
        for words in row[1:]:
            for word_idx, word in enumerate(words):
                if any(word is f for f in decimal_words) and "".join(g.text for g in word.glyphs) == word.text:
                    words[word_idx] = _respell(word, [(mark if g.text in ".," and 0 < k < len(word.glyphs) - 1
                                                       and word.glyphs[k - 1].text.isdigit()
                                                       and word.glyphs[k + 1].text.isdigit()
                                                       else g.text, g) for k, g in enumerate(word.glyphs)])


def _fit_row_baseline(table_print: _TablePrint, row: list[list[int]], box: Box, line_height: float) -> Baseline:
    """Where a row's letters stand, from one side of the table to the other."""
    letters = [i for entry in row
               for i in entry if table_print.pieces[i, 3] >= MIN_LETTER_HEIGHT_LINE_HEIGHTS * line_height]
    if not letters:
        feet = max((int(table_print.pieces[i, 1] + table_print.pieces[i, 3]) for entry in row for i in entry),
                   default=box.bottom)
        return Baseline(((box.x, feet), (box.right, feet)))
    x = table_print.pieces[letters, 0] + table_print.pieces[letters, 2] / 2
    feet = table_print.pieces[letters, 1] + table_print.pieces[letters, 3]
    slope, start = 0.0, float(np.median(feet))
    for _ in range(3):  # letters with descenders fall out
        is_near = np.abs(feet - start - slope * x) <= 0.12 * line_height
        if np.count_nonzero(is_near) < 8 or np.ptp(x[is_near]) < 0.5 * box.w:
            break
        slope, start = np.polyfit(x[is_near], feet[is_near], 1)
    return Baseline(tuple((at, round(start + slope * at)) for at in (box.x, box.right)))


def _insert_table(regions: list[Region], table: Region) -> list[Region]:
    """The page's regions, in order, with the table in place of what was read there."""
    table_box = table.box

    def is_inside(box: Box) -> bool:
        return (table_box.x <= box.x + box.w / 2 < table_box.right
                and table_box.y <= box.y + box.h / 2 < table_box.bottom)

    new_regions: list[Region] = []
    insert_idx = None
    for region in regions:
        if region.type not in TEXT_REGIONS or region.table is not None:
            new_regions.append(region)
            continue
        if not region.lines:
            if region.fallback_image is not None and is_inside(region.box):
                insert_idx = len(new_regions) if insert_idx is None else insert_idx
                continue
            new_regions.append(region)
            continue
        kept_lines = [replace(ln, words=words) for ln in region.lines
                      if (words := [w for w in ln.words if not is_inside(w.box)])]
        if sum(len(ln.words) for ln in kept_lines) == sum(len(ln.words) for ln in region.lines):
            new_regions.append(region)
            continue
        kept_lines = [replace(ln, box=find_enclosing_box([w.box for w in ln.words])) for ln in kept_lines]
        lines_above = [ln for ln in kept_lines if ln.box.y + ln.box.h / 2 < table_box.y + table_box.h / 2]
        lines_below = [ln for ln in kept_lines if not any(ln is o for o in lines_above)]
        if lines_above:
            new_regions.append(replace(region, lines=lines_above,
                                       box=find_enclosing_box([ln.box for ln in lines_above])))
        insert_idx = len(new_regions) if insert_idx is None else insert_idx
        if lines_below:
            region_id = f"{region.id}-below" if lines_above else region.id
            new_regions.append(replace(region, id=region_id, lines=lines_below,
                                       box=find_enclosing_box([ln.box for ln in lines_below])))
    if insert_idx is None:
        insert_idx = next((n for n, r in enumerate(new_regions) if r.type in TEXT_REGIONS and r.box.y > table_box.y),
                          len(new_regions))
    return [*new_regions[:insert_idx], table, *new_regions[insert_idx:]]


def _find_missing_rules(ink: np.ndarray, strokes: list[Box], known_rules: list[Rule], line_height: float) -> list[Rule]:
    """The table's rules that are not among the page's yet."""
    missing_rules: list[Rule] = []
    for stroke in sorted(strokes, key=lambda s: -max(s.w, s.h)):
        covered = 0
        for box in (r.box for r in known_rules + missing_rules if r.upright == (stroke.h > stroke.w)):
            offset = (abs(box.x + box.w / 2 - stroke.x - stroke.w / 2)
                      if stroke.h > stroke.w else abs(box.y + box.h / 2 - stroke.y - stroke.h / 2))
            overlap = ((min(box.bottom, stroke.bottom) - max(box.y, stroke.y))
                       if stroke.h > stroke.w else (min(box.right, stroke.right) - max(box.x, stroke.x)))
            covered += max(overlap, 0) if offset <= 0.3 * line_height else 0
        if covered < MIN_KNOWN_RULE_SHARE * max(stroke.w, stroke.h):
            missing_rules += measure_rules(ink, ink[stroke.y:stroke.bottom, stroke.x:stroke.right], stroke, line_height)
    return missing_rules


def _build_sign_word(text: str, box: Box) -> Word:
    """A word of one sign that was known by its shape."""
    return Word(text, box, 1.0, glyphs=[Glyph(text, box, 1.0)])


def _score_letters(lines: list[Line]) -> float:
    """How many letters and figures a reading has, each as good as its word is sure: signs are read out of letters that
    stand on their side."""
    return sum(w.confidence * sum(c.isalnum() for c in w.text) for ln in lines for w in ln.words)


def _join_text(lines: list[Line]) -> str:
    return "".join(w.text for ln in lines for w in ln.words)


def _drop_bars(word: Word) -> Word | None:
    """A figure without the bar that the end of a rule was read as; None when nothing else is left."""
    if not _is_number(word.text) and word.text.strip("|"):
        return word
    word = _respell(word, [("" if g.text == "|" else g.text, g) for g in word.glyphs]) if word.glyphs else word
    return word if word.text.strip("|") else None


def _drop_stops_before_number(words: list[Word]) -> list[Word]:
    """The words without full stops that stand alone before a number: crumbs of the rule beside it."""
    first_idx = next((n for n, word in enumerate(words) if word.text.strip(".")), 0)
    return words[first_idx:] if first_idx and _is_number(words[first_idx].text) else words


def _is_number(text: str) -> bool:
    digits = sum(c.isdigit() for c in text)
    return digits > 0 and digits >= 0.5 * sum(c.isalnum() for c in text)


def _respell(word: Word, letters: list[tuple[str, Glyph]]) -> Word:
    """The word with other text for some of its glyphs; "" drops one."""
    glyphs = [replace(g, text=text) for text, g in letters if text]
    return replace(word, text="".join(g.text for g in glyphs), glyphs=glyphs)


def _find_edges(spans: list[tuple[int, int]], first: float, last: float) -> list[float]:
    """The edges between spans, midway."""
    return [first, *((a[1] + b[0]) / 2 for a, b in zip(spans, spans[1:])), last]
