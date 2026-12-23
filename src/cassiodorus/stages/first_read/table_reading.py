"""Stage 3's tables: their entries read one by one, and the table laid out as it is printed.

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

from cassiodorus.shared.engines.hocr_parser import mean_confidence
from cassiodorus.shared.model import (TEXT_REGIONS, Baseline, Box, Cell, Flag, Glyph, Line, Page, Region, RegionType,
                                      Rule, Table, Word, enclosing)
from cassiodorus.shared.model.line_measures import page_line_height
from .script_boundaries import label_from_text
from .table_grid import SIGN, Grid, find_tables, print_in, upright_strokes, without_letters
from .rule_measurement import measured

PICTURE = "-picture"  # in the id of a region that page_decoration.py made of a picture
MIN_LINES = 5  # pages with fewer lines read hold no table
DASH = 0.25, 0.4  # a dash is at most this tall and at least this wide
CROSS = 0.4, 1.1  # a plus sign is between these sizes
DITTO = 0.15, 0.45, 0.35  # each stroke of a ditto mark is between these heights and at most this wide
SPACE = 0.15  # space that sets a sign off from what stands before it
PAD = 14  # pixels of paper around an entry that is read
APART = 0.52  # space between the headings of one row; words of one stand nearer
MARKS = 0.15  # share of a table's figures that may have another decimal mark, for it to be a misreading
SURE = 0.5  # words of a heading read with less confidence than this are dirt, or print for unclaimed_print.py
CRUMB = 0.35  # a piece smaller than this and farther than this from a word is dirt
NARROW, ON_RULE = 0.15, 0.2  # a piece this narrow and this near an upright rule is a crumb of it
THROUGH = 0.7  # share of a head's height or width that a rule runs over to cut it
SHORT = 2.5  # line heights that a level rule under a heading is long at least
MEETS = 0.7  # line heights from a level rule, or the head's edge, within which an upright rule in the head ends
ROW_END = 0.55  # share of a row's height over which the end of an upright rule shows unbroken ink
OWN_RULE = 0.5  # share of a rule that is on the page's list already
LETTER = 0.5  # letters this tall show where a row's baseline is


@dataclass
class _Print:
    """The print of a table's area."""

    labels: np.ndarray  # the piece each pixel belongs to
    pieces: np.ndarray  # x, y, w, h and ink of each, on the page
    entry: np.ndarray  # whether it is an entry's...
    leader: np.ndarray  # ...or a leader's dot
    area: Box

    def within(self, x0: float, x1: float, y0: float, y1: float, which: np.ndarray) -> list[int]:
        """The pieces whose middle is there, from left to right."""
        x, y = self.pieces[:, 0] + self.pieces[:, 2] / 2, self.pieces[:, 1] + self.pieces[:, 3] / 2
        found = np.flatnonzero(which & (x >= x0) & (x < x1) & (y >= y0) & (y < y1))
        return sorted((int(i) for i in found), key=lambda i: self.pieces[i, 0])

    def box(self, own: list[int]) -> Box:
        return enclosing([Box(*map(int, self.pieces[i, :4])) for i in own])

    def mask(self, i: int) -> np.ndarray:
        x, y, w, h, _ = self.pieces[i]
        return self.labels[y - self.area.y:y + h - self.area.y, x - self.area.x:x + w - self.area.x] == i

    def alone(self, gray: np.ndarray, own: list[int]) -> tuple[np.ndarray, int, int]:
        """A gray image of these pieces on white paper, and where its corner is on the page."""
        b = self.box(own)
        x0, y0 = max(b.x - 6, self.area.x), max(b.y - 6, self.area.y)
        x1, y1 = min(b.right + 6, self.area.right), min(b.bottom + 6, self.area.bottom)
        labels = self.labels[y0 - self.area.y:y1 - self.area.y, x0 - self.area.x:x1 - self.area.x]
        near = cv2.dilate(np.isin(labels, own).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        image = np.where(near, gray[y0:y1, x0:x1], 255).astype(np.uint8)
        return cv2.copyMakeBorder(image, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255), x0 - PAD, y0 - PAD


def _is_cross(m: np.ndarray) -> bool:
    """Whether a piece is a plus sign: a level and an upright stroke, and nothing in the corners."""
    h, w = m.shape
    if min(h, w) < 8 or not 0.6 < w / h < 1.7:
        return False
    corners = sum(float(q.mean()) for q in (m[:h // 4, :w // 4], m[:h // 4, -(w // 4):], m[-(h // 4):, :w // 4],
                                            m[-(h // 4):, -(w // 4):]))
    return (corners < 0.15 and m[h // 3:h - h // 3].any(axis=0).mean() > 0.9
            and m[:, w // 3:w - w // 3].any(axis=1).mean() > 0.9)


def _sign(p: _Print, i: int, size: float) -> str:
    """A dash or a plus sign, by its shape; "" for anything else."""
    w, h = p.pieces[i, 2:4] / size
    if h <= DASH[0] and w >= DASH[1]:
        return "—"
    return "+" if CROSS[0] <= min(w, h) and max(w, h) <= CROSS[1] and _is_cross(p.mask(i)) else ""


def _mark(p: _Print, own: list[int], size: float) -> str:
    """An entry that is a sign alone or a ditto mark; "" for one that has to be read."""
    if len(own) == 1:
        return _sign(p, own[0], size)
    if len(own) != 2:
        return ""
    a, b = (p.pieces[i] / size for i in own)
    strokes = all(DITTO[0] <= q[3] <= DITTO[1] and q[2] <= DITTO[2] for q in (a, b))
    return "„" if strokes and abs(a[1] - b[1]) <= 0.15 and abs(a[0] - b[0]) <= 0.5 else ""


def _word(text: str, box: Box) -> Word:
    """A word of one sign that was known by its shape."""
    return Word(text, box, 1.0, glyphs=[Glyph(text, box, 1.0)])


def _by_entry(p: _Print, grid: Grid, size: float) -> list[list[list[int]]]:
    """The pieces of each entry of the body, row by row."""
    out = []
    for y0, y1 in grid.rows:
        row = [p.within(x0, x1, y0, y1, p.entry) for x0, x1 in grid.columns]
        for n, (own, after) in enumerate(zip(row, row[1:])):
            if not own or not after or (n and len(own) == 1) or not _sign(p, own[-1], size):
                continue
            x, _, w, _, _ = p.pieces[own[-1]]
            before = max((p.pieces[i, 0] + p.pieces[i, 2] for i in own[:-1]), default=-size)
            if p.pieces[after, 0].min() - (x + w) <= SIGN * size and x - before >= SPACE * size:
                after.insert(0, own.pop())
        out.append(row)
    return out


def _said(lines: list[Line]) -> str:
    return "".join(w.text for ln in lines for w in ln.words)


def _most_said(reads: list[list[Line]]) -> list[Line]:
    """The reading with the most confidence behind what it says, over all that say the same."""
    trust: Counter[str] = Counter()
    for lines in reads:
        trust[_said(lines)] += max(mean_confidence(lines), 0.01)
    reads = [lines for lines in reads if _said(lines)]
    return max(reads, key=lambda lines: trust[_said(lines)], default=[])


def _is_figure(text: str) -> bool:
    digits = sum(c.isdigit() for c in text)
    return digits > 0 and digits >= 0.5 * sum(c.isalnum() for c in text)


def _respelled(word: Word, letters: list[tuple[str, Glyph]]) -> Word:
    """The word with other text for some of its glyphs; "" drops one."""
    glyphs = [replace(g, text=text) for text, g in letters if text]
    return replace(word, text="".join(g.text for g in glyphs), glyphs=glyphs)


def _without_bars(word: Word) -> Word | None:
    """A figure without the bar that the end of a rule was read as; None when nothing else is left."""
    if not _is_figure(word.text) and word.text.strip("|"):
        return word
    word = _respelled(word, [("" if g.text == "|" else g.text, g) for g in word.glyphs]) if word.glyphs else word
    return word if word.text.strip("|") else None


def _with_dash(word: Word) -> Word:
    """The word with a dash for each two hyphens beside each other: Tesseract's name for the dash of a range."""
    if "--" not in word.text or len(word.glyphs) != len(word.text):
        return replace(word, text=word.text.replace("--", "—"))
    out: list[tuple[str, Glyph]] = []
    for g in word.glyphs:
        if g.text == "-" and out and out[-1][0] == "-":
            out[-1] = "—", replace(out[-1][1], text="—", box=out[-1][1].box.union(g.box))
        else:
            out.append((g.text, g))
    return _respelled(word, out)


def _shared_out(p: _Print, own: list[int], boxes: list[Box], upright: bool) -> list[list[int]]:
    """The pieces of print shared out among boxes beside each other (upright: under each other), each to the nearest."""
    out: list[list[int]] = [[] for _ in boxes]
    side = 1 if upright else 0
    spans = [(b.y, b.bottom) if upright else (b.x, b.right) for b in boxes]
    for i in own:
        at = p.pieces[i, side] + p.pieces[i, side + 2] / 2
        away = [max(a - at, at - b, 0) + 1e-3 * abs(at - (a + b) / 2) for a, b in spans]
        out[away.index(min(away))].append(i)
    return out


def _on_print(p: _Print, glyph: Glyph, own: list[int]) -> Glyph:
    """A letter as high as its print: some of the reader's boxes are as high as the line."""
    b = glyph.box
    under = [i for i in own if min(p.pieces[i, 0] + p.pieces[i, 2], b.right) - max(p.pieces[i, 0], b.x)
             >= 0.5 * min(p.pieces[i, 2], b.w)]
    if not under:
        return glyph
    top, bottom = p.box(under).y, p.box(under).bottom
    return replace(glyph, box=Box(b.x, top, b.w, bottom - top))


def _fitted(p: _Print, own: list[int], words: list[Word], size: float, upright: bool = False) -> list[Word]:
    """The words, each as large as its print: a reader's boxes take in paper, or leave out half a letter. upright: they
    are printed sideways."""
    if not words:
        return []
    prints = _shared_out(p, own, [w.box for w in words], upright)
    out = []
    side = 1 if upright else 0
    for word, print_ in zip(words, prints):
        start, end = (word.box.y, word.box.bottom) if upright else (word.box.x, word.box.right)
        print_ = [i for i in print_ if p.pieces[i, 2:4].max() >= CRUMB * size
                  or start - CRUMB * size < p.pieces[i, side] < end + CRUMB * size]
        if print_:
            box = p.box(print_)
            glyphs = [replace(word.glyphs[0], box=box)] if len(word.glyphs) == 1 else [
                _on_print(p, g, print_) for g in word.glyphs]
            word = replace(word, box=box, glyphs=glyphs)
        out.append(word)
    return out


def _read_entry(p: _Print, own: list[int], gray: np.ndarray, reader, size: float, first: bool) -> list[Word]:
    """The words of an entry; first: of the table's first column, where a dash is a word's, not a number's."""
    if not first and (mark := _mark(p, own, size)):
        return [_word(mark, p.box(own))]
    lead = []
    if not first and len(own) > 1 and (sign := _sign(p, own[0], size)):
        x, _, w, _, _ = p.pieces[own[0]]
        if p.pieces[own[1], 0] - (x + w) >= SPACE * size:
            lead, own = [_word(sign, p.box(own[:1]))], own[1:]
    lines = _most_said(reader.read_entry(*p.alone(gray, own)))
    words = [_with_dash(w) for ln in lines for word in ln.words if (w := _without_bars(word))]
    return lead + _fitted(p, own, words, size)


def _one_decimal_mark(rows: list[list[list[Word]]]) -> None:
    """The decimal mark most of the table's figures have, in all of them."""
    figures = [w for row in rows for words in row[1:] for w in words if len(re.findall(r"\d[.,]\d", w.text)) == 1]
    counts = Counter(re.search(r"\d([.,])\d", w.text)[1] for w in figures)
    if len(counts) < 2 or min(counts.values()) > MARKS * sum(counts.values()):
        return
    mark = counts.most_common(1)[0][0]
    for row in rows:
        for words in row[1:]:
            for n, w in enumerate(words):
                if any(w is f for f in figures) and "".join(g.text for g in w.glyphs) == w.text:
                    words[n] = _respelled(w, [(mark if g.text in ".," and 0 < k < len(w.glyphs) - 1
                                               and w.glyphs[k - 1].text.isdigit() and w.glyphs[k + 1].text.isdigit()
                                               else g.text, g) for k, g in enumerate(w.glyphs)])


def _row_baseline(p: _Print, row: list[list[int]], box: Box, size: float) -> Baseline:
    """Where a row's letters stand, from one side of the table to the other."""
    own = [i for entry in row for i in entry if p.pieces[i, 3] >= LETTER * size]
    if not own:
        feet = max((int(p.pieces[i, 1] + p.pieces[i, 3]) for entry in row for i in entry), default=box.bottom)
        return Baseline(((box.x, feet), (box.right, feet)))
    x, feet = p.pieces[own, 0] + p.pieces[own, 2] / 2, p.pieces[own, 1] + p.pieces[own, 3]
    slope, start = 0.0, float(np.median(feet))
    for _ in range(3):  # letters with descenders fall out
        near = np.abs(feet - start - slope * x) <= 0.12 * size
        if np.count_nonzero(near) < 8 or np.ptp(x[near]) < 0.5 * box.w:
            break
        slope, start = np.polyfit(x[near], feet[near], 1)
    return Baseline(tuple((at, round(start + slope * at)) for at in (box.x, box.right)))


def _body(p: _Print, grid: Grid, gray: np.ndarray, reader, size: float, name: str,
          first_row: int) -> tuple[list[Line], list[Cell]]:
    """The entries below the head."""
    entries = _by_entry(p, grid, size)
    rows = [[_read_entry(p, own, gray, reader, size, n == 0) if own else [] for n, own in enumerate(row)]
            for row in entries]
    _one_decimal_mark(rows)
    lines, cells = [], []
    for r, (row, (y0, y1)) in enumerate(zip(rows, grid.rows)):
        baseline = _row_baseline(p, entries[r], grid.box, size)
        for c, (words, (x0, x1)) in enumerate(zip(row, grid.columns)):
            words = sorted(words + [_word(".", p.box([i])) for i in p.within(x0, x1, y0, y1, p.leader)],
                           key=lambda w: w.box.x)
            if words:
                line = Line(f"{name}-r{first_row + r}-c{c}", enclosing([w.box for w in words]), words, baseline)
                lines.append(line)
                cells.append(Cell(first_row + r, c, [line.id]))
    return lines, cells


def _parts(area: Box, strokes: list[Box], level: list[Box], size: float) -> list[Box]:
    """A head with rules, cut where one runs all through it (of several, the one that does so most fully), and its parts
    again."""
    m = 0.5 * size
    across = [((min(r.right, area.right) - max(r.x, area.x)) / area.w, round(r.y + r.h / 2)) for r in level]
    down = [((min(s.bottom, area.bottom) - max(s.y, area.y)) / area.h, round(s.x + s.w / 2)) for s in strokes]
    across = [(share, y) for share, y in across if share >= THROUGH and area.y + m < y < area.bottom - m]
    down = [(share, x) for share, x in down if share >= THROUGH and area.x + m < x < area.right - m]
    if not across and not down:
        return [area]
    if max(down, default=(0, 0))[0] >= max(across, default=(0, 0))[0]:
        x = max(down)[1]
        halves = Box(area.x, area.y, x - area.x, area.h), Box(x, area.y, area.right - x, area.h)
    else:
        y = max(across)[1]
        halves = Box(area.x, area.y, area.w, y - area.y), Box(area.x, y, area.w, area.bottom - y)
    return [part for half in halves for part in _parts(half, strokes, level, size)]


def _turned_back(line: Line, height: int, x0: int, y0: int) -> Line:
    """A line that was read from an image turned with the clock, where it stands on the page. Its letters' places are
    of no use to later stages, which know level letters."""
    def back(b: Box) -> Box:
        return Box(x0 + b.y, y0 + height - b.right, b.h, b.w)

    return replace(line, box=back(line.box), baseline=None, turned=90,
                   words=[replace(w, box=back(w.box), glyphs=[]) for w in line.words])


def _read_heading(p: _Print, own: list[int], gray: np.ndarray, reader, size: float) -> list[Line]:
    """The lines of a heading, level or printed sideways."""
    image, x0, y0 = p.alone(gray, own)
    level = reader.read_entry(image, x0, y0, block=True)[0]
    box = p.box(own)
    if box.h > max(box.w, 2 * size):
        turned = reader.read_entry(np.rot90(image, -1), 0, 0, block=True)[0]
        if mean_confidence(turned) * len(_said(turned)) > mean_confidence(level) * len(_said(level)):
            level = [_turned_back(ln, image.shape[0], x0, y0) for ln in turned]
    level = [ln for ln in level if ln.words]
    upright = any(ln.turned for ln in level)
    out = []
    for line, print_ in zip(level, _shared_out(p, own, [ln.box for ln in level], not upright) if level else ()):
        words = [w for w in _fitted(p, print_, line.words, size, upright) if w.confidence >= SURE and w.text.strip("|")]
        if _said([line]).strip("|-—.,'") and words:
            box = enclosing([w.box for w in words])
            foot = None if upright else _row_baseline(p, [print_], box, size) if print_ else line.baseline
            out.append(replace(line, words=words, box=box, baseline=foot))
    return out


def _ruled_head(p: _Print, grid: Grid, strokes: list[Box], level: list[Box], gray: np.ndarray, reader, size: float,
                name: str) -> tuple[list[Line], list[Cell], list[float]]:
    """The headings between rules; the head's rows begin wherever one of them does."""
    area = Box(grid.box.x, grid.box.y, grid.box.w, grid.head - grid.box.y)
    parts = _parts(area, strokes, level, size)
    tops: list[float] = []
    for y in sorted(b.y for b in parts):
        if not tops or y - tops[-1] > 0.5 * size:
            tops.append(y)
    middles = [(a + b) / 2 for a, b in grid.columns]
    lines, cells = [], []
    for part in parts:
        own = p.within(part.x, part.right, part.y, part.bottom, p.entry)
        over = [n for n, x in enumerate(middles) if part.x <= x < part.right]
        if not own or not over:
            continue
        row = max(n for n, y in enumerate(tops) if y <= part.y + 0.5 * size)
        rows = sum(part.y + 0.5 * size < y < part.bottom - 0.5 * size for y in tops) + 1
        read = [replace(ln, id=f"{name}-h{row}-c{over[0]}-l{n}")
                for n, ln in enumerate(_read_heading(p, own, gray, reader, size))]
        if read:
            lines += read
            cells.append(Cell(row, over[0], [ln.id for ln in read], rows, len(over)))
    return lines, cells, tops


def _middles(p: _Print, grid: Grid) -> list[float]:
    """The middle of what each column holds below the head."""
    out = []
    for x0, x1 in grid.columns:
        own = p.within(x0, x1, grid.head, grid.box.bottom, p.entry)
        out.append((p.pieces[own, 0].min() + (p.pieces[own, 0] + p.pieces[own, 2]).max()) / 2 if own else (x0 + x1) / 2)
    return out


def _headings(p: _Print, row: list[int], middles: list[float], size: float) -> list[tuple[int, int, list[int]]]:
    """The headings of a row, and the first and last column each stands over: those whose middles it covers, else the
    one whose middle is nearest."""
    entries: list[list[int]] = []
    for i in row:
        if entries and p.pieces[i, 0] - max(p.pieces[k, 0] + p.pieces[k, 2] for k in entries[-1]) < APART * size:
            entries[-1].append(i)
        else:
            entries.append([i])
    out: list[tuple[int, int, list[int]]] = []
    for entry in entries:
        b = p.box(entry)
        nearest = min(range(len(middles)), key=lambda c: abs(middles[c] - b.x - b.w / 2))
        over = [c for c, x in enumerate(middles) if b.x <= x <= b.right] or [nearest]
        if out and over[0] <= out[-1][1]:  # one column cannot have two headings in a row
            out[-1] = out[-1][0], max(over[-1], out[-1][1]), out[-1][2] + entry
        else:
            out.append((over[0], over[-1], entry))
    return out


def _plain_head(p: _Print, grid: Grid, gray: np.ndarray, reader, size: float,
                name: str) -> tuple[list[Line], list[Cell], list[float]]:
    """The headings of a table without rules, row by row."""
    own = p.within(grid.box.x, grid.box.right, grid.box.y, grid.head, p.entry)
    rows: list[list[int]] = []
    letters = [i for i in own if p.pieces[i, 3] >= 0.4 * size]
    for i in sorted(letters, key=lambda i: p.pieces[i, 1] + p.pieces[i, 3] / 2):
        y = p.pieces[i, 1] + p.pieces[i, 3] / 2
        if rows and y - np.mean([p.pieces[k, 1] + p.pieces[k, 3] / 2 for k in rows[-1]]) <= 0.5 * size:
            rows[-1].append(i)
        else:
            rows.append([i])
    boxes = [p.box(row) for row in rows]
    lines, cells, tops, middles = [], [], [], _middles(p, grid)
    for n, box in enumerate(boxes):
        top = grid.box.y if n == 0 else round((boxes[n - 1].bottom + box.y) / 2)
        bottom = round((box.bottom + boxes[n + 1].y) / 2) if n + 1 < len(boxes) else grid.head
        tops.append(top)
        row = p.within(grid.box.x, grid.box.right, top, bottom, p.entry)
        for first, last, entry in _headings(p, row, middles, size):
            words = _fitted(p, entry, [w for ln in _most_said(reader.read_entry(*p.alone(gray, entry)))
                                       for w in ln.words], size)
            if words:
                line = Line(f"{name}-h{n}-c{first}", enclosing([w.box for w in words]), words,
                            _row_baseline(p, [entry], p.box(entry), size))
                lines.append(line)
                cells.append(Cell(n, first, [line.id], 1, last - first + 1))
    return lines, cells, tops


def _edges(spans: list[tuple[int, int]], first: float, last: float) -> list[float]:
    """The edges between spans, midway."""
    return [first, *((a[1] + b[0]) / 2 for a, b in zip(spans, spans[1:])), last]


def _goes_on(ink: np.ndarray, grid: Grid, size: float) -> list[Box]:
    """The ends of the table's upright rules that a level rule cuts off: a row high, and in line with a rule above."""
    out = []
    for s in grid.strokes:
        for y0, y1 in grid.rows:
            y0, y1 = round(y0), round(y1)
            in_line = [b for b in grid.strokes if abs(b.x + b.w / 2 - s.x - s.w / 2) <= ON_RULE * size]
            if any(min(b.bottom, y1) - max(b.y, y0) > 0.3 * (y1 - y0) for b in in_line + out
                   if abs(b.x + b.w / 2 - s.x - s.w / 2) <= ON_RULE * size) or abs(y0 - s.bottom) > size:
                continue
            m = max(round(ON_RULE * size), 1)
            x0 = max(s.x - m, 0)
            strip = ink[y0:y1, x0:s.right + m].astype(np.uint8)
            tall = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((max(round(ROW_END * (y1 - y0)), 3), 1), np.uint8))
            ys, xs = np.nonzero(tall)
            if len(ys) and np.ptp(xs) + 1 <= s.w + m:
                out.append(Box(int(x0 + xs.min()), int(y0 + ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1))
    return out


def _short_rules(ink: np.ndarray, grid: Grid, lines: list[Line], size: float) -> list[Box]:
    """Rules too short to be found on a page: those between the headings of a table, upright and level, and the ends of
    upright ones in the rows of its sums."""
    top, left = max(grid.box.y, 0), max(grid.box.x, 0)
    head = ink[top:grid.head, left:grid.box.right]
    if not grid.ruled:
        return []
    if head.shape[0] < size:
        return _goes_on(ink, grid, size)
    level = [Box(b.y, b.x, b.h, b.w) for b in upright_strokes(head.T, size) if b.h >= SHORT * size]
    ends = [0, head.shape[0], *(b.y for b in level)]  # an upright one begins or ends there, letters in two rows do not
    upright = [b for b in upright_strokes(head, size)
               if min(abs(e - y) for e in ends for y in (b.y, b.bottom)) <= MEETS * size]
    found = [Box(b.x + left, b.y + top, b.w, b.h) for b in upright + level]
    return without_letters(found, lines) + _goes_on(ink, grid, size)


def _read_table(ink: np.ndarray, gray: np.ndarray, grid: Grid, rules: list[Box], short: list[Box], reader, size: float,
                name: str, script: str | None) -> Region | None:
    p = _Print(*print_in(ink, grid.box, grid.strokes, rules + short, size), grid.box)
    for s in grid.strokes:
        x = p.pieces[:, 0] + p.pieces[:, 2] / 2
        p.entry &= ~((p.pieces[:, 2] <= NARROW * size) & (abs(x - s.x - s.w / 2) <= ON_RULE * size + s.w / 2))
    level = [r for r in rules + short if r.w > r.h]
    lines, cells, tops = [], [], []
    if grid.head > grid.box.y and grid.ruled:
        strokes = grid.strokes + [s for s in short if s.h > s.w]
        lines, cells, tops = _ruled_head(p, grid, strokes, level, gray, reader, size, name)
    elif grid.head > grid.box.y:
        lines, cells, tops = _plain_head(p, grid, gray, reader, size, name)
    body = _body(p, grid, gray, reader, size, name, len(tops))
    lines, cells = lines + body[0], sorted(cells + body[1], key=lambda c: (c.row, c.column))
    if not body[0]:
        return None
    by_id = {ln.id: ln for ln in lines}
    lines = [by_id[i] for c in cells for i in c.line_ids]
    table = Table(_edges(grid.columns, grid.box.x, grid.box.right),
                  [*tops, *_edges(grid.rows, grid.head, grid.box.bottom)], len(tops), cells)
    region = Region(name, RegionType.TABLE, enclosing([grid.box, *(ln.box for ln in lines)]), lines, script=script,
                    table=table, confidence=mean_confidence(lines))
    return label_from_text(region)[0]


def _with_table(regions: list[Region], table: Region) -> list[Region]:
    """The page's regions, in order, with the table in place of what was read there."""
    b = table.box

    def inside(box: Box) -> bool:
        return b.x <= box.x + box.w / 2 < b.right and b.y <= box.y + box.h / 2 < b.bottom

    out: list[Region] = []
    at = None
    for region in regions:
        if region.type not in TEXT_REGIONS or region.table is not None:
            out.append(region)
            continue
        if not region.lines:
            if region.fallback_image is not None and inside(region.box):
                at = len(out) if at is None else at
                continue
            out.append(region)
            continue
        kept = [replace(ln, words=words) for ln in region.lines
                if (words := [w for w in ln.words if not inside(w.box)])]
        if sum(len(ln.words) for ln in kept) == sum(len(ln.words) for ln in region.lines):
            out.append(region)
            continue
        kept = [replace(ln, box=enclosing([w.box for w in ln.words])) for ln in kept]
        above = [ln for ln in kept if ln.box.y + ln.box.h / 2 < b.y + b.h / 2]
        below = [ln for ln in kept if not any(ln is o for o in above)]
        if above:
            out.append(replace(region, lines=above, box=enclosing([ln.box for ln in above])))
        at = len(out) if at is None else at
        if below:
            name = f"{region.id}-below" if above else region.id
            out.append(replace(region, id=name, lines=below, box=enclosing([ln.box for ln in below])))
    if at is None:
        at = next((n for n, r in enumerate(out) if r.type in TEXT_REGIONS and r.box.y > b.y), len(out))
    return [*out[:at], table, *out[at:]]


def _more_rules(ink: np.ndarray, strokes: list[Box], known: list[Rule], size: float) -> list[Rule]:
    """The table's rules that are not among the page's yet."""
    out: list[Rule] = []
    for s in sorted(strokes, key=lambda s: -max(s.w, s.h)):
        covered = 0
        for b in (r.box for r in known + out if r.upright == (s.h > s.w)):
            across = abs(b.x + b.w / 2 - s.x - s.w / 2) if s.h > s.w else abs(b.y + b.h / 2 - s.y - s.h / 2)
            along = (min(b.bottom, s.bottom) - max(b.y, s.y)) if s.h > s.w else (min(b.right, s.right) - max(b.x, s.x))
            covered += max(along, 0) if across <= 0.3 * size else 0
        if covered < OWN_RULE * max(s.w, s.h):
            out += measured(ink, ink[s.y:s.bottom, s.x:s.right], s, size)
    return out


def read_tables(page: Page, book_height: float, reader, root: Path, unsure: Sequence[Line] = ()) -> tuple[Page, int]:
    """The page with its tables read entry by entry, and how many there are. reader: a recognizer with read_entry;
    unsure: lines read with too little confidence, whose blocks the page keeps as images."""
    texts = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.table is None]
    lines = [*(ln for r in texts for ln in r.lines), *unsure]
    if len(lines) < MIN_LINES or not page.images.bilevel or not page.images.gray:
        return page, 0
    size = page_line_height(page, book_height)
    bilevel, gray = (cv2.imread(str(root / path), cv2.IMREAD_GRAYSCALE)
                     for path in (page.images.bilevel, page.images.gray))
    if bilevel is None or gray is None or gray.shape != bilevel.shape or size <= 0:
        return page, 0
    ink = bilevel < 128
    level = [r.box for r in page.rules]
    pictures = [r.box for r in page.regions if r.type == RegionType.FIGURE and PICTURE in r.id]
    grids = find_tables(ink, lines, level, pictures, size)
    regions = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    rules, count = list(page.rules), 0
    for n, grid in enumerate(sorted(grids, key=lambda g: g.box.y)):
        script = next((r.script for r in texts if r.script), None)
        short = _short_rules(ink, grid, lines, size)
        table = _read_table(ink, gray, grid, level, short, reader, size, f"p{page.index:04d}-table{n}", script)
        if table is not None:
            regions, count = _with_table(regions, table), count + 1
            rules += _more_rules(ink, grid.strokes + short, rules, size)
    if not count:
        return page, 0
    order = iter(range(len(regions)))
    regions = [r if r.reading_order is None and r.type not in TEXT_REGIONS else replace(r, reading_order=next(order))
               for r in regions]
    return replace(page, regions=regions, rules=rules), count


def table_flags(counts: list[int]) -> list[Flag]:
    if not sum(counts):
        return []
    return [Flag(-1, f"tables: {sum(counts)} read entry by entry, on {sum(n > 0 for n in counts)} pages")]
