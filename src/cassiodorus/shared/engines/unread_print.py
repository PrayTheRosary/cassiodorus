"""Print that Tesseract's layout passed over, found on the page once it is read.

Tesseract leaves out words that its layout takes for noise or for part of a picture: a word beside a drop
cap, a heading between two rules, the start of a line in a narrow column. Ink the size of letters that no
word covers shows where. Each such area is read by itself (tesseract_reader.py); what is read with confidence joins
the line or the block it was printed in, or makes a block of its own."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import Box, Line, RegionType, Word, enclosing
from .hocr_parser import mean_confidence

LETTER_HEIGHT = 0.25, 1.3  # a letter's height, as a share of the page's usual line box...
LETTER_WIDTH = 3.0  # ...its width at most (letters that touch)...
LETTER_INK = 0.03  # ...and its ink at least, as a share of the line box's height squared
LETTERS = 5  # letters an area has at least
LETTER_GAP = 0.15  # letters this close, in line heights, are in one word...
WORD_GAP, LINE_GAP = 1.2, 0.9  # ...and these in one area
MARGIN = 3  # pixels above and below an area
SIDES = 0.6  # line heights on both sides of an area, for a worn or broken letter at a line's end
MIN_CONFIDENCE = 0.7  # under it an area holds no print, or little that can be read (dev: noise reads at 0.6 or less)...
MIN_LINE, LINE_LETTERS = 0.6, 4  # ...only its lines read with this confidence, and with this many letters, are kept...
MIN_SURE = 0.8  # ...or whose sure words were read with this: "Festa Junii." with one word at 0 (dev: 3 lines, 14% wrong)
MIN_WORD = 0.5  # and no line without a word read with this confidence; the line's other words are kept with it...
WORD_LETTERS = 3  # ...when they have this many letters (dev: one letter in six is wrong in those; shorter ones are noise)
TALL = 1.6  # times the usual line's height from which print is no letter of the text but a drop cap, a rule...
MISREAD = 0.35  # ...and a word read with less confidence than this is a drop cap run together with the words beside it
JOINED = 0.8  # line heights within which a word belongs to the line beside it, whatever its block...
JOINED_INSIDE = 3  # ...and within which it does in its own block, which may span columns
FEW = 5  # lines under which a part of a page does not show its usual line height
INSIDE = 0.7  # share of a line's width inside a block's sides at which it may belong to the block
NEAR = 1.2  # line heights above or below a block within which a line still belongs to it

Block = tuple[Box, RegionType, list[Line]]


def _usual_height(lines: list[Line]) -> float:
    return float(np.median([line.box.h for line in lines]))


def line_height(part: list[Line], page: list[Line]) -> float | None:
    """The usual height of the lines of a part of a page, or of the whole page when the part has few: in a strip with
    no more than a running title Tesseract often reads nothing. None when the page has no lines either."""
    lines = part if len(part) >= FEW else page
    return _usual_height(lines) if lines else None


def _misread(word: Word, size: float) -> bool:
    """Whether the word is likely a drop cap run together with the words beside it; size: the usual line height."""
    return word.box.h >= TALL * size and word.confidence < MISREAD


def _word_boxes(line: Line) -> list[Box]:
    """Where the line was read: its words, each as high as the line."""
    return [Box(w.box.x, line.box.y, w.box.w, line.box.h) for w in line.words]


def _without_misreads(lines: list[Line], size: float) -> list[Line]:
    out = []
    for line in lines:
        words = [w for w in line.words if not _misread(w, size)]
        if len(words) < len(line.words):
            line = replace(line, words=words, box=enclosing([w.box for w in words]) if words else line.box)
        if words:
            out.append(line)
    return out


def _marks(shape: tuple[int, int], boxes: np.ndarray, gap: float, line_gap: float = 0) -> tuple[int, np.ndarray]:
    """Number and labels of the groups that boxes (x, y, w, h) no further apart than these gaps form."""
    marks = np.zeros(shape, np.uint8)
    for x, y, w, h in boxes.tolist():
        marks[y:y + h, x:x + w] = 1
    kernel = np.ones((int(line_gap) | 1, int(gap) | 1), np.uint8)
    joined = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.connectedComponents(joined, connectivity=8)


def unread_areas(ink: np.ndarray, lines: list[Line], size: float | None) -> tuple[list[Box], np.ndarray]:
    """Areas of letters (ink: uint8, 1 for ink) in words of which nothing was read, and which ink is something else:
    words that were read, drop caps, rules. An area's image is to be read without that. size: see line_height."""
    nothing = [], np.zeros(ink.shape, bool)
    if size is None:
        return nothing
    lines = _without_misreads(lines, size)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    low, high = LETTER_HEIGHT
    letters = ((stats[:, 3] >= low * size) & (stats[:, 3] <= high * size) & (stats[:, 2] <= LETTER_WIDTH * size)
               & (stats[:, 4] >= LETTER_INK * size * size))
    letters[0] = False  # the paper
    read = np.zeros(ink.shape, bool)
    for b in (box for line in lines for box in _word_boxes(line)):
        read[max(b.y - 2, 0):b.bottom + 2, max(b.x - 4, 0):b.right + 4] = True
    x, y = centres[letters, 0].astype(int), centres[letters, 1].astype(int)
    boxes, covered = stats[letters, :4], read[y, x]
    # Tesseract's box may hold only the start of a word it read: the letters joined to it are read too
    count, words = _marks(ink.shape, boxes, LETTER_GAP * size)
    known = np.bincount(words[y[covered], x[covered]], minlength=count) > 0
    unread = ~known[words[y, x]] & ~covered
    if np.count_nonzero(unread) < LETTERS:
        return nothing
    count, areas = _marks(ink.shape, boxes[unread], WORD_GAP * size, LINE_GAP * size)
    of = areas[y[unread], x[unread]]
    height, width = ink.shape
    side, out = max(int(SIDES * size), MARGIN), []
    for i in np.flatnonzero(np.bincount(of, minlength=count) >= LETTERS):
        held = boxes[unread][of == i]
        x0, y0 = max(int(held[:, 0].min()) - side, 0), max(int(held[:, 1].min()) - MARGIN, 0)
        x1 = min(int((held[:, 0] + held[:, 2]).max()) + side, width)
        y1 = min(int((held[:, 1] + held[:, 3]).max()) + MARGIN, height)
        out.append(Box(x0, y0, x1 - x0, y1 - y0))
    larger = stats[:, 3] > TALL * size
    larger[0] = False
    ours = np.zeros(len(stats), bool)
    ours[np.flatnonzero(letters)[unread]] = True
    return out, ((read & (ink > 0)) | larger[labels]) & ~ours[labels]


def confident(lines: list[Line]) -> list[Line]:
    """What was read in an area as far as it can be trusted: only its clearest lines when it is likely no print."""
    clear, out = mean_confidence(lines) >= MIN_CONFIDENCE, []
    for line in lines:
        letters = [(w, sum(c.isalnum() for c in w.text)) for w in line.words]
        sure = [w for w, n in letters if n and w.confidence >= MIN_WORD]
        enough = sum(n for w, n in letters if w.confidence >= MIN_WORD) >= LINE_LETTERS
        if sure and (clear or enough and (mean_confidence([line]) >= MIN_LINE
                                          or mean_confidence([replace(line, words=sure)]) >= MIN_SURE)):
            out.append(replace(line, words=[w for w, n in letters
                                            if n and (w.confidence >= MIN_WORD or n >= WORD_LETTERS)]))
    return out


def _across(a: Box, b: Box) -> int:
    """Pixels between two boxes from side to side; negative where they overlap."""
    return max(a.x - b.right, b.x - a.right)


def _down(a: Box, b: Box) -> int:
    """Pixels between two boxes from top to bottom; negative where they overlap."""
    return max(a.y - b.bottom, b.y - a.bottom)


def _in_row(a: Box, b: Box) -> bool:
    return -_down(a, b) >= 0.5 * min(a.h, b.h)


def _with_words(line: Line, found: Line) -> Line:
    """The line with the words found beside it, each at its place."""
    words = sorted([*line.words, *found.words], key=lambda w: w.box.x)
    return replace(line, words=words, box=line.box.union(found.box))


def _placed(blocks: list[Block], found: Line) -> bool:
    """Puts the line into the block it was printed in: beside the nearest line of its row, or between two lines.
    False when it was printed in none."""
    size = found.box.h
    inside = [min(found.box.right, b.right) - max(found.box.x, b.x) >= INSIDE * found.box.w for b, _, _ in blocks]
    beside = []  # how far the nearest word of each line in its row is
    for n, (_, _, lines) in enumerate(blocks):
        for i, line in enumerate(lines):
            away = min(_across(w, found.box) for w in _word_boxes(line)) if _in_row(line.box, found.box) else -size
            if -size / 2 <= away <= (JOINED_INSIDE if inside[n] else JOINED) * size:
                beside.append((away, n, i))
    if beside:
        _, n, i = min(beside)
        new = [_with_words(blocks[n][2][i], found)]
        after = i + 1
    else:
        n = next((n for n, (b, _, _) in enumerate(blocks) if inside[n] and _down(b, found.box) <= NEAR * size), None)
        if n is None:
            return False
        i = after = sum(line.box.y + line.box.h / 2 < found.box.y + size / 2 for line in blocks[n][2])
        new = [found]
    box, rtype, lines = blocks[n]
    blocks[n] = (box.union(found.box), rtype, [*lines[:i], *new, *lines[after:]])
    return True


def _replaced(blocks: list[Block], found: list[Line]) -> list[Block]:
    """The blocks without the misread words in whose place something was found."""
    if not blocks:
        return []
    size = _usual_height([line for _, _, lines in blocks for line in lines])
    places = [(w.box.x + w.box.w / 2, w.box.y + w.box.h / 2) for line in found for w in line.words]
    out = []
    for box, rtype, lines in blocks:
        kept = []
        for line in lines:
            if any(_misread(w, size) and any(w.box.x <= x < w.box.right and w.box.y <= y < w.box.bottom
                                             for x, y in places) for w in line.words):
                kept += _without_misreads([line], size)
            else:
                kept.append(line)
        if kept:
            out.append((box, rtype, kept))
    return out


def _outside(found: list[Line], blocks: list[Block]) -> list[Line]:
    """The found lines without words inside a word that was read before: leftovers of its letters."""
    boxes = [w.box for _, _, lines in blocks for line in lines for w in line.words]
    out = []
    for line in found:
        words = [w for w in line.words
                 if not any(b.x <= w.box.x + w.box.w / 2 < b.right and b.y <= w.box.y + w.box.h / 2 < b.bottom
                            for b in boxes)]
        if words:
            out.append(replace(line, words=words, box=enclosing([w.box for w in words]))
                       if len(words) < len(line.words) else line)
    return out


def add_lines(blocks: list[Block], areas: list[list[Line]]) -> list[Block]:
    """The blocks, in reading order, with the lines read in each area, in place of what was misread there. Lines
    printed in no block make one of their own beside the nearest block above or below."""
    if not any(areas):
        return blocks
    out = _replaced(blocks, [line for area in areas for line in area])
    for area in [_outside(area, out) for area in areas]:
        alone = [line for line in area if not _placed(out, line)]
        if not alone:
            continue
        box = enclosing([line.box for line in alone])
        size = alone[0].box.h  # a block the box overlaps, such as one across two columns, tells less than others
        column = [(_down(b, box) < -size, abs(_down(b, box)), n + (b.y < box.y))
                  for n, (b, _, _) in enumerate(out) if _across(b, box) < 0]
        at = min(column)[2] if column else len(out)
        out.insert(at, (box, RegionType.TEXT, alone))
    return out
