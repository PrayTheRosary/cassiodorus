"""Captions printed beside other text, which Tesseract reads straight across.

Text that runs around a picture goes on beside its caption, and two pictures side by side have theirs next to each
other. A line read across both mixes them, and types of two sizes in one line are misread as well. A white strip runs
down between them, with a picture over the caption. Each side is then read by itself (tesseract_reader.py)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from cassiodorus.shared.model import Box, Line, RegionType, Word, find_enclosing_box

# line heights the white strip is wide at least, beside text that runs around a picture...
MIN_STRIP_WIDTH_LINE_HEIGHTS = 0.4
MIN_CAPTION_GAP_LINE_HEIGHTS = 0.8  # ...and between two captions, where nothing but the pictures speaks for it
MIN_LINES_ACROSS, MIN_LINES_ACROSS_CAPTIONS = 2, 3  # lines read across the strip at least, in each case...
# ...with this many letters on each side, in words read with confidence: a picture's strokes and
MIN_LETTERS_PER_SIDE = 2
MIN_WORD_CONFIDENCE = 0.6  # shading are read as dashes and letters too, and a line across two texts is often misread
PICTURE_SEARCH_LINE_HEIGHTS = 4.0  # line heights over the caption that are looked at for its picture...
MIN_PICTURE_INK_SHARE = 0.005  # ...which has at least this share of ink there...
# ...of which at most this share was read as words (its lettering, or strokes taken for some)
MAX_PICTURE_WORD_SHARE = 0.3
# line heights a caption is wide at least: beside a picture a column of numbers is narrower
MIN_CAPTION_WIDTH_LINE_HEIGHTS = 5.0
MIN_LINES_BESIDE_PICTURE = 2  # lines beside the picture at least that begin or end at the strip...
MAX_STRIP_DISTANCE_LINE_HEIGHTS = 1.0  # ...within this many line heights...
MAX_EDGE_SHIFT_LINE_HEIGHTS = 0.3  # ...and this near to where they do, those beside the caption begin or end too...
MIN_SAME_EDGE_SHARE = 0.6  # ...or this share of them: a paragraph's first and last lines do not
STRIP_STEP_LINE_HEIGHTS = 0.25  # line heights by which the strip is followed down the page...
# ...until it is suddenly no wider than this share of what it was: a space in the text below it...
MIN_STRIP_WIDTH_RATIO = 0.6
MAX_BLANK_LINE_HEIGHTS = 0.9  # ...or until nothing is printed on either side for this many line heights
# line heights of a row of print: over the caption's first one there is paper, or its picture
MIN_MAX_ROW_LINE_HEIGHTS = 0.3, 1.4

Block = tuple[Box, RegionType, list[Line]]


@dataclass(frozen=True)
class SideBySideTexts:
    """Two texts side by side, and which of them are captions."""

    left: Box
    right: Box
    captions: tuple[bool, bool]


def split_off_captions(blocks: list[Block],
                       side_reads: list[tuple[SideBySideTexts, list[Line], list[Line]]]) -> list[Block]:
    """The blocks with each side of the strips as it was read alone: a caption makes a block of its own after the text
    beside it, and that text goes back where it was."""
    for texts, *sides in side_reads:
        area = texts.left.union(texts.right)
        split_blocks, insert_idx = [], None
        for box, region_type, lines in blocks:
            above = [ln for ln in lines if _get_middle_y(ln.box) < area.y]
            below = [ln for ln in lines if _get_middle_y(ln.box) >= area.bottom]
            if len(above) + len(below) == len(lines):
                split_blocks.append((box, region_type, lines))
                continue
            text_lines = [ln for side, caption in zip(sides, texts.captions) if not caption for ln in side]
            if insert_idx is None and (above or below or text_lines):
                split_blocks.append((box, region_type, [*above, *text_lines, *below]))
            elif above or below:
                split_blocks.append((box, region_type, [*above, *below]))
            insert_idx = len(split_blocks) if insert_idx is None else insert_idx
        caption_blocks = [(find_enclosing_box([ln.box for ln in side]), RegionType.CAPTION, side)
                          for side, caption in zip(sides, texts.captions) if caption and side]
        insert_idx = len(split_blocks) if insert_idx is None else insert_idx
        blocks = [*split_blocks[:insert_idx], *caption_blocks, *split_blocks[insert_idx:]]
    return [(find_enclosing_box([ln.box for ln in lines]) if lines else box, rtype, lines)
            for box, rtype, lines in blocks]


def find_side_captions(ink: np.ndarray, blocks: list[Block], line_height: float | None) -> list[SideBySideTexts]:
    """Where a caption and what is printed beside it were read as one text (ink: 1 for ink), from the top down."""
    lines = sorted((ln for _, _, found in blocks for ln in found if ln.words), key=lambda ln: _get_middle_y(ln.box))
    side_by_side: list[SideBySideTexts] = []
    for line_idx, line in enumerate(lines if line_height else []):
        if side_by_side and _get_middle_y(line.box) < side_by_side[-1].left.bottom:
            continue
        word_boxes = sorted((w.box for w in line.words), key=lambda b: b.x)
        gaps = [(q.x - p.right, p.right, q.x) for p, q in zip(word_boxes, word_boxes[1:])
                if q.x - p.right >= MIN_STRIP_WIDTH_LINE_HEIGHTS * line_height]
        found = next((texts for _, x0, x1 in sorted(gaps, reverse=True)
                      if (texts := _find_texts_at_gap(ink, lines, line_idx, x0, x1, line_height))), None)
        if found:
            side_by_side.append(found)
    return side_by_side


def _find_texts_at_gap(ink: np.ndarray, lines: list[Line], first_idx: int, x0: int, x1: int,
                       line_height: float) -> SideBySideTexts | None:
    """The two texts beside the strip that begins between two words of a line, if one of them is a caption."""
    strip_left, strip_right, strip_end = _follow_strip(ink, x0, x1, lines[first_idx].box, line_height)
    if strip_right - strip_left < MIN_STRIP_WIDTH_LINE_HEIGHTS * line_height:
        return None
    middle = (strip_left + strip_right) / 2
    # two texts read as one line are often misread: only the first line has to be read well
    lines_across = [ln for ln in lines[first_idx:] if _get_middle_y(ln.box) < strip_end
                    and _is_read_across(ln, middle, ln is lines[first_idx])]
    if len(lines_across) < MIN_LINES_ACROSS or lines_across[0] is not lines[first_idx]:
        return None
    left, right = min(ln.box.x for ln in lines_across), max(ln.box.right for ln in lines_across)
    tops = [_find_text_top(ink, x, y, lines_across[0].box, line_height)
            for x, y in ((left, strip_left), (strip_right, right))]
    is_caption = tuple(_is_under_picture(ink, lines, x, y, top, line_height)
                       for x, y, top in ((left, strip_left, tops[0]), (strip_right, right, tops[1])))
    if all(is_caption):
        is_found = (strip_right - strip_left >= MIN_CAPTION_GAP_LINE_HEIGHTS * line_height
                    and len(lines_across) >= MIN_LINES_ACROSS_CAPTIONS)
    else:
        is_found = (any(is_caption) and _has_same_edge(lines, lines_across, strip_left, strip_right,
                                                       tops[is_caption.index(True)], line_height,
                                                       is_left=is_caption[1]))
    if not is_found:
        return None
    top = min(t for t, caption in zip(tops, is_caption) if caption)
    held_boxes = [ln.box for ln in lines if top <= _get_middle_y(ln.box) < strip_end and ln.box.right > left
                  and ln.box.x < right]
    if not all(is_caption):  # the text beside the caption begins with a line of its own, a little higher or lower
        top = min([top, *(box.y for box in held_boxes)])
    bottom, cut_x = min(max(box.bottom for box in held_boxes), strip_end), int(middle)
    return SideBySideTexts(Box(left, top, cut_x - left, bottom - top), Box(cut_x, top, right - cut_x, bottom - top),
                           is_caption)


def _follow_strip(ink: np.ndarray, x0: int, x1: int, line: Box, line_height: float) -> tuple[int, int, int]:
    """The white strip that runs down from this line between columns x0 and x1: its sides, and the row it ends at."""
    taken = np.zeros(x1 - x0, bool)
    left, right, y, step = 0, x1 - x0, line.y, max(int(STRIP_STEP_LINE_HEIGHTS * line_height), 1)
    last_printed = line.bottom  # the last row with print beside the strip
    while y < ink.shape[0]:
        taken_next = taken | ink[y:y + step, x0:x1].any(axis=0)
        start, end = _find_widest_blank(taken_next)
        if (end - start < MIN_STRIP_WIDTH_LINE_HEIGHTS * line_height or y >= line.y + line_height
            and end - start < MIN_STRIP_WIDTH_RATIO * (right - left)):
            break
        inked_rows = np.flatnonzero(ink[y:y + step, line.x:line.right].any(axis=1))
        if len(inked_rows) and y + inked_rows[0] - last_printed >= MAX_BLANK_LINE_HEIGHTS * line_height:
            y = last_printed
            break
        last_printed = y + int(inked_rows[-1]) + 1 if len(inked_rows) else last_printed
        taken, left, right, y = taken_next, start, end, y + step
    return x0 + left, x0 + right, min(y, ink.shape[0])


def _find_widest_blank(taken: np.ndarray) -> tuple[int, int]:
    """Start and end of the longest run of columns without ink."""
    edges = np.flatnonzero(np.diff(np.concatenate(([1], taken.astype(np.int8), [1]))))
    if not len(edges):
        return 0, 0
    starts, ends = edges[::2], edges[1::2]
    widest_idx = int(np.argmax(ends - starts))
    return int(starts[widest_idx]), int(ends[widest_idx])


def _find_text_top(ink: np.ndarray, x0: int, x1: int, line: Box, line_height: float) -> int:
    """The top of the text that this line belongs to, between columns x0 and x1: up from the line, over rows of print
    and the paper between them, to a wider gap or to print that is taller than a line, a picture."""
    is_printed = np.count_nonzero(ink[:line.bottom, x0:x1], axis=1) > 1
    y = int(_get_middle_y(line))
    while y > 0 and is_printed[y - 1]:
        y -= 1
    while True:
        end = y
        while end > 0 and not is_printed[end - 1]:
            end -= 1
        start = end
        while start > 0 and is_printed[start - 1]:
            start -= 1
        if (end == 0 or y - end >= MAX_BLANK_LINE_HEIGHTS * line_height
            or not MIN_MAX_ROW_LINE_HEIGHTS[0] * line_height <= end - start <= MIN_MAX_ROW_LINE_HEIGHTS[1]
            * line_height):
            return y
        y = start


def _is_under_picture(ink: np.ndarray, lines: list[Line], x0: int, x1: int, top: int, line_height: float) -> bool:
    """Whether a picture stands over row top between these columns: ink there that is not text."""
    y0 = max(int(top - PICTURE_SEARCH_LINE_HEIGHTS * line_height), 0)
    if (x1 - x0 < MIN_CAPTION_WIDTH_LINE_HEIGHTS * line_height
        or top - y0 < PICTURE_SEARCH_LINE_HEIGHTS * line_height / 2):
        return False
    area = ink[y0:top, x0:x1]
    ink_count = np.count_nonzero(area)
    if ink_count < MIN_PICTURE_INK_SHARE * area.size:
        return False
    unread = area.copy()
    # a word as tall as the whole area is the picture itself, read as a letter
    word_boxes = [w.box for line in lines for w in _find_well_read_words(line)
                  if w.box.h < PICTURE_SEARCH_LINE_HEIGHTS * line_height]
    for box in (b for b in word_boxes if b.bottom > y0 and b.y < top):
        unread[max(box.y - y0, 0):max(box.bottom - y0, 0), max(box.x - x0, 0):max(box.right - x0, 0)] = 0
    return bool(ink_count - np.count_nonzero(unread) <= MAX_PICTURE_WORD_SHARE * ink_count)


def _has_same_edge(lines: list[Line], lines_across: list[Line], strip_left: int, strip_right: int, top: int,
                   line_height: float, is_left: bool) -> bool:
    """Whether the text on this side of the strip, right of it or left, keeps beside the caption the edge that it has
    beside the picture. Text that goes on under a picture in full width has a space there only by chance."""
    middle = (strip_left + strip_right) / 2
    picture_lines = [ln for ln in lines if top - PICTURE_SEARCH_LINE_HEIGHTS * line_height <= _get_middle_y(ln.box)
                     < top and not _is_read_across(ln, middle)]
    edges = [x for ln in picture_lines if (x := _find_text_edge(ln, middle, is_left)) is not None]
    edges = [x for x in edges if (strip_left - x if is_left else x - strip_right) <= MAX_STRIP_DISTANCE_LINE_HEIGHTS
             * line_height]
    if len(edges) < MIN_LINES_BESIDE_PICTURE:
        return False
    caption_edges = [_find_text_edge(ln, middle, is_left) for ln in lines_across]
    is_same = [x is not None and abs(x - float(np.median(edges))) <= MAX_EDGE_SHIFT_LINE_HEIGHTS * line_height
               for x in caption_edges]
    return sum(is_same) >= MIN_SAME_EDGE_SHARE * len(caption_edges)


def _get_middle_y(box: Box) -> float:
    return box.y + box.h / 2


def _is_read_across(line: Line, x: float, is_sure: bool = True) -> bool:
    """Whether the line has words with letters on both sides of column x: words read with confidence, if sure."""
    counts = [0, 0]
    for word in _find_well_read_words(line) if is_sure else line.words:
        counts[word.box.x + word.box.w / 2 >= x] += sum(c.isalpha() for c in word.text)
    return min(counts) >= MIN_LETTERS_PER_SIDE


def _find_text_edge(line: Line, x: float, is_left: bool) -> int | None:
    """Where the line's text left of column x ends, or right of it begins: by its words read with confidence, since a
    picture's shading beside it is read as stray letters."""
    word_boxes = [w.box for w in _find_well_read_words(line) if (w.box.x + w.box.w / 2 < x) == is_left]
    if not word_boxes:
        return None
    return max(b.right for b in word_boxes) if is_left else min(b.x for b in word_boxes)


def _find_well_read_words(line: Line) -> list[Word]:
    return [w for w in line.words if w.confidence >= MIN_WORD_CONFIDENCE]
