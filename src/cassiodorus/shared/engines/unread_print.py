"""Print that Tesseract's layout passed over, found on the page once it is read.

Tesseract leaves out words that its layout takes for noise or for part of a picture: a word beside a drop
cap, a heading between two rules, the start of a line in a narrow column. Ink the size of letters that no
word covers shows where. Each such area is read by itself (tesseract_reader.py); what is read with confidence joins
the line or the block it was printed in, or makes a block of its own."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import Box, Line, RegionType, Word, find_enclosing_box
from .hocr_parser import compute_mean_confidence

MIN_MAX_LETTER_HEIGHT_RATIO = 0.25, 1.3  # a letter's height, as a share of the page's usual line box...
MAX_LETTER_WIDTH_RATIO = 3.0  # ...its width at most (letters that touch)...
MIN_LETTER_INK_SHARE = 0.03  # ...and its ink at least, as a share of the line box's height squared
MIN_AREA_LETTERS = 5  # letters an area has at least
MAX_LETTER_GAP_LINE_HEIGHTS = 0.15  # letters this close, in line heights, are in one word...
MAX_WORD_GAP_LINE_HEIGHTS, MAX_LINE_GAP_LINE_HEIGHTS = 1.2, 0.9  # ...and these in one area
AREA_MARGIN_PX = 3  # pixels above and below an area
# line heights on both sides of an area, for a worn or broken letter at a line's end
AREA_SIDE_MARGIN_LINE_HEIGHTS = 0.6
# under it an area holds no print, or little that can be read (dev: noise reads at 0.6 or less)...
MIN_AREA_CONFIDENCE = 0.7
# ...only its lines read with this confidence, and with this many letters, are kept...
MIN_LINE_CONFIDENCE, MIN_SURE_LINE_LETTERS = 0.6, 4
# ...or whose sure words were read with this: "Festa Junii." with one word at 0 (dev: 3 lines, 14% wrong)
MIN_SURE_WORDS_CONFIDENCE = 0.8
# and no line without a word read with this confidence; the line's other words are kept with it...
MIN_WORD_CONFIDENCE = 0.5
# ...when they have this many letters (dev: one letter in six is wrong in those; shorter ones are noise)
MIN_UNSURE_WORD_LETTERS = 3
# times the usual line's height from which print is no letter of the text but a drop cap, a rule...
MIN_TALL_PRINT_LINE_HEIGHTS = 1.6
# ...and a word read with less confidence than this is a drop cap run together with the words beside it
MAX_MISREAD_CONFIDENCE = 0.35
# line heights within which a word belongs to the line beside it, whatever its block...
MAX_JOINED_GAP_LINE_HEIGHTS = 0.8
MAX_GAP_IN_BLOCK_LINE_HEIGHTS = 3  # ...and within which it does in its own block, which may span columns
MIN_LINES_FOR_USUAL_HEIGHT = 5  # lines under which a part of a page does not show its usual line height
MIN_WIDTH_INSIDE_BLOCK_SHARE = 0.7  # share of a line's width inside a block's sides at which it may belong to the block
MAX_BLOCK_DISTANCE_LINE_HEIGHTS = 1.2  # line heights above or below a block within which a line still belongs to it

Block = tuple[Box, RegionType, list[Line]]


def add_lines(blocks: list[Block], areas: list[list[Line]]) -> list[Block]:
    """The blocks, in reading order, with the lines read in each area, in place of what was misread there. Lines
    printed in no block make one of their own beside the nearest block above or below."""
    if not any(areas):
        return blocks
    merged_blocks = _drop_replaced_words(blocks, [line for area in areas for line in area])
    for area in [_drop_covered_words(area, merged_blocks) for area in areas]:
        unplaced_lines = [line for line in area if not _place_line(merged_blocks, line)]
        if not unplaced_lines:
            continue
        box = find_enclosing_box([line.box for line in unplaced_lines])
        # a block the box overlaps, such as one across two columns, tells less than others
        line_height = unplaced_lines[0].box.h
        positions = [(_measure_gap_down(b, box) < -line_height, abs(_measure_gap_down(b, box)), n + (b.y < box.y))
                     for n, (b, _, _) in enumerate(merged_blocks) if _measure_gap_across(b, box) < 0]
        insert_idx = min(positions)[2] if positions else len(merged_blocks)
        merged_blocks.insert(insert_idx, (box, RegionType.TEXT, unplaced_lines))
    return merged_blocks


def measure_line_height(part: list[Line], page: list[Line]) -> float | None:
    """The usual height of the lines of a part of a page, or of the whole page when the part has few: in a strip with
    no more than a running title Tesseract often reads nothing. None when the page has no lines either."""
    lines = part if len(part) >= MIN_LINES_FOR_USUAL_HEIGHT else page
    return _measure_usual_height(lines) if lines else None


def find_unread_areas(ink: np.ndarray, lines: list[Line], line_height: float | None) -> tuple[list[Box], np.ndarray]:
    """Areas of letters (ink: uint8, 1 for ink) in words of which nothing was read, and which ink is something else:
    words that were read, drop caps, rules. An area's image is to be read without that. line_height: see
    measure_line_height."""
    nothing = [], np.zeros(ink.shape, bool)
    if line_height is None:
        return nothing
    lines = _drop_misreads(lines, line_height)
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    low, high = MIN_MAX_LETTER_HEIGHT_RATIO
    is_letter = ((stats[:, 3] >= low * line_height) & (stats[:, 3] <= high * line_height)
                 & (stats[:, 2] <= MAX_LETTER_WIDTH_RATIO * line_height)
                 & (stats[:, 4] >= MIN_LETTER_INK_SHARE * line_height * line_height))
    is_letter[0] = False  # the paper
    is_read = np.zeros(ink.shape, bool)
    for box in (box for line in lines for box in _build_word_boxes(line)):
        is_read[max(box.y - 2, 0):box.bottom + 2, max(box.x - 4, 0):box.right + 4] = True
    x, y = centroids[is_letter, 0].astype(int), centroids[is_letter, 1].astype(int)
    letter_boxes, is_covered = stats[is_letter, :4], is_read[y, x]
    # Tesseract's box may hold only the start of a word it is_read: the letters joined to it are read too
    count, word_labels = _group_boxes(ink.shape, letter_boxes, MAX_LETTER_GAP_LINE_HEIGHTS * line_height)
    is_read_word = np.bincount(word_labels[y[is_covered], x[is_covered]], minlength=count) > 0
    is_unread = ~is_read_word[word_labels[y, x]] & ~is_covered
    if np.count_nonzero(is_unread) < MIN_AREA_LETTERS:
        return nothing
    count, area_labels = _group_boxes(ink.shape, letter_boxes[is_unread], MAX_WORD_GAP_LINE_HEIGHTS * line_height,
                                      MAX_LINE_GAP_LINE_HEIGHTS * line_height)
    area_of_letter = area_labels[y[is_unread], x[is_unread]]
    height, width = ink.shape
    side_margin, areas = max(int(AREA_SIDE_MARGIN_LINE_HEIGHTS * line_height), AREA_MARGIN_PX), []
    for area_idx in np.flatnonzero(np.bincount(area_of_letter, minlength=count) >= MIN_AREA_LETTERS):
        area_letters = letter_boxes[is_unread][area_of_letter == area_idx]
        x0, y0 = max(int(area_letters[:, 0].min()) - side_margin,
                     0), max(int(area_letters[:, 1].min()) - AREA_MARGIN_PX, 0)
        x1 = min(int((area_letters[:, 0] + area_letters[:, 2]).max()) + side_margin, width)
        y1 = min(int((area_letters[:, 1] + area_letters[:, 3]).max()) + AREA_MARGIN_PX, height)
        areas.append(Box(x0, y0, x1 - x0, y1 - y0))
    is_larger = stats[:, 3] > MIN_TALL_PRINT_LINE_HEIGHTS * line_height
    is_larger[0] = False
    is_unread_letter = np.zeros(len(stats), bool)
    is_unread_letter[np.flatnonzero(is_letter)[is_unread]] = True
    return areas, ((is_read & (ink > 0)) | is_larger[labels]) & ~is_unread_letter[labels]


def keep_confident_lines(lines: list[Line]) -> list[Line]:
    """What was read in an area as far as it can be trusted: only its clearest lines when it is likely no print."""
    is_clear, kept_lines = compute_mean_confidence(lines) >= MIN_AREA_CONFIDENCE, []
    for line in lines:
        letter_counts = [(w, sum(c.isalnum() for c in w.text)) for w in line.words]
        sure_words = [w for w, n in letter_counts if n and w.confidence >= MIN_WORD_CONFIDENCE]
        has_enough_letters = sum(n for w, n in letter_counts
                                 if w.confidence >= MIN_WORD_CONFIDENCE) >= MIN_SURE_LINE_LETTERS
        if sure_words and (is_clear or has_enough_letters and (compute_mean_confidence([line]) >= MIN_LINE_CONFIDENCE
                                                               or compute_mean_confidence([replace(line,
                                                                                                   words=sure_words)])
                                                               >= MIN_SURE_WORDS_CONFIDENCE)):
            kept_lines.append(replace(line, words=[w for w, n in letter_counts
                                                   if n and (w.confidence >= MIN_WORD_CONFIDENCE
                                                             or n >= MIN_UNSURE_WORD_LETTERS)]))
    return kept_lines


def _drop_replaced_words(blocks: list[Block], found: list[Line]) -> list[Block]:
    """The blocks without the misread words in whose place something was found."""
    if not blocks:
        return []
    line_height = _measure_usual_height([line for _, _, lines in blocks for line in lines])
    places = [(w.box.x + w.box.w / 2, w.box.y + w.box.h / 2) for line in found for w in line.words]
    kept_blocks = []
    for box, region_type, lines in blocks:
        kept_lines = []
        for line in lines:
            if any(_is_misread(w, line_height) and any(w.box.x <= x < w.box.right and w.box.y <= y < w.box.bottom
                                                       for x, y in places) for w in line.words):
                kept_lines += _drop_misreads([line], line_height)
            else:
                kept_lines.append(line)
        if kept_lines:
            kept_blocks.append((box, region_type, kept_lines))
    return kept_blocks


def _drop_covered_words(found: list[Line], blocks: list[Block]) -> list[Line]:
    """The found lines without words inside a word that was read before: leftovers of its letters."""
    read_boxes = [w.box for _, _, lines in blocks for line in lines for w in line.words]
    new_lines = []
    for line in found:
        words = [w for w in line.words
                 if not any(b.x <= w.box.x + w.box.w / 2 < b.right and b.y <= w.box.y + w.box.h / 2 < b.bottom
                            for b in read_boxes)]
        if words:
            new_lines.append(replace(line, words=words, box=find_enclosing_box([w.box for w in words]))
                             if len(words) < len(line.words) else line)
    return new_lines


def _place_line(blocks: list[Block], found: Line) -> bool:
    """Puts the line into the block it was printed in: beside the nearest line of its row, or between two lines.
    False when it was printed in none."""
    line_height = found.box.h
    is_inside = [min(found.box.right, b.right) - max(found.box.x, b.x) >= MIN_WIDTH_INSIDE_BLOCK_SHARE * found.box.w
                 for b, _, _ in blocks]
    neighbors = []  # how far the nearest word of each line in its row is
    for block_idx, (_, _, lines) in enumerate(blocks):
        for line_idx, line in enumerate(lines):
            distance = (min(_measure_gap_across(w, found.box) for w in _build_word_boxes(line))
                        if _is_in_row(line.box, found.box) else -line_height)
            if -line_height / 2 <= distance <= (MAX_GAP_IN_BLOCK_LINE_HEIGHTS
                                                if is_inside[block_idx] else MAX_JOINED_GAP_LINE_HEIGHTS) * line_height:
                neighbors.append((distance, block_idx, line_idx))
    if neighbors:
        _, block_idx, line_idx = min(neighbors)
        new_lines = [_add_words(blocks[block_idx][2][line_idx], found)]
        next_idx = line_idx + 1
    else:
        block_idx = next((n for n, (b, _, _) in enumerate(blocks) if is_inside[n]
                          and _measure_gap_down(b, found.box) <= MAX_BLOCK_DISTANCE_LINE_HEIGHTS * line_height), None)
        if block_idx is None:
            return False
        line_idx = next_idx = sum(line.box.y + line.box.h / 2 < found.box.y + line_height / 2
                                  for line in blocks[block_idx][2])
        new_lines = [found]
    box, region_type, lines = blocks[block_idx]
    blocks[block_idx] = (box.union(found.box), region_type, [*lines[:line_idx], *new_lines, *lines[next_idx:]])
    return True


def _drop_misreads(lines: list[Line], line_height: float) -> list[Line]:
    kept_lines = []
    for line in lines:
        words = [w for w in line.words if not _is_misread(w, line_height)]
        if len(words) < len(line.words):
            line = replace(line, words=words, box=find_enclosing_box([w.box for w in words]) if words else line.box)
        if words:
            kept_lines.append(line)
    return kept_lines


def _group_boxes(shape: tuple[int, int], boxes: np.ndarray, gap: float, line_gap: float = 0) -> tuple[int, np.ndarray]:
    """Number and labels of the groups that boxes (x, y, w, h) no further apart than these gaps form."""
    mask = np.zeros(shape, np.uint8)
    for x, y, w, h in boxes.tolist():
        mask[y:y + h, x:x + w] = 1
    kernel = np.ones((int(line_gap) | 1, int(gap) | 1), np.uint8)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.connectedComponents(joined, connectivity=8)


def _is_in_row(a: Box, b: Box) -> bool:
    return -_measure_gap_down(a, b) >= 0.5 * min(a.h, b.h)


def _measure_gap_down(a: Box, b: Box) -> int:
    """Pixels between two boxes from top to bottom; negative where they overlap."""
    return max(a.y - b.bottom, b.y - a.bottom)


def _measure_gap_across(a: Box, b: Box) -> int:
    """Pixels between two boxes from side to side; negative where they overlap."""
    return max(a.x - b.right, b.x - a.right)


def _add_words(line: Line, found: Line) -> Line:
    """The line with the words found beside it, each at its place."""
    words = sorted([*line.words, *found.words], key=lambda w: w.box.x)
    return replace(line, words=words, box=line.box.union(found.box))


def _measure_usual_height(lines: list[Line]) -> float:
    return float(np.median([line.box.h for line in lines]))


def _is_misread(word: Word, line_height: float) -> bool:
    """Whether the word is likely a drop cap run together with the words beside it; line_height: the usual line
    height."""
    return word.box.h >= MIN_TALL_PRINT_LINE_HEIGHTS * line_height and word.confidence < MAX_MISREAD_CONFIDENCE


def _build_word_boxes(line: Line) -> list[Box]:
    """Where the line was read: its words, each as high as the line."""
    return [Box(w.box.x, line.box.y, w.box.w, line.box.h) for w in line.words]
