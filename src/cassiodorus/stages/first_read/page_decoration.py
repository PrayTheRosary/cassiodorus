"""Stage 3's last step: printed decoration out of the text and into lines and one image layer per page.

After the pages are read, find_decoration (ornaments.py) finds each page's rules, frames, ornaments and
drop caps. Then, per page:

- words that are misreads of the decoration are dropped: those inside a drop cap, and those whose ink
  is mostly decoration (a frame's edge read as "|", "I" or "`"); lines and regions left empty go too;
- regions that fell back to an image but hold mostly decoration are dropped: the layer replaces them. Letters in
  them beside the decoration (a running title under a head band) are read alone, or stay an image of their own;
- the line beside a drop cap is read again from the cap's edge when Tesseract swallowed its first
  word into the cap (the "F" of "Fratres" read as "P" over "Ratres:");
- pictures become figure regions of their own, shown whole but for the words printed in them, which stay text;
- straight rules are measured (rule_measurement.py), to be drawn as lines;
- staves of music (shared/engines/music_staves.py), which were taken off the page before it was read, become regions of
  their own (chant, or music), each a transparent image of its ink;
- all the other decoration becomes one figure region, a transparent image of its ink.

Then, over the book, the drop caps' letters are found (find_initials.py).
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.music_staves import Staff, find_staves, remove_staves
from cassiodorus.shared.engines.unread_print import keep_confident_lines, find_unread_areas
from cassiodorus.shared.model import (TEXT_REGIONS, Box, Flag, Line, Page, Provenance, Region, RegionType, Rule, Word,
                                      find_enclosing_box)
from cassiodorus.shared.model.ink_claims import MAX_SPECK_INK_SQUARE_LINE_HEIGHTS, compute_rule_edge_px, find_rule_area
from cassiodorus.shared.model.line_measures import measure_page_line_height
from .script_boundaries import label_from_text
from .find_initials import Cap, make_cap_picture
from .ornaments import MAX_CAP_HEIGHT_LINE_HEIGHTS, Decoration, find_decoration
from .rule_measurement import find_printed_rules

MAX_CHANT_STAFF_LINES = 4  # lines of a staff of chant; other music has five
MIN_LINES_ON_PAGE = 5  # pages with fewer lines read (plates, handwriting, blanks) are left alone
MIN_MISREAD_INK_SHARE = 0.6  # a word with this share of its ink in rules or ornaments is a misread of them
MIN_WORD_IN_CAP_SHARE = 0.5  # a word with this share of its box inside a drop cap is a misread of the cap...
# an initial that a word's box took in is this many line heights tall at least...
MIN_TAKEN_CAP_HEIGHT_LINE_HEIGHTS = 1.8
MIN_TAKEN_CAP_WIDTH_SHARE = 0.4  # ...with this share of its width in the box...
MAX_LETTER_TO_CAP_HEIGHT_RATIO = 0.7  # ...and the word's own letters at most this share of that
MIN_LETTER_HEIGHT_LINE_HEIGHTS = 0.3  # line heights: pieces of ink lower than this are dots, accents and specks
# ...and so is one that starts inside it with this share (the cap and the word beside it)
MIN_WORD_START_IN_CAP_SHARE = 0.2
CAP_READING_HEIGHT_PX = 64  # a cap is read alone at this height in pixels, which Tesseract reads best
MAX_LEVEL_DISTANCE_LINE_HEIGHTS = 0.6  # line heights between the middles of two lines that are level with each other
MAX_CAP_FOOT_SHARE = 0.35  # share of a drop cap's width over which the next letter may stand
MAX_FIRST_LINE_RISE_LINE_HEIGHTS = 0.4  # line heights above a cap that the middle of its first line may stand
MIN_PICTURE_GAP_LINE_HEIGHTS = 4  # line heights between two words that a picture may stand between...
MIN_PICTURE_GAP_INK_SHARE = 0.5  # ...with ink in at least this share of the gap's rows and of its columns
BEFORE_PICTURE_ID_TAG = "-before"  # in the ids of lines, and their region, that end at a picture
BESIDE_ID_TAG = "-beside"  # in the id of a region made of the letters beside decoration
PAPER_BRIGHTNESS_PERCENTILE = 90  # percentile of a page's brightness that is its paper
MIN_BROAD_STROKE_LINE_HEIGHTS = 0.3  # a stroke this broad is no letter's of the text (a bold stem: 0.2)
# share of the paper's brightness that what is around a printed word has at least...
MIN_BRIGHTNESS_AROUND_WORD_SHARE = 0.7
PAPER_SEARCH_REACH_LINE_HEIGHTS = 6  # ...the paper being the brightest spot within this many line heights...
MIN_CERTAIN_CONFIDENCE = 0.9  # ...unless it was read with this confidence: white letters on black


def flag_decoration(caps: list[Cap], lettered_count: int, dropped_count: int, page_count: int) -> list[Flag]:
    if not page_count:
        return []
    return [Flag(-1,
                 f"decoration: found on {page_count} pages; {len(caps)} drop caps, {lettered_count} of them lettered; "
                     f"{dropped_count} misread words of it dropped")]


def build_ink_region(page: Page, mask: np.ndarray, workspace: Workspace, name: str, reason: str,
                     line_height: float = 0) -> tuple[Region, np.ndarray] | None:
    """The ink in the mask (page-sized, uint8 0/255) as one figure region: from the cleaned grayscale image, transparent
    elsewhere, so that it can lie over or under the text without hiding any. Also what of the page it shows. With a line
    height, solid ink whose middle the black-and-white image left white is filled."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    box = Box(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != mask.shape:
        return None
    if line_height:
        word_boxes = [w.box for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines for w in ln.words]
        mask = _fill_broad_strokes(mask, gray, word_boxes, line_height)
    alpha = cv2.dilate(mask, np.ones((3, 3), np.uint8))[box.y:box.bottom, box.x:box.right]
    tone = np.where(alpha > 0, gray[box.y:box.bottom, box.x:box.right], 255).astype(np.uint8)  # an even ground is small
    path = workspace.make_page_folder(page.index) / f"{name}.png"
    cv2.imwrite(str(path), cv2.merge([tone, tone, tone, alpha]))
    shown = np.zeros(mask.shape, bool)
    shown[box.y:box.bottom, box.x:box.right] = alpha > 0
    return Region(f"p{page.index:04d}-{name}", RegionType.FIGURE, box, fallback_image=workspace.to_relative(path),
                  fallback_reason=reason, provenance=[Provenance("first_read", f"opencv-{name}")]), shown


def decorate_page(page: Page, book_height: float, router, workspace: Workspace,
                  models: tuple[str, ...] = ()) -> tuple[Page, list[Cap], int]:
    """A page with its decoration out of the text and in a layer, and its staves of music in images; its drop caps; how
    many words went."""
    bilevel = (cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
               if page.images.bilevel else None)
    if bilevel is None:
        return page, [], 0
    staves = find_staves((bilevel < 128).view(np.uint8))
    bilevel = remove_staves(bilevel, staves, 255)
    page, caps, dropped_count = _remove_decoration(page, bilevel, book_height, router, workspace, models)
    return replace(page, regions=[*page.regions, *_build_staff_regions(page, staves, workspace)]), caps, dropped_count


def _remove_decoration(page: Page, bilevel: np.ndarray, book_height: float, router, workspace: Workspace,
                       models: tuple[str, ...]) -> tuple[Page, list[Cap], int]:
    """A page with its decoration out of the text and in a layer; its drop caps; how many words went."""
    lines = [ln for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines]
    line_height = measure_page_line_height(page, book_height)
    if len(lines) < MIN_LINES_ON_PAGE or line_height <= 0:
        return page, [], 0
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE) if page.images.gray else None
    if gray is not None:
        bilevel = _blacken_broad_strokes(bilevel, gray, line_height)
    ink = bilevel < 128
    words = [(w.box, w.text, w.confidence) for ln in lines for w in ln.words]
    shading = _find_shading(words, gray, line_height) if gray is not None else [False] * len(words)

    def count_printed_words(page: Page) -> list[tuple[Box, int]]:
        shading_flags = iter(shading)
        return [(ln.box, sum(not next(shading_flags) for _ in ln.words))
                for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines]

    def find_page_decoration(page: Page) -> Decoration:
        words = [(w.box, w.text, w.confidence) for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines
                 for w in ln.words]
        return find_decoration(bilevel, line_height, [w for w, no in zip(words, shading) if not no],
                               count_printed_words(page))

    whole_page = page
    page, decoration = _cut_caps_off_words(page, ink, line_height, find_page_decoration)
    if not np.any(decoration.mask):
        return whole_page, [], 0
    printed_lines = count_printed_words(page)
    other_mask = decoration.mask.copy()  # rules and ornaments: inside a cap, the cap rule decides
    for cap_box in decoration.caps:
        other_mask[cap_box.y:cap_box.bottom, cap_box.x:cap_box.right] = 0
    hints: dict[Box, tuple[int, str]] = {}
    free_ink = ink & (decoration.mask == 0)
    regions, dropped_count = [], 0
    for region in page.regions:
        if region.type in TEXT_REGIONS and region.lines:
            cleaned_lines = [_drop_misread_words(ln, decoration.caps, other_mask, ink, hints) for ln in region.lines]
            dropped_count += sum(len(a.words) - len(b.words) for a, b in zip(region.lines, cleaned_lines))
            cleaned_lines = [ln for ln in cleaned_lines if ln.words]
            if not cleaned_lines:
                continue
            region = replace(region, lines=cleaned_lines)
        elif region.fallback_image == "" and not region.lines:
            if _measure_ink_share(decoration.mask, ink, region.box) >= 0.5:
                regions += _read_letters_beside(router, page, region, free_ink, line_height, workspace)
                continue  # the layer shows the rest
        regions.append(region)
    regions = _part_lines_across_pictures(regions, decoration.mask > 0, line_height)
    caps = []
    for cap in decoration.caps:
        first_row = _find_first_row(regions, cap, line_height)
        line_id = None
        if first_row is not None:
            region_idx, line_idx = first_row
            line = regions[region_idx].lines[line_idx]
            if _has_unread_ink(cap, line, free_ink, line_height):
                new_line = _reread_line_start(router, page, regions[region_idx], line, cap, workspace)
                if new_line is not None:
                    region_lines = list(regions[region_idx].lines)
                    region_lines[line_idx] = new_line
                    regions[region_idx] = replace(regions[region_idx], lines=region_lines)
            line_id = line.id
        page_read = hints.get(cap, (0, ""))[1]
        reads = tuple(r for r in [page_read, *_read_cap(bilevel, cap, list(models))] if r)
        caps.append(Cap(page.index, cap, line_id, reads, cap.h / line_height,
                        make_cap_picture(decoration.mask[cap.y:cap.bottom, cap.x:cap.right] > 0),
                        _find_line_above(regions, cap, line_height)))
    pictures = _build_picture_regions(replace(page, regions=regions), decoration, workspace)
    if len(pictures) < len(decoration.pictures):
        decoration.pictures.clear()  # no image to cut them from: their ink stays in the layer
    rules, _ = find_printed_rules(ink, decoration.rules, decoration.strokes, decoration.ornaments + decoration.pictures,
                                  [b for b, n in printed_lines if n > 1], line_height)
    rest_mask, drawn_rules = _remove_drawn_rules(decoration.mask, rules, line_height)
    layer = _build_layer(replace(page, regions=regions), rest_mask, decoration, workspace, line_height)
    if layer is not None or pictures or rules:
        shown = layer[1] if layer is not None else np.zeros(ink.shape, bool)
        for picture in decoration.pictures:
            shown[picture.y:picture.bottom, picture.x:picture.right] = True
        shown = shown | drawn_rules
        # the layer may hold more than the decoration found, such as words between staves: no image twice
        regions = [r for r in regions if BESIDE_ID_TAG not in r.id or r.lines
                   or _find_letter_areas(ink & ~shown, r.box, line_height)]
        regions += [*pictures, *([layer[0]] if layer is not None else [])]
    return replace(page, regions=regions, rules=rules), caps, dropped_count


def _blacken_broad_strokes(bilevel: np.ndarray, gray: np.ndarray, line_height: float) -> np.ndarray:
    """The black-and-white page with the inside of its broad strokes black. Its threshold follows the brightness around
    each pixel, so an initial in pale red comes out as an outline in pieces, none of them as tall as an initial.
    Rules, shadows and plates, larger than any initial, stay as they are."""
    page_sample, is_ink = gray[::4, ::4], bilevel[::4, ::4] < 128
    if not is_ink.any():
        return bilevel
    ink_tone, paper_tone = np.median(page_sample[is_ink]), np.percentile(page_sample, PAPER_BRIGHTNESS_PERCENTILE)
    is_dark = (gray < (ink_tone + paper_tone) / 2).view(np.uint8)
    kernel_size = max(3, round(MIN_BROAD_STROKE_LINE_HEIGHTS * line_height) | 1)  # odd, or the opening shifts them
    broad_strokes = cv2.morphologyEx(is_dark, cv2.MORPH_OPEN, np.ones((kernel_size, kernel_size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(broad_strokes, connectivity=8)
    longer_sides = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(axis=1)
    is_small = longer_sides <= MAX_CAP_HEIGHT_LINE_HEIGHTS * line_height
    is_small[0] = False  # the page around them
    return np.where(is_small[labels], 0, bilevel).astype(np.uint8)


def _find_shading(words: list[tuple[Box, str, float]], gray: np.ndarray, line_height: float) -> list[bool]:
    """Which words are shading in a picture, read as letters: a printed word has paper around it, these have not. The
    paper is the brightest there is near the word, so that a page under a shadow keeps its text."""
    scale_step = max(1, round(line_height / 8))
    small_gray = cv2.resize(gray, None, fx=1 / scale_step, fy=1 / scale_step, interpolation=cv2.INTER_AREA)
    kernel_size = round(2 * PAPER_SEARCH_REACH_LINE_HEIGHTS * line_height / scale_step) | 1
    paper = cv2.dilate(cv2.blur(small_gray, (3, 3)), np.ones((kernel_size, kernel_size), np.uint8))
    margin = max(1, round(0.25 * line_height / scale_step))
    is_shading = []
    for box, _, confidence in words:
        x0, y0, x1, y1 = (round(v / scale_step) for v in (box.x, box.y, box.right, box.bottom))
        y, x = max(y0 - margin, 0), max(x0 - margin, 0)
        around = small_gray[y:y1 + margin, x:x1 + margin]
        ring = np.ones(around.shape, bool)
        ring[y0 - y:y1 - y, x0 - x:x1 - x] = False
        paper_tone = paper[min(max((y0 + y1) // 2, 0), small_gray.shape[0] - 1), min(max((x0 + x1) // 2, 0),
                                                                                     small_gray.shape[1] - 1)]
        is_shading.append(confidence < MIN_CERTAIN_CONFIDENCE and bool(ring.any())
                          and float(np.median(around[ring])) < MIN_BRIGHTNESS_AROUND_WORD_SHARE * float(paper_tone))
    return is_shading


def _cut_caps_off_words(page: Page, ink: np.ndarray, line_height: float, find) -> tuple[Page, Decoration]:
    """The page with the words beside its initials in boxes that leave those out, and its decoration, which `find`
    finds on a page."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.view(np.uint8), connectivity=8)
    stats = stats[1:][stats[1:, 3] <= MAX_CAP_HEIGHT_LINE_HEIGHTS * line_height]
    swallowed_by_line = {id(ln): _find_swallowed_initials(ln, stats, line_height) for r in page.regions
                         if r.type in TEXT_REGIONS for ln in r.lines}

    def apply_cuts(caps: list[Box] | None) -> Page:
        regions = []
        for region in page.regions:
            lines = []
            for line in region.lines:
                new_words = {n: word for n, (word, cap) in swallowed_by_line.get(id(line), {}).items()
                             if caps is None or any(_measure_overlap_area(cap, c) >= 0.5 * cap.w * cap.h for c in caps)}
                if new_words:
                    words = [new_words.get(n, word) for n, word in enumerate(line.words)]
                    line = replace(line, words=words, box=find_enclosing_box([w.box for w in words]))
                lines.append(line)
            regions.append(replace(region, lines=lines))
        return replace(page, regions=regions)

    if not any(swallowed_by_line.values()):
        return page, find(page)
    decoration = find(apply_cuts(None))
    kept_page = apply_cuts(decoration.caps)
    return kept_page, find(kept_page)


def _find_swallowed_initials(line: Line, stats: np.ndarray, line_height: float) -> dict[int, tuple[Word, Box]]:
    """The words of a line, by place, whose boxes took in an initial at their start, each with the box of its own
    letters, and the initial. (Else its ink counts as the word's: a word read well is no decoration.)"""
    x, y, w, h = stats[:, :4].T
    swallowed = {}
    for word_idx, word in enumerate(line.words):
        word_box, letter_count = word.box, sum(c.isalpha() for c in word.text)
        tall_pieces = np.flatnonzero((h >= MIN_TAKEN_CAP_HEIGHT_LINE_HEIGHTS * line_height)
                                     & (h <= MAX_CAP_HEIGHT_LINE_HEIGHTS * line_height)
                                     & (x <= word_box.x + 0.25 * word_box.w)
                                     & (x + w - word_box.x >= MIN_TAKEN_CAP_WIDTH_SHARE * w) & (x + w < word_box.right)
                                     & (np.minimum(y + h, word_box.bottom) - np.maximum(y,
                                                                                        word_box.y) >= 0.5
                                        * min(word_box.h, line_height)))
        if letter_count < 2 or not len(tall_pieces):
            continue
        cap_piece = tall_pieces[np.argmax(x[tall_pieces] + w[tall_pieces])]
        row_boxes = [o.box for o in line.words if o is not word and o.box.h <= 1.5 * line_height]
        top, bottom = (
            (min(o.y for o in row_boxes), max(o.bottom for o in row_boxes))
            if row_boxes
            else (word_box.y, word_box.bottom)
        )
        middle_ys = y + h / 2
        own_pieces = np.flatnonzero((x >= x[cap_piece] + w[cap_piece] / 2) & (x + w > x[cap_piece] + w[cap_piece])
                                    & (x + w <= word_box.right + 2)
                                    & (middle_ys >= top) & (middle_ys <= bottom)
                                    & (h <= MAX_LETTER_TO_CAP_HEIGHT_RATIO * h[cap_piece]))
        if np.count_nonzero(h[own_pieces] >= MIN_LETTER_HEIGHT_LINE_HEIGHTS * line_height) < letter_count - 1:
            continue  # it is one of the word's letters
        left, right = int(x[own_pieces].min()), int((x[own_pieces] + w[own_pieces]).max())
        top, bottom = int(y[own_pieces].min()), int((y[own_pieces] + h[own_pieces]).max())
        glyphs = []
        for glyph in word.glyphs:
            start = min(max(glyph.box.x, left), right - 1)
            glyphs.append(replace(glyph, box=Box(start, top, max(min(glyph.box.right, right) - start, 1),
                                                 bottom - top)))
        swallowed[word_idx] = (replace(word, box=Box(left, top, right - left, bottom - top), glyphs=glyphs),
                               Box(*(int(v) for v in stats[cap_piece, :4])))
    return swallowed


def _drop_misread_words(line: Line, caps: list[Box], other_mask: np.ndarray, ink: np.ndarray,
                        hints: dict[Box, tuple[int, str]]) -> Line:
    """The line without the words that are misreads of decoration; records Tesseract's reads of caps."""
    kept_words = []
    for word in line.words:
        cap = next((c for c in caps if _is_misread_cap(word, c)), None)
        if cap is not None:
            if len(word.text) == 1 and word.text.isupper() and word.box.w * word.box.h > hints.get(cap, (0, ""))[0]:
                hints[cap] = (word.box.w * word.box.h, word.text)
            continue
        if _measure_ink_share(other_mask, ink, word.box) >= MIN_MISREAD_INK_SHARE:
            continue
        kept_words.append(word)
    if len(kept_words) == len(line.words):
        return line
    return replace(line, words=kept_words, box=find_enclosing_box([w.box for w in kept_words])
                   if kept_words else line.box)


def _part_lines_across_pictures(regions: list[Region], decoration_ink: np.ndarray, line_height: float) -> list[Region]:
    """The regions with each line that was read right across a picture ended at it: what stands before the picture is
    a block of its own ("Introitus. Psal. 138." left of a large initial's engraving)."""
    parted_regions, has_parted = [], False
    for region in regions:
        near_lines, far_lines = [], []
        for line in region.lines if region.type in TEXT_REGIONS and region.table is None else ():
            words = sorted(line.words, key=lambda w: w.box.x)
            gap_idx = next((i for i, (word, next_word) in enumerate(zip(words, words[1:]), start=1)
                            if _is_across_picture(line, word.box, next_word.box, decoration_ink, line_height)), 0)
            if gap_idx:
                near_words, words = words[:gap_idx], words[gap_idx:]
                near_lines.append(replace(line, id=f"{line.id}{BEFORE_PICTURE_ID_TAG}", words=near_words,
                                          box=find_enclosing_box([w.box for w in near_words])))
                line = replace(line, words=words, box=find_enclosing_box([w.box for w in words]))
            far_lines.append(line)
        if near_lines:
            has_parted = True
            parted_regions.append(replace(region, id=f"{region.id}{BEFORE_PICTURE_ID_TAG}", lines=near_lines,
                                          box=find_enclosing_box([ln.box for ln in near_lines])))
            region = replace(region, lines=far_lines)
        parted_regions.append(region)
    if not has_parted:
        return regions
    parted_regions.sort(key=lambda r: (r.reading_order is None, r.reading_order or 0))
    return [r if r.reading_order is None else replace(r, reading_order=n) for n, r in enumerate(parted_regions)]


def _is_across_picture(line: Line, before: Box, after: Box, decoration_ink: np.ndarray, line_height: float) -> bool:
    """Whether a picture fills the gap between two words of a line: a rule fills only few of its rows, a frame's edge
    only few of its columns."""
    if after.x - before.right < MIN_PICTURE_GAP_LINE_HEIGHTS * line_height:
        return False
    gap_ink = decoration_ink[line.box.y:line.box.bottom, before.right:after.x]
    return min(gap_ink.any(axis=0).mean(), gap_ink.any(axis=1).mean()) >= MIN_PICTURE_GAP_INK_SHARE


def _is_misread_cap(word, cap: Box) -> bool:
    """Whether a word is Tesseract's reading of a drop cap (often with the word beside it swallowed)."""
    if word.confidence >= 0.8 and sum(c.isalpha() for c in word.text) >= 3:
        return False  # a well-read word the cap's box reaches over (a heading above an ornate initial)
    word_area, area_in_cap = word.box.w * word.box.h, _measure_overlap_area(word.box, cap)
    if area_in_cap >= MIN_WORD_IN_CAP_SHARE * word_area:
        return True
    if not area_in_cap or word.box.x < cap.x - 0.1 * cap.w:
        return False
    # a poorly read word that starts with the cap swallowed it; one that starts at its far edge stands beside it
    return ((area_in_cap >= MIN_WORD_START_IN_CAP_SHARE * word_area and word.box.x <= cap.right - 0.25 * cap.w)
            or (word.confidence < 0.5 and word.box.x <= cap.x + 0.5 * cap.w))


def _read_letters_beside(router, page: Page, region: Region, free_ink: np.ndarray, line_height: float,
                         workspace: Workspace) -> list[Region]:
    """What an image region holds besides decoration, when the layer takes its place: its areas of letters, each as
    text when read alone with confidence, and as an image otherwise. Without this they would be lost."""
    parts = []
    for area_idx, box in enumerate(_find_letter_areas(free_ink, region.box, line_height)):
        part = replace(region, id=f"{region.id}{BESIDE_ID_TAG}{area_idx}", box=box)
        routed = router.read(page, replace(part, fallback_image=None, fallback_reason=""), workspace, 0)
        lines = keep_confident_lines(routed.read.lines) if routed else []
        if lines:
            region_read = routed.read
            part = replace(part, box=find_enclosing_box([ln.box for ln in lines]), lines=lines,
                           confidence=region_read.confidence,
                           fallback_image=None, fallback_reason="",
                           provenance=[*region.provenance, region_read.provenance])
            part, _ = label_from_text(part)
        parts.append(part)
    return parts


def _find_line_above(regions: list[Region], cap: Box, line_height: float) -> str | None:
    """The line whose middle is a little above a drop cap, a heading or the cap's first line; without one, None or the
    line of its first row."""
    raised_cap = Box(cap.x, cap.y - round(MAX_FIRST_LINE_RISE_LINE_HEIGHTS * line_height), cap.w, cap.h)
    row = _find_first_row(regions, raised_cap, line_height)
    return regions[row[0]].lines[row[1]].id if row is not None else None


def _find_first_row(regions: list[Region], cap: Box, line_height: float) -> tuple[int, int] | None:
    """(region, line) indexes of the line level with the top of a drop cap, just right of it: the highest, and of lines
    level with each other the nearest, since the next column's may stand a little higher."""
    rows = []
    for region_idx, region in enumerate(regions):
        if region.type not in TEXT_REGIONS:
            continue
        for line_idx, line in enumerate(region.lines):
            if not line.words:
                continue
            center_y = line.box.y + line.box.h / 2
            if not (cap.y <= center_y <= cap.y + max(1.2 * line_height, 0.35 * cap.h)):  # an ornate cap stands taller
                continue
            first_box = line.words[0].box  # lost words between the cap and it are read again
            # a U or N stands over the foot of an M
            min_x = cap.right - max(0.5 * line_height, MAX_CAP_FOOT_SHARE * cap.w)
            if not min_x <= first_box.x <= cap.right + 8 * line_height:
                continue
            rows.append((center_y, first_box.x, region_idx, line_idx))
    if not rows:
        return None
    level_rows = [row for row in rows if row[0] <= min(rows)[0] + MAX_LEVEL_DISTANCE_LINE_HEIGHTS * line_height]
    return min(level_rows, key=lambda row: (row[1], row[0]))[2:]


def _has_unread_ink(cap: Box, line: Line, ink: np.ndarray, line_height: float) -> bool:
    """Ink between a drop cap and the first word read beside it: a word Tesseract lost."""
    x0, x1 = cap.right + round(0.15 * line_height), line.words[0].box.x - round(0.2 * line_height)
    if x1 - x0 < 0.5 * line_height:
        return False
    ink_between = ink[line.box.y:line.box.bottom, x0:x1]
    return np.count_nonzero(ink_between) >= 0.3 * line_height * line_height


def _reread_line_start(router, page: Page, region: Region, line: Line, cap: Box, workspace: Workspace) -> Line | None:
    """The line with the words Tesseract lost between the drop cap and its first word read again (the
    rest of the line keeps its first reading, which saw the whole page); None if none were found."""
    first_box = line.words[0].box
    line_height = line.box.h
    # clear of the cap's edge, and tall enough for the capitals and accents the line's box may cut
    x0, y0 = cap.right + max(2, round(0.08 * line_height)), max(line.box.y - round(0.3 * line_height), 0)
    box = Box(x0, y0, max(first_box.right - x0, 1), min(line.box.bottom + round(0.15 * line_height), page.height) - y0)
    band = Region(f"{line.id}-cap", RegionType.TEXT, box, script=region.script)
    readers = router.list_candidates(band)
    if not readers:  # (not router.read: a few words read alone fall below its region confidence floor)
        return None
    region_read = readers[0].recognize(page, band, workspace)
    found_words = [w for ln in region_read.lines for w in ln.words
                   if w.box.x + w.box.w / 2 < first_box.x and line.box.y <= w.box.y + w.box.h / 2 <= line.box.bottom
                   and w.confidence >= 0.3 and sum(c.isalpha() for c in w.text) >= 2]
    if not found_words:
        return None
    words = sorted(found_words, key=lambda w: w.box.x) + line.words
    return replace(line, words=words, box=find_enclosing_box([w.box for w in words]))


def _read_cap(bilevel: np.ndarray, cap: Box, models: list[str]) -> list[str]:
    """The letters Tesseract's models read in a drop cap, scaled to a text letter's height, alone."""
    from cassiodorus.shared.engines.tesseract_reader import read_capital

    crop = bilevel[cap.y:cap.bottom, cap.x:cap.right]
    scale = CAP_READING_HEIGHT_PX / max(cap.h, 1)
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    margin = CAP_READING_HEIGHT_PX // 3
    crop = np.ascontiguousarray(cv2.copyMakeBorder(crop, margin, margin, margin, margin, cv2.BORDER_CONSTANT,
                                                   value=255))
    reads = []
    for model in models:
        try:
            reads.append(read_capital(crop, model))
        except RuntimeError:  # the model is not installed
            continue
    return [r for r in reads if r]


def _build_picture_regions(page: Page, decoration: Decoration, workspace: Workspace) -> list[Region]:
    """A figure region for each picture: its box of the cleaned grayscale image on white paper, transparent where a
    word of the text stands."""
    gray = (cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE)
            if decoration.pictures else None)
    if gray is None or gray.shape != decoration.mask.shape:
        return []
    word_boxes = [w.box for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines for w in ln.words]
    paper_tone = max(float(np.percentile(gray[::4, ::4], PAPER_BRIGHTNESS_PERCENTILE)), 1.0)
    regions = []
    for picture_idx, picture in enumerate(decoration.pictures):
        tone = np.rint(np.minimum(gray[picture.y:picture.bottom, picture.x:picture.right] * (255.0 / paper_tone),
                                  255.0)).astype(np.uint8)
        alpha = np.full(tone.shape, 255, np.uint8)
        for word_box in word_boxes:
            alpha[max(word_box.y - picture.y, 0):max(word_box.bottom - picture.y, 0), max(word_box.x - picture.x,
                                                                                          0):max(word_box.right
                                                                                                 - picture.x, 0)] = 0
        path = workspace.make_page_folder(page.index) / f"picture{picture_idx}.png"
        cv2.imwrite(str(path), cv2.merge([tone, tone, tone, alpha]))
        regions.append(Region(f"p{page.index:04d}-picture{picture_idx}", RegionType.FIGURE, picture,
                              fallback_image=workspace.to_relative(path),
                              fallback_reason="picture", provenance=[Provenance("first_read", "opencv-decoration")]))
    return regions


def _remove_drawn_rules(mask: np.ndarray, rules: list[Rule], line_height: float) -> tuple[np.ndarray, np.ndarray]:
    """The decoration's ink without that of the rules that are drawn, and where those are. What stands out from a rule,
    such as an ornament in its middle, stays whole."""
    edge = compute_rule_edge_px(line_height)
    drawn = find_rule_area(mask > 0, rules, line_height)
    rest_ink = np.where(drawn, 0, mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rest_ink, connectivity=8)
    large = stats[:, 4] >= MAX_SPECK_INK_SQUARE_LINE_HEIGHTS * line_height ** 2
    large[0] = False
    kernel_size = 2 * round(edge + 1) + 1
    near_large = cv2.dilate(large[labels].astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8)) > 0
    return np.where(near_large, mask, np.where(large[labels], rest_ink, 0)).astype(np.uint8), drawn


def _build_layer(page: Page, mask: np.ndarray, decoration: Decoration, workspace: Workspace,
                 line_height: float) -> tuple[Region, np.ndarray] | None:
    """The page's decoration (its ink in `mask`) but its pictures as one figure region, and what of the page it
    shows."""
    layer_mask = mask.copy()
    for picture in decoration.pictures:
        layer_mask[picture.y:picture.bottom, picture.x:picture.right] = 0
    return build_ink_region(page, layer_mask, workspace, "decoration",
                            "printed decoration: ornaments, drop caps, uneven rules",
                            line_height)


def _build_staff_regions(page: Page, staves: list[Staff], workspace: Workspace) -> list[Region]:
    """An image of each staff of music, of its ink alone."""
    regions = []
    for staff_idx, staff in enumerate(staves):
        mask = np.zeros((page.height, page.width), np.uint8)
        staff_box = staff.box
        mask[staff_box.y:staff_box.bottom, staff_box.x:staff_box.right] = staff.ink * 255
        staff_image = build_ink_region(page, mask, workspace, f"staff{staff_idx}", "music")
        if staff_image is not None:
            regions.append(replace(staff_image[0], type=RegionType.CHANT
                                   if staff.lines <= MAX_CHANT_STAFF_LINES else RegionType.MUSIC))
    return regions


def _fill_broad_strokes(mask: np.ndarray, gray: np.ndarray, word_boxes: list[Box], line_height: float) -> np.ndarray:
    """The decoration's ink with the inside of its broad strokes, which the black-and-white image leaves white: its
    threshold follows the brightness around each pixel. Added are pixels between two strokes of the mask, about as
    dark as those strokes and not in a word."""
    kernel_size = max(3, round(line_height)) | 1
    inside = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8)) > 0
    for word_box in word_boxes:
        inside[max(word_box.y, 0):word_box.bottom, max(word_box.x, 0):word_box.right] = False
    ink_pixels = (mask > 0).astype(np.float32)
    ink_amount = cv2.boxFilter(ink_pixels, -1, (2 * kernel_size + 1, 2 * kernel_size + 1))
    ink_tone = cv2.boxFilter(gray * ink_pixels, -1, (2 * kernel_size + 1, 2 * kernel_size + 1)) / np.maximum(ink_amount,
                                                                                                             1e-6)
    paper_tone = float(np.percentile(gray[::4, ::4], 90))
    return np.where(inside & (ink_amount > 1e-6) & (gray < (ink_tone + paper_tone) / 2), 255, mask).astype(np.uint8)


def _measure_overlap_area(a: Box, b: Box) -> int:
    w = min(a.right, b.right) - max(a.x, b.x)
    h = min(a.bottom, b.bottom) - max(a.y, b.y)
    return w * h if w > 0 and h > 0 else 0


def _measure_ink_share(mask: np.ndarray, ink: np.ndarray, b: Box) -> float:
    """The share of the ink in box b that lies in mask."""
    box_ink = ink[b.y:b.bottom, b.x:b.right]
    ink_count = np.count_nonzero(box_ink)
    return np.count_nonzero(mask[b.y:b.bottom, b.x:b.right][box_ink]) / ink_count if ink_count else 0.0


def _find_letter_areas(ink: np.ndarray, b: Box, line_height: float) -> list[Box]:
    """The areas of letters in box b of the page's ink."""
    areas, _ = find_unread_areas(ink[b.y:b.bottom, b.x:b.right].astype(np.uint8), [], line_height)
    return [Box(a.x + b.x, a.y + b.y, a.w, a.h) for a in areas]
