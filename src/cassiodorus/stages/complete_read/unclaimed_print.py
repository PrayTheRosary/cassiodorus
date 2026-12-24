"""Stage 5's check that no print was left out: ink that neither a word nor an image holds.

Recognition drops print without saying so: a word whose box was cut short lost its first letter ("entralprovinzen"), a
figure alone in a table's column or a heading in bold was taken for noise, a word was stretched over three others. Short
rules, table lines and single large letters are too small to be decoration. After the pages are read and their
decoration is found, every piece of ink larger than a speck is accounted for (shared/model/ink_claims.py):

- pieces of a letter's size are gathered into stretches of a row and read again, with the words beside them for context.
  Words that are read over these letters with confidence become text: in place of the words that stood there and said
  less, in the row of a line, or in a line of their own. The other words stay as they were;
- a word that says as much as is printed there was read right and only its box was short: the box grows;
- other print between the text's sides, or beside decoration, is kept as an image of its ink, as it is printed;
- ink over a large part of the page is a picture: a plate on a leaf without text, or a frame whose
  side runs off the scan. A shadow or a stain never is as large;
- what stands outside the text's sides and cannot be read, touches the scan's edge or is paler than print is a
  shadow, dust or a stain. It is left out and marked in the page's `dirt` image, so that the check at the end
  (emit/ink_check.py) knows that it was seen.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.hocr_parser import compute_mean_confidence
from cassiodorus.shared.engines.unread_print import add_lines
from cassiodorus.shared.model import (TEXT_REGIONS, Box, Cell, Flag, Line, Page, Provenance, Region, RegionType, Table,
                                      Word, find_enclosing_box)
from cassiodorus.shared.model.ink_claims import (
    InkPieces,
    find_crowded_words,
    find_own_letters,
    find_page_pieces,
    list_text_words,
)
from cassiodorus.shared.model.line_measures import measure_page_line_height
from cassiodorus.shared.text.writing_systems import SupportLevel, get_script_info
from cassiodorus.stages.first_read.script_boundaries import label_from_text
from cassiodorus.stages.special_blocks.page_decoration import build_ink_region
from cassiodorus.stages.first_read.reader_routing import Router

MAX_LETTER_GAP_LINE_HEIGHTS = 1.2  # line heights between letters of one stretch
MIN_ROW_OVERLAP_SHARE = 0.5  # share of the lower one's height that two things in one row have in common
# share of a stretch's width that the words of its own row cover at most: they stand beside it
MAX_COVERED_WIDTH_SHARE = 0.3
MAX_TOUCH_GAP_LINE_HEIGHTS = 0.25  # line heights between a letter and the word it may belong to
# line heights above a line's baseline at which its letters end at the highest, such as a note's number
MAX_RISE_ABOVE_BASELINE_LINE_HEIGHTS = 0.5
CONTEXT_REACH_LINE_HEIGHTS = 1.0  # line heights to both sides within which words are read along with a stretch
# line heights beside a region within which a stretch still belongs to its line
MAX_GAP_OUTSIDE_REGION_LINE_HEIGHTS = 2.0
MAX_LETTER_HEIGHT_LINE_HEIGHTS = 1.3  # line heights that a letter is tall at most
# line heights that a row is tall at most; a taller box took in two rows, which cannot be read as one
MAX_ROW_HEIGHT_LINE_HEIGHTS = 1.6
# line heights that the place is thick at most where a letter touches what is no text...
MAX_BRIDGE_THICKNESS_LINE_HEIGHTS = 0.16
MIN_LETTER_SIZE_LINE_HEIGHTS = 0.4, 0.15  # ...those that the letter is tall and wide at least...
# ...the share of it that lies in its word's box, and how far it stands off the line
MIN_LETTER_IN_WORD_SHARE, MAX_BASELINE_OFFSET_LINE_HEIGHTS = 0.8, 0.12
CROP_MARGIN_X_LINE_HEIGHTS, CROP_MARGIN_Y_LINE_HEIGHTS = 0.4, 0.25  # line heights around a stretch that is read alone
# confidence that several letters, or one alone, are read with to become text...
MIN_TEXT_CONFIDENCE, MIN_LONE_LETTER_CONFIDENCE = 0.75, 0.9
# confidence that is enough for this many letters when as many pieces are printed
MIN_AS_PRINTED_CONFIDENCE, MIN_AS_PRINTED_LETTERS = 0.5, 4
# ...and outside the text's sides, where shadows are, this many letters with the higher one
MIN_LETTERS_OUTSIDE_TEXT_SIDES = 3
MIN_KEPT_LETTER_SHARE = 0.6  # share of the letters of a well-read word that a new reading still has...
# letters read over words of the same height are a line of their own when they are this many
MIN_LETTERS_FOR_OWN_LINE = 5
MIN_WELL_READ_CONFIDENCE = 0.5  # ...unless the word was read with less confidence than this
# a line of this many letters, read this well, shows where the text's sides are
MIN_LETTERS_TO_SHOW_SIDES, MIN_CONFIDENCE_TO_SHOW_SIDES = 3, 0.6
TEXT_SIDE_TOLERANCE_LINE_HEIGHTS = 1.0  # line heights outside the text's sides that are still inside
MAX_DECORATION_GAP_LINE_HEIGHTS = 0.5  # line heights from decoration within which ink belongs to it
MIN_PRINT_DARKNESS_SHARE = 0.5  # ink whose darkness is under this share of the text's is no print
# share of the page that a picture covers at least (dirt: 0.021 at most on 784 pages; pictures: 0.31)
MIN_PLATE_AREA_SHARE = 0.05
# share of the page's width that it is wide and high at least: shadows at an edge are narrower
MIN_PLATE_SIDE_SHARE = 0.05
MAX_PLATE_INK_GAP_SHARE = 1 / 60  # share of the page's width across which its ink belongs together
STROKE_LIKE_CHARACTERS = frozenset("1lIi")  # one of these alone is as likely a piece of a rule or a shadow

CropReader = Callable[[np.ndarray, Box, str], list[Line]]  # an image of part of the page, where it is, a name


@dataclass
class Leftovers:
    """What became of the ink of one page that nothing held."""

    words: int = 0  # words found or completed
    boxes: int = 0  # words whose box grew
    images: int = 0  # pieces kept as an image
    plates: int = 0  # pictures that take up a large part of the page
    dirt: int = 0  # pieces that are no print
    crowded: list[str] = field(default_factory=list)  # words over more print than they say, which could not be read


def flag_leftovers(pages: list[Page], outcomes: list[Leftovers]) -> list[Flag]:
    words, boxes = sum(d.words for d in outcomes), sum(d.boxes for d in outcomes)
    images, dirt = sum(d.images for d in outcomes), sum(d.dirt for d in outcomes)
    plate_pages = [p.index for p, d in zip(pages, outcomes) if d.plates]
    if not (words or boxes or images or plate_pages or dirt):
        return []
    return [Flag(-1, f"print that nothing held: {words} words read, {boxes} words' boxes widened, {images} pieces "
                     f"kept as images, {dirt} pieces taken for shadows and stains"),
            *(Flag(i, "a picture on a page of its own, or that nothing else held") for i in plate_pages),
            *(Flag(p.index, f"more is printed under {d.crowded} than these words say") for p, d in zip(pages, outcomes)
              if d.crowded)]


def claim_leftovers(page: Page, book_height: float, router: Router, workspace: Workspace) -> tuple[Page, Leftovers]:
    """The page with all of its print in words or images, and what was done for that."""
    line_height = measure_page_line_height(page, book_height)
    pieces = find_page_pieces(page, workspace.root, line_height) if line_height > 0 else None
    if pieces is None or not page.images.gray:
        return page, Leftovers()
    free = pieces.free(line_height)
    crowded_words = find_crowded_words(pieces, list_text_words(page), line_height)
    if not free.any() and not crowded_words:
        return page, Leftovers()
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != pieces.labels.shape:
        return page, Leftovers()
    between_sides = _find_pieces_between_sides(pieces, _find_text_sides(page), line_height)
    dark = _find_dark_pieces(pieces, gray)
    outcome, read_crop = Leftovers(), _find_crop_reader(page, router, workspace)
    if read_crop is not None:
        text_regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines]
        stretches = _gather_stretches(pieces, free & dark, text_regions, crowded_words, line_height)
        entry_line_ids = _collect_entry_line_ids(text_regions)
        stretches = [r for r in stretches if r.line is None or r.line.id not in entry_line_ids]
        page, outcome, held_pieces = _read_stretches(page, pieces, stretches, gray, between_sides, line_height,
                                                     read_crop)
        if held_pieces:
            page, pieces, free = _restore_lost_letters(page, pieces, workspace.root, line_height)
            between_sides = _find_pieces_between_sides(pieces, _find_text_sides(page), line_height)
            dark = _find_dark_pieces(pieces, gray)
        page, held_pieces = _widen_boxes_over_pieces(page, pieces, free & dark, line_height)
        free[held_pieces] = False
        outcome.boxes += len(held_pieces)
    kept = free & (dark & between_sides | _find_pieces_beside_decoration(pieces, line_height))
    words = list_text_words(page)
    for plate_idx, (box, plate_pieces) in enumerate(_find_plates(pieces, free & ~kept)):
        if any(_is_overlapping(w.box, box) for w in words):  # a frame around the text: only its ink is shown
            kept |= plate_pieces
            continue
        if not words:  # a leaf of its own: whole, with the thin frame and the engraver's name, which are often paler
            box = Box(0, 0, page.width, page.height)
        outcome.plates += 1
        plate = Region(f"p{page.index:04d}-plate{plate_idx}", RegionType.FIGURE, box,
                       provenance=[Provenance("complete_read", "leftovers")])
        page = replace(page, regions=[*(r for r in page.regions if box.union(r.box) != box), plate])
        x, y, w, h = pieces.stats[:, :4].T
        free &= ~plate_pieces & ~((x >= box.x) & (y >= box.y) & (x + w <= box.right) & (y + h <= box.bottom))
        kept &= free
        if not words:
            break
    if kept.any():
        kept_image = build_ink_region(page, _mask_kept_ink(pieces, kept, page, line_height), workspace, "leftover",
                                      "print that could not be read, rules and marks", stage_name="complete_read")
        if kept_image is None:
            kept[:] = False
        else:
            page = replace(page, regions=[*page.regions, kept_image[0]])
    dirt = free & ~kept
    if dirt.any():
        path = workspace.make_page_folder(page.index) / "dirt.png"
        cv2.imwrite(str(path), np.where(dirt[pieces.labels], 255, 0).astype(np.uint8), [cv2.IMWRITE_PNG_BILEVEL, 1])
        page = replace(page, images=replace(page.images, dirt=workspace.to_relative(path)))
    outcome.images, outcome.dirt = int(np.count_nonzero(kept)), int(np.count_nonzero(dirt))
    return page, outcome


@dataclass
class _Stretch:
    """Letters of one row that no word holds, or that a crowded word took in."""

    pieces: list[int]
    box: Box
    line: Line | None = None  # the line in whose row it stands
    has_words_over: bool = False  # whether words of that line stand over it
    crowded: Word | None = None


def _find_pieces_between_sides(pieces: InkPieces, sides: tuple[int, int] | None, line_height: float) -> np.ndarray:
    """The pieces that stand between the text's sides and not at the scan's edge."""
    x, y, w, h = pieces.stats[:, :4].T
    height, width = pieces.labels.shape
    if sides is None:
        return np.zeros(len(x), bool)
    return ((x >= sides[0] - TEXT_SIDE_TOLERANCE_LINE_HEIGHTS * line_height)
            & (x + w <= sides[1] + TEXT_SIDE_TOLERANCE_LINE_HEIGHTS * line_height)
            & (x > 0) & (y > 0) & (x + w < width) & (y + h < height))


def _find_dark_pieces(pieces: InkPieces, gray: np.ndarray) -> np.ndarray:
    """The pieces that are as dark as print."""
    tone = np.bincount(pieces.labels.ravel(), gray.ravel(), len(pieces.stats)) / np.maximum(pieces.stats[:, 4], 1)
    text = pieces.text.copy()
    text[0] = False
    if not text.any():
        return np.ones(len(tone), bool)
    paper = float(np.percentile(gray[::4, ::4], 90))
    return paper - tone >= MIN_PRINT_DARKNESS_SHARE * (paper - float(np.average(tone[text],
                                                                                weights=pieces.stats[text, 4])))


def _find_crop_reader(page: Page, router: Router, workspace: Workspace) -> CropReader | None:
    """The page's first recognizer that reads part of a page alone; None when its script is not fully supported."""
    script = next((r.script for r in page.regions if r.type in TEXT_REGIONS and r.script), None)
    if script is not None and get_script_info(script).support != SupportLevel.FULL:
        return None
    region = Region("", RegionType.TEXT, Box(0, 0, page.width, page.height), script=script)
    reader = next((r for r in router.list_candidates(region) if hasattr(r, "read_alone")), None)
    return None if reader is None else lambda image, box, name: reader.read_alone(page, image, box, name, workspace)


def _gather_stretches(pieces: InkPieces, free: np.ndarray, regions: list[Region], crowded_words: list[Word],
                      line_height: float) -> list[_Stretch]:
    """The unheld letters by rows, and the crowded words."""
    letters = pieces.letters(line_height)
    stretches: list[_Stretch] = []
    for piece_idx in sorted(np.flatnonzero(free & letters), key=lambda i: pieces.stats[i, 0]):
        box = _get_piece_box(pieces, piece_idx)
        near_stretches = [s for s in stretches if _measure_gap(s.box, box) < MAX_LETTER_GAP_LINE_HEIGHTS * line_height
                          and _measure_row_overlap(s.box, box) >= MIN_ROW_OVERLAP_SHARE]
        if near_stretches:
            stretch = min(near_stretches, key=lambda s: _measure_gap(s.box, box))
            stretch.pieces.append(int(piece_idx))
            stretch.box = stretch.box.union(box)
        else:
            stretches.append(_Stretch([int(piece_idx)], box))
    for stretch in stretches:
        stretch.line, stretch.has_words_over = _find_line_beside(stretch.box, regions, line_height)
    lines = [line for region in regions for line in region.lines]
    words = [w for line in lines for w in line.words]
    for word in crowded_words:
        line = next(ln for ln in lines if any(w is word for w in ln.words))
        stretches.append(_Stretch(find_own_letters(pieces, word, words, line_height), word.box, line, crowded=word))
    return stretches


def _find_line_beside(box: Box, regions: list[Region], line_height: float) -> tuple[Line | None, bool]:
    """The line in whose row the box stands: the nearest one, in a region it is in or right beside. Also whether words
    of it stand over the box, so that it may be a line of its own."""
    nearest, line_over = None, None
    for region in regions:
        is_inside = region.box.x <= box.x + box.w / 2 < region.box.right
        other_heading_ids = _collect_other_heading_ids(region, box)
        for line in region.lines:
            if line.turned or line.id in other_heading_ids:
                continue
            row_boxes = [w.box for w in line.words if w.box.h <= MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height
                         and _measure_row_overlap(w.box, box) >= MIN_ROW_OVERLAP_SHARE]
            if not _can_stand_on_baseline(box, line, line_height):
                continue
            if row_boxes and sum(max(-_measure_gap(b, box), 0) for b in row_boxes) > MAX_COVERED_WIDTH_SHARE * box.w:
                line_over = line
            elif row_boxes:
                gap = min(_measure_gap(b, box) for b in row_boxes)
                if ((is_inside or gap <= MAX_GAP_OUTSIDE_REGION_LINE_HEIGHTS * line_height)
                    and (nearest is None or gap < nearest[0])):
                    nearest = gap, line
    return (line_over, True) if line_over is not None else (None if nearest is None else nearest[1], False)


def _read_stretches(page: Page, pieces: InkPieces, stretches: list[_Stretch], gray: np.ndarray,
                    between_sides: np.ndarray, line_height: float,
                    read_crop: CropReader) -> tuple[Page, Leftovers, list[int]]:
    """The page with what the stretches say, and the pieces that words hold now."""
    outcome, held_pieces, found_lines = Leftovers(), [], []
    changes: dict[int, tuple[Line, list[Word], list[Word]]] = {}
    for stretch_idx, stretch in enumerate(stretches):
        near_words = [] if stretch.line is None else [
            w for w in stretch.line.words if w is stretch.crowded
            or w.box.h <= MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height
            and _measure_gap(w.box, stretch.box) <= CONTEXT_REACH_LINE_HEIGHTS * line_height
            and _measure_row_overlap(w.box, stretch.box) > 0]
        if stretch.line is not None:  # what was changed already is not changed again
            _, removed_words, added_words = changes.get(id(stretch.line), (stretch.line, [], []))
            near_words = [w for w in near_words if not any(w is o for o in removed_words)]
        if stretch.box.h <= 1.25 * MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height:
            crop, box = _crop_stretch(stretch, near_words, pieces, gray, line_height)
            lines = read_crop(crop, box, f"left{stretch_idx}-{box.x}-{box.y}")
            new_words = [w for ln in lines for w in ln.words
                         if _join_letters([w]) and any(_is_over_piece(w, pieces, i) for i in stretch.pieces)]
        else:
            new_words = []
        covered_pieces = [i for i in stretch.pieces if any(_is_over_piece(w, pieces, i) for w in new_words)]
        if len(covered_pieces) < MIN_ROW_OVERLAP_SHARE * len(stretch.pieces):
            new_words = []
        old_words = _find_replaced_words(stretch, near_words, new_words)
        is_better = bool(old_words) and _is_better_reading(new_words, old_words, len(stretch.pieces))
        if stretch.has_words_over and not is_better and _is_another_line(new_words, near_words):
            stretch.line, near_words = None, []  # the words over it are another row's
        if stretch.line is None:
            if new_words and _is_text(new_words, stretch, bool(between_sides[stretch.pieces].all())):
                new_words.sort(key=lambda w: w.box.x)
                found_lines.append(Line(f"p{page.index:04d}-left{stretch_idx}",
                                        find_enclosing_box([w.box for w in new_words]), new_words))
                held_pieces += covered_pieces
                outcome.words += len(new_words)
            continue
        widened = (_widen_nearest_word(stretch, near_words, pieces, line_height) if near_words
                   and stretch.crowded is None else None)
        same_word = next((w for w in near_words if new_words and _join_letters([w]) == _join_letters(new_words)),
                         None)  # it was put beside its print
        is_apart = (not stretch.has_words_over and (widened is None or _measure_gap(widened[0].box,
                                                                            stretch.box) > MAX_TOUCH_GAP_LINE_HEIGHTS
                                            * line_height))
        if is_better or (not old_words and new_words and same_word is None and is_apart
                         and _is_text(new_words, stretch, bool(between_sides[stretch.pieces].all()))):
            changes[id(stretch.line)] = stretch.line, [*removed_words, *old_words], [*added_words, *new_words]
            held_pieces += covered_pieces
            outcome.words += len(new_words)
        elif stretch.crowded is not None:
            outcome.crowded.append(stretch.crowded.text)
        elif same_word is not None or widened is not None or stretch.has_words_over and near_words:
            word_before = (widened[0] if widened else same_word or min(near_words,
                                                                       key=lambda w: _measure_gap(w.box, stretch.box)))
            word_after = replace(word_before, box=word_before.box.union(stretch.box))
            changes[id(stretch.line)] = stretch.line, [*removed_words, word_before], [*added_words, word_after]
            held_pieces += stretch.pieces
            outcome.boxes += 1
    if changes:
        page = _replace_words(page, changes)
    if found_lines:
        script = next((r.script for r in page.regions if r.type in TEXT_REGIONS and r.lines), None)
        page = _insert_lines(page, found_lines, script)
    return page, outcome, held_pieces


def _crop_stretch(stretch: _Stretch, near_words: list[Word], pieces: InkPieces, gray: np.ndarray,
                  line_height: float) -> tuple[np.ndarray, Box]:
    """The part of the page with the stretch and the words near it, without the ink of other rows and of images; and
    where it is."""
    height, width = gray.shape
    row_box = find_enclosing_box([stretch.box, *(w.box for w in near_words)])
    x0 = max(int(row_box.x - CROP_MARGIN_X_LINE_HEIGHTS * line_height), 0)
    y0 = max(int(row_box.y - CROP_MARGIN_Y_LINE_HEIGHTS * line_height), 0)
    x1 = min(int(row_box.right + CROP_MARGIN_X_LINE_HEIGHTS * line_height), width)
    y1 = min(int(row_box.bottom + CROP_MARGIN_Y_LINE_HEIGHTS * line_height), height)
    crop, labels = gray[y0:y1, x0:x1].copy(), pieces.labels[y0:y1, x0:x1]
    piece_ids = np.unique(labels)
    middle_ys = pieces.stats[piece_ids, 1] + pieces.stats[piece_ids, 3] / 2
    in_stretch = np.isin(piece_ids, stretch.pieces)
    of_others = (middle_ys < row_box.y) | (middle_ys
                                           > row_box.bottom) | pieces.image[piece_ids] | (pieces.stats[piece_ids, 3]
                                                                                          > 1.7 * line_height)
    of_others &= ~in_stretch & (piece_ids > 0)
    if of_others.any():
        erased = cv2.dilate(np.isin(labels, piece_ids[of_others]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        crop[erased & ~np.isin(labels, piece_ids[in_stretch])] = np.percentile(crop, 75)
    return crop, Box(x0, y0, x1 - x0, y1 - y0)


def _find_replaced_words(stretch: _Stretch, near_words: list[Word], new_words: list[Word]) -> list[Word]:
    """The words of the line that stand where the new ones do."""
    replaced_words = [stretch.crowded] if stretch.crowded else []
    for word in near_words:
        overlap_width = sum(max(-_measure_gap(word.box, n.box), 0) for n in new_words)
        if overlap_width >= MIN_ROW_OVERLAP_SHARE * word.box.w and word is not stretch.crowded:
            replaced_words.append(word)
    return sorted(replaced_words, key=lambda w: w.box.x)


def _is_text(new_words: list[Word], stretch: _Stretch, is_between_sides: bool) -> bool:
    """Whether what was read where no word was is text; is_between_sides: whether it stands between the text's sides."""
    letters = _join_letters(new_words)
    if not is_between_sides:
        return (len(letters) >= MIN_LETTERS_OUTSIDE_TEXT_SIDES
                and _average_confidence(new_words) >= MIN_LONE_LETTER_CONFIDENCE and stretch.box.h < stretch.box.w)
    if len(letters) == 1:  # a letter alone on its row is a mark, but a figure may be the page's number
        return (_average_confidence(new_words) >= MIN_LONE_LETTER_CONFIDENCE and letters not in STROKE_LIKE_CHARACTERS
                and (stretch.line is not None or letters.isdigit()))
    is_as_printed = len(letters) >= MIN_AS_PRINTED_LETTERS and abs(len(letters) - len(stretch.pieces)) <= 1
    return (bool(letters) and _average_confidence(new_words) >= (MIN_AS_PRINTED_CONFIDENCE
                                                                 if is_as_printed else MIN_TEXT_CONFIDENCE)
            and len(letters) <= 2 * len(stretch.pieces) + 1)


def _replace_words(page: Page, changes: dict[int, tuple[Line, list[Word], list[Word]]]) -> Page:
    """The page with words replaced: for some lines, by id(), the words that go and those that come."""
    regions = []
    for region in page.regions:
        if any(id(line) in changes for line in region.lines):
            lines = []
            for line in region.lines:
                _, old_words, new_words = changes.get(id(line), (line, [], []))
                if old_words or new_words:
                    words = sorted([w for w in line.words if not any(w is o for o in old_words)] + new_words,
                                   key=lambda w: w.box.x)
                    line = replace(line, words=words, box=line.box.union(find_enclosing_box([w.box for w in words])))
                lines.append(line)
            box = region.box.union(find_enclosing_box([ln.box for ln in lines]))
            region, _ = label_from_text(replace(region, lines=lines, box=box))
        regions.append(region)
    return replace(page, regions=regions)


def _insert_lines(page: Page, found_lines: list[Line], script: str | None) -> Page:
    """The page with lines read where no line was: put in an entry of a table, between the lines of a region, or in a
    region of their own."""
    ordered_regions = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    text_regions = [r for r in ordered_regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines]
    loose_lines = []
    for line in _merge_lines_by_row(found_lines, text_regions):
        table_idx = next((n for n, r in enumerate(ordered_regions) if r.table is not None
                          and _is_middle_inside(line.box, r.box)), None)
        if table_idx is None:
            loose_lines.append(line)
        else:
            ordered_regions[table_idx] = _seat_line(ordered_regions[table_idx], line)
    text_regions = [r for r in ordered_regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines]
    region_by_line = {ln.id: r for r in text_regions for ln in r.lines}
    changed_regions, new_before = {}, {}
    waiting_regions: list[Region] = []
    blocks = [(r.box, r.type, list(r.lines)) for r in text_regions]
    for box, region_type, lines in add_lines(blocks, [[line] for line in loose_lines]):
        region = next((region_by_line[ln.id] for ln in lines if ln.id in region_by_line), None)
        if region is None:
            region = Region(f"p{page.index:04d}-left{len(waiting_regions) + sum(map(len, new_before.values()))}",
                            region_type, box, script=script, confidence=compute_mean_confidence(lines))
            waiting_regions.append(label_from_text(replace(region, lines=lines))[0])
        else:
            changed_regions[region.id], _ = label_from_text(replace(region, lines=lines, box=box.union(region.box)))
            new_before[region.id], waiting_regions = waiting_regions, []
    all_regions = []
    for region in ordered_regions:
        all_regions += [*new_before.get(region.id, []), changed_regions.get(region.id, region)]
    all_regions = [*all_regions, *waiting_regions] if text_regions else [*waiting_regions, *all_regions]
    return replace(page, regions=[r if r.reading_order is None and r.type not in TEXT_REGIONS
                                  else replace(r, reading_order=n) for n, r in enumerate(all_regions)])


def _seat_line(region: Region, line: Line) -> Region:
    """A table with a line that was found later: it joins the entry in its place, or makes one."""
    row, column = _find_place_in_table(region.table, line.box)
    cells, region_lines = list(region.table.cells), [*region.lines, line]
    cell_idx = next((n for n, c in enumerate(cells) if c.row <= row < c.row + c.rows
                     and c.column <= column < c.column + c.columns), None)
    if cell_idx is None:
        cells = sorted([*cells, Cell(row, column, [line.id])], key=lambda c: (c.row, c.column))
    else:
        middles = {ln.id: ln.box.y + ln.box.h / 2 for ln in region_lines}
        line_ids = sorted([*cells[cell_idx].line_ids, line.id], key=lambda i: middles[i])
        cells[cell_idx] = replace(cells[cell_idx], line_ids=line_ids)
    return replace(region, lines=region_lines, table=replace(region.table, cells=cells))


def _find_place_in_table(table: Table, box: Box) -> tuple[int, int]:
    """The row and the column that the middle of a box is in."""
    return tuple(min(max(bisect_right(edges, middle) - 1, 0), len(edges) - 2) for edges, middle in
                 ((table.rows, box.y + box.h / 2), (table.columns, box.x + box.w / 2)))


def _merge_lines_by_row(found_lines: list[Line], regions: list[Region]) -> list[Line]:
    """The lines found, those in one row of a region, or of a table's entry, made one."""
    merged_lines: list[tuple[Line, tuple[str, tuple[int, int] | None] | None]] = []
    for new_line in sorted(found_lines, key=lambda ln: ln.box.x):
        region = next((r for r in regions if _is_middle_inside(new_line.box, r.box)), None)
        region_id = region and (region.id, region.table and _find_place_in_table(region.table, new_line.box))
        merged_idx = next((i for i, (line, where) in enumerate(merged_lines)
                           if region_id and where == region_id
                           and _measure_row_overlap(line.box, new_line.box) >= MIN_ROW_OVERLAP_SHARE), None)
        if merged_idx is None:
            merged_lines.append((new_line, region_id))
        else:
            line = merged_lines[merged_idx][0]
            merged_lines[merged_idx] = replace(line, words=[*line.words, *new_line.words],
                                               box=line.box.union(new_line.box)), region_id
    return [line for line, _ in merged_lines]


def _restore_lost_letters(page: Page, pieces_before: InkPieces, root: Path,
                          line_height: float) -> tuple[Page, InkPieces, np.ndarray]:
    """The page after words were replaced: a letter that the words before held and the new ones do not goes to the word
    beside it, if that says as much. Also the pieces of its ink as they are held now, and those still free."""
    pieces = find_page_pieces(page, root, line_height)
    was_held = pieces_before.text if len(pieces_before.text) == len(pieces.text) else np.zeros(len(pieces.text), bool)
    letters = pieces.letters(line_height)
    free = pieces.free(line_height)
    grown_boxes: dict[int, Box] = {}  # id(word) -> its box now
    lines = [line for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None for line in r.lines]
    for piece_idx in np.flatnonzero(free & was_held & letters):
        box = _get_piece_box(pieces, piece_idx)
        near_words = [w for line in lines for w in line.words
                      if _measure_gap(w.box, box) <= MAX_TOUCH_GAP_LINE_HEIGHTS * line_height
                      and _measure_row_overlap(w.box, box) >= MIN_ROW_OVERLAP_SHARE]
        if near_words:
            word = min(near_words, key=lambda w: _measure_gap(grown_boxes.get(id(w), w.box), box))
            wide_box = grown_boxes.get(id(word), word.box).union(box)
            if _has_all_printed_letters(word, wide_box, pieces, line_height):
                grown_boxes[id(word)] = wide_box
    if grown_boxes:
        page = replace(page, regions=[replace(r, lines=[
            replace(line, words=[replace(w, box=grown_boxes.get(id(w), w.box)) for w in line.words])
            for line in r.lines])
            for r in page.regions])
        pieces = find_page_pieces(page, root, line_height)
        free = pieces.free(line_height)
    return page, pieces, free


def _widen_boxes_over_pieces(page: Page, pieces: InkPieces, unheld: np.ndarray,
                             line_height: float) -> tuple[Page, list[int]]:
    """The page with boxes over the pieces left that are parts of words, and those pieces: a loop that broke off its
    letter, or a letter that touches one of the next row, which leaves both words without it."""
    held_pieces: list[int] = []
    grown_boxes: dict[int, Box] = {}  # id(word) -> its box now
    lines = [line for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None for line in r.lines]
    for piece_idx in np.flatnonzero(unheld):
        box = _get_piece_box(pieces, piece_idx)
        if (box.w > MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height or box.h > 2 * MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height
            or not (pieces.partly[piece_idx] or box.h > MAX_LETTER_HEIGHT_LINE_HEIGHTS * line_height)):
            continue
        found_words = []
        for line in lines:
            if line.box.y >= box.bottom or line.box.bottom <= box.y:
                continue
            near_words = [w for w in line.words if w.box.y < box.bottom and w.box.bottom > box.y
                          and _measure_gap(w.box, box) <= MAX_TOUCH_GAP_LINE_HEIGHTS * line_height]
            if near_words:
                found_words.append(min(near_words, key=lambda w: _measure_gap(w.box, box)))
        is_two_rows = box.h > MAX_LETTER_HEIGHT_LINE_HEIGHTS * line_height  # of two rows, which touch
        if len(found_words) < (2 if is_two_rows else 1):
            continue
        for word in found_words if is_two_rows else [max(found_words, key=lambda w: _measure_row_overlap(w.box, box))]:
            word_box = grown_boxes.get(id(word), word.box)
            wide_box = word_box.union(box)
            grown_boxes[id(word)] = Box(wide_box.x, word_box.y, wide_box.w, word_box.h) if is_two_rows else wide_box
        held_pieces.append(int(piece_idx))
    if not grown_boxes:
        return page, held_pieces
    return replace(page, regions=[replace(r, lines=[
        replace(line, words=[replace(w, box=grown_boxes.get(id(w), w.box)) for w in line.words]) for line in r.lines])
        for r in page.regions]), held_pieces


def _find_pieces_beside_decoration(pieces: InkPieces, line_height: float) -> np.ndarray:
    """The pieces beside decoration, such as thin parts of a frame, and not at the scan's edge."""
    x, y, w, h = pieces.stats[:, :4].T
    height, width = pieces.labels.shape
    if not pieces.image[1:].any():
        return np.zeros(len(x), bool)
    kernel_size = 2 * int(MAX_DECORATION_GAP_LINE_HEIGHTS * line_height) + 1
    near_decoration = cv2.dilate(pieces.image[pieces.labels].astype(np.uint8),
                                 np.ones((kernel_size, kernel_size), np.uint8)) > 0
    return ((np.bincount(pieces.labels[near_decoration], minlength=len(x)) > 0)
            & (x > 0) & (y > 0) & (x + w < width) & (y + h < height))


def _find_plates(pieces: InkPieces, free: np.ndarray) -> list[tuple[Box, np.ndarray]]:
    """The large areas of ink that nothing holds, each with its pieces."""
    height, width = pieces.labels.shape
    if pieces.stats[free,
                    # far less than any picture has
                    4].sum() < MIN_PLATE_AREA_SHARE * MIN_PLATE_SIDE_SHARE * height * width:
        return []
    kernel_size = max(round(MAX_PLATE_INK_GAP_SHARE * width), 3) | 1
    ink = free[pieces.labels]
    _, areas, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink.astype(np.uint8),
                                                                     np.ones((kernel_size, kernel_size), np.uint8)))
    plates = []
    for area_idx in range(1, len(stats)):
        if (stats[area_idx, 2] - kernel_size) * (stats[area_idx, 3]
                                                 - kernel_size) >= MIN_PLATE_AREA_SHARE * height * width:
            ys, xs = np.nonzero(ink & (areas == area_idx))
            box = Box(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)
            if min(box.w, box.h) >= MIN_PLATE_SIDE_SHARE * width:
                plates.append((box, np.bincount(pieces.labels[ys, xs], minlength=len(free)) > 0))
    return plates


def _mask_kept_ink(pieces: InkPieces, kept: np.ndarray, page: Page, line_height: float) -> np.ndarray:
    """The ink of the kept pieces, as a mask, without the letters of words that touch them: those are set as text, and
    would be printed twice (the N of "IN" beside a drop cap)."""
    ink = kept[pieces.labels]
    x, y = pieces.centers[letters := pieces.letters(line_height)].T
    foot_ys = pieces.stats[letters, 1] + pieces.stats[letters, 3]
    text_word_ids = {id(w) for w in list_text_words(page)}
    for line in (line for region in page.regions for line in region.lines):
        touched_boxes = [w.box for w in line.words if id(w) in text_word_ids
                         and ink[max(w.box.y, 0):w.box.bottom, max(w.box.x, 0):w.box.right].any()]
        if not touched_boxes:
            continue
        of_line = np.zeros(len(foot_ys), bool)
        for box in (w.box for w in line.words):
            of_line |= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
        if of_line.any():
            foot_y = float(np.median(foot_ys[of_line]))
            for box in touched_boxes:
                ink[_slice_around(box, line_height)] &= ~_mask_touching_letter(ink, box, foot_y, line_height)
    return np.where(ink, 255, 0).astype(np.uint8)


def _mask_touching_letter(ink: np.ndarray, box: Box, foot_y: float, line_height: float) -> np.ndarray:
    """What of the ink around a word's box is a letter in it that touches something larger beside it, as a mask of the
    page's part `_slice_around`. Thin bridges are broken, and what they held goes with the part it is nearest to. A
    letter stands where the others of its line do, at `foot_y`; an ornament's part that reaches into the box does
    not."""
    y, x = (s.start for s in _slice_around(box, line_height))
    ink_around = ink[_slice_around(box, line_height)].astype(np.uint8)
    box_area = np.s_[max(box.y, 0) - y:box.bottom - y, max(box.x, 0) - x:box.right - x]
    kernel_height = 2 * round(MAX_BRIDGE_THICKNESS_LINE_HEIGHTS * line_height
                              / 2) + 1  # they are serifs: thin up and down, and as long as you like
    opened = cv2.morphologyEx(ink_around, cv2.MORPH_OPEN, np.ones((kernel_height, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    min_height, min_width = MIN_LETTER_SIZE_LINE_HEIGHTS
    parts = (stats[:, 3] >= min_height * line_height) & (stats[:, 2] >= min_width * line_height)
    parts[0] = False
    if not parts.any():
        return np.zeros_like(ink_around, bool)
    in_word = np.bincount(labels[box_area].ravel(), minlength=count) >= MIN_LETTER_IN_WORD_SHARE * stats[:, 4]
    on_line = np.abs(stats[:, 1] + stats[:, 3] + y - foot_y) <= MAX_BASELINE_OFFSET_LINE_HEIGHTS * line_height
    letters = parts & in_word & on_line & (stats[:, 3] <= MAX_LETTER_HEIGHT_LINE_HEIGHTS * line_height)
    seeds = np.where(parts[labels], 0, 1).astype(np.uint8)
    _, nearest = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    part_of = np.zeros(int(nearest.max()) + 1, int)
    part_of[nearest[seeds == 0]] = labels[seeds == 0]
    return letters[part_of[nearest]] & (ink_around > 0)


def _find_text_sides(page: Page) -> tuple[int, int] | None:
    """Where the page's text begins and ends from side to side; also text that was kept as an image."""
    boxes = [ln.box for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines
             if len(_join_letters(ln.words)) >= MIN_LETTERS_TO_SHOW_SIDES
             and compute_mean_confidence([ln]) >= MIN_CONFIDENCE_TO_SHOW_SIDES]
    boxes += [r.box for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is not None]
    return (min(b.x for b in boxes), max(b.right for b in boxes)) if boxes else None


def _can_stand_on_baseline(box: Box, line: Line, line_height: float) -> bool:
    """Whether a box may stand on a line's baseline."""
    if line.baseline is None or not line.baseline.points:
        return True
    baseline_y = line.baseline.interpolate_y(box.x + box.w // 2)
    return box.y < baseline_y and box.bottom > baseline_y - MAX_RISE_ABOVE_BASELINE_LINE_HEIGHTS * line_height


def _collect_other_heading_ids(region: Region, box: Box) -> set[str]:
    """The lines of a table's headings in which the box does not stand: a rule or a space parts them from it."""
    if region.table is None:
        return set()
    _, column = _find_place_in_table(region.table, box)
    return {i for c in region.table.cells if c.row < region.table.head
            and not c.column <= column < c.column + c.columns for i in c.line_ids}


def _collect_entry_line_ids(regions: list[Region]) -> set[str]:
    """The lines of the entries in tables' bodies. Each was read with all of its print and nothing else
    (table_reading.py), so what is left beside it, the end of a rule say, is no letter of it."""
    return {i for r in regions if r.table is not None for c in r.table.cells if c.row >= r.table.head
            for i in c.line_ids}


def _is_over_piece(word: Word, pieces: InkPieces, i: int) -> bool:
    return word.box.x <= pieces.centers[i][0] < word.box.right


def _is_better_reading(new_words: list[Word], old_words: list[Word], unheld_count: int) -> bool:
    """Whether the new words say more than the old ones in their place; unheld_count: the letters nobody held."""
    new_letters, old_letters = _join_letters(new_words), _join_letters(old_words)
    if (not len(old_letters) < len(new_letters) <= len(old_letters) + 2 * unheld_count + 1
        or _average_confidence(new_words) < MIN_TEXT_CONFIDENCE):
        return False
    return (_count_shared_letters(old_letters, new_letters) >= MIN_KEPT_LETTER_SHARE * len(old_letters)
            or _average_confidence(old_words) < MIN_WELL_READ_CONFIDENCE)


def _is_another_line(new_words: list[Word], near_words: list[Word]) -> bool:
    """Whether what was read is a line's worth and says something else than the words near it."""
    new_letters = _join_letters(new_words)
    near_letters = [word_letters for w in near_words if (word_letters := _join_letters([w]))]
    return (len(new_letters) >= MIN_LETTERS_FOR_OWN_LINE
            and all(_count_shared_letters(new_letters, was) < MIN_KEPT_LETTER_SHARE * min(len(new_letters), len(was))
                    for was in near_letters))


def _count_shared_letters(a: str, b: str) -> int:
    """How many letters two readings share, in order."""
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())


def _average_confidence(words: list[Word]) -> float:
    return compute_mean_confidence([Line("", Box(0, 0, 0, 0), words)])


def _widen_nearest_word(stretch: _Stretch, near_words: list[Word], pieces: InkPieces,
                        line_height: float) -> tuple[Word, Word] | None:
    """The word next to the stretch, as it was and with its box over the stretch, when it says all that is printed in
    both."""
    word = min(near_words, key=lambda w: _measure_gap(w.box, stretch.box))
    grown_box = word.box.union(stretch.box)
    return ((word, replace(word, box=grown_box)) if _has_all_printed_letters(word, grown_box, pieces,
                                                                             line_height) else None)


def _has_all_printed_letters(word: Word, box: Box, pieces: InkPieces, line_height: float) -> bool:
    """Whether a word has at least as many letters as are printed in a box."""
    x, y = pieces.centers[pieces.letters(line_height)].T
    printed = (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    return len(_join_letters([word])) >= np.count_nonzero(printed)


def _join_letters(words: list[Word]) -> str:
    return "".join(c for w in words for c in w.text if c.isalnum())


def _get_piece_box(pieces: InkPieces, i: int) -> Box:
    return Box(*map(int, pieces.stats[i, :4]))


def _measure_gap(a: Box, b: Box) -> int:
    return max(a.x - b.right, b.x - a.right)


def _measure_row_overlap(a: Box, b: Box) -> float:
    return (min(a.bottom, b.bottom) - max(a.y, b.y)) / max(min(a.h, b.h), 1)


def _is_middle_inside(box: Box, area: Box) -> bool:
    return area.x <= box.x + box.w / 2 < area.right and area.y <= box.y + box.h / 2 < area.bottom


def _is_overlapping(a: Box, b: Box) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


def _slice_around(box: Box, line_height: float) -> tuple[slice, slice]:
    """The part of the page two line heights around a box."""
    reach = round(2 * line_height)
    return slice(max(box.y - reach, 0), box.bottom + reach), slice(max(box.x - reach, 0), box.right + reach)
