"""Each line set in the book's finished fonts and held against its print, letter by letter.

Where a letter stands is measured from its cut on the page, and a recognizer cuts faint, touching or smeared words in
the wrong places: "Novembris" in pale red with its N half a letter too far left. So once the fonts are built, every
letter is drawn in its font and slid along its line to where it explains the most ink, all letters of the line together:
they keep their order and, within a word, nearly the font's distances. What a letter explains is the ink of the page
less what differs from the letter, so that a letter over blank paper or over another letter's ink loses by it.

A word moves only when its letters then explain clearly more of its ink than before; the measured places are finer than
this comparison, and stay wherever the two agree. A word that explains little even so, its cuts being crowded into a
part of it ("EX DECRETO" with four letters on its C), is looked for in its whole box: spread evenly through it, and with
the font's own distances anywhere in it.

Each word is held against the print at its own height and by its own ink: a red word was printed by itself, a little
above or below the black ones of its line, and is paler than they are.

A line that its font explains poorly is also set in the book's next larger and smaller sizes of type, and is of another
size when that explains clearly more. The height of a few pale letters tells sizes apart that lie 2 pixels from each
other no better than this: "8 Junii" in a table, "Ad annulum cordis." in red. So is the size found of a line whose few
letters told none. A heading in capitals is set in each of the book's founts that has its letters in the same way, and a
letter whose font has two shapes for it takes the one that explains more, where it stands. Stage 7 sets a heading as
wide as it is printed, letter by letter about its middle, so its letters are compared so too.
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cassiodorus.shared.core.worker_processes import run_in_order, create_process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Font, Glyph, Line, Page, Region, Word, to_alternate_character
from cassiodorus.shared.model.document import ALTERNATE_CODE_POINT_OFFSET
from .rendered_fonts import RenderedFaces, find_font_paths
from .loop_control import Placement
from .average_shapes import XHEIGHT_EM
from .text_styles import _split_style_id

log = logging.getLogger(__name__)
X_HEIGHT_PX = 20  # pixels per x-height at which lines are compared
# x-heights above and below the baseline that are compared
COMPARED_ABOVE_X_HEIGHTS, COMPARED_BELOW_X_HEIGHTS = 2.2, 1.0
LINE_BAND_X_HEIGHTS = -1.6, 0.55  # x-heights from the baseline to the first and last row whose ink is the line's
MAX_WORD_DROP_X_HEIGHTS = 0.9  # x-heights above or below its line's baseline at which a word may stand
MIN_WORD_DARKNESS_SHARE = 0.3  # share of the line's darkness that the palest word's ink has
BLUR_SIGMA_PX = 1.0  # blur, in pixels at X_HEIGHT_PX, that forgives small differences of outline
LETTER_REACH_X_HEIGHTS = 1.5  # x-heights from its measured place within which a letter is looked for
# cost, in letters' ink, of a step between two letters one x-height off the font's; it goes by the square
LETTER_STEP_COST = 8.0
WORD_STEP_COST = 0.3  # the same between two words, whose distance only their boxes tell
# what it costs at most to leave the measured place, and the x-heights off where half is due
MAX_SHIFT_COST_AND_HALF_X_HEIGHTS = 0.15, 0.5
MAX_INK_BEYOND_WORD_X_HEIGHTS = 0.75  # x-heights beyond the ends of its word's box at which a letter may have ink
MAX_AGREEING_SHIFT_X_HEIGHTS = 0.1  # x-heights by which two places of a letter agree
MIN_MOVE_GAIN_SHARE = 0.03  # share of a word's letters' ink that new places must explain beyond the old
MIN_RAISE_GAIN_SHARE = 0.1  # the same for a word to move up or down
MIN_LETTER_STEP_RATIO = 0.4  # share of the font's distance below which one of two letters stands on the other's print
# share of its letters' ink that a word in its right place explains; one that does not is looked for
MIN_WORD_EXPLAINED_SHARE = 0.6
MIN_SEARCH_GAIN_SHARE = 0.2  # share that a word found so must explain beyond the old
MAX_WORD_SEARCH_X_HEIGHTS = 8  # x-heights from the middle of its box within which it is looked for
MAX_EXTRA_SPACING_X_HEIGHTS = 2.0  # x-heights that may lie between spread letters beyond the font's distances
# share of its ink that a line of unknown size explains at least in the right one
MIN_UNSIZED_LINE_EXPLAINED_SHARE = 0.75
# share that a line explains at least which is set in the right size for sure; others are tried otherwise
MIN_SURE_EXPLAINED_SHARE = 0.85
# the same of a heading in the right fount: there are few, and many founts to try
MIN_SURE_HEADING_EXPLAINED_SHARE = 0.95
MIN_HEADING_CAPITALS = 3  # capitals of a line without small letters that is one
MIN_MEASURED_HEADING_LETTERS = 5  # letters and figures of a heading that tell how wide it is printed...
MIN_MAX_NATURAL_WIDTH_RATIO = 0.85, 1.2  # ...and between what widths it has its font's own, as in stage 7
MAX_TRIED_SIZE_RATIO = 1.5  # times larger or smaller than a line's size that others tried for it may be
MAX_TRIED_FOUNT_RATIO = 2.5  # times smaller or larger than a heading that type for other headings may be
MAX_SAME_SIZE_LOG_RATIO = 0.03  # logarithm by which the heights of one size of type may differ
MIN_SIZE_CHANGE_GAIN_SHARE = 0.03  # share of the line's ink that another size must explain beyond its own...
MIN_NEW_SIZE_EXPLAINED_SHARE = 0.3  # ...and at least altogether
MIN_LETTERS_FOR_SURE_SIZE = 8  # letters of a line that tell its size for sure
MIN_SURROUNDING_LETTERS = 12  # letters around a shorter one that tell which it is likely to have
MIN_ALTERNATE_GAIN_SHARE = 0.1  # share of a letter's ink that its other shape must explain beyond its own...
MAX_ALTERNATE_SHIFT_X_HEIGHTS = 0.4  # ...within so many x-heights of its place
MIN_DOUBTED_WORD_LETTERS = 3  # letters of a word that is worth looking at when one of them is unlike its print
MIN_CONTRAST_GRAY_LEVELS = 30  # gray levels between a line's paper and its ink
MIN_X_HEIGHT_PX = 8  # pixels: smaller print shows too little
MIN_PAGES_FOR_PROCESS_POOL = 60  # pages from which a book's pages are shared among processes


_shared_faces: _LetterFaces | None = None  # the fonts a drawing process was started with


def place_letters(book: Book, fonts: list[Font], workspace: Workspace, workers: int = 1) -> Placement:
    """Moves the letters whose word lies better elsewhere on its line, and sets lines that fit another size of type
    better in that."""
    began = time.monotonic()
    placement = Placement()
    paths = find_font_paths(book, fonts, workspace)
    if not paths:
        return placement
    faces = _LetterFaces(paths)
    type_sizes, default_style = _TypeSizes(book, faces), book.styles[0].id

    def find_type_lines(page: Page) -> Iterator[tuple[Line, _TypeLine, list[Glyph]]]:
        for region in page.regions:
            if region.type in TEXT_REGIONS and region.fallback_image is None:
                sizes_beside = _find_sizes_beside(region, default_style, type_sizes.style_heights)
                for line in region.lines:
                    if built_line := _build_type_line(line, default_style, faces, type_sizes.style_heights):
                        yield line, replace(built_line[0], beside=sizes_beside.get(line.id)), built_line[1]

    jobs = ((str(workspace.to_absolute(page.images.gray)),
             [(row, *(other for other, _ in type_sizes.build_other_lines(row)))
                                                            for _, row, _ in find_type_lines(page)])
            for page in book.pages)
    raised_count = resized_count = 0
    explained_shares: list[float] = []
    for page, answers in zip(book.pages, _place_pages(jobs, paths, len(book.pages), workers)):
        for (line, type_line, glyphs), answer in zip(list(find_type_lines(page)), answers, strict=True):
            if answer is None:
                continue
            size_idx, placed = answer
            explained_shares.append(placed.explained_share)
            placement.words += sum(u.is_word_start for u in type_line.units)
            placement.doubted += ((page.index, line.id, word) for word in _find_doubted_words(type_line, placed))
            if not line.x_height:
                if placed.explained_share < MIN_UNSIZED_LINE_EXPLAINED_SHARE:
                    continue  # a type the book has no font of, or no type at all
                line.x_height = type_line.xh
            if size_idx:
                other_line, replacements = list(type_sizes.build_other_lines(type_line))[size_idx - 1]
                line.x_height = other_line.xh
                for word in line.words:
                    word.style_id = replacements.get(word.style_id or default_style, word.style_id)
                    for word_glyph in word.glyphs:
                        word_glyph.style_id = (replacements.get(word_glyph.style_id, word_glyph.style_id)
                                               if word_glyph.style_id else None)
                resized_count += 1
            for unit, glyph, x, y, text in zip(type_line.units, glyphs, placed.places, placed.baselines, placed.texts):
                glyph.variant = int(text == to_alternate_character(glyph.text))
                if x is not None:
                    glyph.origin = x
                    placement.moved += unit.is_word_start
                if y is not None:
                    glyph.baseline = y
                    raised_count += unit.is_word_start
    log.info("placing: %d words moved along their line and %d up or down, and %d lines set in another size, of %d, "
             "which explain %.3f of their ink at the median; %d words stand on other print (%.1f s)", placement.moved,
             raised_count, resized_count, len(explained_shares), statistics.median(explained_shares)
             if explained_shares else 0.0, len(placement.doubted),
             time.monotonic() - began)
    return placement


@dataclass(frozen=True)
class _TypeUnit:
    """A letter, or a ligature's letters, set by itself."""

    style: str
    text: str
    origin: float  # page x
    baseline: float
    is_word_start: bool  # it begins a word
    wide: int  # pixels of its box
    other: str = ""  # what sets the font's other shape for this letter, if it has two


@dataclass(frozen=True)
class _TypeLine:
    """A line as a process that draws it needs it."""

    units: tuple[_TypeUnit, ...]
    boxes: tuple[tuple[int, int], ...]  # page x of each word's box
    line_span: tuple[int, int]  # page x of the line's box
    xh: float
    band: float  # x-height that the rows go by whose ink counts: the line's own, in whatever size it is tried
    beside: float | None = None  # x-height of the print around a line too short to tell its size for sure


@dataclass(frozen=True)
class _PlacedLine:
    """A line held against its print."""

    places: tuple[float | None, ...]  # page x of the letters that move; None: it stays
    baselines: tuple[float | None, ...]  # page y of those of the letters whose word moves up or down
    texts: tuple[str, ...]  # what sets each letter: another than before when its other shape fits better
    explained_share: float  # share of the line's ink
    unlike_units: tuple[int, ...] = ()  # the letters that stand on more paper than ink: something else is printed there


class _LetterFaces(RenderedFaces):
    """The book's fonts, to draw single letters in."""

    def __init__(self, paths: dict[str, str]) -> None:
        super().__init__(paths)
        self._drawn: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        self._widths: dict[tuple[str, str], float] = {}
        self._steps: dict[tuple[str, str, str], float] = {}

    def letter(self, style: str, text: str) -> tuple[np.ndarray, int]:
        """The letter's ink (0 to 1) at X_HEIGHT_PX pixels per x-height on the rows compared, and its first column's
        place from the origin."""
        if (style, text) not in self._drawn:
            font = self.font(style, round(X_HEIGHT_PX / XHEIGHT_EM))
            row_count = round((COMPARED_ABOVE_X_HEIGHTS + COMPARED_BELOW_X_HEIGHTS) * X_HEIGHT_PX)
            image = Image.new("L", (int(font.getlength(text)) + 4 * X_HEIGHT_PX, row_count), 0)
            ImageDraw.Draw(image).text((2 * X_HEIGHT_PX, round(COMPARED_ABOVE_X_HEIGHTS * X_HEIGHT_PX)), text,
                                       font=font, fill=255, anchor="ls")
            ink = cv2.GaussianBlur(np.asarray(image, np.float32) / 255, (0, 0), BLUR_SIGMA_PX)
            inked_columns = np.flatnonzero(ink.max(axis=0) > 0.05)
            first_column, end_column = (int(inked_columns[0]),
                                        int(inked_columns[-1]) + 1) if len(inked_columns) else (2 * X_HEIGHT_PX,
                                                                                                2 * X_HEIGHT_PX + 1)
            self._drawn[style, text] = ink[:, first_column:end_column].copy(), first_column - 2 * X_HEIGHT_PX
        return self._drawn[style, text]

    def width(self, style: str, text: str) -> float:
        """The width of its ink in x-heights."""
        if (style, text) not in self._widths:
            x0, _, x1, _ = self.font(style, 1000).getbbox(text, anchor="ls")
            self._widths[style, text] = (x1 - x0) / 1000 / XHEIGHT_EM
        return self._widths[style, text]

    def other(self, style: str, text: str) -> str:
        """What sets the font's other shape for a letter; "" when it has one."""
        if len(text) != 1:
            return ""
        other_letter = _to_plain_letter(text) if _to_plain_letter(text) != text else to_alternate_character(text)
        return other_letter if other_letter and self.has(style, other_letter) else ""

    def measure_step(self, style: str, text: str, next_text: str) -> float:
        """x-heights from the letter's origin to that of the letter after it."""
        if (style, text, next_text) not in self._steps:
            font = self.font(style, 1000)
            # two letters that this word prints apart are no ligature, whatever the font has
            joint_width = font.getlength(text + next_text, features=["-liga"]) - font.getlength(next_text)
            self._steps[style, text, next_text] = joint_width / 1000 / XHEIGHT_EM
        return self._steps[style, text, next_text]


class _TypeSizes:
    """The book's sizes of type: which style is a style's likeness in another size."""

    def __init__(self, book: Book, faces: _LetterFaces) -> None:
        x_heights: dict[str, list[float]] = defaultdict(list)
        for page in book.pages:
            for region in page.regions:
                for line in region.lines:
                    if line.x_height:
                        for word in line.words:
                            x_heights[word.style_id or book.styles[0].id].append(line.x_height)
        self._faces = faces
        self.style_heights = {style: statistics.median(found)
                              for style, found in x_heights.items()}  # each style's x-height
        self._heights_by_kind: dict[str, dict[str, float]] = defaultdict(dict)  # by kind: style -> its x-height
        for style in book.styles:
            if style.id in x_heights and style.kin:  # of the kinds that come in several sizes
                self._heights_by_kind[_split_style_id(style.id)[0]][style.id] = self.style_heights[style.id]

    def build_other_lines(self, type_line: _TypeLine) -> Iterator[tuple[_TypeLine, dict[str, str]]]:
        """The line in each of the other sizes that has all its letters, or a heading in each of the other founts, and
        which style takes the place of which."""
        if _is_heading(type_line):
            styles = {u.style for u in type_line.units}
            for style in self.style_heights:
                if styles != {style} and self._is_near(style, type_line.xh) and all(
                        self._faces.has(style, _to_plain_letter(u.text)) for u in type_line.units):
                    units = tuple(replace(u, style=style, text=_to_plain_letter(u.text),
                                          other=self._faces.other(style, _to_plain_letter(u.text)))
                                  for u in type_line.units)
                    yield replace(type_line, units=units), dict.fromkeys(styles, style)
            return
        kinds = {u.style: _split_style_id(u.style)[0] for u in type_line.units}
        if not all(kind in self._heights_by_kind for kind in kinds.values()):
            return
        for x_height in self._heights_by_kind[min(kinds.values())].values():
            if not MAX_SAME_SIZE_LOG_RATIO < abs(math.log(x_height / type_line.xh)) < math.log(MAX_TRIED_SIZE_RATIO):
                continue
            replacements = {style: next((other for other, h in self._heights_by_kind[kind].items()
                                         if abs(math.log(h / x_height)) <= MAX_SAME_SIZE_LOG_RATIO), None)
                            for style, kind in kinds.items()}
            if (all(replacements.values()) and all(self._faces.has(replacements[u.style], _to_plain_letter(u.text))
                                                   for u in type_line.units)):
                units = tuple(self._set_in_style(u, replacements[u.style]) for u in type_line.units)
                yield replace(type_line, xh=x_height, units=units), replacements

    def _is_near(self, style: str, x_height: float) -> bool:
        """Whether a style's type is of about this size: from much smaller print a letter is coarse."""
        return abs(math.log(self.style_heights[style] / x_height)) <= math.log(MAX_TRIED_FOUNT_RATIO)

    def _set_in_style(self, unit: _TypeUnit, style: str) -> _TypeUnit:
        """The letter in another size, whose font may have no second shape for it."""
        text = unit.text if self._faces.has(style, unit.text) else _to_plain_letter(unit.text)
        return replace(unit, style=style, text=text, other=self._faces.other(style, text))


def _find_sizes_beside(region: Region, default_style: str, style_heights: dict[str, float]) -> dict[str, float]:
    """The x-height of the type around each of the region's short lines, by line: what most of the other letters in
    their block or their column of a table are printed in."""
    column_by_line = {i: cell.column for cell in region.table.cells for i in cell.line_ids} if region.table else {}
    counts: dict[int | None, Counter] = defaultdict(Counter)
    for line in region.lines:
        for word in line.words:
            counts[column_by_line.get(line.id)][word.style_id or default_style] += len(word.text)
    sizes = {}
    for line in region.lines:
        if _count_letters(line) < MIN_LETTERS_FOR_SURE_SIZE:
            other_counts = counts[column_by_line.get(line.id)].copy()
            for word in line.words:
                other_counts[word.style_id or default_style] -= len(word.text)
            style, letter_count = max(other_counts.items(), key=lambda kv: (kv[1], kv[0]), default=("", 0))
            if letter_count >= MIN_SURROUNDING_LETTERS and style in style_heights:
                sizes[line.id] = style_heights[style]
    return sizes


def _build_type_line(line: Line, default_style: str, faces: _LetterFaces,
                     style_heights: dict[str, float]) -> tuple[_TypeLine, list[Glyph]] | None:
    """The line's words that are set letter by letter, from left to right. A line of no known x-height is taken to have
    its style's of `style_heights`."""
    x_height = (line.x_height or max((style_heights.get(w.style_id or default_style, 0.0) for w in line.words),
                                     default=0.0))
    if x_height < MIN_X_HEIGHT_PX:
        return None
    words = [(units, (w.box.x, w.box.right)) for w in line.words if (units := _build_units(w, default_style, faces))]
    words.sort(key=lambda word: word[0][0][0].origin)
    if not words:
        return None
    units = [pair for word, _ in words for pair in word]
    return (_TypeLine(tuple(u for u, _ in units), tuple(box for _, box in words), (line.box.x, line.box.right),
                      x_height, x_height), [g for _, g in units])


def _build_units(word: Word, default_style: str, faces: _LetterFaces) -> list[tuple[_TypeUnit, Glyph]] | None:
    """The word's letters as they are set, each with the glyph that holds its place; None when one has none."""
    units: list[tuple[_TypeUnit, Glyph]] = []
    for glyph in word.glyphs:
        style = glyph.style_id or word.style_id or default_style
        if glyph.origin is None or glyph.baseline is None:
            if not units:
                return None
            unit, place_glyph = units[-1]
            units[-1] = _TypeUnit(unit.style, unit.text + glyph.text, unit.origin, unit.baseline, unit.is_word_start,
                                  unit.wide), place_glyph
            continue
        text = (glyph.variant and to_alternate_character(glyph.text)) or glyph.text
        if not faces.has(style, text):
            return None
        units.append((_TypeUnit(style, text, glyph.origin, glyph.baseline, not units, glyph.box.w,
                                faces.other(style, text)), glyph))
    return units if all(faces.has(u.style, u.text) for u, _ in units) else None


def _place_pages(jobs: Iterable[tuple[str, list[tuple[_TypeLine, ...]]]], paths: dict[str, str], page_count: int,
                 workers: int ) -> Iterator[list[tuple[int, _PlacedLine] | None]]:
    if workers > 1 and page_count >= MIN_PAGES_FOR_PROCESS_POOL:
        with create_process_pool(workers, _share_faces, paths) as pool:
            yield from run_in_order(pool, _place_job, jobs, 2 * workers)
    else:
        faces = _LetterFaces(paths)
        yield from (_place_page(path, lines, faces) for path, lines in jobs)


def _place_page(path: str, lines: list[tuple[_TypeLine, ...]],
                faces: _LetterFaces) -> list[tuple[int, _PlacedLine] | None]:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return [None if gray is None else _find_best_size(gray, sizes, faces) for sizes in lines]


def _find_best_size(gray: np.ndarray, sizes: tuple[_TypeLine, ...],
                    faces: _LetterFaces) -> tuple[int, _PlacedLine] | None:
    """The line in the size or fount of type that explains its ink best, and which of those that is; its own is the
    first. A short line has the size of the print around it, unless its own explains more."""
    own_placed, best_idx, x_height_beside = _place_line(gray, sizes[0], faces), 0, sizes[0].beside
    if own_placed is None:
        return None
    for size_idx, type_line in enumerate(sizes[1:], 1):
        if (x_height_beside and abs(math.log(type_line.xh / x_height_beside)) <= MAX_SAME_SIZE_LOG_RATIO
            and (placed := _place_line(gray, type_line, faces, is_other_type=True))):
            if placed.explained_share > own_placed.explained_share - MIN_SIZE_CHANGE_GAIN_SHARE:
                own_placed, best_idx = placed, size_idx
            break
    if own_placed.explained_share >= (MIN_SURE_HEADING_EXPLAINED_SHARE
                                      if _is_heading(sizes[0]) else MIN_SURE_EXPLAINED_SHARE):
        return best_idx, own_placed
    others = [(placed.explained_share, n, placed) for n, row in enumerate(sizes) if n not in (0, best_idx)
              if (placed := _place_line(gray, row, faces, is_other_type=True))]
    explained, size_idx, placed = max(others, default=(0.0, 0, own_placed), key=lambda other: other[0])
    return ((size_idx, placed) if explained >= max(own_placed.explained_share + MIN_SIZE_CHANGE_GAIN_SHARE,
                                                   MIN_NEW_SIZE_EXPLAINED_SHARE) else (best_idx, own_placed))


def _place_line(gray: np.ndarray, type_line: _TypeLine, faces: _LetterFaces,
                is_other_type: bool = False) -> _PlacedLine | None:
    """Where the line's letters stand best. When `is_other_type`, their places were measured with other letters than
    these: they move wherever that is better at all. Letters that take their other shape are placed once more with
    it."""
    placed = _place_line_once(gray, type_line, faces, is_other_type)
    if placed is None or placed.texts == tuple(u.text for u in type_line.units):
        return placed
    units = tuple(replace(u, text=text, other="", origin=u.origin if x is None else x,
                          baseline=u.baseline if y is None else y)
                  for u, text, x, y in zip(type_line.units, placed.texts, placed.places, placed.baselines))
    placed_again = _place_line_once(gray, replace(type_line, units=units), faces, is_other_type)
    if placed_again is None or placed_again.explained_share <= placed.explained_share:
        return replace(placed, texts=tuple(u.text for u in type_line.units))
    return replace(placed_again, places=tuple(first if x is None else x
                                              for x, first in zip(placed_again.places, placed.places)),
                   baselines=tuple(first if y is None else y for y, first in zip(placed_again.baselines,
                                                                                 placed.baselines)))


def _place_line_once(gray: np.ndarray, type_line: _TypeLine, faces: _LetterFaces,
                     is_other_type: bool) -> _PlacedLine | None:
    """Where the line's letters stand best, and which of its shapes each has there."""
    line_strip = _extract_line_strip(gray, type_line)
    if line_strip is None:
        return None
    strip, left, measured_drops = line_strip
    strip = _even_out_ink(strip, left, type_line)
    scale = type_line.xh / X_HEIGHT_PX
    letters = [faces.letter(u.style, u.text) for u in type_line.units]
    stretch = _measure_heading_stretch(type_line, faces)
    # from a letter's place to that of one set narrower or wider about the same middle
    middle_shifts = np.array([(first + ink.shape[1] / 2) * (1 - stretch) for ink, first in letters])
    letters = [_stretch_letter(letter, stretch) for letter in letters]
    shapes = [[own, _stretch_letter(faces.letter(u.style, u.other), stretch)] if u.other else [own]
              for u, own in zip(type_line.units, letters)]
    measured_places = np.array([(u.origin - left) / scale for u in type_line.units]) + middle_shifts
    full_ink = np.array([float((ink ** 2).sum()) for ink, _ in letters])
    mean_ink = max(float(full_ink.mean()), 1.0)
    word_bounds = [i for i, u in enumerate(type_line.units) if u.is_word_start or not i] + [len(type_line.units)]
    unraised_drops = np.round(measured_drops).astype(np.int64)
    drops = unraised_drops.copy()
    gains, starts = _slide_letters(strip, letters, drops, measured_places, round(LETTER_REACH_X_HEIGHTS * X_HEIGHT_PX))
    is_raised = np.zeros(len(type_line.units), bool)
    for word_start, word_end in pairwise(word_bounds):
        word_slice = slice(word_start, word_end)
        if _sum_explained_ink(gains[word_slice], starts[word_slice],
                              measured_places[word_slice]) < MIN_SURE_EXPLAINED_SHARE * full_ink[word_slice].sum() \
                and (level := _find_word_level(strip, shapes[word_start:word_end], drops[word_slice],
                                               measured_places[word_slice])) is not None:
            drops[word_slice], is_raised[word_slice] = level, True
    if is_raised.any():
        gains, starts = _slide_letters(strip, letters, drops, measured_places,
                                       round(LETTER_REACH_X_HEIGHTS * X_HEIGHT_PX))
    # the ends of each letter's word_slice: beyond them stands other print
    word_spans = np.repeat((np.array(type_line.boxes) - left) / scale, np.diff(word_bounds), axis=0)
    ink_starts = starts[:, None] + np.arange(gains.shape[1])[None,
                                                             :] + np.array([first for _, first in letters])[:, None]
    ink_ends = ink_starts + np.array([ink.shape[1] for ink, _ in letters])[:, None]
    is_outside = (ink_starts < word_spans[:, :1] - MAX_INK_BEYOND_WORD_X_HEIGHTS
                  * X_HEIGHT_PX) | (ink_ends > word_spans[:, 1:] + MAX_INK_BEYOND_WORD_X_HEIGHTS * X_HEIGHT_PX)
    gains = np.where(is_outside, np.minimum(gains, 0), gains)
    unit_pairs = list(zip(type_line.units, type_line.units[1:]))
    is_word_gap = np.array([b.is_word_start for _, b in unit_pairs], bool)
    font_steps = np.array([0.0 if b.is_word_start or a.style != b.style else faces.measure_step(a.style, a.text,
                                                                                                b.text) * X_HEIGHT_PX
                           * stretch for a, b in unit_pairs])
    steps = np.where(font_steps > 0, font_steps, np.diff(measured_places))
    shifts = (starts[:, None] + np.arange(gains.shape[1])[None, :] - measured_places[:, None]) / X_HEIGHT_PX
    shift_costs = MAX_SHIFT_COST_AND_HALF_X_HEIGHTS[0] * shifts ** 2 / (shifts ** 2
                                                                        + MAX_SHIFT_COST_AND_HALF_X_HEIGHTS[1] ** 2)
    best_columns = _find_best_places(gains / mean_ink - shift_costs, starts, steps, is_word_gap)
    peaks = np.array([starts[i] + _refine_peak(gains[i], int(k)) for i, k in enumerate(best_columns)])

    page_places: list[float | None] = [None] * len(type_line.units)
    for (word_start, word_end), box in zip(pairwise(word_bounds), type_line.boxes, strict=True):
        word_slice = slice(word_start, word_end)
        total_ink = float(full_ink[word_slice].sum())
        explained_before = _sum_explained_ink(gains[word_slice], starts[word_slice], measured_places[word_slice])
        new_places = None
        if (is_other_type
            or np.abs(peaks[word_slice] - measured_places[word_slice]).max() > MAX_AGREEING_SHIFT_X_HEIGHTS
            * X_HEIGHT_PX):
            explained_after = _sum_explained_ink(gains[word_slice], starts[word_slice], peaks[word_slice])
            if explained_after - explained_before > (0.0 if is_other_type else MIN_MOVE_GAIN_SHARE * total_ink):
                new_places, explained_before = peaks[word_slice], explained_after
        if (explained_before < MIN_WORD_EXPLAINED_SHARE * total_ink and word_end - word_start > 1
            and (font_steps[word_start:word_end - 1] > 0).all()):
            explained_after, places = _search_word_box(strip, letters[word_start:word_end], drops[word_slice],
                                                       font_steps[word_start:word_end - 1],
                                                       ((box[0] - left) / scale, (box[1] - left) / scale))
            if explained_after >= max(explained_before + MIN_SEARCH_GAIN_SHARE * total_ink,
                                      MIN_WORD_EXPLAINED_SHARE * total_ink):
                new_places, explained_before = places, explained_after
        if new_places is not None:
            page_places[word_start:word_end] = [round(left + p * scale, 2)
                                                for p in (new_places - middle_shifts[word_slice]).tolist()]
    current_places = np.array([place if x is None else (x - left) / scale + off
                               for x, place, off in zip(page_places, measured_places, middle_shifts)])
    explained = _measure_composed_line(strip, letters, current_places, drops)
    if (not is_other_type and (explained_unmoved := _measure_composed_line(strip, letters, measured_places,
                                                                           unraised_drops)) >= explained):
        page_places, current_places, explained = [None] * len(type_line.units), measured_places, explained_unmoved
        drops, is_raised = unraised_drops, np.zeros(len(is_raised), bool)
    for (word_start, word_end), box in zip(pairwise(word_bounds), type_line.boxes, strict=True):
        steps = font_steps[word_start:word_end - 1]
        if (word_end - word_start > 1 and (steps > 0).all()
            and (np.diff(current_places[word_start:word_end]) < MIN_LETTER_STEP_RATIO * steps).any()):
            explained_after, places = _search_word_box(strip, letters[word_start:word_end], drops[word_start:word_end],
                                                       steps,
                                                       ((box[0] - left) / scale, (box[1] - left) / scale))
            if explained_after >= MIN_SURE_EXPLAINED_SHARE * full_ink[word_start:word_end].sum():
                current_places[word_start:word_end] = places
                page_places[word_start:word_end] = [round(left + p * scale, 2)
                                                    for p in (places - middle_shifts[word_start:word_end]).tolist()]
    texts = [u.text for u in type_line.units]
    for unit_idx, unit in enumerate(type_line.units):
        if unit.other:
            own_gain, other_gain = (_measure_explained_ink(strip, ink, first, round(current_places[unit_idx]),
                                                           round(MAX_ALTERNATE_SHIFT_X_HEIGHTS * X_HEIGHT_PX),
                                                           int(drops[unit_idx])).max()
                                    for ink, first in shapes[unit_idx])
            if other_gain - own_gain > MIN_ALTERNATE_GAIN_SHARE * max(full_ink[unit_idx],
                                                                      float((shapes[unit_idx][1][0] ** 2).sum())):
                texts[unit_idx] = unit.other
    unlike_units = tuple(i for i, u in enumerate(type_line.units) if u.text[0].isalnum() and max(
        _measure_explained_ink(strip, ink, first, round(current_places[i]), 1, int(drops[i])).max()
        for ink, first in shapes[i]) < 0)
    baselines = tuple(round(u.baseline + (float(drop) - float(stood)) * scale, 2) if moves else None
                      for u, drop, stood, moves in zip(type_line.units, drops, measured_drops, is_raised))
    total_ink = _measure_band_ink(strip, left, type_line, (drops - unraised_drops)[word_bounds[:-1]].tolist())
    return _PlacedLine(tuple(page_places), baselines, tuple(texts), explained / total_ink, unlike_units)


def _extract_line_strip(gray: np.ndarray, type_line: _TypeLine) -> tuple[np.ndarray, float, np.ndarray] | None:
    """The line's ink (0 to 1) at X_HEIGHT_PX pixels per x-height with its baseline level, MAX_WORD_DROP_X_HEIGHTS
    x-heights more above and below than are compared; the page x of its first column; and how many rows below its
    baseline each letter stands. None when the page shows too little of it."""
    scale, margin = type_line.xh / X_HEIGHT_PX, (LETTER_REACH_X_HEIGHTS + 1) * type_line.xh
    x = np.array([u.origin for u in type_line.units])
    y = np.array([u.baseline for u in type_line.units])
    slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 4 * type_line.xh else 0.0
    intercept = float(np.median(y - slope * x))
    left = min(type_line.line_span[0], float(x.min())) - margin
    width = round((max(type_line.line_span[1], float(x.max())) + margin - left) / scale)
    above = COMPARED_ABOVE_X_HEIGHTS + MAX_WORD_DROP_X_HEIGHTS
    below = COMPARED_BELOW_X_HEIGHTS + MAX_WORD_DROP_X_HEIGHTS
    y0 = max(int(min(intercept + slope * left,
                     intercept + slope * (left + width * scale)) - (above + 1) * type_line.xh), 0)
    y1 = int(max(intercept + slope * left, intercept + slope * (left + width * scale)) + (below + 1) * type_line.xh)
    x0 = max(int(left) - 1, 0)
    page_part = gray[y0:y1, x0:int(left + width * scale) + 2]
    if min(page_part.shape) < 3:
        return None
    dark, paper = np.percentile(page_part[:, max(type_line.line_span[0] - x0, 0):max(type_line.line_span[1] - x0, 1)],
                                (2, 80))
    if paper - dark < MIN_CONTRAST_GRAY_LEVELS:
        return None
    if scale > 1.5:
        page_part = cv2.GaussianBlur(page_part, (0, 0), 0.4 * scale)
    # page x and y (pixel edges) of each strip pixel's middle, on the rows that follow the baseline
    to_page = np.array([[scale, 0, left + scale / 2 - 0.5 - x0],
                        [slope * scale, scale, intercept + slope * left - above * type_line.xh + scale / 2 - 0.5 - y0]],
                       np.float32)
    size = width, round((above + below) * X_HEIGHT_PX)
    flat_strip = cv2.warpAffine(page_part, to_page, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderValue=float(paper))
    ink = np.clip((float(paper) - flat_strip.astype(np.float32)) / float(paper - dark), 0, 1)
    max_drop = round(MAX_WORD_DROP_X_HEIGHTS * X_HEIGHT_PX)
    drops = np.clip((y - slope * x - intercept) / scale, -max_drop, max_drop)
    return cv2.GaussianBlur(ink, (0, 0), BLUR_SIGMA_PX), left, drops


def _even_out_ink(strip: np.ndarray, left: float, type_line: _TypeLine) -> np.ndarray:
    """The strip with every word's ink as dark as the darkest's; between words, the nearer one's measure holds."""
    scale = type_line.xh / X_HEIGHT_PX
    top, bottom = (round((COMPARED_ABOVE_X_HEIGHTS + MAX_WORD_DROP_X_HEIGHTS) * X_HEIGHT_PX + rows * type_line.band
                         / scale) for rows in LINE_BAND_X_HEIGHTS)
    word_spans = [(max(round((x0 - left) / scale), 0), max(round((x1 - left) / scale), 0))
                  for x0, x1 in type_line.boxes]
    word_darkness = [float(np.percentile(strip[max(top, 0):bottom, a:b], 98)) if a < b else 0.0 for a, b in word_spans]
    if max(word_darkness) <= 0:
        return strip
    columns = np.arange(strip.shape[1])
    distances = np.array([np.maximum(np.maximum(a - columns, columns - b + 1), 0) + 0.001 * (b - a)
                          for a, b in word_spans])
    column_darkness = np.clip(np.array(word_darkness), MIN_WORD_DARKNESS_SHARE, 1)[distances.argmin(axis=0)]
    return np.minimum(strip / column_darkness, 1).astype(np.float32)


def _measure_heading_stretch(type_line: _TypeLine, faces: _LetterFaces) -> float:
    """How many times as wide as their font has them the letters of a heading will be set."""
    if not _is_heading(type_line):
        return 1.0
    ratios = [u.wide / (width * type_line.xh) for u in type_line.units
              if len(u.text) == 1 and _to_plain_letter(u.text).isalnum()
              and (width := faces.width(u.style, u.text)) > 0.1]
    ratio = statistics.median(ratios) if len(ratios) >= MIN_MEASURED_HEADING_LETTERS else 1.0
    return 1.0 if MIN_MAX_NATURAL_WIDTH_RATIO[0] <= ratio <= MIN_MAX_NATURAL_WIDTH_RATIO[1] else ratio


def _stretch_letter(letter: tuple[np.ndarray, int], stretch: float) -> tuple[np.ndarray, int]:
    if stretch == 1.0:
        return letter
    ink, ink_offset = letter
    size = max(round(ink.shape[1] * stretch), 1), ink.shape[0]
    return cv2.resize(ink, size, interpolation=cv2.INTER_AREA), round(ink_offset * stretch)


def _find_word_level(strip: np.ndarray, letters: list[list[tuple[np.ndarray, int]]], drops: np.ndarray,
                     around: np.ndarray ) -> int | None:
    """How many rows below the line's baseline a word stands, where its letters explain clearly more ink than where they
    were measured, each by itself; None when they do not. What fits ever better up to the last row compared is print of
    the next line. letters: the shapes that each may have."""
    max_drop, reach = round(MAX_WORD_DROP_X_HEIGHTS * X_HEIGHT_PX), round(LETTER_REACH_X_HEIGHTS * X_HEIGHT_PX)
    level_gains = np.zeros(2 * max_drop + 1)
    explained_before = total_ink = 0.0
    for shapes, drop, column in zip(letters, drops, np.round(around).astype(np.int64)):
        gains = np.full(len(level_gains), -np.inf)  # on each row, where the letter stands best on it
        for letter_ink, ink_offset in shapes:
            page_ink = strip[:letter_ink.shape[0] + 2 * max_drop, max(column - reach + ink_offset,
                                                                      0):column + reach + ink_offset
                             + letter_ink.shape[1]]
            if page_ink.shape[1] >= letter_ink.shape[1]:
                row_gains = 2 * cv2.matchTemplate(page_ink, letter_ink,
                                                  cv2.TM_CCORR).max(axis=1) - float((letter_ink ** 2).sum())
                gains = np.maximum(gains, row_gains)
        level_gains += gains
        explained_before += float(gains[int(drop) + max_drop])
        total_ink += float((shapes[0][0] ** 2).sum())
    inner_gains = level_gains[1:-1]
    peaks = np.where((inner_gains >= level_gains[:-2]) & (inner_gains >= level_gains[2:]), inner_gains, -np.inf)
    best_row = int(peaks.argmax())
    return best_row + 1 - max_drop if peaks[best_row] > explained_before + MIN_RAISE_GAIN_SHARE * total_ink else None


def _search_word_box(strip: np.ndarray, letters: list[tuple[np.ndarray, int]], drops: np.ndarray, steps: np.ndarray,
                     box_span: tuple[float, float]) -> tuple[float, np.ndarray]:
    """The best places of a word's letters in its box, given in columns, wherever they were measured; and what they
    explain there."""
    (_, first_offset), (last_ink, last_offset) = letters[0], letters[-1]
    word_width = float(steps.sum()) + last_offset + last_ink.shape[1] - first_offset
    spare_width = box_span[1] - box_span[0] - word_width
    mean_letter_ink = float((np.concatenate([i.ravel() for i, _ in letters]) ** 2).sum()) / len(letters)
    candidates = []
    for extra_spacing, start, reach in ((min(max(spare_width / len(steps), 0),
                                             MAX_EXTRA_SPACING_X_HEIGHTS * X_HEIGHT_PX), box_span[0] - first_offset,
                                         LETTER_REACH_X_HEIGHTS * X_HEIGHT_PX),
                                        (0.0, box_span[0] - first_offset + spare_width / 2,
                                         min(max(spare_width / 2, 0) + X_HEIGHT_PX,
                                             MAX_WORD_SEARCH_X_HEIGHTS * X_HEIGHT_PX))):
        spaced_steps = steps + extra_spacing
        around = start + np.concatenate([[0.0], np.cumsum(spaced_steps)])
        gains, starts = _slide_letters(strip, letters, drops, around, round(reach))
        best_columns = _find_best_places(gains / mean_letter_ink, starts, spaced_steps, np.zeros(len(steps), bool))
        places = np.array([starts[i] + _refine_peak(gains[i], int(k)) for i, k in enumerate(best_columns)])
        candidates.append((_sum_explained_ink(gains, starts, places), places))
    return max(candidates, key=lambda one: one[0])


def _slide_letters(strip: np.ndarray, letters: list[tuple[np.ndarray, int]], drops: np.ndarray, around: np.ndarray,
                   reach: int ) -> tuple[np.ndarray, np.ndarray]:
    """What each letter explains on the columns within reach of its place, and the first of those columns."""
    center_columns = np.round(around).astype(np.int64)
    return np.array([_measure_explained_ink(strip, ink, first, int(at), reach, int(drop))
                     for (ink, first), at, drop in zip(letters, center_columns, drops)]), center_columns - reach


def _measure_explained_ink(strip: np.ndarray, letter: np.ndarray, ink_offset: int, around: int, reach: int,
                           drop: int) -> np.ndarray:
    """The ink a letter explains with its origin on each column from around - reach to around + reach: the page's ink
    there less what differs from the letter. It stands `drop` rows below the line's baseline; columns beyond the strip
    are blank."""
    start, end = around - reach + ink_offset, around + reach + ink_offset + letter.shape[1]
    top = round(MAX_WORD_DROP_X_HEIGHTS * X_HEIGHT_PX) + drop
    page_ink = np.zeros((letter.shape[0], end - start), np.float32)
    x0, x1 = max(start, 0), min(end, strip.shape[1])
    if x0 < x1:
        page_ink[:, x0 - start:x1 - start] = strip[top:top + letter.shape[0], x0:x1]
    return 2 * cv2.matchTemplate(page_ink, letter, cv2.TM_CCORR)[0] - float((letter ** 2).sum())


def _find_best_places(gains: np.ndarray, starts: np.ndarray, steps: np.ndarray, is_word_gap: np.ndarray) -> np.ndarray:
    """The column of each letter, all together. gains: letters x columns, starts: the page column of each letter's
    first; steps: the columns from each letter to the next; is_word_gap: whether that is a step between words."""
    letter_count, column_count = gains.shape
    columns = np.arange(column_count)
    best_gains, previous_columns = gains[0], np.zeros((letter_count, column_count), np.int32)
    for letter_idx in range(1, letter_count):
        # columns: this letter's place; rows: the one's before it
        step_errors = (starts[letter_idx] + columns[None, :] - starts[letter_idx - 1] - columns[:, None]
                       - steps[letter_idx - 1]) / X_HEIGHT_PX
        totals = best_gains[:, None] - (WORD_STEP_COST
                                        if is_word_gap[letter_idx - 1] else LETTER_STEP_COST) * step_errors ** 2
        previous_columns[letter_idx] = totals.argmax(axis=0)
        best_gains = gains[letter_idx] + totals[previous_columns[letter_idx], columns]
    places = np.zeros(letter_count, np.int64)
    places[-1] = int(best_gains.argmax())
    for letter_idx in range(letter_count - 1, 0, -1):
        places[letter_idx - 1] = previous_columns[letter_idx, places[letter_idx]]
    return places


def _refine_peak(gains: np.ndarray, best_column: int) -> float:
    """The place of the best column, between columns, where it is a peak of what the letter explains."""
    if 0 < best_column < len(gains) - 1:
        a, b, c = gains[best_column - 1:best_column + 2]
        if b >= a and b >= c and a + c < 2 * b:
            return best_column + 0.5 * float(a - c) / float(a - 2 * b + c)
    return float(best_column)


def _measure_composed_line(strip: np.ndarray, letters: list[tuple[np.ndarray, int]], places: Iterable[float],
                           drops: np.ndarray ) -> float:
    """What the whole line explains with its letters at these places: ink under two of them counts once."""
    line_ink = np.zeros_like(strip)
    for (ink, ink_offset), x, drop in zip(letters, places, drops):
        column, top = round(x) + ink_offset, round(MAX_WORD_DROP_X_HEIGHTS * X_HEIGHT_PX) + int(drop)
        start, end = max(column, 0), min(column + ink.shape[1], strip.shape[1])
        if start < end:
            line_part = line_ink[top:top + ink.shape[0], start:end]
            np.maximum(line_part, ink[:, start - column:end - column], out=line_part)
    return float((2 * strip * line_ink - line_ink ** 2).sum())


def _measure_band_ink(strip: np.ndarray, left: float, type_line: _TypeLine, word_drops: Iterable[int]) -> float:
    """The ink on the line's own rows, between the ends of its box, in the measure of _measure_explained_ink.
    word_drops: by how many rows each word moves down; the rows it comes to are the line's too."""
    scale = type_line.xh / X_HEIGHT_PX
    top, bottom = (round((COMPARED_ABOVE_X_HEIGHTS + MAX_WORD_DROP_X_HEIGHTS) * X_HEIGHT_PX + rows * type_line.band
                         / scale) for rows in LINE_BAND_X_HEIGHTS)
    line_span, *boxes = (tuple(max(round((x - left) / scale), 0) for x in span)
                         for span in (type_line.line_span, *type_line.boxes))
    is_on_line = np.zeros(strip.shape, bool)
    is_on_line[max(top, 0):bottom, slice(*line_span)] = True
    for box, drop in zip(boxes, word_drops):
        is_on_line[max(top + min(drop, 0), 0):max(bottom + max(drop, 0), 0), slice(*box)] = True
    return max(float((strip[is_on_line] ** 2).sum()), 1.0)


def _count_letters(line: Line) -> int:
    return sum(c.isalnum() for w in line.words for c in w.text)


def _share_faces(paths: dict[str, str]) -> None:
    global _shared_faces
    _shared_faces = _LetterFaces(paths)


def _place_job(job: tuple[str, list[tuple[_TypeLine, ...]]]) -> list[tuple[int, _PlacedLine] | None]:
    return _place_page(*job, _shared_faces)


def _is_heading(type_line: _TypeLine) -> bool:
    letters = [c for u in type_line.units for c in _to_plain_letter(u.text)]
    return sum(map(str.isupper, letters)) >= MIN_HEADING_CAPITALS and not any(map(str.islower, letters))


def _sum_explained_ink(gains: np.ndarray, starts: np.ndarray, places: np.ndarray) -> float:
    """What letters explain altogether at these places."""
    columns = np.arange(gains.shape[1])
    return sum(float(np.interp(x - start, columns, gain)) for gain, start, x in zip(gains, starts, places))


def _find_doubted_words(type_line: _TypeLine, placed: _PlacedLine) -> list[str]:
    """The line's words of three letters or more that hold a letter unlike the print it stands on."""
    word_bounds = [i for i, u in enumerate(type_line.units) if u.is_word_start or not i] + [len(type_line.units)]
    unlike_words = ("".join(_to_plain_letter(u.text) for u in type_line.units[a:b]) for a, b in pairwise(word_bounds)
                    if any(a <= i < b for i in placed.unlike_units))
    return [word for word in unlike_words if sum(map(str.isalnum, word)) >= MIN_DOUBTED_WORD_LETTERS]


def _to_plain_letter(text: str) -> str:
    """The letter that a private-use character sets the second shape of; other text as it is."""
    return (chr(ord(text) - ALTERNATE_CODE_POINT_OFFSET) if len(text) == 1
            and ord(text) >= ALTERNATE_CODE_POINT_OFFSET else text)
