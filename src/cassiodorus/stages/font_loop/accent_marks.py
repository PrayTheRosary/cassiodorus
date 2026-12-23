"""Accents that neither reader knows, told by the strip above the letter.

The readers are nearly always right about the accents they know. But Tesseract has no ǽ, and where the second reader
missed one ("quæsumus" for "quǽsumus") nothing in the text says so: an æ is as good a letter. The scan shows it plainly.
Above its plain letters stands paper, above its accented ones the accent, and the two means part a book's prints by
over ten times their own spread. So the strips of each letter's prints are compared with both means. Where many plain
letters bear the mark, for each that was read with it, the readers do not know the letter, and those prints get it.
Where few do, the letter is known, and what stands above those few is ink of the line above, a rule or dirt.

A letter larger than the rest of its line (a dictionary's headword) reaches into its strip itself, which looks much like
a mark. Its strip's foot is dark, where the others have paper, and it is left alone."""

from __future__ import annotations

import logging
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, Page, fit_ink_baseline
from .average_shapes import _measure_line_xheights

log = logging.getLogger(__name__)
STRIP_XHEIGHT_PX = 14  # pixels per x-height at which strips are compared
# x-heights above the baseline between which a letter's strip lies
STRIP_BOTTOM_X_HEIGHTS, STRIP_TOP_X_HEIGHTS = 0.95, 1.95
STRIP_HALF_WIDTH_X_HEIGHTS = 0.75  # x-heights to either side of the letter's middle that it reaches
STRIP_ROWS, STRIP_COLUMNS = round((STRIP_TOP_X_HEIGHTS - STRIP_BOTTOM_X_HEIGHTS)
                                  * STRIP_XHEIGHT_PX), round(2 * STRIP_HALF_WIDTH_X_HEIGHTS * STRIP_XHEIGHT_PX)
MAX_SAMPLED_PRINTS = 1000  # prints of a letter, plain and with a mark, from which the means are taken
COMBINING_CLASS_ABOVE = 230  # Unicode's combining class of marks above the letter
MIN_PRINTS_TO_KNOW_MARK = 20  # prints with a mark for it to be known
MIN_MEANS_SEPARATION_SPREADS = 6.0  # times their prints' spread that the two means stand apart at least
# how far from the middle (0) to the marked mean (1) a strip lies that plainly bears the mark, and
MIN_CLEAR_MARK_PLACE_SCORE = 0.5, 0.7
# its correlation with that mean
# ...and one that does where the readers do not know the letter: the line above may reach in
MIN_LIKELY_MARK_PLACE_SCORE = 0.25, 0.3
# plain prints that bear the mark for each read with it, and among the plain ones, at least
MIN_UNREAD_MARK_RATIO_SHARE = 0.1, 0.02
# rows at a strip's foot, and how much darker than most a letter's are that reaches into them
STRIP_FOOT_ROWS, MAX_EXTRA_FOOT_DARKNESS = 2, 0.25
MIN_XHEIGHT_PX = 8  # pixels: smaller print shows too little
MIN_CONTRAST_GRAY_LEVELS = 40  # gray levels between a line's paper and its ink


class MarkReader:
    """Gives letters the accents that the readers do not know. `glyphs`: the book's cut glyphs, each with its page,
    line, bounds and label; `set_letter`: gives one another letter, and says whether it could."""

    def __init__(self, glyphs: Callable[[], list], set_letter: Callable[[Book, object, str], bool], workers: int = 1):
        self.glyphs = glyphs
        self.set_letter = set_letter
        self.workers = workers

    def read(self, book: Book, workspace: Workspace) -> int:
        """Changes the letters; returns how many."""
        began, glyphs = time.monotonic(), self.glyphs()
        face_by_style = {style.id: min([style.id, *style.kin]) for style in book.styles}  # its sizes are one typeface
        usual_style = book.styles[0].id if book.styles else None
        glyphs_by_letter: dict[tuple[str | None, str], list] = defaultdict(list)  # by typeface and letter
        for glyph in glyphs:
            if len(glyph.label) == 1 and glyph.label.isalpha() and glyph.label.islower():
                style = glyph.line.words[glyph.word].style_id or usual_style
                glyphs_by_letter[face_by_style.get(style, style), glyph.label].append(glyph)
        pairs = [(face, plain, letter) for face, letter in glyphs_by_letter
                 if (plain := _remove_mark(letter)) is not None
                 and len(glyphs_by_letter[face, letter]) >= MIN_PRINTS_TO_KNOW_MARK
                 and len(glyphs_by_letter.get((face, plain), ())) >= MIN_PRINTS_TO_KNOW_MARK]
        if not pairs:
            return 0
        xheights, changed_count = _measure_line_xheights(book), 0
        rng = np.random.default_rng(0)

        def sample_strips(key: tuple[str | None, str]) -> np.ndarray:
            letter_glyphs = glyphs_by_letter[key]
            letter_glyphs = [letter_glyphs[i] for i in rng.permutation(len(letter_glyphs))[:MAX_SAMPLED_PRINTS]]
            strips = self._search_strips(book, workspace, letter_glyphs, xheights, lambda _, strips: list(strips))
            return np.array(strips, np.float32).reshape(-1, STRIP_ROWS * STRIP_COLUMNS)

        for face, plain, letter in pairs:
            unmarked, marked = sample_strips((face, plain)), sample_strips((face, letter))
            if not len(unmarked) or not len(marked):
                continue
            max_foot_darkness = float(np.median(_measure_foot_darkness(unmarked))) + MAX_EXTRA_FOOT_DARKNESS
            unmarked, marked = (strips[_measure_foot_darkness(strips) <= max_foot_darkness]
                                for strips in (unmarked, marked))
            difference = _find_mark_difference(unmarked, marked)
            if difference is None:
                continue
            marked_share, plain_count = float(difference.is_on(unmarked, MIN_CLEAR_MARK_PLACE_SCORE).mean()), len(
                glyphs_by_letter[face, plain]
            )
            if (marked_share < MIN_UNREAD_MARK_RATIO_SHARE[1]
                or marked_share * plain_count < MIN_UNREAD_MARK_RATIO_SHARE[0] * len(glyphs_by_letter[face, letter])):
                continue

            def find_marked(page_glyphs: list, strips: np.ndarray) -> list:
                return [g for g, on in zip(page_glyphs,
                                           difference.is_on(strips,
                                                            MIN_LIKELY_MARK_PLACE_SCORE)
                                           & (_measure_foot_darkness(strips) <= max_foot_darkness)) if on]

            marked_glyphs = self._search_strips(book, workspace, glyphs_by_letter[face, plain], xheights, find_marked)
            changed_glyphs = [g for g in marked_glyphs if self.set_letter(book, g, letter)]
            for glyph in changed_glyphs:
                glyph.label = letter
            changed_count += len(changed_glyphs)
            log.info("marks: %d of %d %s are %s in typeface %s, beside %d read as such", len(changed_glyphs),
                     plain_count, plain, letter, face, len(glyphs_by_letter[face, letter]))
        log.info("marks: %d letters got the mark they bear (%.1f s)", changed_count, time.monotonic() - began)
        return changed_count

    def _search_strips(self, book: Book, workspace: Workspace, wanted_glyphs: list, xheights: dict[int, float],
                       judge: Callable[[list, np.ndarray], list]) -> list:
        """What `judge` finds, page by page, for these letters and their strips."""
        def judge_page(gray: np.ndarray, page_glyphs: list) -> list:
            lines = {id(g.line): g.line for g in page_glyphs}
            strips = _cut_strips(gray, page_glyphs, xheights, {i: fit_ink_baseline(line) for i, line in lines.items()})
            return judge([page_glyphs[i] for i in strips], np.array(list(strips.values()))) if strips else []

        return search_pages(book, workspace, wanted_glyphs, self.workers, judge_page)


def search_pages(book: Book, workspace: Workspace, wanted_glyphs: list, workers: int,
                 search_page: Callable[[np.ndarray, list], list]) -> list:
    """What `search_page` finds, page by page, for these letters, given the page's gray image and those of them on
    it."""
    glyphs_by_page: dict[int, list] = defaultdict(list)
    for glyph in wanted_glyphs:
        glyphs_by_page[glyph.page].append(glyph)

    def read_and_search(page: Page) -> list:
        gray = cv2.imread(str(workspace.to_absolute(page.images.gray or page.images.master)), cv2.IMREAD_GRAYSCALE)
        return [] if gray is None else search_page(gray, glyphs_by_page[page.index])

    with ThreadPoolExecutor(max(workers, 1)) as pool:
        return [found for part in pool.map(read_and_search, [p for p in book.pages if p.index in glyphs_by_page])
                for found in part]


@dataclass
class _MarkDifference:
    """How a typeface's prints of one letter with a mark differ from those without."""

    plain_mean: np.ndarray  # the mean strips
    marked_mean: np.ndarray
    weight: np.ndarray  # by pixel: how much it tells

    def locate_strips(self, strips: np.ndarray) -> np.ndarray:
        """Where strips lie between the two means: -1 at the plain one's, 1 at the marked one's."""
        half_distance = (self.marked_mean - self.plain_mean) @ self.weight / 2
        return (strips - (self.plain_mean + self.marked_mean) / 2) @ self.weight / half_distance

    def is_on(self, strips: np.ndarray, min_place_score: tuple[float, float]) -> np.ndarray:
        """Which strips bear the mark: they lie near its mean, and look like it (a rule or a neighbour does not)."""
        centered_strips, centered_mean = strips - strips.mean(axis=1,
                                                              keepdims=True), self.marked_mean - self.marked_mean.mean()
        correlations = (
            centered_strips
            @ centered_mean
            / np.maximum(np.linalg.norm(centered_strips, axis=1) * np.linalg.norm(centered_mean), 1e-6)
        )
        return (self.locate_strips(strips) >= min_place_score[0]) & (correlations >= min_place_score[1])


def _find_mark_difference(plain: np.ndarray, marked: np.ndarray) -> _MarkDifference | None:
    """What tells the marked strips from the plain ones; None when they do not part. Some of either may be read
    wrongly: they are changed over, and the means taken again."""
    strips = np.concatenate([plain, marked])
    is_marked = np.arange(len(strips)) >= len(plain)
    for _ in range(3):
        without_mark, with_mark = strips[~is_marked], strips[is_marked]
        if min(len(without_mark), len(with_mark)) < MIN_PRINTS_TO_KNOW_MARK:
            return None
        variance = (without_mark.var(axis=0) * len(without_mark) + with_mark.var(axis=0)
                    * len(with_mark)) / len(strips) + 0.01
        difference = _MarkDifference(without_mark.mean(axis=0), with_mark.mean(axis=0),
                                     (with_mark.mean(axis=0) - without_mark.mean(axis=0)) / variance)
        places = difference.locate_strips(strips)
        (plain_middle, plain_spread), (marked_middle, marked_spread) = _measure_median_and_spread(
            places[~is_marked]
        ), _measure_median_and_spread(places[is_marked])
        is_marked = places > 0
    return (difference if (marked_middle - plain_middle) / np.hypot(plain_spread,
                                                                    marked_spread) >= MIN_MEANS_SEPARATION_SPREADS
            else None)


def _cut_strips(gray: np.ndarray, glyphs: list, xheights: dict[int, float],
                baselines: dict[int, Baseline | None]) -> dict[int, np.ndarray]:
    """What stands above these letters of a page, from paper (0) to ink (1), by their place in the list."""
    strips, levels = {}, {}
    for glyph_idx, glyph in enumerate(glyphs):
        line, xheight, baseline = glyph.line, xheights.get(id(glyph.line), 0.0), baselines[id(glyph.line)]
        if xheight < MIN_XHEIGHT_PX or baseline is None:
            continue
        if id(line) not in levels:
            box = line.box
            line_gray = gray[max(box.y, 0):box.bottom, max(box.x, 0):box.right]
            levels[id(line)] = np.percentile(line_gray, (2, 90)).tolist() if line_gray.size else (0.0, 0.0)
        ink, paper = levels[id(line)]
        if paper - ink < MIN_CONTRAST_GRAY_LEVELS:
            continue
        middle_x, scale = (glyph.x0 + glyph.x1) / 2, xheight / STRIP_XHEIGHT_PX
        strip_to_page = np.float32([[scale, 0, middle_x - STRIP_COLUMNS * scale / 2],
                                    [0, scale, baseline.interpolate_y(round(middle_x)) - STRIP_TOP_X_HEIGHTS
                                     * xheight]])
        strip = cv2.warpAffine(gray, strip_to_page, (STRIP_COLUMNS, STRIP_ROWS),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        strips[glyph_idx] = np.clip((paper - strip.astype(np.float32).ravel()) / (paper - ink), 0, 1)
    return strips


def _remove_mark(letter: str) -> str | None:
    """The letter without the mark above it; None for one that has none, several, or one below (ç)."""
    parts = unicodedata.normalize("NFD", letter)
    return (parts[0] if len(parts) == 2 and len(letter) == 1
            and unicodedata.combining(parts[1]) == COMBINING_CLASS_ABOVE else None)


def _measure_foot_darkness(strips: np.ndarray) -> np.ndarray:
    """How dark strips are right above their letters' x-height."""
    middle_columns = slice(STRIP_COLUMNS // 2 - STRIP_XHEIGHT_PX // 4 - 1,
                           STRIP_COLUMNS // 2 + STRIP_XHEIGHT_PX // 4 + 1)
    return strips.reshape(-1, STRIP_ROWS, STRIP_COLUMNS)[:, -STRIP_FOOT_ROWS:, middle_columns].mean(axis=(1, 2))


def _measure_median_and_spread(values: np.ndarray) -> tuple[float, float]:
    middle = float(np.median(values))
    return middle, max(1.48 * float(np.median(np.abs(values - middle))), 1e-3)
