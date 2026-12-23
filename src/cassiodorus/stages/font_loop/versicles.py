"""The signs ℣ and ℟, which the recognizers read as V and R.

A versicle and its response are marked in liturgical books by these letters with a stroke through them, before a point.
Neither reader knows them; the 1852 Missale has some 2,000. In the same type the letters also begin words ("Vídeant",
"Redémptor"), without the stroke. So the prints of a V or R that stands alone before a point are laid on the capital of
the book's words. When they have ink that it has not, and lack none that it has, they are the sign, and each is told
from the letter ("R." for a name) by that ink alone. Other capitals before a point (S., N., B.) show no difference at
all, and an abbreviation in another cut of type lacks as much ink as it adds."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, fit_ink_baseline
from .accent_marks import search_pages
from .average_shapes import _measure_line_xheights

log = logging.getLogger(__name__)
SIGN_BY_LETTER = {"V": "℣", "R": "℟"}
LETTER_BY_MISREADING = {"W": "V"}  # what the sign is read as besides its letter
POINT_CHARACTERS = ".:,"
PRINT_XHEIGHT_PX = 14  # pixels per x-height at which prints are compared
# x-heights above and below the baseline that a print reaches
PRINT_ABOVE_BASELINE_X_HEIGHTS, PRINT_BELOW_BASELINE_X_HEIGHTS = 1.75, 0.5
# x-heights before a letter's cut where its print begins, and how wide the print is
PRINT_BEFORE_CUT_X_HEIGHTS, PRINT_WIDTH_X_HEIGHTS = 0.2, 2.1
PRINT_ROWS, PRINT_COLUMNS = round((PRINT_ABOVE_BASELINE_X_HEIGHTS + PRINT_BELOW_BASELINE_X_HEIGHTS)
                                  * PRINT_XHEIGHT_PX), round(PRINT_WIDTH_X_HEIGHTS * PRINT_XHEIGHT_PX)
MAX_SHIFT_X_PX, MAX_SHIFT_Y_PX = 12, 3  # pixels to the side, and up or down, that a print may lie off its cut
MIN_COMPARED_PRINTS = 10  # prints of either kind to compare
MAX_COMPARED_PRINTS = 400  # prints of either kind that are compared
MIN_DARKNESS_DIFFERENCE = 0.25  # darkness by which the two differ where one has ink and the other has not
MIN_INK_DARKNESS = 0.5  # darkness from which a pixel is ink
MIN_STROKE_INK_SHARE = 0.01  # share of the letter's ink that the stroke adds at least
MAX_MISSING_TO_STROKE_RATIO = 0.25  # ...and share of that which may be missing elsewhere: another cut of type
MIN_XHEIGHT_PX = 8  # pixels: smaller print shows too little
MIN_CONTRAST_GRAY_LEVELS = 40  # gray levels between paper and ink


class VersicleReader:
    """Tells ℣ and ℟ from V and R. `glyphs`: the book's cut glyphs, each with its page, line, bounds and label;
    `set_letter`: gives one another letter, and says whether it could."""

    def __init__(self, glyphs: Callable[[], list], set_letter: Callable[[Book, object, str], bool], workers: int = 1):
        self.glyphs = glyphs
        self.set_letter = set_letter
        self.workers = workers

    def read(self, book: Book, workspace: Workspace) -> int:
        """Changes the letters; returns how many."""
        began = time.monotonic()
        face_by_style = {style.id: min([style.id, *style.kin]) for style in book.styles}  # its sizes are one typeface
        usual_style = book.styles[0].id if book.styles else None
        lone_glyphs, word_initials = defaultdict(list), defaultdict(list)  # by typeface and letter
        for glyph in self.glyphs():
            letter = LETTER_BY_MISREADING.get(glyph.label, glyph.label)
            if glyph.index or letter not in SIGN_BY_LETTER:
                continue
            word = glyph.line.words[glyph.word]
            style, rest_of_word = word.style_id or usual_style, word.text[len(glyph.label):]
            if rest_of_word and all(c in POINT_CHARACTERS for c in rest_of_word):
                lone_glyphs[face_by_style.get(style, style), letter].append(glyph)
            elif (glyph.label in SIGN_BY_LETTER and len(rest_of_word) > 1 and rest_of_word[:2].isalpha()
                  and rest_of_word[:2].islower()):
                word_initials[face_by_style.get(style, style), letter].append(glyph)
        xheights, changed_count = _measure_line_xheights(book), 0
        rng = np.random.default_rng(0)

        def sample_prints(glyphs: list, is_alone: bool) -> list[np.ndarray]:
            sampled = [glyphs[i] for i in rng.permutation(len(glyphs))[:MAX_COMPARED_PRINTS]]
            return search_pages(book, workspace, sampled, self.workers,
                                lambda gray,
                                mine: [print_ for _, print_ in _cut_prints(gray, mine, xheights, is_alone)])

        for (face, letter), lone_letters in lone_glyphs.items():
            word_prints = sample_prints(word_initials[face, letter], False)
            lone_prints = sample_prints([g for g in lone_letters if g.label == letter], True)
            if min(len(word_prints), len(lone_prints)) < MIN_COMPARED_PRINTS:
                continue
            capital = _compute_median_print(word_prints)
            stroke = _find_stroke(lone_prints, capital)
            if stroke is None:
                continue
            # a print has the stroke when it is at least half as dark there as most of them, beyond the letter's own ink
            stroke_ink = float((stroke * stroke).sum())

            def find_signs(gray: np.ndarray, page_glyphs: list) -> list:
                return [g for g, print_ in _cut_prints(gray, page_glyphs, xheights, True)
                        if float(((_align_to_shape([print_], capital)[0] - capital) * stroke).sum()) >= stroke_ink / 2]

            sign_glyphs = search_pages(book, workspace, lone_letters, self.workers, find_signs)
            changed_glyphs = [g for g in sign_glyphs if self.set_letter(book, g, SIGN_BY_LETTER[letter])]
            for glyph in changed_glyphs:
                glyph.label = SIGN_BY_LETTER[letter]
                glyph.line.words[glyph.word].first = None  # what the other reader made of it
            changed_count += len(changed_glyphs)
            log.info("versicles: %d of %d %s that stand alone are %s in typeface %s", len(changed_glyphs),
                     len(lone_letters), letter, SIGN_BY_LETTER[letter], face)
        log.info("versicles: %d signs told from letters (%.1f s)", changed_count, time.monotonic() - began)
        return changed_count


def _cut_prints(gray: np.ndarray, glyphs: list, xheights: dict[int, float],
                is_alone: bool) -> list[tuple[object, np.ndarray]]:
    """The letters with their prints, from paper (0) to ink (1), at one size, and what is around them. One that is not
    alone ends at its cut."""
    glyph_prints, baselines = [], {}
    for glyph in glyphs:
        line, xheight = glyph.line, xheights.get(id(glyph.line), 0.0)
        if id(line) not in baselines:
            baselines[id(line)] = fit_ink_baseline(line)
        baseline: Baseline | None = baselines[id(line)]
        if xheight < MIN_XHEIGHT_PX or baseline is None:
            continue
        baseline_y = baseline.interpolate_y(glyph.x0)
        glyph_gray = gray[max(round(baseline_y - PRINT_ABOVE_BASELINE_X_HEIGHTS * xheight),
                              0):round(baseline_y + PRINT_BELOW_BASELINE_X_HEIGHTS * xheight), max(glyph.x0,
                                                                                                   0):glyph.x1]
        if not glyph_gray.size:
            continue
        ink, paper = np.percentile(glyph_gray, (3, 95)).tolist()  # a red letter's own ink
        if paper - ink < MIN_CONTRAST_GRAY_LEVELS:
            continue
        scale, left_x = xheight / PRINT_XHEIGHT_PX, glyph.x0 - PRINT_BEFORE_CUT_X_HEIGHTS * xheight
        print_to_page = np.float32([[scale, 0, left_x - MAX_SHIFT_X_PX * scale],
                                    [0, scale, baseline_y - PRINT_ABOVE_BASELINE_X_HEIGHTS * xheight - MAX_SHIFT_Y_PX
                                     * scale]])
        print_ = cv2.warpAffine(gray, print_to_page, (PRINT_COLUMNS + 2 * MAX_SHIFT_X_PX,
                                                      PRINT_ROWS + 2 * MAX_SHIFT_Y_PX), borderMode=cv2.BORDER_REPLICATE,
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)
        print_ = np.clip((paper - print_) / (paper - ink), 0, 1)
        if not is_alone:
            print_[:, MAX_SHIFT_X_PX + round((glyph.x1 - left_x) / scale) + 1:] = 0
        glyph_prints.append((glyph, print_))
    return glyph_prints


def _compute_median_print(prints: list[np.ndarray]) -> np.ndarray:
    """What most of the prints show, once they lie on each other."""
    first_median = np.median(prints, axis=0).astype(np.float32)[MAX_SHIFT_Y_PX:-MAX_SHIFT_Y_PX,
                                                                MAX_SHIFT_X_PX:-MAX_SHIFT_X_PX]
    return np.median(_align_to_shape(prints, first_median), axis=0).astype(np.float32)


def _find_stroke(lone_prints: list[np.ndarray], letter: np.ndarray) -> np.ndarray | None:
    """The ink that the prints standing alone have and the letter has not (0 to 1 by pixel); None when it is no stroke
    through the same letter."""
    difference = np.median(_align_to_shape(lone_prints, letter), axis=0) - letter
    difference[:, np.flatnonzero(letter.max(axis=0) >= MIN_INK_DARKNESS)[-1] + 1:] = 0  # there stands the point
    extra_share, missing_share = (float(np.maximum(side - MIN_DARKNESS_DIFFERENCE, 0).sum() / letter.sum())
                                  for side in (difference, -difference))
    return (np.maximum(difference, 0) if extra_share >= MIN_STROKE_INK_SHARE
            and missing_share <= MAX_MISSING_TO_STROKE_RATIO * extra_share else None)


def _align_to_shape(prints: list[np.ndarray], shape: np.ndarray) -> np.ndarray:
    """The prints, each cut out where it fits this shape best."""
    aligned = []
    for print_ in prints:
        _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(print_, shape, cv2.TM_CCOEFF_NORMED))
        aligned.append(print_[y:y + PRINT_ROWS, x:x + PRINT_COLUMNS])
    return np.stack(aligned)
