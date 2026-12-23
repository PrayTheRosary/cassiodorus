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
from cassiodorus.shared.model import Baseline, Book, ink_baseline
from .accent_marks import on_pages
from .average_shapes import _line_xheights

log = logging.getLogger(__name__)
SIGNS = {"V": "℣", "R": "℟"}
ALSO = {"W": "V"}  # what the sign is read as besides its letter
POINTS = ".:,"
XH = 14  # pixels per x-height at which prints are compared
UP, DOWN = 1.75, 0.5  # x-heights above and below the baseline that a print reaches
BEFORE, WIDE = 0.2, 2.1  # x-heights before a letter's cut where its print begins, and how wide the print is
ROWS, COLUMNS = round((UP + DOWN) * XH), round(WIDE * XH)
ASIDE, RISE = 12, 3  # pixels to the side, and up or down, that a print may lie off its cut
FEWEST = 10  # prints of either kind to compare
SAMPLE = 400  # prints of either kind that are compared
DARKER = 0.25  # darkness by which the two differ where one has ink and the other has not
INKED = 0.5  # darkness from which a pixel is ink
MORE = 0.01  # share of the letter's ink that the stroke adds at least
LESS = 0.25  # ...and share of that which may be missing elsewhere: another cut of type
MIN_XH = 8  # pixels: smaller print shows too little
MIN_CONTRAST = 40  # gray levels between paper and ink


def _prints(gray: np.ndarray, glyphs: list, xheights: dict[int, float],
            alone: bool) -> list[tuple[object, np.ndarray]]:
    """The letters with their prints, from paper (0) to ink (1), at one size, and what is around them. One that is not
    alone ends at its cut."""
    found, bases = [], {}
    for g in glyphs:
        line, xh = g.line, xheights.get(id(g.line), 0.0)
        if id(line) not in bases:
            bases[id(line)] = ink_baseline(line)
        base: Baseline | None = bases[id(line)]
        if xh < MIN_XH or base is None:
            continue
        foot = base.y_at(g.x0)
        around = gray[max(round(foot - UP * xh), 0):round(foot + DOWN * xh), max(g.x0, 0):g.x1]
        if not around.size:
            continue
        ink, paper = np.percentile(around, (3, 95)).tolist()  # a red letter's own ink
        if paper - ink < MIN_CONTRAST:
            continue
        step, left = xh / XH, g.x0 - BEFORE * xh
        m = np.float32([[step, 0, left - ASIDE * step], [0, step, foot - UP * xh - RISE * step]])
        print_ = cv2.warpAffine(gray, m, (COLUMNS + 2 * ASIDE, ROWS + 2 * RISE), borderMode=cv2.BORDER_REPLICATE,
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)
        print_ = np.clip((paper - print_) / (paper - ink), 0, 1)
        if not alone:
            print_[:, ASIDE + round((g.x1 - left) / step) + 1:] = 0
        found.append((g, print_))
    return found


def _laid(prints: list[np.ndarray], on: np.ndarray) -> np.ndarray:
    """The prints, each cut out where it fits this shape best."""
    out = []
    for print_ in prints:
        _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(print_, on, cv2.TM_CCOEFF_NORMED))
        out.append(print_[y:y + ROWS, x:x + COLUMNS])
    return np.stack(out)


def _median(prints: list[np.ndarray]) -> np.ndarray:
    """What most of the prints show, once they lie on each other."""
    first = np.median(prints, axis=0).astype(np.float32)[RISE:-RISE, ASIDE:-ASIDE]
    return np.median(_laid(prints, first), axis=0).astype(np.float32)


def _stroke(alone: list[np.ndarray], letter: np.ndarray) -> np.ndarray | None:
    """The ink that the prints standing alone have and the letter has not (0 to 1 by pixel); None when it is no stroke
    through the same letter."""
    apart = np.median(_laid(alone, letter), axis=0) - letter
    apart[:, np.flatnonzero(letter.max(axis=0) >= INKED)[-1] + 1:] = 0  # there stands the point
    more, less = (float(np.maximum(side - DARKER, 0).sum() / letter.sum()) for side in (apart, -apart))
    return np.maximum(apart, 0) if more >= MORE and less <= LESS * more else None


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
        faces = {style.id: min([style.id, *style.kin]) for style in book.styles}  # its sizes are one typeface
        usual = book.styles[0].id if book.styles else None
        lone, begins = defaultdict(list), defaultdict(list)  # by typeface and letter
        for g in self.glyphs():
            letter = ALSO.get(g.label, g.label)
            if g.index or letter not in SIGNS:
                continue
            word = g.line.words[g.word]
            style, rest = word.style_id or usual, word.text[len(g.label):]
            if rest and all(c in POINTS for c in rest):
                lone[faces.get(style, style), letter].append(g)
            elif g.label in SIGNS and len(rest) > 1 and rest[:2].isalpha() and rest[:2].islower():
                begins[faces.get(style, style), letter].append(g)
        xheights, changed = _line_xheights(book), 0
        rng = np.random.default_rng(0)

        def sample(glyphs: list, alone: bool) -> list[np.ndarray]:
            some = [glyphs[i] for i in rng.permutation(len(glyphs))[:SAMPLE]]
            return on_pages(book, workspace, some, self.workers,
                            lambda gray, mine: [print_ for _, print_ in _prints(gray, mine, xheights, alone)])

        for (face, letter), signs in lone.items():
            words = sample(begins[face, letter], False)
            some = sample([g for g in signs if g.label == letter], True)
            if min(len(words), len(some)) < FEWEST:
                continue
            capital = _median(words)
            stroke = _stroke(some, capital)
            if stroke is None:
                continue
            # a print has the stroke when it is at least half as dark there as most of them, beyond the letter's own ink
            usual_ink = float((stroke * stroke).sum())

            def has_stroke(gray: np.ndarray, mine: list) -> list:
                return [g for g, print_ in _prints(gray, mine, xheights, True)
                        if float(((_laid([print_], capital)[0] - capital) * stroke).sum()) >= usual_ink / 2]

            found = on_pages(book, workspace, signs, self.workers, has_stroke)
            done = [g for g in found if self.set_letter(book, g, SIGNS[letter])]
            for g in done:
                g.label = SIGNS[letter]
                g.line.words[g.word].first = None  # what the other reader made of it
            changed += len(done)
            log.info("versicles: %d of %d %s that stand alone are %s in typeface %s", len(done), len(signs), letter,
                     SIGNS[letter], face)
        log.info("versicles: %d signs told from letters (%.1f s)", changed, time.monotonic() - began)
        return changed
