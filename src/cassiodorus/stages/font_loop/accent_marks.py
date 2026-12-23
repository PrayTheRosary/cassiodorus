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
from cassiodorus.shared.model import Baseline, Book, Page, ink_baseline
from .average_shapes import _line_xheights

log = logging.getLogger(__name__)
XH = 14  # pixels per x-height at which strips are compared
FROM, TO = 0.95, 1.95  # x-heights above the baseline between which a letter's strip lies
HALF = 0.75  # x-heights to either side of the letter's middle that it reaches
ROWS, COLUMNS = round((TO - FROM) * XH), round(2 * HALF * XH)
SAMPLE = 1000  # prints of a letter, plain and with a mark, from which the means are taken
ABOVE = 230  # Unicode's combining class of marks above the letter
FEWEST = 20  # prints with a mark for it to be known
APART = 6.0  # times their prints' spread that the two means stand apart at least
PLAINLY = 0.5, 0.7  # how far from the middle (0) to the marked mean (1) a strip lies that plainly bears the mark, and
# its correlation with that mean
LIKELY = 0.25, 0.3  # ...and one that does where the readers do not know the letter: the line above may reach in
UNKNOWN = 0.1, 0.02  # plain prints that bear the mark for each read with it, and among the plain ones, at least
FOOT, OWN_TOP = 2, 0.25  # rows at a strip's foot, and how much darker than most a letter's are that reaches into them
MIN_XH = 8  # pixels: smaller print shows too little
MIN_CONTRAST = 40  # gray levels between a line's paper and its ink


@dataclass
class _Mark:
    """How a typeface's prints of one letter with a mark differ from those without."""

    plain: np.ndarray  # the mean strips
    marked: np.ndarray
    weight: np.ndarray  # by pixel: how much it tells

    def place(self, strips: np.ndarray) -> np.ndarray:
        """Where strips lie between the two means: -1 at the plain one's, 1 at the marked one's."""
        half = (self.marked - self.plain) @ self.weight / 2
        return (strips - (self.plain + self.marked) / 2) @ self.weight / half

    def is_on(self, strips: np.ndarray, least: tuple[float, float]) -> np.ndarray:
        """Which strips bear the mark: they lie near its mean, and look like it (a rule or a neighbour does not)."""
        own, mean = strips - strips.mean(axis=1, keepdims=True), self.marked - self.marked.mean()
        alike = own @ mean / np.maximum(np.linalg.norm(own, axis=1) * np.linalg.norm(mean), 1e-6)
        return (self.place(strips) >= least[0]) & (alike >= least[1])


def _plain(letter: str) -> str | None:
    """The letter without the mark above it; None for one that has none, several, or one below (ç)."""
    parts = unicodedata.normalize("NFD", letter)
    return parts[0] if len(parts) == 2 and len(letter) == 1 and unicodedata.combining(parts[1]) == ABOVE else None


def _strips(gray: np.ndarray, glyphs: list, xheights: dict[int, float],
            baselines: dict[int, Baseline | None]) -> dict[int, np.ndarray]:
    """What stands above these letters of a page, from paper (0) to ink (1), by their place in the list."""
    found, levels = {}, {}
    for i, g in enumerate(glyphs):
        line, xh, base = g.line, xheights.get(id(g.line), 0.0), baselines[id(g.line)]
        if xh < MIN_XH or base is None:
            continue
        if id(line) not in levels:
            box = line.box
            own = gray[max(box.y, 0):box.bottom, max(box.x, 0):box.right]
            levels[id(line)] = np.percentile(own, (2, 90)).tolist() if own.size else (0.0, 0.0)
        ink, paper = levels[id(line)]
        if paper - ink < MIN_CONTRAST:
            continue
        middle, step = (g.x0 + g.x1) / 2, xh / XH
        m = np.float32([[step, 0, middle - COLUMNS * step / 2], [0, step, base.y_at(round(middle)) - TO * xh]])
        strip = cv2.warpAffine(gray, m, (COLUMNS, ROWS), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        found[i] = np.clip((paper - strip.astype(np.float32).ravel()) / (paper - ink), 0, 1)
    return found


def _foot(strips: np.ndarray) -> np.ndarray:
    """How dark strips are right above their letters' x-height."""
    middle = slice(COLUMNS // 2 - XH // 4 - 1, COLUMNS // 2 + XH // 4 + 1)
    return strips.reshape(-1, ROWS, COLUMNS)[:, -FOOT:, middle].mean(axis=(1, 2))


def _spread(values: np.ndarray) -> tuple[float, float]:
    middle = float(np.median(values))
    return middle, max(1.48 * float(np.median(np.abs(values - middle))), 1e-3)


def _tell_apart(plain: np.ndarray, marked: np.ndarray) -> _Mark | None:
    """What tells the marked strips from the plain ones; None when they do not part. Some of either may be read
    wrongly: they are changed over, and the means taken again."""
    strips = np.concatenate([plain, marked])
    bears = np.arange(len(strips)) >= len(plain)
    for _ in range(3):
        a, b = strips[~bears], strips[bears]
        if min(len(a), len(b)) < FEWEST:
            return None
        varies = (a.var(axis=0) * len(a) + b.var(axis=0) * len(b)) / len(strips) + 0.01
        mark = _Mark(a.mean(axis=0), b.mean(axis=0), (b.mean(axis=0) - a.mean(axis=0)) / varies)
        places = mark.place(strips)
        (low, below), (high, above) = _spread(places[~bears]), _spread(places[bears])
        bears = places > 0
    return mark if (high - low) / np.hypot(below, above) >= APART else None


def on_pages(book: Book, workspace: Workspace, wanted: list, workers: int,
             see: Callable[[np.ndarray, list], list]) -> list:
    """What `see` finds, page by page, for these letters, given the page's gray image and those of them on it."""
    by_page: dict[int, list] = defaultdict(list)
    for g in wanted:
        by_page[g.page].append(g)

    def look(page: Page) -> list:
        gray = cv2.imread(str(workspace.to_absolute(page.images.gray or page.images.master)), cv2.IMREAD_GRAYSCALE)
        return [] if gray is None else see(gray, by_page[page.index])

    with ThreadPoolExecutor(max(workers, 1)) as pool:
        return [found for part in pool.map(look, [p for p in book.pages if p.index in by_page]) for found in part]


class MarkReader:
    """Gives letters the accents that the readers do not know. `glyphs`: the book's cut glyphs, each with its page,
    line, bounds and label; `set_letter`: gives one another letter, and says whether it could."""

    def __init__(self, glyphs: Callable[[], list], set_letter: Callable[[Book, object, str], bool], workers: int = 1):
        self.glyphs = glyphs
        self.set_letter = set_letter
        self.workers = workers

    def _look(self, book: Book, workspace: Workspace, wanted: list, xheights: dict[int, float],
              judge: Callable[[list, np.ndarray], list]) -> list:
        """What `judge` finds, page by page, for these letters and their strips."""
        def see(gray: np.ndarray, mine: list) -> list:
            lines = {id(g.line): g.line for g in mine}
            strips = _strips(gray, mine, xheights, {i: ink_baseline(line) for i, line in lines.items()})
            return judge([mine[i] for i in strips], np.array(list(strips.values()))) if strips else []

        return on_pages(book, workspace, wanted, self.workers, see)

    def read(self, book: Book, workspace: Workspace) -> int:
        """Changes the letters; returns how many."""
        began, glyphs = time.monotonic(), self.glyphs()
        faces = {style.id: min([style.id, *style.kin]) for style in book.styles}  # its sizes are one typeface
        usual = book.styles[0].id if book.styles else None
        prints: dict[tuple[str | None, str], list] = defaultdict(list)  # by typeface and letter
        for g in glyphs:
            if len(g.label) == 1 and g.label.isalpha() and g.label.islower():
                style = g.line.words[g.word].style_id or usual
                prints[faces.get(style, style), g.label].append(g)
        pairs = [(face, plain, letter) for face, letter in prints if (plain := _plain(letter)) is not None
                 and len(prints[face, letter]) >= FEWEST and len(prints.get((face, plain), ())) >= FEWEST]
        if not pairs:
            return 0
        xheights, changed = _line_xheights(book), 0
        rng = np.random.default_rng(0)

        def sample(key: tuple[str | None, str]) -> np.ndarray:
            own = prints[key]
            own = [own[i] for i in rng.permutation(len(own))[:SAMPLE]]
            strips = self._look(book, workspace, own, xheights, lambda _, strips: list(strips))
            return np.array(strips, np.float32).reshape(-1, ROWS * COLUMNS)

        for face, plain, letter in pairs:
            unmarked, marked = sample((face, plain)), sample((face, letter))
            if not len(unmarked) or not len(marked):
                continue
            most = float(np.median(_foot(unmarked))) + OWN_TOP
            unmarked, marked = (strips[_foot(strips) <= most] for strips in (unmarked, marked))
            mark = _tell_apart(unmarked, marked)
            if mark is None:
                continue
            share, many = float(mark.is_on(unmarked, PLAINLY).mean()), len(prints[face, plain])
            if share < UNKNOWN[1] or share * many < UNKNOWN[0] * len(prints[face, letter]):
                continue

            def bearing(mine: list, strips: np.ndarray) -> list:
                return [g for g, on in zip(mine, mark.is_on(strips, LIKELY) & (_foot(strips) <= most)) if on]

            found = self._look(book, workspace, prints[face, plain], xheights, bearing)
            done = [g for g in found if self.set_letter(book, g, letter)]
            for g in done:
                g.label = letter
            changed += len(done)
            log.info("marks: %d of %d %s are %s in typeface %s, beside %d read as such", len(done), many, plain, letter,
                     face, len(prints[face, letter]))
        log.info("marks: %d letters got the mark they bear (%.1f s)", changed, time.monotonic() - began)
        return changed
