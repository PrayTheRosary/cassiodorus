"""Stage 4 parts that work on glyph images: cutting, clustering by shape, and correcting misreads.

Findings behind the choices (docs/pipeline.md, "What the glyph experiments found"):
- Tesseract's glyph boxes drift at ligatures and some letter pairs, and worn print both touches and
  breaks, so glyphs are cut by columns: each boundary between neighbours goes to the column with the
  least ink, and later passes move boundaries next to poorly fitting glyphs to where both glyphs best
  fit their cluster's average shape. A glyph is framed by its cut, not trimmed to its ink.
- Average shapes blur the thin strokes that tell letters apart ("e" from "c"), so misreads are found
  by nearest neighbours: a glyph whose most similar glyphs nearly all carry another label.
- Shape evidence alone flags too many correct glyphs; a letter is changed only when the change also
  turns a non-word into a word of the book's word lists. Changes between two real words are left
  alone: on Fraktur, mis-cut letters ("m" cut to look like "n") turned real words into other words.
  Nor does a letter change accent or case on shape votes: plain letters outnumber accented ones and
  outvote them ("congrégations" in an English book became "congregations").

Fonts are not built yet: until they are, the book keeps one style, its fonts are placeholders, and a
line's match is how well its glyphs fit their clusters.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import functools
import logging
import time
import unicodedata

import cv2
import numpy as np

from cassiodorus.shared.core.worker_processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, Line, Page, TextStyle
from cassiodorus.shared.text.lexicon import known, lexicon, words
from .loop_control import ClusterChanges, LabelPolicy, Labels, LineMatch, FontLoopParts

log = logging.getLogger(__name__)

CUT_H, CUT_W = 32, 40  # cut-framed shape for clusters and re-cuts: line height -> 32 rows
SHARP = 48  # centred shape for neighbours: line height -> 48 rows, 48 columns
DIMS = 64  # sharp shapes are compared after projection onto this many principal components
PCA_SAMPLE = 20000  # glyphs used to fit the projection
SHAPE_BATCH = 4096  # sharp shapes cut and projected at once (memory: SHAPE_BATCH x 9 KB)
NEIGHBOURS = 9
PEERS_PER_LABEL = 5000  # neighbours are sought among at most this many glyphs of each label (all of a rare one)
SEARCH_BYTES = 256 * 2**20  # memory for one block of the neighbour search
SAY_EVERY = 30.0  # seconds between progress lines of a long search
CUT_LEVELS = 255  # cut-framed shapes are kept as bytes, 0..CUT_LEVELS for 0..1
MIN_INK = 4  # inked pixels a glyph's cut needs to have a shape
MIN_CLUSTER = 5  # glyphs a label needs before it has an average shape
POOR_FIT = 1.2  # a glyph fits poorly when its distance to its cluster exceeds this many times the median
MEASURE_BATCH = 256  # shapes compared at once
RECUT_STEP = 3  # pixels between candidate boundaries
RECUT_RANGE = 1  # a boundary moves at most this share of its two glyphs' width
FIRST_RECUTS = 8  # rounds of recutting in the first pass, against average shapes from the recognizer's cuts
FULL_RECUTS = 3  # ...of which the first revisit every boundary; later ones only those beside a moved glyph
POOL_GLYPHS = 100_000  # glyphs from which a book's pages are shared among processes
OWN_VOTES = 2  # a glyph is changed only when at most this many neighbours share its label
SHARE = 0.6  # share of neighbours that must agree on the other label
BOOK_WORD = 3  # a word printed this often in the book counts as a word, listed or not (names, inflections)
EDGE_PUNCTUATION = ".,;:!?'’\"«»„“”()[]"
HYPHENS = "-¬"


@dataclass(slots=True)
class _Glyph:
    page: int
    line: Line
    word: int
    index: int
    label: str
    x0: int
    x1: int
    fragment: bool  # its word is split by a line-end hyphen
    cut_span: tuple[int, int] | None = None  # the bounds its cut-framed shape was taken at


@dataclass
class _BookGlyphs:
    """A book's glyphs: a small record each, and their images and fits in arrays with a row per glyph. (An
    image of its own in every record took 5 GB on an 825-page book, and measured slower.)"""

    glyphs: list[_Glyph] = field(default_factory=list)
    words: dict[tuple[int, str, int], list[int]] = field(default_factory=dict)  # (page, line, word) -> glyphs
    cuts: np.ndarray = field(default_factory=lambda: np.zeros((0, CUT_H * CUT_W), np.uint8))  # cut-framed
    has_cut: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # False: no ink in its bounds
    fit: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # distance to its average shape

    def allocate(self) -> None:
        """The arrays, once every glyph is in."""
        n = len(self.glyphs)
        self.cuts = np.zeros((n, CUT_H * CUT_W), np.uint8)
        self.has_cut, self.fit = np.zeros(n, bool), np.zeros(n, np.float32)

    def with_cuts(self) -> dict[str, np.ndarray]:
        """Rows of the glyphs that have a cut, by label, in order of the labels' first glyph."""
        rows: dict[str, list[int]] = {}
        for i, (g, has) in enumerate(zip(self.glyphs, self.has_cut.tolist())):
            if has:
                rows.setdefault(g.label, []).append(i)
        return {label: np.array(r, np.int64) for label, r in rows.items()}


@dataclass
class _Ink:
    """A page's ink, bit-packed (a 300-page book unpacked would take gigabytes); unpacked a line at a time."""

    packed: np.ndarray
    width: int
    _cache: tuple[int, int, np.ndarray] | None = None

    def band(self, line: Line) -> np.ndarray:
        return self.rows(line.box.y, line.box.bottom)

    def rows(self, y0: int, y1: int) -> np.ndarray:
        if self._cache is None or self._cache[:2] != (y0, y1):
            rows = np.unpackbits(self.packed[y0:y1], axis=1, count=self.width)
            self._cache = (y0, y1, rows)
        return self._cache[2]


def _ink(page: Page, workspace: Workspace) -> _Ink | None:
    rel = page.images.bilevel or page.images.gray
    if not rel:
        return None
    img = cv2.imread(str(workspace.to_absolute(rel)), cv2.IMREAD_GRAYSCALE)
    return None if img is None else _Ink(np.packbits(img < 128, axis=1), img.shape[1])


def _word_edges(cols: np.ndarray, boxes: list[Box]) -> list[int]:
    """Cut columns for a word's glyphs: each inner boundary moved to the column with the least ink
    within a third of a glyph width of Tesseract's boundary."""
    edges = [boxes[0].x]
    for left, right in zip(boxes, boxes[1:]):
        x = (left.right + right.x) // 2
        r = max(2, min(left.w, right.w) // 3)
        lo, hi = max(x - r, edges[-1] + 1), min(x + r, len(cols) - 1)
        edges.append(lo + int(np.argmin(cols[lo:hi + 1])) if hi > lo else max(x, edges[-1] + 1))
    edges.append(max(boxes[-1].right, edges[-1] + 1))
    return edges


def _framed(rows: np.ndarray, height: int, x0: int, x1: int) -> np.ndarray | None:
    """Columns x0..x1 of a line's ink (`rows`, of a line box `height` tall) as a cut-framed shape."""
    band = rows[:, x0:x1].astype(np.float32)
    if x1 <= x0 or band.sum() < MIN_INK:
        return None
    scale = CUT_H / max(height, 1)
    w = max(1, min(CUT_W, round(band.shape[1] * scale)))
    out = np.zeros((CUT_H, CUT_W), np.float32)
    off = (CUT_W - w) // 2
    out[:, off:off + w] = cv2.resize(band, (w, CUT_H), interpolation=cv2.INTER_AREA)
    return out.ravel()


def _cut_shape(ink: _Ink, line: Line, x0: int, x1: int) -> np.ndarray | None:
    return _framed(ink.band(line), line.box.h, x0, x1)


def _sharp_shape(ink: _Ink, top: int, bottom: int, x0: int, x1: int) -> np.ndarray | None:
    """The ink of columns x0..x1 of a line (its box's rows top..bottom), centred, blurred, of length 1."""
    band = ink.rows(top, bottom)[:, x0:x1].astype(np.float32)
    if x1 <= x0 or band.sum() < MIN_INK:
        return None
    w = max(1, round(band.shape[1] * SHARP / max(bottom - top, 1)))
    small = cv2.resize(band, (w, SHARP), interpolation=cv2.INTER_AREA)
    cx = (small.sum(0) * np.arange(w)).sum() / max(small.sum(), 1e-6)
    out = np.zeros((SHARP, SHARP), np.float32)
    off = int(round(SHARP / 2 - cx))
    a, b = max(0, off), max(0, -off)
    n = min(SHARP - a, w - b)
    if n > 0:
        out[:, a:a + n] = small[:, b:b + n]
    out = cv2.GaussianBlur(out, (5, 5), 1.0).ravel()
    return out / max(float(np.linalg.norm(out)), 1e-6)


def _shift_indices() -> np.ndarray:
    """For each small shift (rows -1..1, columns -2..2, wrapping round), where each pixel of the shifted
    shape comes from: shape.ravel()[SHIFTS] is every shifted copy at once, as np.roll would make them."""
    grid = np.arange(CUT_H * CUT_W).reshape(CUT_H, CUT_W)
    return np.stack([np.roll(np.roll(grid, dy, 0), dx, 1).ravel() for dy in (-1, 0, 1) for dx in (-2, -1, 0, 1, 2)])


COLUMN_EDGES = np.arange(CUT_W + 1)
SHIFTS = _shift_indices()
UNSHIFTS = np.argsort(SHIFTS, axis=1)  # each shift undone: <s[SHIFTS[k]], p> = <s, p[UNSHIFTS[k]]>


def _shift_distance(shape: np.ndarray, proto: np.ndarray) -> float:
    """Squared distance between two cut-framed shapes, the best over small shifts."""
    return float((np.square(shape[SHIFTS] - proto)).sum(1).min())


def _distances(shapes: np.ndarray, shifted: np.ndarray, square: float) -> np.ndarray:
    """_shift_distance for each row of shapes, given the prototype under every shift (a column each) and
    its squared norm. A wrapping shift keeps a shape's norm, so each distance is
    |s|^2 + |p|^2 - 2 <s, p shifted back>: one product with the shifted prototypes."""
    sq = np.einsum("ij,ij->i", shapes, shapes)[:, None] + square
    return np.maximum(sq - 2.0 * (shapes @ shifted), 0.0).min(1)


def _shift_distances(shapes: np.ndarray, proto: np.ndarray) -> np.ndarray:
    return _distances(shapes, proto[UNSHIFTS].T, float(proto @ proto))


def _collect(book: Book) -> _BookGlyphs:
    out = _BookGlyphs()
    for page in book.pages:
        prev_line, prev_hyphen = None, False
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                for wi, word in enumerate(line.words):
                    if not word.glyphs:
                        continue
                    first = line is not prev_line
                    end = word.glyphs[-1].text
                    fragment = end in HYPHENS or (first and prev_hyphen)
                    prev_line, prev_hyphen = line, end in HYPHENS
                    key = (page.index, line.id, wi)
                    out.words[key] = []
                    for gi, g in enumerate(word.glyphs):
                        out.words[key].append(len(out.glyphs))
                        out.glyphs.append(_Glyph(page.index, line, wi, gi, g.text, g.box.x, g.box.right, fragment))
    out.allocate()
    return out


def _initial_cuts(data: _BookGlyphs, inks: dict[int, _Ink]) -> None:
    for (page, _, _), members in data.words.items():
        ink = inks.get(page)
        if ink is None:
            continue
        line = data.glyphs[members[0]].line
        cols = ink.band(line).sum(0, dtype=np.int64)
        word = line.words[data.glyphs[members[0]].word]
        edges = _word_edges(cols, [g.box for g in word.glyphs])
        for k, i in enumerate(members):
            data.glyphs[i].x0, data.glyphs[i].x1 = edges[k], edges[k + 1]


def _prototypes(data: _BookGlyphs) -> dict[str, np.ndarray]:
    out = {}
    for label, rows in data.with_cuts().items():
        if len(rows) >= MIN_CLUSTER:
            total = np.zeros(CUT_H * CUT_W, np.float64)
            for k in range(0, len(rows), SHAPE_BATCH):
                total += data.cuts[rows[k:k + SHAPE_BATCH]].sum(0, dtype=np.float64)
            out[label] = (total / (len(rows) * CUT_LEVELS)).astype(np.float32)
    return out


def _measure(data: _BookGlyphs, inks: dict[int, _Ink], protos: dict[str, np.ndarray], workers: int = 1) -> None:
    """Each glyph's cut (taken again only where its bounds moved) and its distance to its cluster; the
    distances `workers` batches at a time (threads: NumPy works outside Python)."""
    for i, g in enumerate(data.glyphs):
        if g.cut_span != (g.x0, g.x1):
            ink = inks.get(g.page)
            cut = None if ink is None else _cut_shape(ink, g.line, g.x0, g.x1)
            data.has_cut[i] = cut is not None
            if cut is not None:
                data.cuts[i] = np.rint(cut * CUT_LEVELS)
            g.cut_span = (g.x0, g.x1)
    data.fit[:] = 0.0

    def fit(batch: tuple[str, np.ndarray]) -> None:
        label, rows = batch
        data.fit[rows] = _shift_distances(data.cuts[rows].astype(np.float32) / CUT_LEVELS, protos[label])

    batches = [(label, rows[k:k + MEASURE_BATCH]) for label, rows in data.with_cuts().items() if label in protos
               for k in range(0, len(rows), MEASURE_BATCH)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _ in pool.map(fit, batches):
            pass


class _WordInk:
    """A word's ink, ready to give the cut-framed shapes of many candidate cuts at once: shrinking by area
    is an average over columns, so with running sums along the line a shape is one difference per column.
    (A resize per candidate took most of the font loop.) The same shapes as _framed, to rounding."""

    def __init__(self, rows: np.ndarray, height: int, x0: int, x1: int):
        self.x0, self.rows, self.height = max(x0, 0), rows, max(height, 1)  # height: the line box's
        band = rows[:, self.x0:max(x1, self.x0 + 1)].astype(np.float32)
        self.ink = np.concatenate(([0.0], np.cumsum(band.sum(0))))
        self.sums: np.ndarray | None = None
        if len(rows) >= CUT_H and band.shape[1]:  # OpenCV interpolates where it enlarges: no running sums there
            small = cv2.resize(band, (band.shape[1], CUT_H), interpolation=cv2.INTER_AREA)
            self.sums = np.zeros((band.shape[1] + 1, CUT_H), np.float32)
            np.cumsum(small.T, 0, out=self.sums[1:])

    def inked(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Which of the cuts starts..ends hold enough ink to have a shape."""
        last = len(self.ink) - 1
        return self.ink[np.clip(ends - self.x0, 0, last)] - self.ink[np.clip(starts - self.x0, 0, last)] >= MIN_INK

    def shapes(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """The inked cuts starts..ends as shapes, a row each, column by column (see _by_columns)."""
        if self.sums is None:
            return np.stack([_framed(self.rows, self.height, a, b).reshape(CUT_H, CUT_W).T.ravel()
                             for a, b in zip(starts.tolist(), ends.tolist())])
        last = len(self.sums) - 1
        starts, ends = np.clip(starts - self.x0, 0, last), np.clip(ends - self.x0, 0, last)
        width = ends - starts
        w = np.clip(np.rint(width * (CUT_H / self.height)), 1, CUT_W)
        step = width / w  # line columns to a column of the shape
        at = starts[:, None] + np.clip(COLUMN_EDGES - ((CUT_W - w) // 2)[:, None], 0, w[:, None]) * step[:, None]
        whole = at.astype(np.int64)
        below = self.sums[whole]
        edge = below + (self.sums[np.minimum(whole + 1, last)] - below) * (at - whole).astype(np.float32)[..., None]
        out = edge[:, 1:] - edge[:, :-1]
        out /= step.astype(np.float32)[:, None, None]
        return out.reshape(len(starts), -1)


@dataclass
class _RecutWord:
    """What recutting needs of a word, small enough to send to another process."""

    top: int  # the rows of its line's box
    bottom: int
    rows: list[int]  # its glyphs' rows in the book
    labels: list[str]
    fits: list[float]
    x0: list[int]
    x1: list[int]


@dataclass
class _Averages:
    """The clusters as recutting uses them."""

    shifted: dict[str, np.ndarray]  # each average shape under every small shift, column by column
    square: dict[str, float]
    median: dict[str, float]  # median distance of a cluster's glyphs


def _by_columns(proto: np.ndarray) -> np.ndarray:
    """A prototype under every shift (one to a column of the result), its pixels in _WordInk's order."""
    shifted = proto[UNSHIFTS].reshape(-1, CUT_H, CUT_W)
    return np.ascontiguousarray(shifted.transpose(0, 2, 1).reshape(len(shifted), -1).T)


def _averages(data: _BookGlyphs, protos: dict[str, np.ndarray]) -> _Averages:
    median = {label: float(np.median(data.fit[rows].astype(np.float64)))
              for label, rows in data.with_cuts().items() if label in protos}
    return _Averages({label: _by_columns(p) for label, p in protos.items()},
                     {label: float(p @ p) for label, p in protos.items()}, median)


def _recut_word(word: _RecutWord, ink: _Ink, averages: _Averages, only: set[int] | None) -> list[tuple[int, int]]:
    """The word's moved boundaries: (position of the glyph on the left, new column)."""
    n, moved = len(word.rows), []
    x0, x1, seen = list(word.x0), list(word.x1), None
    for k in range(n - 1):
        if only is not None and word.rows[k] not in only and word.rows[k + 1] not in only:
            continue
        left, right = word.labels[k], word.labels[k + 1]
        if left not in averages.shifted or right not in averages.shifted:
            continue
        # a cluster whose glyphs all lack cuts has no median, and no poor fits either
        if (word.fits[k] <= POOR_FIT * averages.median.get(left, 0.0)
                and word.fits[k + 1] <= POOR_FIT * averages.median.get(right, 0.0)):
            continue
        x, r = x1[k], max(RECUT_STEP, int((x1[k + 1] - x0[k]) * RECUT_RANGE))
        cands = np.arange(x - r // RECUT_STEP * RECUT_STEP, x + r + 1, RECUT_STEP)
        cands = cands[(cands != x) & (cands >= x0[k] + 2) & (cands <= x1[k + 1] - 2)]
        if not len(cands):
            continue
        if seen is None:
            seen = _WordInk(ink.rows(word.top, word.bottom), word.bottom - word.top, min(x0), max(x1))
        start, end = np.full(len(cands), x0[k]), np.full(len(cands), x1[k + 1])
        ok = seen.inked(start, cands) & seen.inked(cands, end)
        cands, start, end = cands[ok], start[ok], end[ok]
        if not len(cands):
            continue
        shapes = seen.shapes(np.concatenate((start, cands)), np.concatenate((cands, end)))
        costs = (_distances(shapes[:len(cands)], averages.shifted[left], averages.square[left])
                 + _distances(shapes[len(cands):], averages.shifted[right], averages.square[right]))
        best = int(np.argmin(costs))
        if costs[best] < word.fits[k] + word.fits[k + 1] - 1e-6:
            x1[k] = x0[k + 1] = int(cands[best])
            moved.append((k, x1[k]))
    return moved


_shared: tuple[_Averages, set[int] | None] | None = None  # what a recutting process was started with


def _share(averages: _Averages, only: set[int] | None) -> None:
    global _shared
    _shared = averages, only


def _recut_page(job: tuple[_Ink, list[_RecutWord]]) -> list[list[tuple[int, int]]]:
    ink, page_words = job
    return [_recut_word(word, ink, *_shared) for word in page_words]


def _recut(data: _BookGlyphs, inks: dict[int, _Ink], protos: dict[str, np.ndarray],
           only: set[int] | None = None, workers: int = 1) -> set[int]:
    """Move boundaries next to poorly fitting glyphs to where both neighbours best fit their clusters.
    Only boundaries beside a glyph in `only`, when given. Returns the glyphs whose bounds moved. A word is
    recut on its own, so a large book's pages are shared among `workers` processes (the many small steps
    hold Python's lock: threads gain nothing), with the same result."""
    fit = data.fit
    pages: dict[int, list[list[int]]] = {}  # the glyphs of each word to look at
    for (page, _, _), members in data.words.items():
        if page in inks and len(members) > 1 and (only is None or not only.isdisjoint(members)):
            pages.setdefault(page, []).append(members)
    shared = _averages(data, protos), only

    def job(page: int) -> tuple[_Ink, list[_RecutWord]]:
        page_words = []
        for members in pages[page]:
            glyphs = [data.glyphs[i] for i in members]
            box = glyphs[0].line.box
            page_words.append(_RecutWord(box.y, box.bottom, members, [g.label for g in glyphs],
                                         fit[members].tolist(), [g.x0 for g in glyphs], [g.x1 for g in glyphs]))
        return inks[page], page_words

    jobs = map(job, pages)
    moved: set[int] = set()

    def apply(results: Iterable[list[list[tuple[int, int]]]]) -> None:
        for page_words, found in zip(pages.values(), results):
            for members, cuts in zip(page_words, found):
                for k, x in cuts:
                    left, right = members[k], members[k + 1]
                    data.glyphs[left].x1 = data.glyphs[right].x0 = x
                    moved.update((left, right))

    if workers > 1 and sum(len(members) for page_words in pages.values() for members in page_words) >= POOL_GLYPHS:
        with process_pool(workers, _share, *shared) as pool:
            apply(in_order(pool, _recut_page, jobs, 2 * workers))
    else:
        apply([_recut_word(word, ink, *shared) for word in page_words] for ink, page_words in jobs)
    return moved


def _ink_rows(inked: np.ndarray, top: int, bottom: int) -> tuple[int, int] | None:
    """First and last inked row (indices into `inked`, a row mask) of the runs of inked rows that overlap
    rows top..bottom: ink in a run of its own, apart by blank rows, belongs to a neighbouring line."""
    rows = np.flatnonzero(inked)
    if rows.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(rows) > 1)
    starts = np.concatenate(([rows[0]], rows[breaks + 1]))
    ends = np.concatenate((rows[breaks], [rows[-1]]))
    keep = (ends >= top) & (starts <= bottom)
    if not keep.any():
        return None
    return int(starts[keep].min()), int(ends[keep].max())


def _write_boxes(data: _BookGlyphs, inks: dict[int, _Ink]) -> None:
    """Glyph boxes from the cuts: the cut's columns, and the rows of the ink in them that reaches into
    the recognizer's box (the line's band can hold a neighbouring line's descenders and accents)."""
    for g in data.glyphs:
        ink = inks.get(g.page)
        glyph = g.line.words[g.word].glyphs[g.index]
        if ink is None or g.x1 <= g.x0:
            continue
        y0 = g.line.box.y
        found = _ink_rows(ink.band(g.line)[:, g.x0:g.x1].any(1), glyph.box.y - y0, glyph.box.bottom - 1 - y0)
        if found:
            glyph.box = Box(g.x0, y0 + found[0], g.x1 - g.x0, found[1] - found[0] + 1)


def _principal_axes(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and leading principal axes of a sample of sharp shapes. Works on SHAPE_BATCH shapes at a time: a
    centred float64 copy of the whole sample is twice its size."""
    mean = sample.mean(0)
    # the leading eigenvectors of the sample's scatter matrix: the SVD's leading right singular
    # vectors, 9 times faster to find (the SVD of the 20000 x 2304 sample took most of the font loop)
    scatter = np.zeros((sample.shape[1], sample.shape[1]))
    for a in range(0, len(sample), SHAPE_BATCH):
        centred = (sample[a:a + SHAPE_BATCH] - mean).astype(np.float64)
        scatter += centred.T @ centred
    _, vectors = np.linalg.eigh(scatter)
    return mean, vectors[:, ::-1][:, :DIMS].astype(np.float32)


def _project(shapes: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Shapes projected onto the axes, scaled to unit length."""
    z = (shapes - mean) @ axes
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)


def _peers(labels: np.ndarray) -> np.ndarray:
    """Rows the neighbour search looks among: every glyph of a label with at most PEERS_PER_LABEL, an
    even sample of a commoner one. A book-sized search otherwise grows with the square of its glyphs."""
    rng = np.random.default_rng(0)
    keep = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        keep.append(rows if len(rows) <= PEERS_PER_LABEL else rng.choice(rows, PEERS_PER_LABEL, replace=False))
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, np.int64)


def _neighbours(z: np.ndarray, peers: np.ndarray | None = None, k: int = NEIGHBOURS,
                asked: np.ndarray | None = None, workers: int = 1) -> np.ndarray:
    """For each row of z in `asked` (default all), the rows (among `peers`, default all) nearest to it,
    itself left out. Searched `workers` blocks at a time (threads: NumPy works outside Python), which
    share SEARCH_BYTES."""
    peers = np.arange(len(z)) if peers is None else peers
    asked = np.arange(len(z)) if asked is None else asked
    where = np.full(len(z), -1, np.int64)
    where[peers] = np.arange(len(peers))
    ref = np.ascontiguousarray(z[peers].T)
    # a block holds float32 similarities + int64 partition indices
    chunk = max(1, SEARCH_BYTES // (max(1, workers) * max(1, len(peers)) * 12))
    out = np.zeros((len(asked), k), np.int64)

    def search(a: int) -> int:
        block = asked[a:a + chunk]
        sim = z[block] @ ref
        rows = np.arange(len(block))
        own = where[block]
        sim[rows[own >= 0], own[own >= 0]] = -2.0  # not itself
        out[a:a + chunk] = peers[np.argpartition(sim, -k, axis=1)[:, -k:]]
        return a + len(block)

    began = said = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done in pool.map(search, range(0, len(asked), chunk)):
            now = time.monotonic()
            if now - said >= SAY_EVERY:
                said = now
                log.info("glyphs: neighbour search: %d of %d, about %.0f min left", done, len(asked),
                         (now - began) / done * (len(asked) - done) / 60)
    return out


def _lexicons(book: Book) -> list[frozenset[str]]:
    return [lex for lex in (lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS)
            if lex]


def _core(text: str) -> str:
    return text.strip(EDGE_PUNCTUATION)


def _is_word(text: str, lexicons: list[frozenset[str]]) -> bool:
    hits, total = known(text, lexicons)
    return total == 1 and hits == 1


def _base(letter: str) -> str:
    return unicodedata.normalize("NFD", letter)[0].lower()


def _book_words(book: Book) -> Counter:
    return Counter(w for page in book.pages for region in page.regions for line in region.lines
                   for word in line.words for w in words(word.text))


def _changeable(text: str, lexicons: list[frozenset[str]], book_words: Counter) -> bool:
    """Whether the corrector may change a letter of this word: only a non-word made wholly of letters. A
    word the book prints BOOK_WORD times or more is a real word even when the lists lack it."""
    found = words(text)
    return (_core(text).isalpha() and len(found) == 1 and book_words[found[0]] < BOOK_WORD
            and not _is_word(text, lexicons))


def _worth_changing(before: str, after: str, lexicons: list[frozenset[str]], book_words: Counter) -> bool:
    """Only a changeable word becomes a word of the lists; changes the word lists cannot see (long s for
    s) and changes between two real words are left alone: shape alone is too weak for those."""
    return (words(before) != words(after) and _changeable(before, lexicons, book_words)
            and _is_word(after, lexicons))


def _asked(data: _BookGlyphs, rows: list[int], lexicons: list[frozenset[str]], book_words: Counter) -> np.ndarray:
    """Positions in `rows` of the glyphs the corrector may change: letters of changeable words. Neighbours
    are searched for these alone (8% of the glyphs of an 825-page missal, 17% on the dev books)."""
    verdicts: dict[str, bool] = {}
    out = []
    for r, i in enumerate(rows):
        g = data.glyphs[i]
        if g.fragment or not g.label.isalpha():
            continue
        text = "".join(x.text for x in g.line.words[g.word].glyphs)
        if text not in verdicts:
            verdicts[text] = _changeable(text, lexicons, book_words)
        if verdicts[text]:
            out.append(r)
    return np.array(out, np.int64)


def _set_letter(book: Book, g: _Glyph, letter: str) -> bool:
    word = g.line.words[g.word]
    if "".join(x.text for x in word.glyphs) != word.text:
        return False  # the word's text is not the run of its glyphs: leave it
    word.glyphs[g.index].text = letter
    word.text = "".join(x.text for x in word.glyphs)
    return True


class ShapeClusterer:
    """Glyph clusters by label, refined each pass: cuts move where both neighbours fit better.

    Keeps the book's cuts and average shapes between passes (one instance per book run)."""

    def __init__(self, workers: int = 1) -> None:
        self.workers = workers
        self._data: _BookGlyphs | None = None
        self._inks: dict[int, _Ink] = {}
        self._protos: dict[str, np.ndarray] = {}
        self._line_fit: dict[int, float] = {}

    def refine(self, book: Book, fonts: list[Font], matches: list[LineMatch], iteration: int,
               workspace: Workspace) -> ClusterChanges:
        moved = 0
        if self._data is None or iteration == 1:
            began = time.monotonic()
            self._inks = {p.index: ink for p in book.pages if (ink := _ink(p, workspace)) is not None}
            self._data = _collect(book)
            log.info("glyphs: %d glyphs on %d pages loaded (%.1f s)", len(self._data.glyphs), len(self._inks),
                     time.monotonic() - began)
            began = time.monotonic()
            _initial_cuts(self._data, self._inks)
            _measure(self._data, self._inks, {}, self.workers)
            log.info("glyphs: first cuts measured (%.1f s)", time.monotonic() - began)
            changed = None
            for round_ in range(FIRST_RECUTS):  # the recognizer's cuts against first average shapes
                began = time.monotonic()
                protos = _prototypes(self._data)
                _measure(self._data, self._inks, protos, self.workers)
                changed = _recut(self._data, self._inks, protos, changed if round_ >= FULL_RECUTS else None,
                                 self.workers)
                log.info("glyphs: recut round %d of at most %d: %d boundaries moved, %d letter shapes (%.1f s)",
                         round_ + 1, FIRST_RECUTS, len(changed), len(protos), time.monotonic() - began)
                if not changed:
                    break
        else:
            for g in self._data.glyphs:  # labels may have been corrected since the last pass
                g.label = g.line.words[g.word].glyphs[g.index].text
            moved = len(_recut(self._data, self._inks, self._protos, workers=self.workers))
        self._protos = _prototypes(self._data)
        _measure(self._data, self._inks, self._protos, self.workers)
        _write_boxes(self._data, self._inks)
        fits: dict[int, list[float]] = {}
        for g, has, fit in zip(self._data.glyphs, self._data.has_cut.tolist(), self._data.fit.tolist()):
            g.line.words[g.word].glyphs[g.index].cluster_id = g.label if g.label in self._protos else None
            if has and g.label in self._protos:
                fits.setdefault(id(g.line), []).append(1.0 / (1.0 + fit / (CUT_H * CUT_W) * 50))
        self._line_fit = {k: float(np.mean(v)) for k, v in fits.items()}
        return ClusterChanges(len(self._protos), moved=moved)

    def mean_fit(self, line: Line) -> float:
        """0..1: how well the line's glyphs fit their clusters (1 = every glyph is its cluster's average)."""
        return self._line_fit.get(id(line), 0.0)

    def glyphs(self) -> _BookGlyphs | None:
        return self._data

    def letters(self) -> list[_Glyph]:
        """The book's letters as they are cut and read now."""
        return self._data.glyphs if self._data is not None else []

    def inks(self) -> dict[int, _Ink]:
        return self._inks


_axes: tuple[np.ndarray, np.ndarray] | None = None  # mean and axes a projecting process was started with


def _share_axes(mean: np.ndarray, axes: np.ndarray) -> None:
    global _axes
    _axes = mean, axes


def _project_page(ink: _Ink, cuts: list[tuple[int, int, int, int]], mean: np.ndarray,
                  axes: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Which of a page's cuts have a sharp shape, and those shapes' projections. SHAPE_BATCH at a time."""
    rows, parts = [], [np.zeros((0, DIMS), np.float32)]
    for a in range(0, len(cuts), SHAPE_BATCH):
        got = [(k, s) for k, cut in enumerate(cuts[a:a + SHAPE_BATCH], a) if (s := _sharp_shape(ink, *cut)) is not None]
        if got:
            rows.extend(k for k, _ in got)
            parts.append(_project(np.array([s for _, s in got], np.float32), mean, axes))
    return rows, np.concatenate(parts)


def _project_job(job: tuple[_Ink, list[tuple[int, int, int, int]]]) -> tuple[list[int], np.ndarray]:
    return _project_page(*job, *_axes)


def _sharp_projections(data: _BookGlyphs, inks: dict[int, _Ink], workers: int = 1) -> tuple[list[int], np.ndarray]:
    """The glyphs that have a sharp shape, and each one's projection onto the principal axes of a sample
    of them. Shapes are cut a page at a time (a large book's pages in `workers` processes), so only the
    projections (DIMS numbers a glyph) are kept: a whole book's sharp shapes (9 KB each) would not fit in
    memory."""

    def cut(g: _Glyph) -> tuple[int, int, int, int]:
        return g.line.box.y, g.line.box.bottom, g.x0, g.x1

    rng = np.random.default_rng(0)
    order = rng.permutation(len(data.glyphs))[:PCA_SAMPLE]
    sample, taken = np.zeros((len(order), SHARP * SHARP), np.float32), 0
    for g in (data.glyphs[i] for i in order):
        if g.page in inks and (shape := _sharp_shape(inks[g.page], *cut(g))) is not None:
            sample[taken], taken = shape, taken + 1
    if not taken:
        return [], np.zeros((0, DIMS), np.float32)
    mean, axes = _principal_axes(sample[:taken])
    del sample  # 180 MB
    pages: dict[int, list[int]] = {}
    for i, g in enumerate(data.glyphs):
        if g.page in inks:
            pages.setdefault(g.page, []).append(i)
    jobs = ((inks[page], [cut(data.glyphs[i]) for i in members]) for page, members in pages.items())
    rows, parts = [], []

    def gather(results: Iterable[tuple[list[int], np.ndarray]]) -> None:
        for members, (found, z) in zip(pages.values(), results):
            rows.extend(members[k] for k in found)
            parts.append(z)

    if workers > 1 and len(data.glyphs) >= POOL_GLYPHS:
        with process_pool(workers, _share_axes, mean, axes) as pool:
            gather(in_order(pool, _project_job, jobs, 2 * workers))
    else:
        gather(_project_page(ink, cuts, mean, axes) for ink, cuts in jobs)
    return rows, np.concatenate(parts)


class NeighbourCorrector:
    """Changes a letter its nearest neighbours by shape agree is another letter, when the change makes
    a word of the book's word lists. Letters only: punctuation is left alone."""

    def __init__(self, clusterer: ShapeClusterer):
        self.clusterer = clusterer
        self.changes: list[tuple[int, str, str, str]] = []  # page, word before, word after, letter

    def correct(self, book: Book, matches: list[LineMatch], workspace: Workspace) -> int:
        data, inks = self.clusterer.glyphs(), self.clusterer.inks()
        lexicons = _lexicons(book)
        if data is None or not lexicons:
            return 0
        began = time.monotonic()
        rows, z = _sharp_projections(data, inks, self.clusterer.workers)
        if len(rows) <= NEIGHBOURS * 10:
            return 0
        log.info("glyphs: corrector: %d shapes cut and projected (%.1f s)", len(rows), time.monotonic() - began)
        began = time.monotonic()
        labels = np.array([data.glyphs[i].label for i in rows])
        book_words = _book_words(book)
        asked = _asked(data, rows, lexicons, book_words)
        near = _neighbours(z, _peers(labels), asked=asked, workers=self.clusterer.workers)
        log.info("glyphs: corrector: nearest neighbours of %d glyphs found (%.1f s)", len(asked),
                 time.monotonic() - began)
        changed = 0
        for r, nearest in zip(asked, near):
            g = data.glyphs[rows[r]]
            votes = Counter(labels[nearest])
            top, count = votes.most_common(1)[0]
            if top == g.label or votes[g.label] > OWN_VOTES:
                continue
            if not top.isalpha() or _base(g.label) == _base(top):
                continue  # accents and case are fine detail that common plain letters outvote
            word = g.line.words[g.word]
            letters = [x.text for x in word.glyphs]
            before = "".join(letters)
            after = "".join(letters[:g.index] + [top] + letters[g.index + 1:])
            if count / NEIGHBOURS < SHARE or not _worth_changing(before, after, lexicons, book_words):
                continue
            if _set_letter(book, g, top):
                g.label = top
                labels[r] = top
                self.changes.append((g.page, before, word.text, top))
                log.debug("glyphs: p%d %r -> %r", g.page, before, word.text)
                changed += 1
        log.info("glyphs: %d letters corrected among %d glyphs", changed, len(rows))
        return changed


class NoCorrections:
    """Corrector that changes nothing: fonts are built, letters are left as read."""

    changes: list = []

    def correct(self, book: Book, matches: list[LineMatch], workspace: Workspace) -> int:
        return 0


class OneStyle:
    """Until fonts are built: the book keeps one text style; no word changes style or script."""

    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> Labels:
        styles = book.styles or [TextStyle("s0")]
        return Labels(styles, 0, [])


class PlaceholderFonts:
    """Until fonts are built: each style points at a placeholder font record with no file."""

    def build(self, book: Book, style: TextStyle, iteration: int, workspace: Workspace) -> Font:
        return Font(f"placeholder-{style.id}", "placeholder", iteration=iteration)


class ClusterFit:
    """Until lines can be re-set in rebuilt fonts: a line's match is how well its glyphs fit their clusters."""

    def __init__(self, clusterer: ShapeClusterer):
        self.clusterer = clusterer

    def compare(self, page: Page, line: Line, fonts: list[Font], workspace: Workspace) -> LineMatch:
        return LineMatch(line.id, self.clusterer.mean_fit(line))


def glyph_parts(correct: bool = True, fonts: bool = False, workers: int = 1, check: bool = True,
                initials: bool = False) -> FontLoopParts:
    """Stage 4 parts for one book run: shape clusters; the neighbour corrector when `correct`; when
    `fonts`, roman, italic and bold styles told from the words' pixels (font_loop/text_styles.py) and fonts
    traced from the clusters (font_loop/font_builder.py), and, when `check`, doubtful words held against the scan
    in them (font_loop/word_check.py) and the letters moved to their ink (font_loop/line_placing.py); else one style
    and placeholder fonts. When `initials`, the drop caps get fonts of their own (font_loop/initial_fonts.py). `workers`
    pages or batches of glyphs are worked on at once."""
    from .font_builder import TracedFonts
    from .initial_fonts import build_initials
    from .accent_marks import MarkReader
    from .line_placing import place_letters
    from .text_styles import SlantStyles
    from .versicles import VersicleReader
    from .word_check import FontWordCheck

    clusterer = ShapeClusterer(workers)
    return FontLoopParts(SlantStyles(workers) if fonts else OneStyle(), clusterer,
                           TracedFonts(clusterer, workers) if fonts else PlaceholderFonts(),
                           ClusterFit(clusterer), NeighbourCorrector(clusterer) if correct else NoCorrections(),
                           fonts_each_pass=False,  # all of them go by the clusters
                           unknown=(MarkReader(clusterer.letters, _set_letter, workers),
                                    VersicleReader(clusterer.letters, _set_letter, workers)) if correct else (),
                           words=FontWordCheck(workers) if fonts and check else None,
                           places=functools.partial(place_letters, workers=workers) if fonts else None,
                           initials=functools.partial(build_initials, workers=workers) if initials else None,
                           programs=("potrace",) if fonts or initials else ())
