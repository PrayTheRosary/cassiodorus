"""Stage 4's font builder: one OpenType font per text style, rebuilt from the book's own glyphs.

For each glyph cluster (for now: one per letter label):
1. Instances are resampled from the gray page image onto a common canvas, at CANVAS_XH pixels per
   x-height, with the line's baseline on a fixed row. Up to MAX_INSTANCES are used.
2. Each instance is aligned to the cluster's mean by phase correlation (sub-pixel), the worst fits are
   dropped, and the rest averaged again. Averaging dozens of aligned prints cancels wear, ink spread and
   paper noise, and the sub-pixel offsets between them recover detail finer than one scan pixel.
3. The mean is cut at half darkness, ink outside the glyph's own cut is removed (neighbours that often
   stand beside it, "u" after "q"), and potrace traces the outline.
4. Outlines are scaled so that x-height letters measure XHEIGHT_EM of the em, the ratio stage 7 assumes
   when it sizes text from the scan's x-height, so a rebuilt font and the placeholder are sized alike.
5. Side bearings come from the scan: every gap between two neighbouring letters is the right bearing of
   the first plus the left bearing of the second, solved for all letters at once by least squares.
   The space is the median gap between words less the bearings either side; pairs whose gaps stay off
   the solution by more than KERN_MIN in KERN_PAIRS or more prints become kerning pairs.

Fonts are CFF-flavoured OpenType (potrace draws cubic curves), written with fontTools.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
import logging
import time
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.misc.bezierTools import calcCubicBounds
from fontTools.pens.t2CharStringPen import T2CharStringPen

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, Font, Line, Page, TextStyle, alternate, ink_baseline

log = logging.getLogger(__name__)

UPM = 1000
XHEIGHT_EM = 0.46  # x-height per em of every font built here; stage 7 sizes text by this same ratio
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
CANVAS_XH = 100  # canvas pixels per x-height
CANVAS_EM = CANVAS_XH / XHEIGHT_EM
CANVAS_ABOVE, CANVAS_BELOW = 1.05, 0.40  # canvas extent above and below the baseline, in em
CANVAS_WIDTH = 1.7  # canvas width, in em
MAX_INSTANCES = 400  # prints averaged per cluster, at most
SAMPLE_SEED = 0  # the sample of prints averaged per cluster is drawn the same way every run
MIN_XHEIGHT_SAMPLES = 3  # x-height letters a line needs for its own x-height
PHASE_SCALE = 3  # prints are aligned by phase correlation on the canvas reduced this many times
SHIFT_LIMIT = 0.15  # largest fine alignment shift, in x-heights
SEARCH = 0.5  # x-heights either way a print's glyph is looked for in its cluster's mean
TYPICAL_CUT = 0.3  # a cut this far from its label's usual width (as a share) is not used to seed the mean
KEEP_SHARE = 0.75  # share of a cluster's prints kept after alignment (the best-fitting ones)
CUT_MARGIN = 0.06
AREA_WINDOW = 0.0  # x-heights beside a print's cut counted in its ink area (neighbours crowd in)
LEVEL_RANGE = (0.4, 0.6)  # darkness a glyph's mean may be cut at, chosen by ink area (no bilevel page)
LEVELS = np.round(np.arange(0.2, 0.701, 0.02), 2)  # darkness a glyph's mean may be cut at, chosen by fit
LINE_MARGIN = 0.05  # x-heights beyond its line's box a print's ink is taken from
SUPPORT_LEVEL = 0.1  # a letter's prints are compared with it where its first mean is at least this dark...
SUPPORT_MARGIN = 0.05  # ...or this many x-heights from there
MAX_OVERHANG = 0.4  # x-heights a glyph may reach past its cut before it is taken to have caught a neighbour
THUMB = 4  # thumbnails for splitting clusters: canvas reduced this many times
SPLIT_MIN = 3  # prints each shape needs before a cluster is split...
SPLIT_SHARE = 0.1  # ...and this share of the cluster's prints...
SPLIT_DISTANCE = 1.0  # ...and the two shapes' distance, against their spread
KERN_MIN = 12  # font units
# letter pairs often cast as one joined sort (roman fi, fl, ff; Fraktur ch, ck, tz, long-s pairs); a pair
# becomes a ligature glyph when its prints, averaged, are one joined shape
LIGATURE_CANDIDATES = frozenset({"ch", "ck", "tz", "ſt", "ſſ", "ſi", "ſl", "ſch", "ff", "fi", "fl", "ft", "ffi", "ffl"})
MIN_LIGATURE = 5  # prints
JOINED_SHARE = 0.85  # the largest piece of ink spans this share of the pair's ink
KERN_PAIRS = 4  # prints of a pair needed before it is kerned
MISPLACED = 0.1  # em a letter may stand from where the font's advances put it, both ways, before it is
MISPLACED_LAST = 0.3  # ...taken to be misaligned and set by them (a word's last letter: this far)
ALT = ".alt"  # a shape key's suffix: the label's second shape (small capitals among capitals)
POTRACE = ("potrace", "--svg", "--turdsize", "4", "--alphamax", "0.5", "--opttolerance", "0.2", "-o", "-", "-")


@functools.cache
def _canvas_size() -> tuple[int, int]:
    """Canvas width and height in pixels: at least CANVAS_WIDTH and CANVAS_ABOVE + CANVAS_BELOW em, of a size
    the Fourier transform behind phase correlation is fast for (370 x 315 took 60% longer than 375 x 320)."""
    return (cv2.getOptimalDFTSize(int(round(CANVAS_WIDTH * CANVAS_EM))),
            cv2.getOptimalDFTSize(int(round((CANVAS_ABOVE + CANVAS_BELOW) * CANVAS_EM))))


@dataclass
class _Print:
    """One printed instance of a glyph, located on its page."""

    page: int
    line: Line
    label: str
    x0: int  # the glyph's cut, in page pixels
    x1: int
    xh: float  # its line's x-height, in page pixels
    in_mixed_case: bool  # its word has both capitals and lowercase letters
    base: Baseline | None  # where its line's letters stand (model.ink_baseline)
    centre: float = 0.0  # ink centroid inside the cut, in page pixel edges: the canvas's middle column
    shift: tuple[float, float] = (0.0, 0.0)  # alignment to its cluster's mean, in canvas pixels
    score: float = 0.0  # correlation with its cluster's mean once aligned
    thumb: np.ndarray | None = None  # the aligned print, small, for splitting clusters
    group: int = 0  # 0: the shape the font takes for this label; 1: another shape under the same label
    averaged: bool = False  # one of the prints the cluster's shape was averaged from
    clipped: bool = False  # a letter inside a ligature
    glyphs: tuple = ()  # the book's Glyph records it prints (a ligature's: each of its letters')

    @property
    def key(self) -> str:
        """The shape this print is set with: its label's, or its label's second shape."""
        return self.label + ALT if self.group == 1 else self.label

    def page_x(self, canvas_u: float) -> float:
        """Page x of a canvas column, for this print's placement (the baseline's slope ignored)."""
        width, _ = _canvas_size()
        return self.centre + (canvas_u - width / 2 - self.shift[0]) * self.xh / CANVAS_XH


@dataclass
class _Shape:
    """A cluster's averaged shape on the canvas and what was traced from it."""

    label: str
    mean: np.ndarray
    prints: int
    cut: tuple[float, float]  # mean cut, in canvas columns
    contours: list[list[tuple]] = field(default_factory=list)  # potrace path commands, in font units
    x_min: float = 0.0  # ink extent, in font units from the canvas's middle column
    x_max: float = 0.0
    groups: tuple[int, int] = (0, 0)  # prints in the font's shape and in another shape under this label
    clip: bool = False  # averaged from letters cut out of ligatures: its ink ends at its cut
    level: float = 0.5  # darkness the mean is cut at: its ink area is then its prints' median ink area

    def canvas_u(self, units: float) -> float:
        return units * CANVAS_EM / UPM + _canvas_size()[0] / 2


def _baseline_row() -> float:
    return CANVAS_ABOVE * CANVAS_EM


def _line_xheights(book: Book) -> dict[int, float]:
    """x-height in page pixels for every text line (by id()): its own median when it has enough
    x-height letters, else its region's, else its page's."""
    out: dict[int, float] = {}
    for page in book.pages:
        page_heights: list[int] = []
        regions = []
        for region in page.regions:
            per_line = {id(ln): [g.box.h for w in ln.words for g in w.glyphs
                                 if g.text in XHEIGHT_LETTERS and g.box.h > 0] for ln in region.lines}
            region_heights = [h for hs in per_line.values() for h in hs]
            page_heights += region_heights
            regions.append((region, per_line, region_heights))
        page_xh = float(np.median(page_heights)) if page_heights else 0.0
        for region, per_line, region_heights in regions:
            region_xh = float(np.median(region_heights)) if len(region_heights) >= MIN_XHEIGHT_SAMPLES else page_xh
            for ln in region.lines:
                hs = per_line[id(ln)]
                out[id(ln)] = float(np.median(hs)) if len(hs) >= MIN_XHEIGHT_SAMPLES else region_xh
    return out


def _darkness(gray: np.ndarray, line: Line) -> tuple[float, float]:
    """Paper and ink gray levels around a line."""
    band = gray[max(line.box.y, 0):line.box.bottom, max(line.box.x, 0):line.box.right]
    if band.size == 0:
        return 255.0, 0.0
    paper, ink = np.percentile(band, 90), np.percentile(band, 2)
    return float(paper), float(min(ink, paper - 32))


@functools.lru_cache(maxsize=4096)
def _darkness_table(levels: tuple[float, float]) -> np.ndarray:
    """Darkness (0 paper .. 1 ink) of each gray value, for a line's paper and ink levels."""
    paper, ink = levels
    return np.clip((paper - np.arange(256, dtype=np.float32)) / (paper - ink), 0.0, 1.0).astype(np.float32)


def _warp(gray: np.ndarray, p: _Print, levels: tuple[float, float]) -> np.ndarray:
    """The print resampled onto the canvas as darkness (0 paper .. 1 ink), its centre on the canvas's
    middle column and its baseline on the baseline row, shifted by p.shift; paper beyond its line's box."""
    centre = p.centre
    width, height = _canvas_size()
    s = CANVAS_XH / p.xh  # canvas pixels per page pixel
    base = p.base
    y0 = base.y_at(centre) if base else float(p.line.box.bottom)
    if base and len(base.points) >= 2:
        (ax, ay), (bx, by) = base.points[0], base.points[-1]
        angle = np.arctan2(by - ay, bx - ax) if bx != ax else 0.0
    else:
        angle = 0.0
    c, sn = np.cos(angle), np.sin(angle)
    u0, v0 = width / 2 + p.shift[0], _baseline_row() + p.shift[1]
    # in pixel edges, canvas (U, V) -> page (X, Y): X = centre + (c*(U-u0) - sn*(V-v0)) / s,
    # Y = y0 + (sn*(U-u0) + c*(V-v0)) / s; OpenCV maps pixel centres: U = u + 0.5, x = X - 0.5
    a = np.array([[c / s, -sn / s], [sn / s, c / s]])
    t = np.array([centre, y0]) - a @ np.array([u0, v0]) + a @ np.array([0.5, 0.5]) - 0.5
    m = np.hstack([a, t[:, None]]).astype(np.float64)
    warped = cv2.warpAffine(gray, m, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    # rows beyond the print's line box hold the lines above and below: paper (their ink, averaged over
    # many prints, makes a faint band that a low cut turns into a bar)
    margin = LINE_MARGIN * CANVAS_XH
    top = int(np.floor(v0 + (p.line.box.y - y0) * s - margin))
    bottom = int(np.ceil(v0 + (p.line.box.bottom - y0) * s + margin))
    if top > 0:
        warped[:top] = 255
    if bottom < height:
        warped[max(bottom, 0):] = 255
    return cv2.LUT(warped, _darkness_table(levels))  # in OpenCV, out of Python: pages are read in threads


def _centroid(gray: np.ndarray, p: _Print, levels: tuple[float, float]) -> float:
    y0, y1 = max(p.line.box.y, 0), p.line.box.bottom
    x0, x1 = max(p.x0, 0), min(p.x1, gray.shape[1])
    paper, ink = levels
    dark = np.clip((paper - gray[y0:y1, x0:x1].astype(np.float32)) / (paper - ink), 0.0, 1.0)
    cols = dark.sum(axis=0)
    total = float(cols.sum())
    return x0 + (float((cols * (np.arange(cols.size) + 0.5)).sum()) / total if total > 0 else (x1 - x0) / 2)


@functools.lru_cache(maxsize=4)
@functools.cache
def _window(shape: tuple[int, int]) -> np.ndarray:
    return cv2.createHanningWindow(shape[::-1], cv2.CV_32F)


@functools.cache
def _reduced_size() -> tuple[int, int]:
    """The canvas reduced about PHASE_SCALE times, to a size the Fourier transform is fast for."""
    width, height = _canvas_size()
    return cv2.getOptimalDFTSize(width // PHASE_SCALE), cv2.getOptimalDFTSize(height // PHASE_SCALE)


def _half(img: np.ndarray) -> np.ndarray:
    """The canvas reduced for phase correlation: aligning prints on it, their noise and wear smoothed
    away, made line ink IoU 0.02 to 0.03 better than at full resolution, in a tenth of the time."""
    return cv2.resize(img.astype(np.float32), _reduced_size(), interpolation=cv2.INTER_AREA)


def _phase_shift(half_mean: np.ndarray, img: np.ndarray) -> tuple[float, float]:
    """Canvas shift that moves img onto a mean, given at half resolution (_half). (OpenCV gives img's
    offset from the mean: the opposite.)"""
    (dx, dy), _ = cv2.phaseCorrelate(half_mean, _half(img), _window(half_mean.shape))
    (width, height), (w, h) = _canvas_size(), _reduced_size()
    limit = SHIFT_LIMIT * CANVAS_XH
    return float(np.clip(-dx * width / w, -limit, limit)), float(np.clip(-dy * height / h, -limit, limit))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / d if d > 0 else 0.0


def _bilevel(page: Page, workspace: Workspace) -> np.ndarray | None:
    """The page as the preprocessor binarized it (0 ink, 255 paper), if it has a bilevel image."""
    if not page.images.bilevel:
        return None
    return cv2.imread(str(workspace.abs(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)


def _support(mean: np.ndarray) -> np.ndarray:
    """Where a letter's prints have their ink: the canvas around its first mean's ink. Ink elsewhere in
    a print's cut belongs to a neighbour, or to the lines above and below."""
    near = int(round(SUPPORT_MARGIN * CANVAS_XH))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near + 1, 2 * near + 1))
    return cv2.dilate((mean >= SUPPORT_LEVEL).astype(np.uint8), kernel) > 0


def _overlaps(mean: np.ndarray, ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the mean cut at each of LEVELS: the pixels it shares with a print's ink (a boolean image of
    the same pixels), and the pixels of either."""
    on = np.sort(mean[ink])
    every = np.sort(mean, axis=None)
    shared = on.size - np.searchsorted(on, LEVELS)
    drawn = every.size - np.searchsorted(every, LEVELS)
    return shared, drawn + on.size - shared


def _print_overlaps(bilevel: np.ndarray, p: _Print, mean: np.ndarray, support: np.ndarray, lo: int, hi: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """_overlaps of the mean with the print's ink from the page's bilevel image, aligned as the print is:
    within canvas columns lo..hi (its cut) and the letter's support."""
    ink = _warp(bilevel, p, (255.0, 0.0))[:, lo:hi] >= 0.5
    keep = support[:, lo:hi]
    return _overlaps(mean[:, lo:hi][keep], ink[keep])


def _split(ps: list[_Print]) -> tuple[np.ndarray, np.ndarray] | None:
    """Mark prints of a second shape under the same label (small capitals among capitals, a damaged
    sort): 2-means on the aligned thumbnails, accepted when the two shapes lie further apart than
    SPLIT_DISTANCE times their spread and the smaller holds SPLIT_SHARE of the prints. For a capital the font keeps the
    shape seen more often in mixed-case words (a capital in running text, not in a small-caps heading);
    for anything else, the more common shape. Returns the two shapes' thumbnails (the kept one first),
    or None when the cluster is one shape."""
    thumbs = [p for p in ps if p.thumb is not None]
    if len(thumbs) < 2 * SPLIT_MIN:
        return None
    data = np.stack([p.thumb.ravel() for p in thumbs]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(data, 2, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    sizes = np.bincount(labels, minlength=2)
    if sizes.min() < max(SPLIT_MIN, SPLIT_SHARE * len(thumbs)):
        return None
    spread = np.mean([np.linalg.norm(data[k] - centres[labels[k]]) for k in range(len(thumbs))])
    if np.linalg.norm(centres[0] - centres[1]) < SPLIT_DISTANCE * spread:
        return None
    if thumbs[0].label.isupper():  # capitals and small capitals: keep the capitals of running text
        mixed = [np.mean([p.in_mixed_case for p, l in zip(thumbs, labels) if l == g]) for g in (0, 1)]
        keep = int(np.argmax([mixed[g] + 1e-3 * sizes[g] for g in (0, 1)]))
    else:  # anything else: the shape printed more often
        keep = int(np.argmax(sizes))
    for p, l in zip(thumbs, labels):
        p.group = 0 if l == keep else 1
    return centres[keep], centres[1 - keep]


def _by_label(everyone: dict[int, list[_Print]], prints: dict[str, list[_Print]]) -> dict[str, list[_Print]]:
    out: dict[str, list[_Print]] = defaultdict(list)
    for ps in everyone.values():
        for p in ps:
            if p.label in prints:
                out[p.label].append(p)
    return out


def _typical_cuts(ps: list[_Print]) -> list[_Print]:
    """The prints whose cut is of about the usual width for their label (Tesseract's boxes for thin
    letters often take in a neighbour); all of them when too few are."""
    widths = [(p.x1 - p.x0) / p.xh for p in ps]
    if not widths:
        return []
    usual = float(np.median(widths))
    typical = [p for p, w in zip(ps, widths) if abs(w - usual) <= TYPICAL_CUT * usual]
    return typical if len(typical) >= 3 else list(ps)


def _canvas_span(ps: list[_Print]) -> tuple[int, int]:
    """The canvas columns the prints' cuts cover, by median."""
    width, _ = _canvas_size()
    if not ps:
        return width // 2 - CANVAS_XH // 4, width // 2 + CANVAS_XH // 4
    lo = np.median([(p.x0 - p.centre) * CANVAS_XH / p.xh for p in ps]) + width / 2
    hi = np.median([(p.x1 - p.centre) * CANVAS_XH / p.xh for p in ps]) + width / 2
    return int(lo), int(np.ceil(hi))


def _coarse_shift(mean: np.ndarray, img: np.ndarray, span: tuple[int, int]) -> float:
    """Horizontal canvas shift that puts the print's glyph where the mean has it: the mean's glyph
    columns (with a margin) matched along the print within SEARCH x-heights."""
    margin, reach = int(CUT_MARGIN * CANVAS_XH), int(SEARCH * CANVAS_XH)
    lo, hi = max(span[0] - margin, 0), min(span[1] + margin, mean.shape[1])
    a, b = max(lo - reach, 0), min(hi + reach, img.shape[1])
    template = mean[:, lo:hi].astype(np.float32)
    if template.std() == 0 or hi - lo < 2:
        return 0.0
    scores = cv2.matchTemplate(img[:, a:b].astype(np.float32), template, cv2.TM_CCOEFF_NORMED).ravel()
    found = a + int(np.argmax(scores))
    return float(lo - found)  # moving the print by this brings its glyph onto the mean's


def _area_level(mean: np.ndarray, area: float) -> float:
    """The darkness at which the mean has the given ink area, not clamped."""
    values = np.sort(mean, axis=None)[::-1]
    k = int(min(max(area, 1), values.size)) - 1
    return float(values[k])


PROGRESS_EVERY = 30.0  # seconds between progress lines of a long walk over the pages


def _by_page(book: Book, workspace: Workspace, pages: set[int], work, workers: int, what: str = ""):
    """(page, work(page, gray)) for each of the pages that has a gray image, in page order; `workers`
    pages at a time (OpenCV leaves Python while it works), a batch at a time so that only a few pages'
    results are held. On a long walk, logs how far it has got under the name `what`."""
    todo = [page for page in book.pages if page.index in pages]
    yield from _progress(_walk(todo, workspace, work, workers), len(todo), what)


def _progress(results, total: int, what: str):
    start = last = time.monotonic()
    for done, item in enumerate(results, 1):
        now = time.monotonic()
        if what and now - last >= PROGRESS_EVERY and done < total:
            log.info("%s: %d of %d pages (%.0f s)", what, done, total, now - start)
            last = now
        yield item


def _walk(todo: list[Page], workspace: Workspace, work, workers: int):
    """(page, work(page, gray)) for each page of todo with a gray image, `workers` at a time."""
    def run(page: Page):
        rel = page.images.gray or page.images.master
        gray = cv2.imread(str(workspace.abs(rel)), cv2.IMREAD_GRAYSCALE) if rel else None
        return None if gray is None else work(page, gray)

    if workers <= 1:
        for page in todo:
            result = run(page)
            if result is not None:
                yield page, result
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(todo), workers):
            batch = todo[i:i + workers]
            for page, result in zip(batch, pool.map(run, batch)):
                if result is not None:
                    yield page, result


def _add(sums: dict[str, np.ndarray], counts: dict[str, int], part: tuple[dict, dict]) -> None:
    for label, image in part[0].items():
        sums[label] += image
        counts[label] += part[1][label]


def _average(book: Book, workspace: Workspace, prints: dict[str, list[_Print]],
             every: list[_Print], workers: int = 1) -> dict[str, _Shape]:
    """Each cluster's aligned mean on the canvas. Every print gets its centre; the sampled ones their
    alignment, score and shape group."""
    width, height = _canvas_size()
    sampled: dict[int, list[_Print]] = defaultdict(list)
    for ps in prints.values():
        for p in ps:
            sampled[p.page].append(p)
    everyone: dict[int, list[_Print]] = defaultdict(list)
    seen: set[int] = set()
    for p in [*every, *(p for ps in prints.values() for p in ps)]:  # letters cut from ligatures are in no word
        if id(p) not in seen:
            seen.add(id(p))
            everyone[p.page].append(p)
    levels: dict[int, tuple[float, float]] = {}
    sums = {label: np.zeros((height, width), np.float64) for label in prints}
    counts = {label: 0 for label in prints}
    reliable = {id(p) for ps in prints.values() for p in _typical_cuts(ps)}

    # pass 1: every print's centre; the sampled ones whose cut is of the usual width averaged, centred
    def centre(page: Page, gray: np.ndarray):
        mine: dict[int, tuple[float, float]] = {}
        for p in everyone[page.index]:
            if id(p.line) not in mine:
                mine[id(p.line)] = _darkness(gray, p.line)
            p.centre = _centroid(gray, p, mine[id(p.line)])
        part_sums: dict[str, np.ndarray] = {}
        part_counts: dict[str, int] = defaultdict(int)
        for p in sampled[page.index]:
            if id(p) in reliable:
                img = _warp(gray, p, mine[id(p.line)])
                part_sums[p.label] = part_sums[p.label] + img if p.label in part_sums else img.astype(np.float64)
                part_counts[p.label] += 1
        return mine, (part_sums, part_counts)

    for _, (mine, part) in _by_page(book, workspace, set(everyone), centre, workers, "averaging: centring prints"):
        levels.update(mine)
        _add(sums, counts, part)
    means = {label: sums[label] / max(counts[label], 1) for label in prints}
    supports = {label: _support(mean) for label, mean in means.items()}
    halves = {label: _half(mean) for label, mean in means.items()}
    spans = {label: _canvas_span([p for p in ps if id(p) in reliable]) for label, ps in prints.items()}
    # pass 2: find each sampled print with an unusual cut in its cluster's mean; align all finely
    # (every print, sampled or not: the spacing measures every word from its letters' positions)
    small = (width // THUMB, height // THUMB)
    is_sampled = {id(p) for ps in prints.values() for p in ps}
    typical = {label: set(map(id, _typical_cuts(ps))) for label, ps in _by_label(everyone, prints).items()}

    def align(page: Page, gray: np.ndarray):
        for p in everyone[page.index]:
            if p.label not in means:
                continue
            lv = levels[id(p.line)]
            if id(p) not in typical[p.label]:  # centred on a cut that took in a neighbour, or missed part of it
                p.shift = (_coarse_shift(means[p.label], _warp(gray, p, lv), spans[p.label]), 0.0)
            dx, dy = _phase_shift(halves[p.label], _warp(gray, p, lv))
            p.shift = (p.shift[0] + dx, dy)
            if id(p) in is_sampled:
                img = _warp(gray, p, lv)
                p.score = _correlation(means[p.label], img)
                p.thumb = cv2.resize(img, small, interpolation=cv2.INTER_AREA)
        return True

    for _ in _by_page(book, workspace, set(everyone), align, workers, "averaging: aligning prints"):
        pass
    split = {label: c for label, ps in prints.items() if (c := _split(ps)) is not None}
    unsampled: dict[int, list[_Print]] = defaultdict(list)  # prints of a split label not sampled: which shape?
    for page, ps in everyone.items():
        unsampled[page] = [p for p in ps if p.label in split and id(p) not in is_sampled]
    # pass 3: average the font's shape from its best-fitting prints, and a second shape of a single
    # character (small capitals) from all of its prints
    cutoff = {}
    for label, ps in prints.items():
        scores = sorted(p.score for p in ps if p.group == 0)
        cutoff[label] = scores[int((1 - KEEP_SHARE) * len(scores))] if len(scores) >= 4 else -1.0
    keys = [*prints, *(label + ALT for label in split if len(label) == 1)]
    sums = {key: np.zeros((height, width), np.float64) for key in keys}
    counts = {key: 0 for key in keys}
    areas: dict[str, list[int]] = defaultdict(list)
    window = AREA_WINDOW * CANVAS_XH

    def columns(p: _Print) -> tuple[int, int]:
        lo = int(max((p.x0 - p.centre) * CANVAS_XH / p.xh + width / 2 + p.shift[0] - window, 0))
        return lo, int((p.x1 - p.centre) * CANVAS_XH / p.xh + width / 2 + p.shift[0] + window)

    def average(page: Page, gray: np.ndarray):
        part_sums: dict[str, np.ndarray] = {}
        part_counts: dict[str, int] = defaultdict(int)
        part_areas: list[tuple[str, int]] = []
        for p in unsampled[page.index]:
            thumb = cv2.resize(_warp(gray, p, levels[id(p.line)]), small, interpolation=cv2.INTER_AREA).ravel()
            ours, other = split[p.label]
            p.group = int(np.linalg.norm(thumb - other) < np.linalg.norm(thumb - ours))
        for p in sampled[page.index]:
            if p.key in counts and (p.group == 1 or p.score >= cutoff[p.label]):
                img = _warp(gray, p, levels[id(p.line)])
                part_sums[p.key] = part_sums[p.key] + img if p.key in part_sums else img.astype(np.float64)
                part_counts[p.key] += 1
                p.averaged = True
                lo, hi = columns(p)
                part_areas.append((p.key, int((img[:, lo:hi] >= 0.5).sum())))
        return (part_sums, part_counts), part_areas

    pages = set(sampled) | {page for page, ps in unsampled.items() if ps}
    for _, (part, part_areas) in _by_page(book, workspace, pages, average, workers, "averaging: summing prints"):
        _add(sums, counts, part)
        for label, area in part_areas:
            areas[label].append(area)
    finals = {key: (sums[key] / counts[key]).astype(np.float32) for key in keys if counts[key]}

    # pass 4: the darkness each mean is cut at: where it best matches its prints' ink as the preprocessor
    # binarized it (summed over the prints, the pixels both have over the pixels either has)
    def fit(page: Page, gray: np.ndarray):
        bilevel = _bilevel(page, workspace)
        part: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if bilevel is None:
            return part
        for p in sampled[page.index]:
            if p.averaged and p.key in finals:
                shared, either = _print_overlaps(bilevel, p, finals[p.key], supports[p.label], *columns(p))
                if p.key in part:
                    shared, either = part[p.key][0] + shared, part[p.key][1] + either
                part[p.key] = (shared, either)
        return part

    fits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _, part in _by_page(book, workspace, set(sampled), fit, workers, "averaging: fitting darkness"):
        for key, (shared, either) in part.items():
            fits[key] = (fits[key][0] + shared, fits[key][1] + either) if key in fits else (shared, either)
    shapes = {}
    raw: list[float] = []
    clipped = {label: len(label) == 1 and any(p.clipped for p in ps) for label, ps in prints.items()}
    for key in keys:
        label = key[0] if _is_alt(key) else key
        ps = prints[label]
        if counts[key] < (SPLIT_MIN if _is_alt(key) else 1):
            continue
        mine = [p for p in ps if p.averaged and p.key == key]
        cuts = [((p.x0 - p.centre) * CANVAS_XH / p.xh + width / 2 + p.shift[0],
                 (p.x1 - p.centre) * CANVAS_XH / p.xh + width / 2 + p.shift[0]) for p in mine]
        cut = (float(np.median([c[0] for c in cuts])), float(np.median([c[1] for c in cuts])))
        groups = (sum(p.group == 0 for p in ps), sum(p.group == 1 for p in ps))
        mean = finals[key]
        if key in fits and fits[key][1].max() > 0:
            shared, either = fits[key]
            level = float(LEVELS[int(np.argmax(shared / np.maximum(either, 1)))])
        else:  # no bilevel page: the darkness that gives the prints' median ink area, within LEVEL_RANGE
            # (averaging prints that never line up exactly thins their strokes at half darkness)
            lo, hi = int(max(cut[0] - window, 0)), int(cut[1] + window)
            level = float(np.clip(_area_level(mean[:, lo:hi], float(np.median(areas[key]))), *LEVEL_RANGE))
        raw.append(level)
        shapes[key] = _Shape(key, mean, counts[key], cut, groups=groups, clip=clipped.get(key, False), level=level)
    if raw:
        log.debug("typography: %d shapes cut at darkness %.2f median (%.2f to %.2f)", len(raw), np.median(raw),
                  min(raw), max(raw))
    for p in every:
        if p.label in shapes and p.thumb is None and p.label not in split:
            p.group = 0  # not sampled: taken to be the label's common shape
    return shapes


def _glyph_bitmap(shape: _Shape) -> np.ndarray:
    """The mean cut at its level. The glyph is the ink component that covers most of the mean cut, weighted
    by the share of its ink inside the cut, whatever its width (an "F" whose arm reaches past the cut), with every piece whose centre lies over
    it or inside the cut (accents, dots, the halves of ";" or "%"). Ink beside it is a neighbour that
    often stands there ("u" after "q"); a piece cut by the canvas's top or bottom edge is from the line
    above or below."""
    ink = (shape.mean >= shape.level).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return ink
    lo, hi = int(max(shape.cut[0], 0)), int(min(shape.cut[1], ink.shape[1] - 1)) + 1
    inside = [int((labels[:, lo:hi] == i).sum()) for i in range(n)]
    # most ink inside the cut, weighted by the share of its own ink that is: a neighbour reaching into a
    # wide cut (the letter before a hyphen) can have more ink there than a small glyph, never as large a share
    main = 1 + int(np.argmax([inside[i] * inside[i] / max(stats[i, cv2.CC_STAT_AREA], 1) for i in range(1, n)]))
    if inside[main] == 0:
        return np.zeros_like(ink)
    margin = CUT_MARGIN * CANVAS_XH
    left = min(stats[main, cv2.CC_STAT_LEFT], shape.cut[0]) - margin
    right = max(stats[main, cv2.CC_STAT_LEFT] + stats[main, cv2.CC_STAT_WIDTH], shape.cut[1]) + margin
    keep = np.zeros(n, bool)
    keep[main] = True
    for i in range(1, n):
        top, bottom = stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
        from_next_line = top == 0 or bottom == ink.shape[0]  # the canvas edge cuts it: the line above or below
        keep[i] |= left <= centroids[i][0] <= right and not from_next_line
    out = keep[labels].astype(np.uint8)
    cols = np.where(out.any(axis=0))[0]
    overhang = max(shape.cut[0] - cols[0], cols[-1] + 1 - shape.cut[1]) / CANVAS_XH if cols.size else 0.0
    if shape.clip or overhang > MAX_OVERHANG:  # the main piece runs on into a neighbour
        out[:, :max(int(shape.cut[0] - margin), 0)] = 0
        out[:, int(shape.cut[1] + margin) + 1:] = 0
    return out


def _parse_svg_paths(svg: str) -> list[list[tuple]]:
    """potrace's SVG paths as contours of ("M"|"L"|"C", points...) in potrace's own coordinates
    (y up, tenths of a pixel)."""
    contours: list[list[tuple]] = []
    for d in re.findall(r'<path d="([^"]+)"', svg):
        tokens = re.findall(r"[MmLlCcZz]|-?\d+(?:\.\d+)?", d)
        x = y = 0.0
        start = (0.0, 0.0)
        cmd = ""
        i = 0
        current: list[tuple] = []
        while i < len(tokens):
            t = tokens[i]
            if t.isalpha():
                cmd = t
                i += 1
                if cmd in "Zz":
                    if current:
                        contours.append(current)
                    current = []
                    x, y = start
                continue
            if cmd in "Mm":
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                x, y = (nx, ny) if cmd == "M" else (x + nx, y + ny)
                start = (x, y)
                current = [("M", (x, y))]
                cmd = "L" if cmd == "M" else "l"  # further pairs after a move are lines
                i += 2
            elif cmd in "Ll":
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                x, y = (nx, ny) if cmd == "L" else (x + nx, y + ny)
                current.append(("L", (x, y)))
                i += 2
            elif cmd in "Cc":
                vals = [float(v) for v in tokens[i:i + 6]]
                if cmd == "c":
                    pts = [(x + vals[0], y + vals[1]), (x + vals[2], y + vals[3]), (x + vals[4], y + vals[5])]
                else:
                    pts = [(vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5])]
                current.append(("C", *pts))
                x, y = pts[2]
                i += 6
            else:
                i += 1
        if current:
            contours.append(current)
    return contours


def _x_extent(contours: list[list[tuple]]) -> tuple[float, float]:
    """Leftmost and rightmost ink of the outline: of the curves themselves, not their control points."""
    xs: list[float] = []
    for contour in contours:
        here = contour[0][1]
        for c in contour:
            if c[0] == "C":
                x0, _, x1, _ = calcCubicBounds(here, *c[1:])
                xs += [x0, x1]
            else:
                xs.append(c[1][0])
            here = c[-1]
    return (min(xs), max(xs)) if xs else (0.0, 0.0)


def _trace(shape: _Shape) -> None:
    """Outline of the shape in font units, origin at the canvas centre column on the baseline."""
    bitmap = _glyph_bitmap(shape)
    if not bitmap.any():
        return
    height, width = bitmap.shape
    pbm = f"P4\n{width} {height}\n".encode() + np.packbits(bitmap, axis=1).tobytes()
    svg = subprocess.run(POTRACE, input=pbm, capture_output=True, check=True).stdout.decode()
    k = UPM / CANVAS_EM  # font units per canvas pixel
    base_native = height - _baseline_row()  # the baseline in potrace's coordinates (y up from the bottom)

    def unit(pt: tuple[float, float]) -> tuple[float, float]:
        return ((pt[0] / 10 - width / 2) * k, (pt[1] / 10 - base_native) * k)

    shape.contours = [[(c[0], *[unit(pt) for pt in c[1:]]) for c in contour]
                      for contour in _parse_svg_paths(svg)]
    shape.x_min, shape.x_max = _x_extent(shape.contours)


def _is_alt(key: str) -> bool:
    return len(key) == 1 + len(ALT) and key.endswith(ALT)


def _glyph_name(label: str) -> str:
    if _is_alt(label):
        return _glyph_name(label[0]) + ALT
    if len(label) == 1:
        cp = ord(label)
        return f"uni{cp:04X}" if cp <= 0xFFFF else f"u{cp:05X}"
    return "_".join(f"uni{ord(ch):04X}" for ch in label)


@dataclass
class _Spacing:
    lsb: dict[str, float]
    rsb: dict[str, float]
    space: float
    kerning: dict[tuple[str, str], float]


SYMMETRIC = frozenset("ilmnouvwxzHIMNOTUVWXYAo0")


def _edges(p: _Print, shapes: dict[str, _Shape]) -> tuple[float, float] | None:
    """The print's left and right ink edges in page pixels, from its cluster's traced shape."""
    s = shapes.get(p.key)
    if s is None or not s.contours:
        return None
    return p.page_x(s.canvas_u(s.x_min)), p.page_x(s.canvas_u(s.x_max))


def _spacing(words: list[list[_Print]], shapes: dict[str, _Shape]) -> _Spacing:
    """Side bearings, space and kerning from the gaps between neighbouring prints, in font units."""
    labels = sorted(label for label, s in shapes.items() if s.contours)
    index = {label: i for i, label in enumerate(labels)}
    n = len(index)

    def units(p: _Print, px: float) -> float:
        return px * XHEIGHT_EM * UPM / p.xh

    edges = {id(p): _edges(p, shapes) for w in words for p in w}
    rows, rhs, pairs = [], [], []
    for word in words:
        for a, b in zip(word, word[1:]):
            ea, eb = edges[id(a)], edges[id(b)]
            if ea is None or eb is None:
                continue
            gap = units(a, eb[0] - ea[1])
            row = np.zeros(2 * n)
            row[n + index[a.key]] = 1.0  # rsb of a
            row[index[b.key]] = 1.0  # lsb of b
            rows.append(row)
            rhs.append(gap)
            pairs.append((a.key, b.key, gap))
    # weak priors: symmetric letters have equal bearings; every bearing stays near a tenth of the x-height
    for label, i in index.items():
        if label[0] in SYMMETRIC and len(label) in (1, 1 + len(ALT)):
            row = np.zeros(2 * n)
            row[i], row[n + i] = 3.0, -3.0
            rows.append(row)
            rhs.append(0.0)
        for j in (i, n + i):
            row = np.zeros(2 * n)
            row[j] = 0.05
            rows.append(row)
            rhs.append(0.05 * 0.1 * XHEIGHT_EM * UPM)
    if not rows:
        return _Spacing({}, {}, 0.25 * UPM, {})
    solution = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    lsb = {label: float(solution[i]) for label, i in index.items()}
    rsb = {label: float(solution[n + i]) for label, i in index.items()}
    residuals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for a, b, gap in pairs:
        residuals[(a, b)].append(gap - rsb[a] - lsb[b])
    kerning = {pair: round(float(np.median(r))) for pair, r in residuals.items()
               if len(r) >= KERN_PAIRS and abs(np.median(r)) >= KERN_MIN}
    spaces = []
    for left, right in zip(words, words[1:]):
        a, b = left[-1], right[0]
        ea, eb = edges[id(a)], edges[id(b)]
        if a.line is b.line and ea and eb:
            spaces.append(units(a, eb[0] - ea[1]) - rsb[a.key] - lsb[b.key])
    space = float(np.median(spaces)) if spaces else 0.25 * UPM
    return _Spacing(lsb, rsb, space, kerning)


def _add_features(fb: FontBuilder, kerning: dict[tuple[str, str], float],
                  ligatures: dict[tuple[str, ...], str]) -> None:
    """The kern feature, and the liga feature joining letters into the book's ligatures (longest first)."""
    if not kerning and not ligatures:
        return
    lines = ["languagesystem DFLT dflt;", "languagesystem latn dflt;"]
    if ligatures:
        lines.append("feature liga {")
        lines += [f"    sub {' '.join(parts)} by {name};"
                  for parts, name in sorted(ligatures.items(), key=lambda kv: (-len(kv[0]), kv[0]))]
        lines.append("} liga;")
    if kerning:
        lines.append("feature kern {")
        lines += [f"    pos {a} {b} {int(v)};" for (a, b), v in sorted(kerning.items())]
        lines.append("} kern;")
    fb.addOpenTypeFeatures("\n".join(lines))


def _left_bearing(spacing: _Spacing, label: str) -> float:
    """The glyph's left side bearing in font units: measured, else a small default."""
    return spacing.lsb.get(label, 0.08 * XHEIGHT_EM * UPM)


def _write_font(path: Path, family: str, style_name: str, shapes: dict[str, _Shape], spacing: _Spacing) -> int:
    """The OpenType file; returns how many glyphs it holds (with .notdef and space)."""
    traced = {label: s for label, s in shapes.items() if s.contours}
    traced = {label: s for label, s in traced.items()  # a ligature needs its letters; an alternate, its letter's code point
              if len(label) == 1 or (alternate(label[0]) if _is_alt(label) else all(ch in traced for ch in label))}
    names = {label: _glyph_name(label) for label in traced}
    order = [".notdef", "space", *sorted(names.values())]
    charstrings, metrics = {}, {}

    pen = T2CharStringPen(UPM // 2, None)
    for x0, y0, x1, y1 in ((50, 0, 450, 700), (100, 50, 400, 650)):  # .notdef: a box
        pen.moveTo((x0, y0))
        pen.lineTo((x1, y0) if (x0, y0) == (50, 0) else (x0, y1))
        pen.lineTo((x1, y1))
        pen.lineTo((x0, y1) if (x0, y0) == (50, 0) else (x1, y0))
        pen.closePath()
    charstrings[".notdef"] = pen.getCharString()
    metrics[".notdef"] = (UPM // 2, 50)
    space = max(int(round(spacing.space)), 50)
    pen = T2CharStringPen(space, None)
    charstrings["space"] = pen.getCharString()
    metrics["space"] = (space, 0)

    y_min, y_max = 0.0, XHEIGHT_EM * UPM
    for label, shape in traced.items():
        lsb = _left_bearing(spacing, label)
        rsb = spacing.rsb.get(label, 0.08 * XHEIGHT_EM * UPM)
        dx = lsb - shape.x_min  # move the outline so its leftmost ink sits at the left bearing
        advance = max(int(round(lsb + (shape.x_max - shape.x_min) + rsb)), 1)
        pen = T2CharStringPen(advance, None)
        for contour in shape.contours:
            for c in contour:
                pts = [(round(x + dx), round(y)) for x, y in c[1:]]
                y_min = min(y_min, *(p[1] for p in pts))
                y_max = max(y_max, *(p[1] for p in pts))
                if c[0] == "M":
                    pen.moveTo(pts[0])
                elif c[0] == "L":
                    pen.lineTo(pts[0])
                else:
                    pen.curveTo(*pts)
            pen.closePath()
        charstrings[names[label]] = pen.getCharString()
        metrics[names[label]] = (advance, int(round(shape.x_min + dx)))

    fb = FontBuilder(UPM, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({0x20: "space", **{ord(label): name for label, name in names.items() if len(label) == 1},
                          **{ord(alternate(label[0])): name for label, name in names.items() if _is_alt(label)}})
    ps_name = re.sub(r"[^A-Za-z0-9-]", "", f"{family}-{style_name}")[:63] or "Cassiodorus-Regular"
    fb.setupCFF(ps_name, {"FullName": f"{family} {style_name}"}, charstrings, {})
    fb.setupHorizontalMetrics(metrics)
    ascent, descent = int(round(max(y_max, 0.7 * UPM))), int(round(min(y_min, -0.2 * UPM)))
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable({"familyName": family, "styleName": style_name, "fullName": f"{family} {style_name}",
                       "psName": ps_name, "uniqueFontIdentifier": f"Cassiodorus: {ps_name}",
                       "version": "Version 1.000"})
    cap = shapes.get("H") or shapes.get("I") or shapes.get("E")
    cap_height = int(round(0.68 * UPM))
    if cap is not None and cap.contours:
        cap_height = int(round(max(pt[1] for contour in cap.contours for c in contour for pt in c[1:])))
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, sTypoLineGap=0, usWinAscent=ascent,
                usWinDescent=-descent, sxHeight=int(XHEIGHT_EM * UPM), sCapHeight=cap_height)
    fb.setupPost()
    _add_features(fb, {(names[a], names[b]): v for (a, b), v in spacing.kerning.items() if a in names and b in names},
                  {tuple(names[ch] for ch in label): name for label, name in names.items()
                   if len(label) > 1 and not _is_alt(label)})
    path.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(path))
    return len(order)


def _merge(word: list[_Print], ligatures: frozenset[str]) -> list[_Print]:
    """The word's prints with each run of letters forming a ligature (longest first) made one print."""
    out: list[_Print] = []
    i = 0
    longest = max((len(lig) for lig in ligatures), default=0)
    while i < len(word):
        for n in range(min(longest, len(word) - i), 1, -1):
            run = word[i:i + n]
            label = "".join(p.label for p in run)
            if label in ligatures:
                first = run[0]
                out.append(replace(first, label=label, x0=min(p.x0 for p in run), x1=max(p.x1 for p in run),
                                   glyphs=tuple(g for p in run for g in p.glyphs)))
                i += n
                break
        else:
            out.append(word[i])
            i += 1
    return out


def _prints(book: Book, glyphs, style: TextStyle, ligatures: frozenset[str] = frozenset()
            ) -> tuple[dict[str, list[_Print]], list[list[_Print]]]:
    """The style's prints by label (single characters, NFC, and the given ligatures), and every word's
    prints in order."""
    xh = _line_xheights(book)
    bases: dict[int, Baseline | None] = {}
    words: list[list[_Print]] = []
    current: tuple | None = None
    # in reading order, whatever order the clusterer keeps them in: the sample below depends on it
    order = sorted(glyphs.glyphs, key=lambda g: (g.page, g.line.box.y, g.line.box.x, g.word, g.index))
    for g in order:
        label = unicodedata.normalize("NFC", g.label)
        if g.line.words[g.word].style_id not in (None, style.id) or xh.get(id(g.line), 0) <= 0:
            continue
        text = g.line.words[g.word].text
        mixed = any(ch.isupper() for ch in text) and any(ch.islower() for ch in text)
        if id(g.line) not in bases:
            bases[id(g.line)] = ink_baseline(g.line)
        p = _Print(g.page, g.line, label, g.x0, g.x1, xh[id(g.line)], mixed, bases[id(g.line)],
                   glyphs=(g.line.words[g.word].glyphs[g.index],))
        key = (g.page, id(g.line), g.word)
        if key != current:
            words.append([])
            current = key
        words[-1].append(p)
    whole = words
    if ligatures:
        words = [_merge(w, ligatures) for w in words]
    by_label: dict[str, list[_Print]] = defaultdict(list)
    for word in words:
        for p in word:
            if (len(p.label) == 1 and not p.label.isspace()) or p.label in ligatures:
                by_label[p.label].append(p)
    # a letter seen too rarely on its own (German c, nearly always in ch or ck) is built from its
    # prints inside ligatures, clipped to its cut: the font needs it for the ligature to apply
    rare = {ch for lig in ligatures for ch in lig if len(by_label.get(ch, ())) < MIN_LIGATURE}
    for word in whole:
        for p in word:
            if p.label in rare and p not in by_label[p.label]:
                by_label[p.label].append(replace(p, clipped=True))
    rng = np.random.default_rng(SAMPLE_SEED)
    for label, ps in by_label.items():
        if len(ps) > MAX_INSTANCES:
            # measure edges on all, average a deterministic sample
            pick = sorted(rng.choice(len(ps), MAX_INSTANCES, replace=False))
            by_label[label] = [ps[i] for i in pick]
    return dict(by_label), words


def _joined(shape: _Shape) -> bool:
    """Whether the glyph is one piece of ink across its width (pieces under 3% of its ink ignored)."""
    ink = _glyph_bitmap(shape)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    total = stats[1:, cv2.CC_STAT_AREA].sum() if n > 1 else 0
    pieces = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.03 * total]
    if not pieces:
        return False
    left = min(stats[i, cv2.CC_STAT_LEFT] for i in pieces)
    right = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in pieces)
    widest = max(stats[i, cv2.CC_STAT_WIDTH] for i in pieces)
    return widest >= JOINED_SHARE * (right - left)


def _ligatures(book: Book, glyphs, style: TextStyle, workspace: Workspace, workers: int = 1) -> frozenset[str]:
    """The candidate pairs this book prints joined."""
    prints, words = _prints(book, glyphs, style, LIGATURE_CANDIDATES)
    pairs = {label: ps for label, ps in prints.items() if len(label) > 1 and len(ps) >= MIN_LIGATURE}
    if not pairs:
        return frozenset()
    shapes = _average(book, workspace, pairs, [p for w in words for p in w if p.label in pairs], workers)
    return frozenset(label for label, s in shapes.items() if _joined(s))


def _advance(shapes: dict[str, _Shape], spacing: _Spacing, label: str, after: str | None) -> float:
    """The pen's move from one glyph's origin to the next's in the font, in font units, with kerning."""
    s = shapes[label]
    return (_left_bearing(spacing, label) + (s.x_max - s.x_min) + spacing.rsb.get(label, 0.08 * XHEIGHT_EM * UPM)
            + (spacing.kerning.get((label, after), 0.0) if after else 0.0))


def _print_baseline(p: _Print) -> float:
    """Page y of the baseline the print stands on: its line's, moved by its vertical alignment."""
    line_y = p.base.y_at(p.centre) if p.base else float(p.line.box.bottom)
    return line_y - p.shift[1] * p.xh / CANVAS_XH


def _misplaced(off: list[float | None]) -> set[int]:
    """Letters whose alignment put them far from both neighbours, by off[i], how far letter i stands from
    where the font's advance from letter i - 1 puts it (None where either is unmeasured): more than
    MISPLACED one way from the letter before and the other way from the one after; or, with one
    measured neighbour (not misplaced itself), more than MISPLACED_LAST from it."""
    n = len(off)
    left = [off[i] if i >= 1 else None for i in range(n)]
    right = [off[i + 1] if i + 1 < n else None for i in range(n)]
    out = {i for i in range(n) if left[i] is not None and right[i] is not None
           and abs(left[i]) > MISPLACED and abs(right[i]) > MISPLACED and left[i] * right[i] < 0}
    for i in range(n):
        if i in out:
            continue
        if right[i] is None and left[i] is not None and i - 1 not in out:
            if abs(left[i]) > MISPLACED_LAST:
                out.add(i)
        elif left[i] is None and right[i] is not None and i + 1 not in out:
            if abs(right[i]) > MISPLACED_LAST:
                out.add(i)
    return out


def _set_origins(words: list[list[_Print]], shapes: dict[str, _Shape], spacing: _Spacing) -> None:
    """Each print's glyph origin on the page, from its alignment to its cluster's traced shape, and the
    baseline it stands on, on the book's Glyph: stage 7 sets each letter there. A ligature's later
    letters get none (set with the first). A letter its alignment put far from its neighbours (a thin
    letter aligned onto the next one's stem) goes where the font's advance from a neighbour puts it, on
    its line's baseline."""
    for word in words:
        origins: list[float | None] = []
        for p in word:
            s = shapes.get(p.key)
            if s is None or not s.contours:
                origins.append(None)
                continue
            # the font draws the outline with its leftmost ink at the left bearing: its origin lies that far
            # left of the ink
            origins.append(p.page_x(s.canvas_u(s.x_min - _left_bearing(spacing, p.key))))
        steps = [_advance(shapes, spacing, a.key, b.key) / UPM * a.xh / XHEIGHT_EM
                 if a.key in shapes and shapes[a.key].contours else None for a, b in zip(word, word[1:])]
        off: list[float | None] = [None] * len(word)
        for i in range(1, len(word)):
            if origins[i - 1] is not None and origins[i] is not None and steps[i - 1] is not None:
                off[i] = (origins[i] - origins[i - 1] - steps[i - 1]) / (word[i - 1].xh / XHEIGHT_EM)
        misplaced = _misplaced(off)
        for i in sorted(misplaced):  # left to right, each from a neighbour already in place
            if i >= 1 and origins[i - 1] is not None and steps[i - 1] is not None:
                origins[i] = origins[i - 1] + steps[i - 1]
            elif i + 1 < len(word) and origins[i + 1] is not None and steps[i] is not None:
                origins[i] = origins[i + 1] - steps[i]
            else:
                origins[i] = None
        for i, (p, origin) in enumerate(zip(word, origins)):
            if p.glyphs:
                p.glyphs[0].origin = round(origin, 2) if origin is not None else None
                measured = origin is not None and i not in misplaced
                p.glyphs[0].baseline = round(_print_baseline(p), 2) if measured else None
                p.glyphs[0].variant = int(origin is not None and _is_alt(p.key))
                for g in p.glyphs[1:]:
                    g.origin = g.baseline = None
                    g.variant = 0


def build_font(book: Book, glyphs, style: TextStyle, path: Path, workspace: Workspace,
               family: str = "Cassiodorus", workers: int = 1) -> tuple[int, dict[str, _Shape], _Spacing]:
    """Build the style's font from the book's cut glyphs (a ShapeClusterer's glyphs()); returns the glyph
    count, the traced shapes and the spacing."""
    began = time.monotonic()
    ligatures = _ligatures(book, glyphs, style, workspace, workers)
    log.info("font %s: ligatures %s (%.1f s)", style.id, " ".join(sorted(ligatures)) or "none",
             time.monotonic() - began)
    began = time.monotonic()
    prints, words = _prints(book, glyphs, style, ligatures)
    log.info("font %s: %d prints of %d letters in %d words (%.1f s)", style.id, sum(len(v) for v in prints.values()),
             len(prints), len(words), time.monotonic() - began)
    began = time.monotonic()
    shapes = _average(book, workspace, prints, [p for w in words for p in w], workers)
    log.info("font %s: %d average shapes (%.1f s)", style.id, len(shapes), time.monotonic() - began)
    began = time.monotonic()
    for shape in shapes.values():
        _trace(shape)
    spacing = _spacing(words, shapes)
    count = _write_font(path, family, style.id, shapes, spacing)
    _set_origins(words, shapes, spacing)
    log.info("font %s: traced, spaced and written (%.1f s)", style.id, time.monotonic() - began)
    return count, shapes, spacing


class TracedFonts:
    """FontBuilder: fonts traced from the clusterer's glyphs (see the module docstring)."""

    def __init__(self, clusterer, workers: int = 1):
        self.clusterer = clusterer
        self.workers = workers  # pages read at once

    def build(self, book: Book, style: TextStyle, iteration: int, workspace: Workspace) -> Font:
        glyphs = self.clusterer.glyphs()
        if glyphs is None:
            return Font(f"placeholder-{style.id}", "placeholder", iteration=iteration)
        path = workspace.stage_dir(4, "typography") / "fonts" / f"{style.id}-pass{iteration}.otf"
        count, _, _ = build_font(book, glyphs, style, path, workspace, workers=self.workers)
        log.info("typography: font %s, %d glyphs", path.name, count)
        scripts = Counter(w.script for p in book.pages for r in p.regions for ln in r.lines for w in ln.words
                          if w.script and w.style_id in (None, style.id))
        return Font(f"{style.id}-pass{iteration}", "Cassiodorus", style.id,
                    scripts=[s for s, _ in scripts.most_common(1)], path=workspace.rel(path),
                    glyph_count=count, iteration=iteration)
