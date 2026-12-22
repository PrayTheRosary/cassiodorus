"""Average letter shapes: a book's prints of each letter aligned to less than a pixel and averaged.

Prints are resampled from the gray page onto a common canvas, CANVAS_XH pixels per x-height, the baseline
on a fixed row; fonts.py describes the whole builder."""

from __future__ import annotations

import functools
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.core.processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, Box, Line, Page

log = logging.getLogger(__name__)


UPM = 1000
XHEIGHT_EM = 0.46  # x-height per em of every font built here; stage 7 sizes text by this same ratio
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
CANVAS_XH = 100  # canvas pixels per x-height
CANVAS_EM = CANVAS_XH / XHEIGHT_EM
CANVAS_ABOVE, CANVAS_BELOW = 1.05, 0.40  # canvas extent above and below the baseline, in em
CANVAS_WIDTH = 1.7  # canvas width, in em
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
POOL_PRINTS = 100_000  # prints from which worker processes, slow to start, beat threads
THUMB = 4  # thumbnails for splitting clusters: canvas reduced this many times
SPLIT_MIN = 3  # prints each shape needs before a cluster is split...
SPLIT_SHARE = 0.1  # ...and this share of the cluster's prints...
SPLIT_DISTANCE = 1.0  # ...and the two shapes' distance, against their spread
ALT = ".alt"  # a shape key's suffix: the label's second shape (small capitals among capitals)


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


def _darkness(gray: np.ndarray, box: Box) -> tuple[float, float]:
    """Paper and ink gray levels in a line's box."""
    band = gray[max(box.y, 0):box.bottom, max(box.x, 0):box.right]
    if band.size == 0:
        return 255.0, 0.0
    paper, ink = np.percentile(band, 90), np.percentile(band, 2)
    return float(paper), float(min(ink, paper - 32))


@functools.lru_cache(maxsize=4096)
def _darkness_table(levels: tuple[float, float]) -> np.ndarray:
    """Darkness (0 paper .. 1 ink) of each gray value, for a line's paper and ink levels."""
    paper, ink = levels
    return np.clip((paper - np.arange(256, dtype=np.float32)) / (paper - ink), 0.0, 1.0).astype(np.float32)


def _warp(gray: np.ndarray, p: _Print, levels: tuple[float, float], size: tuple[int, int] | None = None
          ) -> np.ndarray:
    """The print resampled onto the canvas as darkness (0 paper .. 1 ink), its centre on the canvas's
    middle column and its baseline on the baseline row, shifted by p.shift; paper beyond its line's box.
    With a size, onto the canvas drawn at that many pixels."""
    centre = p.centre
    width, height = _canvas_size()
    w, h = size or (width, height)
    fx, fy = width / w, height / h  # canvas pixels per pixel drawn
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
    t = np.array([centre, y0]) - a @ np.array([u0, v0]) + a @ np.array([0.5 * fx, 0.5 * fy]) - 0.5
    m = np.hstack([a * (fx, fy), t[:, None]]).astype(np.float64)
    warped = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    # rows beyond the print's line box hold the lines above and below: paper (their ink, averaged over
    # many prints, makes a faint band that a low cut turns into a bar)
    margin = LINE_MARGIN * CANVAS_XH
    top = int(np.floor((v0 + (p.line.box.y - y0) * s - margin) / fy))
    bottom = int(np.ceil((v0 + (p.line.box.bottom - y0) * s + margin) / fy))
    if top > 0:
        warped[:top] = 255
    if bottom < h:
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


def _phase_shift(half_mean: np.ndarray, half_img: np.ndarray) -> tuple[float, float]:
    """Canvas shift that moves a print onto a mean, both reduced: the mean by _half, the print drawn at that
    size (on its full canvas and then reduced, 95% of prints come out within 0.5% of an x-height of the same
    place, in 2.5 times the time). (OpenCV gives the print's offset from the mean: the opposite.)"""
    (dx, dy), _ = cv2.phaseCorrelate(half_mean, half_img, _window(half_mean.shape))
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


def _template(mean: np.ndarray, span: tuple[int, int]) -> tuple[np.ndarray, int]:
    """The mean's glyph columns with a margin, and the first of them."""
    margin = int(CUT_MARGIN * CANVAS_XH)
    lo, hi = max(span[0] - margin, 0), min(span[1] + margin, mean.shape[1])
    return mean[:, lo:hi].astype(np.float32), lo


def _coarse_shift(template: np.ndarray, lo: int, img: np.ndarray) -> float:
    """Horizontal canvas shift that puts the print's glyph where the mean has it: the mean's glyph
    columns (_template) matched along the print within SEARCH x-heights."""
    reach, hi = int(SEARCH * CANVAS_XH), lo + template.shape[1]
    a, b = max(lo - reach, 0), min(hi + reach, img.shape[1])
    if hi - lo < 2 or template.std() == 0:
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


@dataclass
class _Sheet:
    """A page's prints as a worker process gets them: without the words and glyphs that hang on their lines."""

    image: str  # its gray image
    lines: list[tuple[Box, Baseline | None, float]]  # each line's box, baseline and x-height
    prints: list[tuple[int, str, int, int, float, bool]]  # line, label, cut, centre; is its cut of the usual width
    levels: list[tuple[float, float]]  # each line's paper and ink, once measured

    def unpack(self) -> list[_Print]:
        lines = [Line("", box, []) for box, _, _ in self.lines]
        return [_Print(0, lines[n], label, x0, x1, self.lines[n][2], False, self.lines[n][1], centre=centre)
                for n, label, x0, x1, centre, _ in self.prints]


@dataclass
class _Targets:
    """What prints are aligned to: each label's mean reduced (_half), and its glyph columns (_template)."""

    halves: dict[str, np.ndarray]
    templates: dict[str, tuple[np.ndarray, int]]


def _sheet(image: str, prints: list[_Print], levels: dict[int, tuple[float, float]] | None = None,
           typical: set[int] | None = None) -> _Sheet:
    """The page's prints packed for a worker; `levels` by id() of the line, `typical` cuts by id() of the print."""
    lines: dict[tuple, int] = {}
    rows, packed = [], []
    for p in prints:
        key = (id(p.line), id(p.base), p.xh)
        if key not in lines:
            lines[key] = len(rows)
            rows.append((p.line.box, p.base, p.xh))
        packed.append((lines[key], p.label, p.x0, p.x1, p.centre, typical is None or id(p) in typical))
    return _Sheet(image, rows, packed, [levels[line] for line, _, _ in lines] if levels is not None else [])


def _centre_page(sheet: _Sheet) -> tuple[list[tuple[float, float]], list[float]] | None:
    """The paper and ink of each of the page's lines, and each print's centre. None without the image."""
    gray = cv2.imread(sheet.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    levels = [_darkness(gray, box) for box, _, _ in sheet.lines]
    return levels, [_centroid(gray, p, levels[row[0]]) for row, p in zip(sheet.prints, sheet.unpack())]


def _align_page(sheet: _Sheet, targets: _Targets) -> list[tuple[float, float]] | None:
    """Each print's shift onto its label's mean. None without the image."""
    gray = cv2.imread(sheet.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    prints = sheet.unpack()
    for row, p in zip(sheet.prints, prints):
        levels = sheet.levels[row[0]]
        if not row[5]:  # centred on a cut that took in a neighbour, or missed part of it
            p.shift = (_coarse_shift(*targets.templates[p.label], _warp(gray, p, levels)), 0.0)
        dx, dy = _phase_shift(targets.halves[p.label], _warp(gray, p, levels, _reduced_size()))
        p.shift = (p.shift[0] + dx, dy)
    return [p.shift for p in prints]


_targets: _Targets | None = None  # what an aligning process was started with


def _share_targets(targets: _Targets) -> None:
    global _targets
    _targets = targets


def _align_job(sheet: _Sheet) -> list[tuple[float, float]] | None:
    return _align_page(sheet, _targets)


def _share_nothing() -> None:
    pass


def _on_sheets(work, sheets, count: int, workers: int, *targets: _Targets):
    """work(sheet, *targets) for each sheet, in order; `count`: how many prints they hold. Centring and aligning
    take many small steps that hold Python's lock, so a large book's pages are shared among processes; for a
    few prints, reading their pages is most of the work, and threads do that as well."""
    if workers > 1 and count >= POOL_PRINTS:
        job, share = (_align_job, _share_targets) if targets else (work, _share_nothing)
        with process_pool(workers, share, *targets) as pool:
            yield from in_order(pool, job, sheets, 2 * workers)
    elif workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from in_order(pool, lambda sheet: work(sheet, *targets), sheets, 2 * workers)
    else:
        yield from (work(sheet, *targets) for sheet in sheets)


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
    images = {page.index: str(workspace.abs(rel)) for page in book.pages
              if (rel := page.images.gray or page.images.master)}
    seen: set[int] = set()
    for p in [*every, *(p for ps in prints.values() for p in ps)]:  # letters cut from ligatures are in no word
        if id(p) not in seen:
            seen.add(id(p))
            everyone[p.page].append(p)
    levels: dict[int, tuple[float, float]] = {}
    sums = {label: np.zeros((height, width), np.float64) for label in prints}
    counts = {label: 0 for label in prints}
    reliable = {id(p) for ps in prints.values() for p in _typical_cuts(ps)}

    pages = [n for n in images if n in everyone]
    count = sum(map(len, everyone.values()))

    # pass 1: every print's centre; the sampled ones whose cut is of the usual width averaged, centred
    results = _on_sheets(_centre_page, (_sheet(images[n], everyone[n]) for n in pages), count, workers)
    for n, result in zip(pages, _progress(results, len(pages), "averaging: centring prints")):
        if result is not None:
            for p, at in zip(everyone[n], result[1]):
                p.centre = at
            order = dict.fromkeys((id(p.line), id(p.base), p.xh) for p in everyone[n])
            levels.update(zip((line for line, _, _ in order), result[0]))

    def seed(page: Page, gray: np.ndarray):
        part_sums: dict[str, np.ndarray] = {}
        part_counts: dict[str, int] = defaultdict(int)
        for p in sampled[page.index]:
            if id(p) in reliable:
                img = _warp(gray, p, levels[id(p.line)])
                part_sums[p.label] = part_sums[p.label] + img if p.label in part_sums else img.astype(np.float64)
                part_counts[p.label] += 1
        return part_sums, part_counts

    for _, part in _by_page(book, workspace, set(sampled), seed, workers, "averaging: summing first means"):
        _add(sums, counts, part)
    means = {label: sums[label] / max(counts[label], 1) for label in prints}
    supports = {label: _support(mean) for label, mean in means.items()}
    targets = _Targets({label: _half(mean) for label, mean in means.items()},
                       {label: _template(means[label], _canvas_span([p for p in ps if id(p) in reliable]))
                        for label, ps in prints.items()})
    # pass 2: find each print with an unusual cut in its cluster's mean; align all finely (every print,
    # sampled or not: the spacing measures every word from its letters' positions); score the sampled
    small = (width // THUMB, height // THUMB)
    is_sampled = {id(p) for ps in prints.values() for p in ps}
    typical = {id(p) for ps in _by_label(everyone, prints).values() for p in _typical_cuts(ps)}

    def aligned(n: int) -> list[_Print]:
        return [p for p in everyone[n] if p.label in means and id(p.line) in levels]

    def score(page: Page, gray: np.ndarray):
        for p in sampled[page.index]:
            img = _warp(gray, p, levels[id(p.line)])
            p.score = _correlation(means[p.label], img)
            p.thumb = cv2.resize(img, small, interpolation=cv2.INTER_AREA)
        return True

    sheets = (_sheet(images[n], aligned(n), levels, typical) for n in pages)
    results = _on_sheets(_align_page, sheets, count, workers, targets)
    for n, result in zip(pages, _progress(results, len(pages), "averaging: aligning prints")):
        for p, shift in zip(aligned(n), result or ()):
            p.shift = shift
    for _ in _by_page(book, workspace, set(sampled), score, workers, "averaging: scoring prints"):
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

    drawn = set(sampled) | {page for page, ps in unsampled.items() if ps}
    for _, (part, part_areas) in _by_page(book, workspace, drawn, average, workers, "averaging: summing prints"):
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


def _is_alt(key: str) -> bool:
    return len(key) == 1 + len(ALT) and key.endswith(ALT)
