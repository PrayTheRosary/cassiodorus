"""Average letter shapes: a book's prints of each letter aligned to less than a pixel and averaged.

Prints are resampled from the gray page onto a common canvas, CANVAS_XH pixels per x-height, the baseline
on a fixed row; font_builder.py describes the whole builder."""

from __future__ import annotations

import functools
import logging
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.core.worker_processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, Box, Line, Page
from .print_agreement import LIKE_SHAPE, NEAR, REACH, Agreement, agree, alone, columns, extent, fit, looks_like
from .shape_sharpening import sharpen, usual_blur, usual_ink

log = logging.getLogger(__name__)


UPM = 1000
XHEIGHT_EM = 0.46  # x-height per em of every font built here; stage 7 sizes text by this same ratio
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
TALL, LOW = frozenset("bdfhkl"), frozenset("gpqy")  # letters with an ascender, and with a descender
CANVAS_XH = 100  # canvas pixels per x-height
CANVAS_EM = CANVAS_XH / XHEIGHT_EM
CANVAS_ABOVE, CANVAS_BELOW = 1.05, 0.40  # canvas extent above and below the baseline, in em
CANVAS_WIDTH = 1.7  # canvas width, in em
MIN_XHEIGHT_SAMPLES = 3  # x-height letters a line needs for its own x-height
REDUCED = 3  # prints are compared and aligned on the canvas reduced this many times
TYPICAL_CUT = 0.3  # a cut this far from its label's usual width (as a share) is not used to seed the mean
KEEP_SHARE = 0.75  # share of the prints showing a letter's shape that are averaged (the best-fitting ones)
CUT_MARGIN = 0.06
LINE_MARGIN = 0.05  # x-heights beyond its line's box a print's ink is taken from
POOL_PRINTS = 100_000  # prints from which worker processes, slow to start, beat threads
KNOWN = 8  # prints that agree, for a letter's shape to be sure enough to know a misread print by
DOUBTED = 60  # prints a letter has at most for them to be looked at that way
AS_WELL = 0.01  # correlation another letter's shape may fit a print worse by, and still be what it shows
AROUND = 50  # canvas pixels beside a letter's cut that are sharpened with it: as far as it may reach over
TELLING = 30  # letters, the commonest, that the scan's blur and ink are measured on
MANY = 20  # prints a letter has at least for the scan's blur to be read from its mean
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
    group: int = 0  # 0: the shape the font takes for this label; 1: another shape under the same label
    fits: bool = True  # it shows that shape, and is no other letter or mark under this label
    averaged: bool = False  # one of the prints the cluster's shape was averaged from
    clipped: bool = False  # a letter inside a ligature
    beside: tuple[str, str] = ("", "")  # the letters before and after it in its word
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
    margin: float = CUT_MARGIN  # x-heights beyond the cut that its pieces may stand in
    level: float = 0.5  # darkness the mean is cut at: half, once its blur is taken out
    own: np.ndarray | None = None  # where ink can be the letter's own, and no neighbour's; None: anywhere

    def canvas_u(self, units: float) -> float:
        return units * CANVAS_EM / UPM + _canvas_size()[0] / 2


def _baseline_row() -> float:
    return CANVAS_ABOVE * CANVAS_EM


def _line_xheights(book: Book) -> dict[int, float]:
    """x-height in page pixels for every text line (by id()): that of its type (Line.x_height, font_loop/type_sizes.py) where
    known, else its own median when it has enough x-height letters, else its region's, else its page's."""
    out: dict[int, float] = {}
    for page in book.pages:
        page_heights: list[int] = []
        regions = []
        for region in page.regions:
            per_line = {id(ln): [ln.x_height or g.box.h for w in ln.words for g in w.glyphs
                                 if g.text in XHEIGHT_LETTERS and g.box.h > 0] for ln in region.lines}
            region_heights = [h for hs in per_line.values() for h in hs]
            page_heights += region_heights
            regions.append((region, per_line, region_heights))
        page_xh = float(np.median(page_heights)) if page_heights else 0.0
        for region, per_line, region_heights in regions:
            region_xh = float(np.median(region_heights)) if len(region_heights) >= MIN_XHEIGHT_SAMPLES else page_xh
            for ln in region.lines:
                hs = per_line[id(ln)]
                out[id(ln)] = ln.x_height or (float(np.median(hs)) if len(hs) >= MIN_XHEIGHT_SAMPLES else region_xh)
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


@functools.cache
def _reduced_size() -> tuple[int, int]:
    """The canvas reduced about REDUCED times. Prints are aligned on it, their noise and wear smoothed away: line ink
    IoU was 0.02 to 0.03 better than with prints aligned at full resolution, in a tenth of the time."""
    width, height = _canvas_size()
    return width // REDUCED, height // REDUCED


def _reduction() -> np.ndarray:
    """Canvas pixels, across and down, per pixel of the reduced canvas."""
    return np.array(_canvas_size()) / _reduced_size()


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
        gray = cv2.imread(str(workspace.to_absolute(rel)), cv2.IMREAD_GRAYSCALE) if rel else None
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
    """What prints are aligned to: each label's shapes on the reduced canvas, each with the columns that count."""

    shapes: dict[str, list[tuple[np.ndarray, tuple[int, int]]]]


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


def _align_page(sheet: _Sheet, targets: _Targets) -> list[tuple[int, float, float]] | None:
    """Which of its label's shapes each print shows, and its shift onto that. None without the image."""
    gray = cv2.imread(sheet.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    across, down = _reduction()
    out = []
    for row, p in zip(sheet.prints, sheet.unpack()):
        small = _warp(gray, p, sheet.levels[row[0]], _reduced_size())
        # a cut that is not of the usual width took in a neighbour, or missed part of the letter
        found = [fit(small, shape, columns_, NEAR if row[5] else REACH) for shape, columns_ in targets.shapes[p.label]]
        best = max(range(len(found)), key=lambda i: found[i][2])
        out.append((best, found[best][0] * across, found[best][1] * down))
    return out


_targets: _Targets | None = None  # what an aligning process was started with


def _share_targets(targets: _Targets) -> None:
    global _targets
    _targets = targets


def _align_job(sheet: _Sheet) -> list[tuple[int, float, float]] | None:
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


def _cut_columns(ps: list[_Print]) -> np.ndarray:
    """The columns of the reduced canvas that each print's cut covers, once the print is centred."""
    half = _canvas_size()[0] / 2
    return np.array([[(x - p.centre) * CANVAS_XH / p.xh + half for x in (p.x0, p.x1)] for p in ps]) / _reduction()[0]


def _agree(ps: list[_Print], crops: np.ndarray, strange: np.ndarray | None = None, **more) -> Agreement:
    """Sort out a label's prints, drawn on the reduced canvas: each gets its shape, its shift onto it and its score."""
    across, down = _reduction()
    typical = {id(p) for p in _typical_cuts(ps)}
    # capitals and small capitals: the letter's own shape is the capital of running text
    prefer = np.array([p.in_mixed_case for p in ps]) if ps[0].label.isupper() else None
    found = agree(crops, _cut_columns(ps), np.array([id(p) in typical for p in ps]), prefer, strange,
                  beside=[p.beside for p in ps], **more)
    if len(ps[0].label) > 1:  # a ligature has no second shape in the font
        del found.shapes[1:], found.spans[1:]
    for p, group, shift, score in zip(ps, found.group, found.shift, found.score):
        p.fits = 0 <= group < len(found.shapes)
        p.group = int(group) if p.fits else 0
        p.shift, p.score = (float(shift[0] * across), float(shift[1] * down)), float(score)
    return found


def _same_letter(a: str, b: str) -> bool:
    """Whether two characters are one letter but for case and accents."""
    return unicodedata.normalize("NFD", a)[0].lower() == unicodedata.normalize("NFD", b)[0].lower()


def _heights(image: np.ndarray, across: tuple[int, int]) -> tuple[float, float]:
    """How high above the baseline a print's ink, drawn on the reduced canvas, reaches and starts, in x-heights."""
    top, bottom = extent(image, across)
    base, down = _baseline_row(), _reduction()[1]
    return (base - top * down) / CANVAS_XH, (base - bottom * down) / CANVAS_XH


def _stands_wrong(label: str, top: float, foot: float, deep: bool) -> bool:
    """Whether ink from `foot` to `top` (x-heights above the baseline) cannot be this letter: a capital as low as an x,
    an h without its ascender, a mark that floats above the line. `deep`: the type is one whose h reaches below it."""
    if label.isupper():
        return top < 1.15 or foot > 0.2 or (foot < -0.2 and not deep and label not in "JQ")
    if label in TALL:
        return top < 1.2 or foot > 0.2
    if label in XHEIGHT_LETTERS:
        return not 0.75 < top < 1.25 or foot > 0.2 or (foot < -0.2 and not deep)
    return label in LOW and foot > -0.12


def _sort_out(prints: dict[str, list[_Print]], crops: dict[str, np.ndarray]) -> dict[str, Agreement]:
    """Each label's shapes. Of a rare letter's few prints most may be other letters read wrongly, or marks, which agree
    on nothing or, worse, on the wrong shape. The letters the book has many of tell which: prints that pass for one of
    them, or do not stand as the letter must, are then left out."""
    found = {label: _agree(ps, crops[label]) for label, ps in prints.items() if len(ps) >= KNOWN}
    known = {label: (*alone(a.shapes[0], a.spans[0]), a.bar()) for label, a in found.items()
             if a.members() >= KNOWN and len(label) == 1}
    floor = float(np.percentile([bar for *_, bar in known.values()], 20)) if known else LIKE_SHAPE[0]
    deep = "h" in known and _heights(*known["h"][:2])[1] < -0.15
    for label, ps in prints.items():
        if label in known or len(label) > 1 and label in found:
            continue
        found[label] = _agree(ps, crops[label], floor=floor)
        if not 1 < len(ps) <= DOUBTED:
            continue
        others = [a for other, a in known.items() if not _same_letter(label, other)]
        # prints that agree among themselves are misread ones only where they fit the other letter as well as each other
        own = found[label].score if found[label].members() >= 3 else np.zeros(len(ps))
        strange = np.array([_stands_wrong(label, *_heights(crop, columns(span, crop.shape[1])), deep)
                            or looks_like(crop, span, others, least - AS_WELL)
                            for crop, span, least in zip(crops[label], _cut_columns(ps), own)])
        if strange.any() and not strange.all():
            found[label] = _agree(ps, crops[label], strange, floor=floor)
    return found


def _average(book: Book, workspace: Workspace, prints: dict[str, list[_Print]],
             every: list[_Print], workers: int = 1) -> dict[str, _Shape]:
    """Each cluster's aligned mean on the canvas. Every print gets its centre, alignment and shape; the sampled ones
    their score."""
    width, height = _canvas_size()
    sampled: dict[int, list[_Print]] = defaultdict(list)
    for ps in prints.values():
        for p in ps:
            sampled[p.page].append(p)
    everyone: dict[int, list[_Print]] = defaultdict(list)
    images = {page.index: str(workspace.to_absolute(rel)) for page in book.pages
              if (rel := page.images.gray or page.images.master)}
    seen: set[int] = set()
    for p in [*every, *(p for ps in prints.values() for p in ps)]:  # letters cut from ligatures are in no word
        if id(p) not in seen:
            seen.add(id(p))
            everyone[p.page].append(p)
    levels: dict[int, tuple[float, float]] = {}
    pages = [n for n in images if n in everyone]
    count = sum(map(len, everyone.values()))

    # pass 1: every print's centre
    results = _on_sheets(_centre_page, (_sheet(images[n], everyone[n]) for n in pages), count, workers)
    for n, result in zip(pages, _progress(results, len(pages), "averaging: centring prints")):
        if result is not None:
            for p, at in zip(everyone[n], result[1]):
                p.centre = at
            order = dict.fromkeys((id(p.line), id(p.base), p.xh) for p in everyone[n])
            levels.update(zip((line for line, _, _ in order), result[0]))

    # pass 2: the sampled prints drawn small, and sorted out label by label: which show the same shape, and where
    small = _reduced_size()
    crops = {label: np.zeros((len(ps), small[1], small[0]), np.uint8) for label, ps in prints.items()}
    place = {id(p): (label, i) for label, ps in prints.items() for i, p in enumerate(ps)}

    def draw(page: Page, gray: np.ndarray) -> bool:
        for p in sampled[page.index]:
            label, i = place[id(p)]
            crops[label][i] = np.rint(_warp(gray, p, levels[id(p.line)], small) * 255)
        return True

    for _ in _by_page(book, workspace, set(sampled), draw, workers, "averaging: drawing prints"):
        pass
    found = _sort_out(prints, crops)
    crops.clear()

    # pass 3: every other print laid on its letter's shapes: the spacing measures each word from its letters' places
    targets = _Targets({label: [(shape, columns(span, small[0])) for shape, span in zip(a.shapes, a.spans)]
                        for label, a in found.items()})
    typical = {id(p) for ps in _by_label(everyone, prints).values() for p in _typical_cuts(ps)}

    def others(n: int) -> list[_Print]:
        return [p for p in everyone[n] if p.label in found and id(p.line) in levels and id(p) not in place]

    sheets = (_sheet(images[n], others(n), levels, typical) for n in pages)
    results = _on_sheets(_align_page, sheets, count, workers, targets)
    for n, result in zip(pages, _progress(results, len(pages), "averaging: aligning prints")):
        for p, (group, dx, dy) in zip(others(n), result or ()):
            p.group, p.shift = group, (dx, dy)

    # pass 4: each shape averaged from the prints that fit it best
    cutoff = {}
    for label, ps in prints.items():
        for key in {p.key for p in ps}:
            scores = sorted(p.score for p in ps if p.fits and p.key == key)
            cutoff[key] = scores[int((1 - KEEP_SHARE) * len(scores))] if len(scores) >= 4 else -1.0
    sums = {key: np.zeros((height, width), np.float64) for key in cutoff}
    counts = {key: 0 for key in cutoff}

    def average(page: Page, gray: np.ndarray):
        part_sums: dict[str, np.ndarray] = {}
        part_counts: dict[str, int] = defaultdict(int)
        for p in sampled[page.index]:
            if p.fits and p.score >= cutoff[p.key]:
                img = _warp(gray, p, levels[id(p.line)])
                part_sums[p.key] = part_sums[p.key] + img if p.key in part_sums else img.astype(np.float64)
                part_counts[p.key] += 1
                p.averaged = True
        return part_sums, part_counts

    for _, part in _by_page(book, workspace, set(sampled), average, workers, "averaging: summing prints"):
        _add(sums, counts, part)
    finals = {key: (sums[key] / counts[key]).astype(np.float32) for key in sums if counts[key]}

    # where each letter's cut lies in its mean, and the part of the mean around it
    clipped = {label: len(label) == 1 and any(p.clipped for p in ps) for label, ps in prints.items()}
    cuts, around = {}, {}
    for key in finals:
        mine = [p for p in prints[key[0] if _is_alt(key) else key] if p.averaged and p.key == key]
        ends = np.array([[(x - p.centre) * CANVAS_XH / p.xh + width / 2 + p.shift[0] for x in (p.x0, p.x1)]
                         for p in mine])
        cuts[key] = tuple(np.median(ends, axis=0).tolist())
        around[key] = slice(max(int(cuts[key][0]) - AROUND, 0), max(int(cuts[key][1]) + AROUND, 1))

    # every letter has the scan's blur: taken out, its edge is at half of solid ink's darkness (shape_sharpening.py)
    often = [key for key in sorted(finals, key=lambda key: -counts[key]) if len(key) == 1 and key.isalpha()]
    often = [finals[key][:, around[key]] for key in often[:TELLING] if counts[key] >= MANY]
    often = often or [finals[key][:, around[key]] for key in finals]
    blur = usual_blur(often)
    ink = usual_ink(often, blur)
    shapes = {}
    for key, mean in finals.items():
        ps, part = prints[key[0] if _is_alt(key) else key], mean[:, around[key]]
        letter = np.zeros_like(mean)
        letter[:, around[key]] = sharpen(part, blur, ink)
        own = found[key[0] if _is_alt(key) else key].own[int(_is_alt(key))].astype(np.float32)
        own = cv2.resize(own, (width, height), interpolation=cv2.INTER_LINEAR) >= 0.5
        groups = (sum(p.group == 0 for p in ps), sum(p.group == 1 for p in ps))
        shapes[key] = _Shape(key, letter, counts[key], cuts[key], groups=groups, clip=clipped.get(key, False),
                             own=own)
    log.info("font loop: %d shapes sharpened by %.1f canvas pixels, solid ink %.2f", len(shapes), blur, ink)
    return shapes


def _is_alt(key: str) -> bool:
    return len(key) == 1 + len(ALT) and key.endswith(ALT)
