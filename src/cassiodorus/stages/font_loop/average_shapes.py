"""Average letter shapes: a book's prints of each letter aligned to less than a pixel and averaged.

Prints are resampled from the gray page onto a common canvas, CANVAS_XHEIGHT_PX pixels per x-height, the baseline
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

from cassiodorus.shared.core.worker_processes import run_in_order, create_process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, Box, Line, Page
from .print_agreement import (
    MIN_MAX_SCORE_BAR,
    MAX_SHIFT_X_TRUSTED_PX,
    MAX_SHIFT_X_UNTRUSTED_PX,
    PrintAgreement,
    find_agreement,
    isolate_cut,
    find_compared_columns,
    find_ink_rows,
    fit_print,
    is_like_other_letter,
)
from .shape_sharpening import sharpen, measure_usual_blur, measure_usual_ink

log = logging.getLogger(__name__)


UNITS_PER_EM = 1000
XHEIGHT_EM = 0.46  # x-height per em of every font built here; stage 7 sizes text by this same ratio
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
# letters with an ascender, and with a descender
ASCENDER_LETTERS, DESCENDER_LETTERS = frozenset("bdfhkl"), frozenset("gpqy")
CANVAS_XHEIGHT_PX = 100  # canvas pixels per x-height
CANVAS_EM_PX = CANVAS_XHEIGHT_PX / XHEIGHT_EM
CANVAS_ABOVE_BASELINE_EM, CANVAS_BELOW_BASELINE_EM = 1.05, 0.40  # canvas extent above and below the baseline, in em
CANVAS_WIDTH_EM = 1.7  # canvas width, in em
MIN_XHEIGHT_SAMPLES = 3  # x-height letters a line needs for its own x-height
CANVAS_REDUCTION_FACTOR = 3  # prints are compared and aligned on the canvas reduced this many times
# a cut this far from its label's usual width (as a share) is not used to seed the mean
MAX_CUT_WIDTH_DEVIATION_SHARE = 0.3
AVERAGED_PRINTS_SHARE = 0.75  # share of the prints showing a letter's shape that are averaged (the best-fitting ones)
CUT_MARGIN_X_HEIGHTS = 0.06
LINE_MARGIN_X_HEIGHTS = 0.05  # x-heights beyond its line's box a print's ink is taken from
MIN_PRINTS_FOR_PROCESSES = 100_000  # prints from which worker processes, slow to start, beat threads
MIN_PRINTS_FOR_KNOWN_SHAPE = 8  # prints that agree, for a letter's shape to be sure enough to know a misread print by
MAX_PRINTS_FOR_MISREAD_CHECK = 60  # prints a letter has at most for them to be looked at that way
# correlation another letter's shape may fit a print worse by, and still be what it shows
OTHER_LETTER_SCORE_TOLERANCE = 0.01
SHARPENED_MARGIN_PX = 50  # canvas pixels beside a letter's cut that are sharpened with it: as far as it may reach over
MAX_LETTERS_FOR_BLUR = 30  # letters, the commonest, that the scan's blur and ink are measured on
MIN_PRINTS_FOR_BLUR = 20  # prints a letter has at least for the scan's blur to be read from its mean
ALTERNATE_SUFFIX = ".alt"  # a shape key's suffix: the label's second shape (small capitals among capitals)


PROGRESS_INTERVAL_SECONDS = 30.0  # seconds between progress lines of a long walk over the pages


_shared_targets: _AlignmentTargets | None = None  # what an aligning process was started with


@dataclass
class _Print:
    """One printed instance of a glyph, located on its page."""

    page: int
    line: Line
    label: str
    x0: int  # the glyph's cut, in page pixels
    x1: int
    xh: float  # its line's x-height, in page pixels
    is_in_mixed_case: bool  # its word has both capitals and lowercase letters
    base: Baseline | None  # where its line's letters stand (model.ink_baseline)
    center_x: float = 0.0  # ink centroid inside the cut, in page pixel edges: the canvas's middle column
    shift: tuple[float, float] = (0.0, 0.0)  # alignment to its cluster's mean, in canvas pixels
    score: float = 0.0  # correlation with its cluster's mean once aligned
    group: int = 0  # 0: the shape the font takes for this label; 1: another shape under the same label
    fits: bool = True  # it shows that shape, and is no other letter or mark under this label
    is_averaged: bool = False  # one of the prints the cluster's shape was averaged from
    is_clipped: bool = False  # a letter inside a ligature
    beside: tuple[str, str] = ("", "")  # the letters before and after it in its word
    glyphs: tuple = ()  # the book's Glyph records it prints (a ligature's: each of its letters')

    @property
    def key(self) -> str:
        """The shape this print is set with: its label's, or its label's second shape."""
        return self.label + ALTERNATE_SUFFIX if self.group == 1 else self.label

    def to_page_x(self, canvas_u: float) -> float:
        """Page x of a canvas column, for this print's placement (the baseline's slope ignored)."""
        width, _ = _compute_canvas_size()
        return self.center_x + (canvas_u - width / 2 - self.shift[0]) * self.xh / CANVAS_XHEIGHT_PX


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
    margin: float = CUT_MARGIN_X_HEIGHTS  # x-heights beyond the cut that its pieces may stand in
    level: float = 0.5  # darkness the mean is cut at: half, once its blur is taken out
    own_area: np.ndarray | None = None  # where ink can be the letter's own, and no neighbour's; None: anywhere

    def to_canvas_u(self, units: float) -> float:
        return units * CANVAS_EM_PX / UNITS_PER_EM + _compute_canvas_size()[0] / 2


@dataclass
class _PrintSheet:
    """A page's prints as a worker process gets them: without the words and glyphs that hang on their lines."""

    image: str  # its gray image
    lines: list[tuple[Box, Baseline | None, float]]  # each line's box, baseline and x-height
    prints: list[tuple[int, str, int, int, float, bool]]  # line, label, cut, centre; is its cut of the usual width
    levels: list[tuple[float, float]]  # each line's paper and ink, once measured

    def unpack(self) -> list[_Print]:
        lines = [Line("", box, []) for box, _, _ in self.lines]
        return [_Print(0, lines[n], label, x0, x1, self.lines[n][2], False, self.lines[n][1], center_x=centre)
                for n, label, x0, x1, centre, _ in self.prints]


@dataclass
class _AlignmentTargets:
    """What prints are aligned to: each label's shapes on the reduced canvas, each with the columns that count."""

    shapes: dict[str, list[tuple[np.ndarray, tuple[int, int]]]]


def _measure_line_xheights(book: Book) -> dict[int, float]:
    """x-height in page pixels for every text line (by id()): that of its type (Line.x_height, font_loop/type_sizes.py)
    where known, else its own median when it has enough x-height letters, else its region's, else its page's."""
    xheights: dict[int, float] = {}
    for page in book.pages:
        page_heights: list[int] = []
        regions = []
        for region in page.regions:
            heights_by_line = {id(ln): [ln.x_height or g.box.h for w in ln.words for g in w.glyphs
                                        if g.text in XHEIGHT_LETTERS and g.box.h > 0] for ln in region.lines}
            region_heights = [h for hs in heights_by_line.values() for h in hs]
            page_heights += region_heights
            regions.append((region, heights_by_line, region_heights))
        page_xheight = float(np.median(page_heights)) if page_heights else 0.0
        for region, heights_by_line, region_heights in regions:
            region_xheight = (float(np.median(region_heights))
                              if len(region_heights) >= MIN_XHEIGHT_SAMPLES else page_xheight)
            for line in region.lines:
                line_heights = heights_by_line[id(line)]
                xheights[id(line)] = (line.x_height or (float(np.median(line_heights))
                                                        if len(line_heights) >= MIN_XHEIGHT_SAMPLES
                                                        else region_xheight))
    return xheights


def _average_prints(book: Book, workspace: Workspace, prints: dict[str, list[_Print]],
                    all_prints: list[_Print], workers: int = 1) -> dict[str, _Shape]:
    """Each cluster's aligned mean on the canvas. Every print gets its centre, alignment and shape; the sampled ones
    their score."""
    width, height = _compute_canvas_size()
    sampled_by_page: dict[int, list[_Print]] = defaultdict(list)
    for label_prints in prints.values():
        for print_ in label_prints:
            sampled_by_page[print_.page].append(print_)
    prints_by_page: dict[int, list[_Print]] = defaultdict(list)
    image_paths = {page.index: str(workspace.to_absolute(image_path)) for page in book.pages
                   if (image_path := page.images.gray or page.images.master)}
    seen: set[int] = set()
    for print_ in [*all_prints, *(p for ps in prints.values()
                                  for p in ps)]:  # letters cut from ligatures are in no word
        if id(print_) not in seen:
            seen.add(id(print_))
            prints_by_page[print_.page].append(print_)
    levels: dict[int, tuple[float, float]] = {}
    page_idxs = [n for n in image_paths if n in prints_by_page]
    print_count = sum(map(len, prints_by_page.values()))

    # pass 1: every print's centre
    results = _run_on_sheets(_center_page, (_pack_sheet(image_paths[n], prints_by_page[n]) for n in page_idxs),
                             print_count, workers)
    for page_idx, result in zip(page_idxs, _log_progress(results, len(page_idxs), "averaging: centring prints")):
        if result is not None:
            for print_, center_x in zip(prints_by_page[page_idx], result[1]):
                print_.center_x = center_x
            line_keys = dict.fromkeys((id(p.line), id(p.base), p.xh) for p in prints_by_page[page_idx])
            levels.update(zip((line for line, _, _ in line_keys), result[0]))

    # pass 2: the sampled prints drawn small, and sorted out label by label: which show the same shape, and where
    reduced_size = _compute_reduced_size()
    crops = {label: np.zeros((len(ps), reduced_size[1], reduced_size[0]), np.uint8) for label, ps in prints.items()}
    sample_places = {id(p): (label, i) for label, ps in prints.items() for i, p in enumerate(ps)}

    def draw_crops(page: Page, gray: np.ndarray) -> bool:
        for print_ in sampled_by_page[page.index]:
            label, sample_idx = sample_places[id(print_)]
            crops[label][sample_idx] = np.rint(_draw_on_canvas(gray, print_, levels[id(print_.line)],
                                                               reduced_size) * 255)
        return True

    for _ in _walk_pages_with_progress(book, workspace, set(sampled_by_page), draw_crops, workers,
                                       "averaging: drawing prints"):
        pass
    agreements = _find_all_agreements(prints, crops)
    crops.clear()

    # pass 3: every other print laid on its letter's shapes: the spacing measures each word from its letters' places
    targets = _AlignmentTargets({label: [(shape, find_compared_columns(span, reduced_size[0]))
                                         for shape, span in zip(a.shapes, a.spans)]
                                 for label, a in agreements.items()})
    typical_ids = {id(p) for ps in _group_by_label(prints_by_page, prints).values() for p in _select_typical_cuts(ps)}

    def find_unsampled(page_idx: int) -> list[_Print]:
        return [p for p in prints_by_page[page_idx] if p.label in agreements and id(p.line) in levels
                and id(p) not in sample_places]

    sheets = (_pack_sheet(image_paths[n], find_unsampled(n), levels, typical_ids) for n in page_idxs)
    results = _run_on_sheets(_align_page, sheets, print_count, workers, targets)
    for page_idx, result in zip(page_idxs, _log_progress(results, len(page_idxs), "averaging: aligning prints")):
        for print_, (group, dx, dy) in zip(find_unsampled(page_idx), result or ()):
            print_.group, print_.shift = group, (dx, dy)

    # pass 4: each shape averaged from the prints that fit it best
    min_scores = {}
    for label, label_prints in prints.items():
        for key in {p.key for p in label_prints}:
            scores = sorted(p.score for p in label_prints if p.fits and p.key == key)
            min_scores[key] = scores[int((1 - AVERAGED_PRINTS_SHARE) * len(scores))] if len(scores) >= 4 else -1.0
    sums = {key: np.zeros((height, width), np.float64) for key in min_scores}
    counts = {key: 0 for key in min_scores}

    def sum_page(page: Page, gray: np.ndarray):
        part_sums: dict[str, np.ndarray] = {}
        part_counts: dict[str, int] = defaultdict(int)
        for print_ in sampled_by_page[page.index]:
            if print_.fits and print_.score >= min_scores[print_.key]:
                drawn = _draw_on_canvas(gray, print_, levels[id(print_.line)])
                part_sums[print_.key] = (part_sums[print_.key] + drawn
                                         if print_.key in part_sums else drawn.astype(np.float64))
                part_counts[print_.key] += 1
                print_.is_averaged = True
        return part_sums, part_counts

    for _, part in _walk_pages_with_progress(book, workspace, set(sampled_by_page), sum_page, workers,
                                             "averaging: summing prints"):
        _add_to_sums(sums, counts, part)
    means = {key: (sums[key] / counts[key]).astype(np.float32) for key in sums if counts[key]}

    # where each letter's cut lies in its mean, and the part of the mean around it
    clipped = {label: len(label) == 1 and any(p.is_clipped for p in ps) for label, ps in prints.items()}
    cuts, sharpened_columns = {}, {}
    for key in means:
        shape_prints = [p for p in prints[key[0] if _is_alternate(key) else key] if p.is_averaged and p.key == key]
        cut_ends = np.array([[(x - p.center_x) * CANVAS_XHEIGHT_PX / p.xh + width / 2 + p.shift[0]
                              for x in (p.x0, p.x1)]
                             for p in shape_prints])
        cuts[key] = tuple(np.median(cut_ends, axis=0).tolist())
        sharpened_columns[key] = slice(max(int(cuts[key][0]) - SHARPENED_MARGIN_PX, 0),
                                       max(int(cuts[key][1]) + SHARPENED_MARGIN_PX, 1))

    # every letter has the scan's blur: taken out, its edge is at half of solid ink's darkness (shape_sharpening.py)
    blur_samples = [key for key in sorted(means, key=lambda key: -counts[key]) if len(key) == 1 and key.isalpha()]
    blur_samples = [means[key][:, sharpened_columns[key]] for key in blur_samples[:MAX_LETTERS_FOR_BLUR]
                    if counts[key] >= MIN_PRINTS_FOR_BLUR]
    blur_samples = blur_samples or [means[key][:, sharpened_columns[key]] for key in means]
    blur = measure_usual_blur(blur_samples)
    ink = measure_usual_ink(blur_samples, blur)
    shapes = {}
    for key, mean in means.items():
        label_prints, part = prints[key[0] if _is_alternate(key) else key], mean[:, sharpened_columns[key]]
        sharpened = np.zeros_like(mean)
        sharpened[:, sharpened_columns[key]] = sharpen(part, blur, ink)
        own_area = agreements[key[0]
                              if _is_alternate(key) else key].own_area[int(_is_alternate(key))].astype(np.float32)
        own_area = cv2.resize(own_area, (width, height), interpolation=cv2.INTER_LINEAR) >= 0.5
        groups = (sum(p.group == 0 for p in label_prints), sum(p.group == 1 for p in label_prints))
        shapes[key] = _Shape(key, sharpened, counts[key], cuts[key], groups=groups, clip=clipped.get(key, False),
                             own_area=own_area)
    log.info("font loop: %d shapes sharpened by %.1f canvas pixels, solid ink %.2f", len(shapes), blur, ink)
    return shapes


def _run_on_sheets(work, sheets, print_count: int, workers: int, *targets: _AlignmentTargets):
    """work(sheet, *targets) for each sheet, in order; `print_count`: how many prints they hold. Centring and aligning
    take many small steps that hold Python's lock, so a large book's pages are shared among processes; for a
    few prints, reading their pages is most of the work, and threads do that as well."""
    if workers > 1 and print_count >= MIN_PRINTS_FOR_PROCESSES:
        job, initializer = (_align_with_shared_targets, _share_targets) if targets else (work, _share_nothing)
        with create_process_pool(workers, initializer, *targets) as pool:
            yield from run_in_order(pool, job, sheets, 2 * workers)
    elif workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from run_in_order(pool, lambda sheet: work(sheet, *targets), sheets, 2 * workers)
    else:
        yield from (work(sheet, *targets) for sheet in sheets)


def _align_with_shared_targets(sheet: _PrintSheet) -> list[tuple[int, float, float]] | None:
    return _align_page(sheet, _shared_targets)


def _align_page(sheet: _PrintSheet, targets: _AlignmentTargets) -> list[tuple[int, float, float]] | None:
    """Which of its label's shapes each print shows, and its shift onto that. None without the image."""
    gray = cv2.imread(sheet.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    across, down = _compute_reduction()
    placements = []
    for record, print_ in zip(sheet.prints, sheet.unpack()):
        crop = _draw_on_canvas(gray, print_, sheet.levels[record[0]], _compute_reduced_size())
        # a cut that is not of the usual width took in a neighbour, or missed part of the letter
        fits = [fit_print(crop, shape, columns_, MAX_SHIFT_X_TRUSTED_PX if record[5] else MAX_SHIFT_X_UNTRUSTED_PX)
                for shape, columns_ in targets.shapes[print_.label]]
        best_idx = max(range(len(fits)), key=lambda i: fits[i][2])
        placements.append((best_idx, fits[best_idx][0] * across, fits[best_idx][1] * down))
    return placements


def _draw_on_canvas(gray: np.ndarray, print_: _Print, levels: tuple[float, float], size: tuple[int, int] | None = None
                    ) -> np.ndarray:
    """The print resampled onto the canvas as darkness (0 paper .. 1 ink), its centre on the canvas's
    middle column and its baseline on the baseline row, shifted by p.shift; paper above and below its line's box and
    its own.
    With a size, onto the canvas drawn at that many pixels."""
    center_x = print_.center_x
    width, height = _compute_canvas_size()
    w, h = size or (width, height)
    fx, fy = width / w, height / h  # canvas pixels per pixel drawn
    scale = CANVAS_XHEIGHT_PX / print_.xh  # canvas pixels per page pixel
    baseline = print_.base
    y0 = baseline.interpolate_y(center_x) if baseline else float(print_.line.box.bottom)
    if baseline and len(baseline.points) >= 2:
        (ax, ay), (bx, by) = baseline.points[0], baseline.points[-1]
        angle = np.arctan2(by - ay, bx - ax) if bx != ax else 0.0
    else:
        angle = 0.0
    cosine, sine = np.cos(angle), np.sin(angle)
    u0, v0 = width / 2 + print_.shift[0], _compute_baseline_row() + print_.shift[1]
    # in pixel edges, canvas (U, V) -> page (X, Y): X = centre + (c*(U-u0) - sn*(V-v0)) / s,
    # Y = y0 + (sn*(U-u0) + c*(V-v0)) / s; OpenCV maps pixel centres: U = u + 0.5, x = X - 0.5
    rotation = np.array([[cosine / scale, -sine / scale], [sine / scale, cosine / scale]])
    offset = np.array([center_x, y0]) - rotation @ np.array([u0, v0]) + rotation @ np.array([0.5 * fx, 0.5 * fy]) - 0.5
    canvas_to_page = np.hstack([rotation * (fx, fy), offset[:, None]]).astype(np.float64)
    warped = cv2.warpAffine(gray, canvas_to_page, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    # rows beyond the print's line box hold the lines above and below: paper (their ink, averaged over
    # many prints, makes a faint band that a low cut turns into a bar). An accent may stand out of the line's box
    boxes = [print_.line.box, *(glyph.box for glyph in print_.glyphs if glyph.box.h)]
    margin = LINE_MARGIN_X_HEIGHTS * CANVAS_XHEIGHT_PX
    top = int(np.floor((v0 + (min(box.y for box in boxes) - y0) * scale - margin) / fy))
    bottom = int(np.ceil((v0 + (max(box.bottom for box in boxes) - y0) * scale + margin) / fy))
    if top > 0:
        warped[:top] = 255
    if bottom < h:
        warped[max(bottom, 0):] = 255
    return cv2.LUT(warped, _build_darkness_table(levels))  # in OpenCV, out of Python: pages are read in threads


def _center_page(sheet: _PrintSheet) -> tuple[list[tuple[float, float]], list[float]] | None:
    """The paper and ink of each of the page's lines, and each print's centre. None without the image."""
    gray = cv2.imread(sheet.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    levels = [_measure_paper_and_ink(gray, box) for box, _, _ in sheet.lines]
    return levels, [_find_ink_center_x(gray, p, levels[row[0]]) for row, p in zip(sheet.prints, sheet.unpack())]


def _measure_paper_and_ink(gray: np.ndarray, box: Box) -> tuple[float, float]:
    """Paper and ink gray levels in a line's box."""
    band = gray[max(box.y, 0):box.bottom, max(box.x, 0):box.right]
    if band.size == 0:
        return 255.0, 0.0
    paper, ink = np.percentile(band, 90), np.percentile(band, 2)
    return float(paper), float(min(ink, paper - 32))


def _find_ink_center_x(gray: np.ndarray, print_: _Print, levels: tuple[float, float]) -> float:
    y0, y1 = max(print_.line.box.y, 0), print_.line.box.bottom
    x0, x1 = max(print_.x0, 0), min(print_.x1, gray.shape[1])
    paper, ink = levels
    darkness = np.clip((paper - gray[y0:y1, x0:x1].astype(np.float32)) / (paper - ink), 0.0, 1.0)
    column_ink = darkness.sum(axis=0)
    total_ink = float(column_ink.sum())
    return x0 + (float((column_ink * (np.arange(column_ink.size) + 0.5)).sum()) / total_ink
                 if total_ink > 0 else (x1 - x0) / 2)


def _pack_sheet(image_path: str, prints: list[_Print], levels: dict[int, tuple[float, float]] | None = None,
                typical_ids: set[int] | None = None) -> _PrintSheet:
    """The page's prints packed for a worker; `levels` by id() of the line, `typical_ids` cuts by id() of the print."""
    line_numbers: dict[tuple, int] = {}
    line_records, print_records = [], []
    for print_ in prints:
        line_key = (id(print_.line), id(print_.base), print_.xh)
        if line_key not in line_numbers:
            line_numbers[line_key] = len(line_records)
            line_records.append((print_.line.box, print_.base, print_.xh))
        print_records.append((line_numbers[line_key], print_.label, print_.x0, print_.x1, print_.center_x,
                              typical_ids is None or id(print_) in typical_ids))
    return _PrintSheet(image_path, line_records, print_records, [levels[line] for line, _, _ in line_numbers]
                       if levels is not None else [])


def _walk_pages_with_progress(book: Book, workspace: Workspace, page_idxs: set[int], work, workers: int,
                              task_name: str = ""):
    """(page, work(page, gray)) for each of the pages that has a gray image, in page order; `workers`
    pages at a time (OpenCV leaves Python while it works), a batch at a time so that only a few pages'
    results are held. On a long walk, logs how far it has got under the name `task_name`."""
    wanted_pages = [page for page in book.pages if page.index in page_idxs]
    yield from _log_progress(_walk_pages(wanted_pages, workspace, work, workers), len(wanted_pages), task_name)


def _log_progress(results, total: int, task_name: str):
    started_at = last_logged_at = time.monotonic()
    for done, item in enumerate(results, 1):
        now = time.monotonic()
        if task_name and now - last_logged_at >= PROGRESS_INTERVAL_SECONDS and done < total:
            log.info("%s: %d of %d pages (%.0f s)", task_name, done, total, now - started_at)
            last_logged_at = now
        yield item


def _walk_pages(pages: list[Page], workspace: Workspace, work, workers: int):
    """(page, work(page, gray)) for each page of todo with a gray image, `workers` at a time."""
    def work_on_page(page: Page):
        image_path = page.images.gray or page.images.master
        gray = cv2.imread(str(workspace.to_absolute(image_path)), cv2.IMREAD_GRAYSCALE) if image_path else None
        return None if gray is None else work(page, gray)

    if workers <= 1:
        for page in pages:
            result = work_on_page(page)
            if result is not None:
                yield page, result
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(pages), workers):
            batch = pages[i:i + workers]
            for page, result in zip(batch, pool.map(work_on_page, batch)):
                if result is not None:
                    yield page, result


def _find_all_agreements(prints: dict[str, list[_Print]], crops: dict[str, np.ndarray]) -> dict[str, PrintAgreement]:
    """Each label's shapes. Of a rare letter's few prints most may be other letters read wrongly, or marks, which agree
    on nothing or, worse, on the wrong shape. The letters the book has many of tell which: prints that pass for one of
    them, or do not stand as the letter must, are then left out."""
    agreements = {label: _find_label_agreement(ps, crops[label]) for label, ps in prints.items()
                  if len(ps) >= MIN_PRINTS_FOR_KNOWN_SHAPE}
    known_letters = {label: (*isolate_cut(a.shapes[0], a.spans[0]), a.bar()) for label, a in agreements.items()
                     if a.members() >= MIN_PRINTS_FOR_KNOWN_SHAPE and len(label) == 1}
    floor = (float(np.percentile([bar for *_, bar in known_letters.values()], 20))
             if known_letters else MIN_MAX_SCORE_BAR[0])
    has_descending_h = "h" in known_letters and _measure_top_and_foot(*known_letters["h"][:2])[1] < -0.15
    for label, label_prints in prints.items():
        if label in known_letters or len(label) > 1 and label in agreements:
            continue
        agreements[label] = _find_label_agreement(label_prints, crops[label], floor=floor)
        if not 1 < len(label_prints) <= MAX_PRINTS_FOR_MISREAD_CHECK:
            continue
        other_letters = [a for other, a in known_letters.items() if not _is_same_letter(label, other)]
        # prints that agree among themselves are misread ones only where they fit the other letter as well as each other
        own_scores = agreements[label].score if agreements[label].members() >= 3 else np.zeros(len(label_prints))
        is_strange = np.array([_has_wrong_height(label,
                                                 *_measure_top_and_foot(crop,
                                                                        find_compared_columns(span, crop.shape[1])),
                                                 has_descending_h)
                               or is_like_other_letter(crop, span, other_letters, least - OTHER_LETTER_SCORE_TOLERANCE)
                               for crop, span, least in zip(crops[label], _find_cut_columns(label_prints), own_scores)])
        if is_strange.any() and not is_strange.all():
            agreements[label] = _find_label_agreement(label_prints, crops[label], is_strange, floor=floor)
    return agreements


def _find_label_agreement(prints: list[_Print], crops: np.ndarray, is_strange: np.ndarray | None = None,
                          **options) -> PrintAgreement:
    """Sort out a label's prints, drawn on the reduced canvas: each gets its shape, its shift onto it and its score."""
    across, down = _compute_reduction()
    typical_ids = {id(p) for p in _select_typical_cuts(prints)}
    # capitals and small capitals: the letter's own shape is the capital of running text
    is_preferred = np.array([p.is_in_mixed_case for p in prints]) if prints[0].label.isupper() else None
    agreement = find_agreement(crops, _find_cut_columns(prints), np.array([id(p) in typical_ids for p in prints]),
                               is_preferred, is_strange, beside=[p.beside for p in prints], **options)
    if len(prints[0].label) > 1:  # a ligature has no second shape in the font
        del agreement.shapes[1:], agreement.spans[1:]
    for print_, group, shift, score in zip(prints, agreement.group, agreement.shift, agreement.score):
        print_.fits = 0 <= group < len(agreement.shapes)
        print_.group = int(group) if print_.fits else 0
        print_.shift, print_.score = (float(shift[0] * across), float(shift[1] * down)), float(score)
    return agreement


def _select_typical_cuts(prints: list[_Print]) -> list[_Print]:
    """The prints whose cut is of about the usual width for their label (Tesseract's boxes for thin
    letters often take in a neighbour); all of them when too few are."""
    widths = [(p.x1 - p.x0) / p.xh for p in prints]
    if not widths:
        return []
    usual_width = float(np.median(widths))
    typical = [p for p, w in zip(prints, widths) if abs(w - usual_width) <= MAX_CUT_WIDTH_DEVIATION_SHARE * usual_width]
    return typical if len(typical) >= 3 else list(prints)


def _has_wrong_height(label: str, top: float, foot: float, has_descending_h: bool) -> bool:
    """Whether ink from `foot` to `top` (x-heights above the baseline) cannot be this letter: a capital as low as an x,
    an h without its ascender, a mark that floats above the line. `has_descending_h`: the type is one whose h reaches
    below it."""
    if label.isupper():
        return top < 1.15 or foot > 0.2 or (foot < -0.2 and not has_descending_h and label not in "JQ")
    if label in ASCENDER_LETTERS:
        return top < 1.2 or foot > 0.2
    if label in XHEIGHT_LETTERS:
        return not 0.75 < top < 1.25 or foot > 0.2 or (foot < -0.2 and not has_descending_h)
    return label in DESCENDER_LETTERS and foot > -0.12


def _group_by_label(prints_by_page: dict[int, list[_Print]],
                    prints: dict[str, list[_Print]]) -> dict[str, list[_Print]]:
    prints_by_label: dict[str, list[_Print]] = defaultdict(list)
    for page_prints in prints_by_page.values():
        for print_ in page_prints:
            if print_.label in prints:
                prints_by_label[print_.label].append(print_)
    return prints_by_label


@functools.lru_cache(maxsize=4096)
def _build_darkness_table(levels: tuple[float, float]) -> np.ndarray:
    """Darkness (0 paper .. 1 ink) of each gray value, for a line's paper and ink levels."""
    paper, ink = levels
    return np.clip((paper - np.arange(256, dtype=np.float32)) / (paper - ink), 0.0, 1.0).astype(np.float32)


def _share_targets(targets: _AlignmentTargets) -> None:
    global _shared_targets
    _shared_targets = targets


def _share_nothing() -> None:
    pass


def _find_cut_columns(prints: list[_Print]) -> np.ndarray:
    """The columns of the reduced canvas that each print's cut covers, once the print is centred."""
    half_width = _compute_canvas_size()[0] / 2
    return np.array([[(x - p.center_x) * CANVAS_XHEIGHT_PX / p.xh + half_width for x in (p.x0, p.x1)]
                     for p in prints]) / _compute_reduction()[0]


def _measure_top_and_foot(image: np.ndarray, cut_columns: tuple[int, int]) -> tuple[float, float]:
    """How high above the baseline a print's ink, drawn on the reduced canvas, reaches and starts, in x-heights."""
    top, bottom = find_ink_rows(image, cut_columns)
    baseline_row, down = _compute_baseline_row(), _compute_reduction()[1]
    return (baseline_row - top * down) / CANVAS_XHEIGHT_PX, (baseline_row - bottom * down) / CANVAS_XHEIGHT_PX


def _compute_baseline_row() -> float:
    return CANVAS_ABOVE_BASELINE_EM * CANVAS_EM_PX


def _compute_reduction() -> np.ndarray:
    """Canvas pixels, across and down, per pixel of the reduced canvas."""
    return np.array(_compute_canvas_size()) / _compute_reduced_size()


@functools.cache
def _compute_reduced_size() -> tuple[int, int]:
    """The canvas reduced about CANVAS_REDUCTION_FACTOR times. Prints are aligned on it, their noise and wear smoothed
    away: line ink IoU was 0.02 to 0.03 better than with prints aligned at full resolution, in a tenth of the time."""
    width, height = _compute_canvas_size()
    return width // CANVAS_REDUCTION_FACTOR, height // CANVAS_REDUCTION_FACTOR


def _is_same_letter(a: str, b: str) -> bool:
    """Whether two characters are one letter but for case and accents."""
    return unicodedata.normalize("NFD", a)[0].lower() == unicodedata.normalize("NFD", b)[0].lower()


def _add_to_sums(sums: dict[str, np.ndarray], counts: dict[str, int], part: tuple[dict, dict]) -> None:
    for label, image in part[0].items():
        sums[label] += image
        counts[label] += part[1][label]


def _is_alternate(key: str) -> bool:
    return len(key) == 1 + len(ALTERNATE_SUFFIX) and key.endswith(ALTERNATE_SUFFIX)


@functools.cache
def _compute_canvas_size() -> tuple[int, int]:
    """Canvas width and height in pixels: at least CANVAS_WIDTH_EM and CANVAS_ABOVE_BASELINE_EM +
    CANVAS_BELOW_BASELINE_EM em, of a size the Fourier transform behind phase correlation is fast for (370 x 315 took
    60% longer than 375 x 320)."""
    return (cv2.getOptimalDFTSize(int(round(CANVAS_WIDTH_EM * CANVAS_EM_PX))),
            cv2.getOptimalDFTSize(int(round((CANVAS_ABOVE_BASELINE_EM + CANVAS_BELOW_BASELINE_EM) * CANVAS_EM_PX))))
