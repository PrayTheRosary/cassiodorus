"""Corrections made just before the LaTeX is written: what the scan shows crooked and the book meant straight.

The book model says where things stand on the scan, and everything before this step works with that: the check that
all ink is held, ALTO, the search for tables. The finished page shows the typeset that was intended (docs/pipeline.md,
Scope), so small faults of the press and of the scan are taken out here, on a copy that only the LaTeX is made from.

So far it corrects printed rules:

- **Thickness.** A rule was found in the black-and-white image, where a hairline is two or three pixels thick. In the
  gray image its darkness, summed across it, tells how much ink it has. The rules of a book come in a few thicknesses:
  those that lie close together are set to one.
- **Double rules** that ran together in the black-and-white image show two peaks in the gray one, and become two
  again.
- **Level and upright.** A rule within MAX_RULE_SLOPE of either is made exactly so, about its middle.
- **Pieces** of one rule, parted where it is worn, lie on one line, and are joined over a short gap, or a longer one
  where a rule beside them runs on.
- **Ends.** Where a level and an upright rule nearly meet they do, and rules side by side end together. Half of a
  double rule is made as long as the other where the gray image shows that it is."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Page, Rule

log = logging.getLogger(__name__)
SAMPLES_ALONG_RULE = 80  # places along a rule at which it is measured
SAMPLE_STEP_PX = 0.5  # pixels from one sample to the next across it
MAX_SAMPLE_OFFSET_PX = 9.0  # pixels to either side that are looked at
MIN_PEAK_DARKNESS_SHARE = 0.2  # share of full ink that a stroke's middle has at least...
MAX_VALLEY_DARKNESS_SHARE = 0.8  # ...and what is left of it between two strokes, at most
MIN_INKED_LENGTH_SHARE = 0.7  # share of a stretch that shows ink where a rule runs on
MAX_RULE_SLOPE = 0.026  # slope up to which a rule is meant to be level or upright (1.5 degrees)
# distances in points (1/72 inch)
MAX_LINE_OFFSET_PT = 0.5  # how far one piece of a rule lies off the line of another at most
MAX_CLOSED_GAP_PT = 4.0  # a gap in a rule that is closed
MAX_DOUBLE_RULE_DISTANCE_PT = 2.5  # how far apart the rules of a double one lie at most
MAX_END_DISTANCE_PT = 3.0  # how far short of another rule, or past it, one ends that is meant to meet it
THICKNESS_LOG_SPREAD = 0.18  # by how much (natural logarithm) the thicknesses of one kind of rule spread
MAX_INK_GRAY_LEVEL = 140  # gray levels under which a pixel is surely ink


def correct_rules(book: Book, workspace: Workspace, workers: int = 1) -> Book:
    """The book with its printed rules as they were meant, for the LaTeX to be made from. `book` stays as it is."""
    start_time = time.monotonic()
    ruled_pages = [page for page in book.pages if page.rules]
    if not ruled_pages:
        return book
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        page_strokes = list(pool.map(lambda page: _straighten_page_rules(page, workspace), ruled_pages))
    thicknesses = np.array([s.width * 72 / page.dpi for page, own in zip(ruled_pages, page_strokes) for s in own])
    even_thicknesses = iter(_even_thicknesses(thicknesses).tolist())
    rules_by_page = {page.index: [_to_rule(s, next(even_thicknesses) * page.dpi / 72) for s in own]
                     for page, own in zip(ruled_pages, page_strokes)}
    log.info("emit: %d printed rules made even, from %d (%.1f s)", len(thicknesses),
             sum(len(p.rules) for p in ruled_pages), time.monotonic() - start_time)
    return replace(book, pages=[replace(p, rules=rules_by_page[p.index]) if p.index in rules_by_page else p
                                for p in book.pages])


@dataclass
class _Stroke:
    """A rule on its page, in pixels: along it from `low` to `high`, and across it at `at` in its middle."""

    upright: bool
    low: float
    high: float
    at: float
    slope: float  # across per along, as scanned
    width: float
    ink: str | None

    def across(self, along: float) -> float:
        return self.at + self.slope * (along - (self.low + self.high) / 2)

    def measure_overlap(self, other: _Stroke) -> float:
        """How much of the shorter one's length runs beside the other."""
        shared_length = min(self.high, other.high) - max(self.low, other.low)
        return shared_length / max(min(self.high - self.low, other.high - other.low), 1.0)


def _straighten_page_rules(page: Page, workspace: Workspace) -> list[_Stroke]:
    """The page's rules, measured and straight."""
    strokes = [_to_stroke(rule) for rule in page.rules]
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray or page.images.master)), cv2.IMREAD_GRAYSCALE)
    if gray is not None:
        dark_pixels = gray[gray < MAX_INK_GRAY_LEVEL]
        ink_level = float(np.percentile(dark_pixels, 20)) if dark_pixels.size else 0.0
        distinct_strokes: list[_Stroke] = []
        for stroke in (s for old in strokes for s in _measure_stroke(gray, old, ink_level)):
            if not any(s.upright == stroke.upright and s.measure_overlap(stroke) > 0.5
                       and abs(s.across((stroke.low + stroke.high) / 2) - stroke.at) <= 1.2 for s in distinct_strokes):
                distinct_strokes.append(stroke)
        strokes = _extend_double_rules(gray, distinct_strokes, ink_level, page.dpi / 72)
    pixels_per_point = page.dpi / 72
    straight = [s for s in strokes if abs(s.slope) <= MAX_RULE_SLOPE]
    slanted = [s for s in strokes if abs(s.slope) > MAX_RULE_SLOPE]
    straight = [replace(s, slope=0.0) for s in _join_pieces(straight, pixels_per_point)]
    _align_ends(straight, pixels_per_point)
    return straight + slanted


def _to_stroke(rule: Rule) -> _Stroke:
    if rule.upright:
        low, high, across_low, across_high = rule.y0, rule.y1, rule.x0, rule.x1
    else:
        low, high, across_low, across_high = rule.x0, rule.x1, rule.y0, rule.y1
    if low > high:
        low, high, across_low, across_high = high, low, across_high, across_low
    return _Stroke(rule.upright, low, high, (across_low + across_high) / 2,
                   (across_high - across_low) / max(high - low, 1.0), rule.thickness, rule.ink)


def _measure_stroke(gray: np.ndarray, stroke: _Stroke, ink_level: float) -> list[_Stroke]:
    """A rule as the gray image shows it: with its true thickness, and as two where it is a double one."""
    offsets = np.arange(-MAX_SAMPLE_OFFSET_PX, MAX_SAMPLE_OFFSET_PX + SAMPLE_STEP_PX / 2, SAMPLE_STEP_PX)
    profile = np.median(_sample_darkness(gray, stroke, stroke.low, stroke.high, offsets, ink_level), axis=0)
    max_center_offset = max(stroke.width / 2, 1.0) + SAMPLE_STEP_PX
    strokes = []
    for first, peak, last in _find_profile_peaks(profile):
        if abs(offsets[peak]) <= max_center_offset:
            stroke_profile = profile[first:last + 1]
            center_offset = float(np.average(offsets[first:last + 1], weights=stroke_profile))
            strokes.append(replace(stroke, at=stroke.at + center_offset,
                                   width=float(stroke_profile.sum()) * SAMPLE_STEP_PX))
    return strokes or [stroke]


def _find_profile_peaks(profile: np.ndarray) -> list[tuple[int, int, int]]:
    """The strokes in a profile across a rule: where each begins, is darkest and ends."""
    local_maxima = [i for i in range(1, len(profile) - 1)
                    if profile[i] >= MIN_PEAK_DARKNESS_SHARE and profile[i] >= profile[i - 1]
                    and profile[i] > profile[i + 1]]
    peaks: list[int] = []
    for i in local_maxima:
        if peaks and profile[peaks[-1]:i + 1].min() > MAX_VALLEY_DARKNESS_SHARE * min(profile[peaks[-1]], profile[i]):
            peaks[-1] = max(peaks[-1], i, key=lambda k: profile[k])
        else:
            peaks.append(i)
    boundaries = [0, *(a + int(np.argmin(profile[a:b + 1])) for a, b in zip(peaks, peaks[1:])), len(profile) - 1]
    return [(boundaries[n], top, boundaries[n + 1]) for n, top in enumerate(peaks)]


def _extend_double_rules(gray: np.ndarray, strokes: list[_Stroke], ink_level: float,
                         pixels_per_point: float) -> list[_Stroke]:
    """The strokes, those of double rules as long as their other half where the gray image shows them that long."""
    extended = []
    offsets = np.arange(-MAX_SAMPLE_OFFSET_PX, MAX_SAMPLE_OFFSET_PX + SAMPLE_STEP_PX / 2, SAMPLE_STEP_PX)
    for stroke in strokes:
        parallel_strokes = [s for s in strokes if s is not stroke and s.upright == stroke.upright
                            and s.measure_overlap(stroke) > 0.5
                            and abs(s.across((stroke.low + stroke.high) / 2) - stroke.at) <= MAX_DOUBLE_RULE_DISTANCE_PT
                            * pixels_per_point]
        low, high = min([stroke.low, *(s.low for s in parallel_strokes)]), max([stroke.high,
                                                                                *(s.high for s in parallel_strokes)])
        goes_on = []
        for start, end in ((low, stroke.low), (stroke.high, high)):
            has_ink = _sample_darkness(gray, stroke, start, end, offsets,
                                       ink_level)[:, np.abs(offsets) <= 1].max(axis=1) >= MIN_PEAK_DARKNESS_SHARE
            goes_on.append(end - start > 1 and has_ink.mean() >= MIN_INKED_LENGTH_SHARE)
        start, end = low if goes_on[0] else stroke.low, high if goes_on[1] else stroke.high
        extended.append(replace(stroke, low=start, high=end, at=stroke.across((start + end) / 2)))
    return extended


def _sample_darkness(gray: np.ndarray, stroke: _Stroke, low: float, high: float, offsets: np.ndarray,
                     ink_level: float) -> np.ndarray:
    """How dark it is, from paper (0) to ink (1), at SAMPLES_ALONG_RULE places from low to high along a stroke's line
    (rows) and at these distances across it (columns)."""
    along = low + (high - low) * (np.arange(SAMPLES_ALONG_RULE) + 0.5) / SAMPLES_ALONG_RULE
    across = (stroke.at + stroke.slope * (along - (stroke.low + stroke.high) / 2))[:, None] + offsets
    along = np.repeat(along[:, None], len(offsets), axis=1)
    x, y = (across, along) if stroke.upright else (along, across)
    gray_samples = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    paper = np.percentile(gray_samples, 90, axis=1)[:, None]
    return np.clip((paper - gray_samples) / np.maximum(paper - ink_level, 1.0), 0, 1)


def _join_pieces(strokes: list[_Stroke], pixels_per_point: float) -> list[_Stroke]:
    """The strokes with the pieces of one rule made one, or brought onto one line. pixels_per_point: pixels in a
    point."""
    joined: list[_Stroke] = []
    for stroke in sorted(strokes, key=lambda s: s.low - s.high):  # the longest first
        for kept_idx, kept in enumerate(joined):
            middle = (stroke.low + stroke.high) / 2
            if (kept.upright != stroke.upright
                or abs(kept.across(middle) - stroke.at) > MAX_LINE_OFFSET_PT * pixels_per_point):
                continue
            gap = max(stroke.low - kept.high, kept.low - stroke.high)
            gap_low, gap_high = min(kept.high, stroke.high), max(kept.low, stroke.low)  # what lies between them
            is_bridged = any(s.upright == kept.upright and s is not stroke and s is not kept and s.low <= gap_low
                             and s.high >= gap_high
                             and abs(s.at - kept.at) <= MAX_DOUBLE_RULE_DISTANCE_PT * pixels_per_point for s in strokes)
            if gap <= MAX_CLOSED_GAP_PT * pixels_per_point or is_bridged:
                start, end = min(kept.low, stroke.low), max(kept.high, stroke.high)
                joined[kept_idx] = replace(kept, low=start, high=end, at=kept.across((start + end) / 2))
            else:
                joined.append(replace(stroke, at=kept.at, slope=0.0))  # on the line that the longer one will be on
            break
        else:
            joined.append(stroke)
    return joined


def _align_ends(strokes: list[_Stroke], pixels_per_point: float) -> None:
    """Brings the ends of rules that nearly meet together, and the ends of rules side by side."""
    originals = [replace(s) for s in strokes]
    free_ends = set()
    for stroke_idx, (stroke, original) in enumerate(zip(strokes, originals)):
        for end in ("low", "high"):
            side, end_position = (-1 if end == "low" else 1), getattr(original, end)
            near_rules = [s for s in originals if s.upright != original.upright
                          and abs(s.at - end_position) <= MAX_END_DISTANCE_PT * pixels_per_point
                          and s.low - MAX_END_DISTANCE_PT * pixels_per_point <= original.at <= s.high
                          + MAX_END_DISTANCE_PT * pixels_per_point]
            if not near_rules:
                free_ends.add((stroke_idx, end))
                continue
            met_rule = min(near_rules, key=lambda s: abs(s.at - end_position))
            setattr(stroke, end, met_rule.at + side * met_rule.width / 2)
    for stroke_idx, end in sorted(free_ends):
        original = originals[stroke_idx]
        ends_beside = [getattr(s, end) for s in originals if s.upright == original.upright
                       and abs(s.at - original.at) <= MAX_DOUBLE_RULE_DISTANCE_PT * pixels_per_point
                       and abs(getattr(s, end) - getattr(original, end)) <= MAX_END_DISTANCE_PT * pixels_per_point]
        setattr(strokes[stroke_idx], end, float(np.mean(ends_beside)))


def _even_thicknesses(widths: np.ndarray) -> np.ndarray:
    """Each thickness replaced by that of its kind, the most common one near it. Zero stays."""
    evened = widths.copy()
    is_left = widths > 0
    while is_left.any():
        log_widths = np.log(widths[is_left])
        bins = np.round((log_widths - log_widths.min()) / (THICKNESS_LOG_SPREAD / 4)).astype(int)
        counts = np.convolve(np.bincount(bins), np.ones(5), "same")
        log_peak = log_widths.min() + int(np.argmax(counts)) * THICKNESS_LOG_SPREAD / 4
        is_near = is_left & (np.abs(np.log(np.maximum(widths, 1e-6)) - log_peak) <= 2 * THICKNESS_LOG_SPREAD)
        if not is_near.any():
            break
        evened[is_near] = float(np.median(widths[is_near]))
        is_left &= ~is_near
    return evened


def _to_rule(stroke: _Stroke, thickness: float) -> Rule:
    across_low, across_high = stroke.across(stroke.low), stroke.across(stroke.high)
    if stroke.upright:
        return Rule(across_low, stroke.low, across_high, stroke.high, thickness, stroke.ink)
    return Rule(stroke.low, across_low, stroke.high, across_high, thickness, stroke.ink)
