"""Measurements derived from a line's glyphs, shared by the stages that place text (font_loop, emit).

Coordinates are pixel edges: a box's bottom is the edge below its last row of ink."""

from __future__ import annotations

import statistics

import numpy as np

from .document import TEXT_REGIONS, Book, Line, Page
from .geometry import Baseline

# letters whose foot is flat on the baseline in roman, italic and Fraktur type (Fraktur's f, h, x and z
# reach below it; capitals vary too much between faces); round letters overshoot it
FLAT_FOOTED_LETTERS = frozenset("iklmnru")
BASELINE_LETTERS = FLAT_FOOTED_LETTERS | frozenset("abcdeostvw")
X_HEIGHT_LETTERS = frozenset("acemnorsuvwxz")  # letters without ascender or descender
MIN_FEET_FOR_BASELINE = 3
MIN_FEET_FOR_SLOPE = 8  # feet enough to fit the line's own slope
MIN_SLOPE_FEET_SPREAD_SHARE = 0.4  # ... spread over this share of the line's width
MIN_FEET_FOR_CURVE = 10  # feet enough to fit the line's curve...
MIN_CURVE_F_STATISTIC = 10.0  # ...when it fits them better than a straight line by this F statistic
MIN_CURVE_FEET_SPREAD_SHARE = 0.6
POINTS_PER_CURVE = 9
MIN_LINES_FOR_PAGE_LINE_HEIGHT = 10  # with fewer lines than this, a page's line height is the book's
MAX_FIT_RESIDUAL_PX = 2.0  # pixels off the first fit for a foot to be left out of the second
# line of agreement: heights of the line's small letters that a foot may lie off it
FOOT_TOLERANCE_LETTER_HEIGHTS = 0.25
MIN_FOOT_TOLERANCE_PX = 3.0  # ...and pixels, for small print
MAX_LINE_SLOPE = 0.06  # slope of a line on its (leveled) page, at most
MAX_TRIED_FEET = 40  # feet, spread over the line, whose pairs are tried as its slope
# feet that a slope must hold more for each height of the small letters by which it tips the line's ends
EXTRA_FEET_PER_LETTER_HEIGHT_TIPPED = 8.0
MAX_LINE_BEND_LETTER_HEIGHTS = 0.5  # heights of the small letters that a line may bend in its middle


def fit_ink_baseline(line: Line) -> Baseline | None:
    """Where the line's letters stand: a line through the feet of its flat-footed letters, or, when they are few or
    stand close together, of all letters that sit on the baseline; without those that most of them don't agree with.
    With enough feet spread along the line it takes their own slope; otherwise the engine's, moved to their median. The
    engine's baseline can sit a few pixels below the ink and tilt by a few pixels end to end, differently on every line.
    None without glyphs or a baseline to start from."""
    engine_baseline = line.baseline
    x0, x1 = line.box.x, line.box.right
    letter_heights = sorted(g.box.h for w in line.words for g in w.glyphs if g.text in X_HEIGHT_LETTERS)
    tolerance = max(FOOT_TOLERANCE_LETTER_HEIGHTS * (letter_heights[len(letter_heights) // 4]
                                                     if letter_heights else line.box.h / 2),
                    MIN_FOOT_TOLERANCE_PX)  # some hold ink of the next line
    for letters in (FLAT_FOOTED_LETTERS, BASELINE_LETTERS):
        feet = _list_feet(line, letters)
        if len(feet) >= MIN_FEET_FOR_BASELINE:
            feet = _select_agreeing_feet(feet, tolerance, engine_baseline)
        spread = (max(x for x, _ in feet) - min(x for x, _ in feet)) / max(x1 - x0, 1) if feet else 0.0
        if (len(feet) >= MIN_FEET_FOR_CURVE and spread >= MIN_CURVE_FEET_SPREAD_SHARE
            and (curve := _fit_curve(feet, x0, x1,
                                     MAX_LINE_BEND_LETTER_HEIGHTS * tolerance / FOOT_TOLERANCE_LETTER_HEIGHTS))):
            return Baseline(curve)
        if len(feet) >= MIN_FEET_FOR_SLOPE and spread >= MIN_SLOPE_FEET_SPREAD_SHARE:
            a, b = _fit_line(feet)
            return Baseline(((x0, a + b * x0), (x1, a + b * x1)))
    if len(feet) < MIN_FEET_FOR_BASELINE:
        return engine_baseline
    slopes = [0.0]
    if engine_baseline is not None and engine_baseline.points[-1][0] > engine_baseline.points[0][0]:
        (xa, ya), (xb, yb) = engine_baseline.points[0], engine_baseline.points[-1]
        slopes = [v for v in ((yb - ya) / (xb - xa),) if abs(v) <= MAX_LINE_SLOPE] or slopes
    slope = slopes[0]
    y = float(statistics.median(b - slope * (x - x0) for x, b in feet))
    return Baseline(((x0, y), (x1, y + slope * (x1 - x0))))


def measure_book_line_height(book: Book) -> float:
    """The median height of the book's lines of text; 0 when it has none."""
    heights = [h for page in book.pages for h in _list_line_heights(page)]
    return float(statistics.median(heights)) if heights else 0.0


def measure_page_line_height(page: Page, book_height: float) -> float:
    """The median height of the page's lines of text, or the book's when it has few."""
    heights = _list_line_heights(page)
    return float(statistics.median(heights)) if len(heights) >= MIN_LINES_FOR_PAGE_LINE_HEIGHT else book_height


def _select_agreeing_feet(feet: list[tuple[float, float]], tolerance: float,
                          engine_baseline: Baseline | None) -> list[tuple[float, float]]:
    """The feet that most of the line's letters agree on. A letter's box can reach into the line below (its cut took
    ink from there), and half a line of such feet tips any fit through all of them; but they agree with each other
    less than the letters that stand on the line. A slope that is neither the page's (level) nor the engine's has to
    hold more feet than those; of slopes that hold as many, it is the one that holds them closest."""
    tried_feet = (feet if len(feet) <= MAX_TRIED_FEET else [feet[len(feet) * i // MAX_TRIED_FEET]
                                                            for i in range(MAX_TRIED_FEET)])
    xs, ys = np.array([x for x, _ in feet], float), np.array([y for _, y in feet], float)
    candidates = [(y, 0.0, x) for x, y in tried_feet]
    usual_slopes = [0.0]
    if engine_baseline is not None:
        x0, x1 = engine_baseline.points[0][0], engine_baseline.points[-1][0]
        slope = (engine_baseline.interpolate_y(x1) - engine_baseline.interpolate_y(x0)) / (x1 - x0) if x1 > x0 else 0.0
        if abs(slope) <= MAX_LINE_SLOPE:
            candidates += [(y, slope, x) for x, y in tried_feet]
            usual_slopes.append(slope)
    min_distance = max((xs.max() - xs.min()) / 4, 1.0)
    for i, (xa, ya) in enumerate(tried_feet):
        candidates += [(ya, (yb - ya) / (xb - xa), xa) for xb, yb in tried_feet[i + 1:]
                       if xb - xa >= min_distance and abs(yb - ya) <= MAX_LINE_SLOPE * (xb - xa)]
    y, slope, x = (np.array(t)[:, None] for t in zip(*candidates))
    offsets = np.abs(ys[None] - (y + slope * (xs[None] - x)))
    is_held = offsets <= tolerance
    tip_heights = (
        np.abs(slope - np.array(usual_slopes)[None]).min(1)
        * (xs.max() - xs.min())
        * FOOT_TOLERANCE_LETTER_HEIGHTS
        / tolerance
    )
    best_idx = int(np.argmax(is_held.sum(1) - EXTRA_FEET_PER_LETTER_HEIGHT_TIPPED * tip_heights
                             - (offsets * is_held).sum(1) / (tolerance * (len(feet) + 1))))
    return [f for f, keep in zip(feet, is_held[best_idx]) if keep]


def _fit_curve(feet: list[tuple[float, float]], x0: float, x1: float, max_bend: float
               ) -> tuple[tuple[float, float], ...] | None:
    """A quadratic through the feet (a page that curls bends its lines), refitted without those far off
    the first fit, as POINTS_PER_CURVE points from x0 to x1; None when the curve fits the feet no better
    than a straight line would (by an F-test on the residuals), or bends by more than bent."""
    xs = np.array([x for x, _ in feet], float)
    ys = np.array([y for _, y in feet], float)
    middle, half_width = (x0 + x1) / 2, max((x1 - x0) / 2, 1.0)
    u = (xs - middle) / half_width
    coefficients = np.polyfit(u, ys, 2)
    is_close = np.abs(ys - np.polyval(coefficients, u)) <= MAX_FIT_RESIDUAL_PX
    if is_close.sum() < MIN_FEET_FOR_CURVE:
        return None
    u, ys = u[is_close], ys[is_close]
    coefficients = np.polyfit(u, ys, 2)
    curve_error = float(np.square(ys - np.polyval(coefficients, u)).sum())
    line_error = float(np.square(ys - np.polyval(np.polyfit(u, ys, 1), u)).sum())
    if (line_error - curve_error <= MIN_CURVE_F_STATISTIC * max(curve_error, 1e-9) / (len(ys) - 3)
        or abs(coefficients[0]) > max_bend):
        return None
    point_xs = np.linspace(x0, x1, POINTS_PER_CURVE)
    return tuple((float(x), float(np.polyval(coefficients, (x - middle) / half_width))) for x in point_xs)


def _fit_line(feet: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares line y = a + b * x through the feet, refitted without those far off the first fit."""
    def solve(points):
        n = len(points)
        mean_x = sum(x for x, _ in points) / n
        mean_y = sum(y for _, y in points) / n
        sxx = sum((x - mean_x) ** 2 for x, _ in points)
        b = sum((x - mean_x) * (y - mean_y) for x, y in points) / sxx if sxx else 0.0
        return mean_y - b * mean_x, b
    a, b = solve(feet)
    close_feet = [(x, y) for x, y in feet if abs(y - (a + b * x)) <= MAX_FIT_RESIDUAL_PX]
    return solve(close_feet) if len(close_feet) >= MIN_FEET_FOR_SLOPE // 2 else (a, b)


def _list_feet(line: Line, letters: frozenset[str]) -> list[tuple[float, float]]:
    return [(g.box.x + g.box.w / 2, g.box.bottom) for w in line.words for g in w.glyphs if g.text in letters]


def _list_line_heights(page: Page) -> list[int]:
    """The heights of the page's lines, without a table's entries, of which some are a dash or a figure alone."""
    return [ln.box.h for r in page.regions if r.type in TEXT_REGIONS and r.table is None for ln in r.lines]
