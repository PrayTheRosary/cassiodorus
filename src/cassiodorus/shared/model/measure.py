"""Measurements derived from a line's glyphs, shared by the stages that place text (typography, emit).

Coordinates are pixel edges: a box's bottom is the edge below its last row of ink."""

from __future__ import annotations

import statistics

import numpy as np

from .document import TEXT_REGIONS, Book, Line, Page
from .geometry import Baseline

# letters whose foot is flat on the baseline in roman, italic and Fraktur type (Fraktur's f, h, x and z
# reach below it; capitals vary too much between faces); round letters overshoot it
FLAT_FOOTED = frozenset("iklmnru")
ON_BASELINE = FLAT_FOOTED | frozenset("abcdeostvw")
MIN_FEET = 3
FIT_FEET = 8  # feet enough to fit the line's own slope
FIT_SPREAD = 0.4  # ... spread over this share of the line's width
CURVE_FEET = 10  # feet enough to fit the line's curve...
CURVE_F = 10.0  # ...when it fits them better than a straight line by this F statistic
CURVE_SPREAD = 0.6
CURVE_POINTS = 9
OWN_HEIGHT = 10  # with fewer lines than this, a page's line height is the book's
FIT_OUTLIER = 2.0  # pixels off the first fit for a foot to be left out of the second


def _line_heights(page: Page) -> list[int]:
    """The heights of the page's lines, without a table's entries, of which some are a dash or a figure alone."""
    return [ln.box.h for r in page.regions if r.type in TEXT_REGIONS and r.table is None for ln in r.lines]


def book_line_height(book: Book) -> float:
    """The median height of the book's lines of text; 0 when it has none."""
    heights = [h for page in book.pages for h in _line_heights(page)]
    return float(statistics.median(heights)) if heights else 0.0


def page_line_height(page: Page, book_height: float) -> float:
    """The median height of the page's lines of text, or the book's when it has few."""
    heights = _line_heights(page)
    return float(statistics.median(heights)) if len(heights) >= OWN_HEIGHT else book_height


def _fit(feet: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares line y = a + b * x through the feet, refitted without those far off the first fit."""
    def solve(pts):
        n = len(pts)
        mx = sum(x for x, _ in pts) / n
        my = sum(y for _, y in pts) / n
        sxx = sum((x - mx) ** 2 for x, _ in pts)
        b = sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx else 0.0
        return my - b * mx, b
    a, b = solve(feet)
    near = [(x, y) for x, y in feet if abs(y - (a + b * x)) <= FIT_OUTLIER]
    return solve(near) if len(near) >= FIT_FEET // 2 else (a, b)


def _curve(feet: list[tuple[float, float]], x0: float, x1: float) -> tuple[tuple[float, float], ...] | None:
    """A quadratic through the feet (a page that curls bends its lines), refitted without those far off
    the first fit, as CURVE_POINTS points from x0 to x1; None when the curve fits the feet no better
    than a straight line would (by an F-test on the residuals)."""
    xs = np.array([x for x, _ in feet], float)
    ys = np.array([y for _, y in feet], float)
    mid, half = (x0 + x1) / 2, max((x1 - x0) / 2, 1.0)
    u = (xs - mid) / half
    c = np.polyfit(u, ys, 2)
    near = np.abs(ys - np.polyval(c, u)) <= FIT_OUTLIER
    if near.sum() < CURVE_FEET:
        return None
    u, ys = u[near], ys[near]
    c = np.polyfit(u, ys, 2)
    rss_curve = float(np.square(ys - np.polyval(c, u)).sum())
    rss_line = float(np.square(ys - np.polyval(np.polyfit(u, ys, 1), u)).sum())
    if rss_line - rss_curve <= CURVE_F * max(rss_curve, 1e-9) / (len(ys) - 3):
        return None
    at = np.linspace(x0, x1, CURVE_POINTS)
    return tuple((float(x), float(np.polyval(c, (x - mid) / half))) for x in at)


def ink_baseline(line: Line) -> Baseline | None:
    """Where the line's letters stand: a line through the feet of its flat-footed letters (else of all
    letters that sit on the baseline). With enough feet spread along the line it takes their own slope;
    otherwise the engine's baseline moved to their median. The engine's baseline can sit a few pixels
    below the ink and tilt by a few pixels end to end, differently on every line. None without glyphs
    or a baseline to start from."""
    engine = line.baseline
    feet = [(g.box.x + g.box.w / 2, g.box.bottom) for w in line.words for g in w.glyphs if g.text in FLAT_FOOTED]
    if len(feet) < MIN_FEET:
        feet = [(g.box.x + g.box.w / 2, g.box.bottom) for w in line.words for g in w.glyphs if g.text in ON_BASELINE]
    if len(feet) < MIN_FEET:
        return engine
    x0, x1 = line.box.x, line.box.right
    spread = max(x for x, _ in feet) - min(x for x, _ in feet)
    curve = _curve(feet, x0, x1) if len(feet) >= CURVE_FEET and spread >= CURVE_SPREAD * max(x1 - x0, 1) else None
    if curve:
        return Baseline(curve)
    if len(feet) >= FIT_FEET and spread >= FIT_SPREAD * max(x1 - x0, 1):
        a, b = _fit(feet)
        return Baseline(((x0, a + b * x0), (x1, a + b * x1)))
    if engine is None:
        y = float(statistics.median(b for _, b in feet))
        return Baseline(((x0, y), (x1, y)))
    shift = statistics.median(b - engine.y_at(x) for x, b in feet)
    return Baseline(tuple((x, y + shift) for x, y in engine.points))
