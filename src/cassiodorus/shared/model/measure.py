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
SMALL = frozenset("acemnorsuvwxz")  # letters without ascender or descender
MIN_FEET = 3
FIT_FEET = 8  # feet enough to fit the line's own slope
FIT_SPREAD = 0.4  # ... spread over this share of the line's width
CURVE_FEET = 10  # feet enough to fit the line's curve...
CURVE_F = 10.0  # ...when it fits them better than a straight line by this F statistic
CURVE_SPREAD = 0.6
CURVE_POINTS = 9
OWN_HEIGHT = 10  # with fewer lines than this, a page's line height is the book's
FIT_OUTLIER = 2.0  # pixels off the first fit for a foot to be left out of the second
FOOT = 0.25  # line of agreement: heights of the line's small letters that a foot may lie off it
FOOT_LEAST = 3.0  # ...and pixels, for small print
STEEPEST = 0.06  # slope of a line on its (leveled) page, at most
TRIED = 40  # feet, spread over the line, whose pairs are tried as its slope
ODD = 8.0  # feet that a slope must hold more for each height of the small letters by which it tips the line's ends
BENT = 0.5  # heights of the small letters that a line may bend in its middle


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


def _agreed(feet: list[tuple[float, float]], near: float, engine: Baseline | None) -> list[tuple[float, float]]:
    """The feet that most of the line's letters agree on. A letter's box can reach into the line below (its cut took
    ink from there), and half a line of such feet tips any fit through all of them; but they agree with each other
    less than the letters that stand on the line. A slope that is neither the page's (level) nor the engine's has to hold
    more feet than those; of slopes that hold as many, it is the one that holds them closest."""
    some = feet if len(feet) <= TRIED else [feet[len(feet) * i // TRIED] for i in range(TRIED)]
    xs, ys = np.array([x for x, _ in feet], float), np.array([y for _, y in feet], float)
    tried = [(y, 0.0, x) for x, y in some]
    usual = [0.0]
    if engine is not None:
        x0, x1 = engine.points[0][0], engine.points[-1][0]
        slope = (engine.y_at(x1) - engine.y_at(x0)) / (x1 - x0) if x1 > x0 else 0.0
        if abs(slope) <= STEEPEST:
            tried += [(y, slope, x) for x, y in some]
            usual.append(slope)
    apart = max((xs.max() - xs.min()) / 4, 1.0)
    for i, (xa, ya) in enumerate(some):
        tried += [(ya, (yb - ya) / (xb - xa), xa) for xb, yb in some[i + 1:]
                  if xb - xa >= apart and abs(yb - ya) <= STEEPEST * (xb - xa)]
    y, slope, x = (np.array(t)[:, None] for t in zip(*tried))
    off = np.abs(ys[None] - (y + slope * (xs[None] - x)))
    held = off <= near
    tipped = np.abs(slope - np.array(usual)[None]).min(1) * (xs.max() - xs.min()) * FOOT / near
    best = int(np.argmax(held.sum(1) - ODD * tipped - (off * held).sum(1) / (near * (len(feet) + 1))))
    return [f for f, keep in zip(feet, held[best]) if keep]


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


def _curve(feet: list[tuple[float, float]], x0: float, x1: float, bent: float
           ) -> tuple[tuple[float, float], ...] | None:
    """A quadratic through the feet (a page that curls bends its lines), refitted without those far off
    the first fit, as CURVE_POINTS points from x0 to x1; None when the curve fits the feet no better
    than a straight line would (by an F-test on the residuals), or bends by more than bent."""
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
    if rss_line - rss_curve <= CURVE_F * max(rss_curve, 1e-9) / (len(ys) - 3) or abs(c[0]) > bent:
        return None
    at = np.linspace(x0, x1, CURVE_POINTS)
    return tuple((float(x), float(np.polyval(c, (x - mid) / half))) for x in at)


def _feet(line: Line, letters: frozenset[str]) -> list[tuple[float, float]]:
    return [(g.box.x + g.box.w / 2, g.box.bottom) for w in line.words for g in w.glyphs if g.text in letters]


def ink_baseline(line: Line) -> Baseline | None:
    """Where the line's letters stand: a line through the feet of its flat-footed letters, or, when they are few or stand
    close together, of all letters that sit on the baseline; without those that most of them don't agree with. With
    enough feet spread along the line it takes their own slope; otherwise the engine's, moved to their median. The
    engine's baseline can sit a few pixels below the ink and tilt by a few pixels end to end, differently on every line.
    None without glyphs or a baseline to start from."""
    engine = line.baseline
    x0, x1 = line.box.x, line.box.right
    small = sorted(g.box.h for w in line.words for g in w.glyphs if g.text in SMALL)
    near = max(FOOT * (small[len(small) // 4] if small else line.box.h / 2), FOOT_LEAST)  # some hold ink of the next line
    for letters in (FLAT_FOOTED, ON_BASELINE):
        feet = _feet(line, letters)
        if len(feet) >= MIN_FEET:
            feet = _agreed(feet, near, engine)
        spread = (max(x for x, _ in feet) - min(x for x, _ in feet)) / max(x1 - x0, 1) if feet else 0.0
        if len(feet) >= CURVE_FEET and spread >= CURVE_SPREAD and (curve := _curve(feet, x0, x1, BENT * near / FOOT)):
            return Baseline(curve)
        if len(feet) >= FIT_FEET and spread >= FIT_SPREAD:
            a, b = _fit(feet)
            return Baseline(((x0, a + b * x0), (x1, a + b * x1)))
    if len(feet) < MIN_FEET:
        return engine
    slopes = [0.0]
    if engine is not None and engine.points[-1][0] > engine.points[0][0]:
        (xa, ya), (xb, yb) = engine.points[0], engine.points[-1]
        slopes = [v for v in ((yb - ya) / (xb - xa),) if abs(v) <= STEEPEST] or slopes
    slope = slopes[0]
    y = float(statistics.median(b - slope * (x - x0) for x, b in feet))
    return Baseline(((x0, y), (x1, y + slope * (x1 - x0))))
