"""Measurements derived from a line's glyphs, shared by the stages that place text (typography, emit).

Coordinates are pixel edges: a box's bottom is the edge below its last row of ink."""

from __future__ import annotations

import statistics

from .document import Line
from .geometry import Baseline

# letters whose foot is flat on the baseline in roman, italic and Fraktur type (Fraktur's f, h, x and z
# reach below it; capitals vary too much between faces); round letters overshoot it
FLAT_FOOTED = frozenset("iklmnru")
ON_BASELINE = FLAT_FOOTED | frozenset("abcdeostvw")
MIN_FEET = 3
FIT_FEET = 8  # feet enough to fit the line's own slope
FIT_SPREAD = 0.4  # ... spread over this share of the line's width
FIT_OUTLIER = 2.0  # pixels off the first fit for a foot to be left out of the second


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
    if len(feet) >= FIT_FEET and spread >= FIT_SPREAD * max(x1 - x0, 1):
        a, b = _fit(feet)
        return Baseline(((x0, a + b * x0), (x1, a + b * x1)))
    if engine is None:
        y = float(statistics.median(b for _, b in feet))
        return Baseline(((x0, y), (x1, y)))
    shift = statistics.median(b - engine.y_at(x) for x, b in feet)
    return Baseline(tuple((x, y + shift) for x, y in engine.points))
