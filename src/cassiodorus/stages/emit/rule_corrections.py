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
- **Level and upright.** A rule within TILT of either is made exactly so, about its middle.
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
SAMPLES = 80  # places along a rule at which it is measured
STEP = 0.5  # pixels from one sample to the next across it
REACH = 9.0  # pixels to either side that are looked at
PEAK = 0.2  # share of full ink that a stroke's middle has at least...
VALLEY = 0.8  # ...and what is left of it between two strokes, at most
RUNS = 0.7  # share of a stretch that shows ink where a rule runs on
TILT = 0.026  # slope up to which a rule is meant to be level or upright (1.5 degrees)
# distances in points (1/72 inch)
SAME = 0.5  # how far one piece of a rule lies off the line of another at most
GAP = 4.0  # a gap in a rule that is closed
BESIDE = 2.5  # how far apart the rules of a double one lie at most
MEET = 3.0  # how far short of another rule, or past it, one ends that is meant to meet it
KIND = 0.18  # by how much (natural logarithm) the thicknesses of one kind of rule spread
DARK = 140  # gray levels under which a pixel is surely ink


def corrected(book: Book, workspace: Workspace, workers: int = 1) -> Book:
    """The book with its printed rules as they were meant, for the LaTeX to be made from. `book` stays as it is."""
    began = time.monotonic()
    ruled = [page for page in book.pages if page.rules]
    if not ruled:
        return book
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        strokes = list(pool.map(lambda page: _on_page(page, workspace), ruled))
    points = np.array([s.width * 72 / page.dpi for page, own in zip(ruled, strokes) for s in own])
    kinds = iter(_kinds(points).tolist())
    rules = {page.index: [_rule(s, next(kinds) * page.dpi / 72) for s in own] for page, own in zip(ruled, strokes)}
    log.info("emit: %d printed rules made even, from %d (%.1f s)", len(points), sum(len(p.rules) for p in ruled),
             time.monotonic() - began)
    return replace(book, pages=[replace(p, rules=rules[p.index]) if p.index in rules else p for p in book.pages])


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

    def shares(self, other: _Stroke) -> float:
        """How much of the shorter one's length runs beside the other."""
        both = min(self.high, other.high) - max(self.low, other.low)
        return both / max(min(self.high - self.low, other.high - other.low), 1.0)


def _on_page(page: Page, workspace: Workspace) -> list[_Stroke]:
    """The page's rules, measured and straight."""
    strokes = [_stroke(rule) for rule in page.rules]
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray or page.images.master)), cv2.IMREAD_GRAYSCALE)
    if gray is not None:
        dark = gray[gray < DARK]
        ink = float(np.percentile(dark, 20)) if dark.size else 0.0
        found: list[_Stroke] = []
        for stroke in (s for old in strokes for s in _measured(gray, old, ink)):
            if not any(s.upright == stroke.upright and s.shares(stroke) > 0.5
                       and abs(s.across((stroke.low + stroke.high) / 2) - stroke.at) <= 1.2 for s in found):
                found.append(stroke)
        strokes = _run_on(gray, found, ink, page.dpi / 72)
    bp = page.dpi / 72
    straight = [s for s in strokes if abs(s.slope) <= TILT]
    slanted = [s for s in strokes if abs(s.slope) > TILT]
    straight = [replace(s, slope=0.0) for s in _joined(straight, bp)]
    _met(straight, bp)
    return straight + slanted


def _measured(gray: np.ndarray, stroke: _Stroke, ink: float) -> list[_Stroke]:
    """A rule as the gray image shows it: with its true thickness, and as two where it is a double one."""
    off = np.arange(-REACH, REACH + STEP / 2, STEP)
    profile = np.median(_seen(gray, stroke, stroke.low, stroke.high, off, ink), axis=0)
    own = max(stroke.width / 2, 1.0) + STEP
    found = []
    for first, top, last in _peaks(profile):
        if abs(off[top]) <= own:
            part = profile[first:last + 1]
            middle = float(np.average(off[first:last + 1], weights=part))
            found.append(replace(stroke, at=stroke.at + middle, width=float(part.sum()) * STEP))
    return found or [stroke]


def _run_on(gray: np.ndarray, strokes: list[_Stroke], ink: float, bp: float) -> list[_Stroke]:
    """The strokes, those of double rules as long as their other half where the gray image shows them that long."""
    out = []
    off = np.arange(-REACH, REACH + STEP / 2, STEP)
    for own in strokes:
        beside = [s for s in strokes if s is not own and s.upright == own.upright and s.shares(own) > 0.5
                  and abs(s.across((own.low + own.high) / 2) - own.at) <= BESIDE * bp]
        low, high = min([own.low, *(s.low for s in beside)]), max([own.high, *(s.high for s in beside)])
        goes_on = []
        for a, b in ((low, own.low), (own.high, high)):
            shown = _seen(gray, own, a, b, off, ink)[:, np.abs(off) <= 1].max(axis=1) >= PEAK
            goes_on.append(b - a > 1 and shown.mean() >= RUNS)
        a, b = low if goes_on[0] else own.low, high if goes_on[1] else own.high
        out.append(replace(own, low=a, high=b, at=own.across((a + b) / 2)))
    return out


def _joined(strokes: list[_Stroke], bp: float) -> list[_Stroke]:
    """The strokes with the pieces of one rule made one, or brought onto one line. bp: pixels in a point."""
    out: list[_Stroke] = []
    for new in sorted(strokes, key=lambda s: s.low - s.high):  # the longest first
        for n, old in enumerate(out):
            middle = (new.low + new.high) / 2
            if old.upright != new.upright or abs(old.across(middle) - new.at) > SAME * bp:
                continue
            gap = max(new.low - old.high, old.low - new.high)
            low, high = min(old.high, new.high), max(old.low, new.low)  # what lies between them
            runs_on = any(s.upright == old.upright and s is not new and s is not old and s.low <= low and s.high >= high
                          and abs(s.at - old.at) <= BESIDE * bp for s in strokes)
            if gap <= GAP * bp or runs_on:
                a, b = min(old.low, new.low), max(old.high, new.high)
                out[n] = replace(old, low=a, high=b, at=old.across((a + b) / 2))
            else:
                out.append(replace(new, at=old.at, slope=0.0))  # on the line that the longer one will be on
            break
        else:
            out.append(new)
    return out


def _met(strokes: list[_Stroke], bp: float) -> None:
    """Brings the ends of rules that nearly meet together, and the ends of rules side by side."""
    before = [replace(s) for s in strokes]
    free = set()
    for n, (stroke, old) in enumerate(zip(strokes, before)):
        for end in ("low", "high"):
            side, here = (-1 if end == "low" else 1), getattr(old, end)
            near = [s for s in before if s.upright != old.upright and abs(s.at - here) <= MEET * bp
                    and s.low - MEET * bp <= old.at <= s.high + MEET * bp]
            if not near:
                free.add((n, end))
                continue
            meets = min(near, key=lambda s: abs(s.at - here))
            setattr(stroke, end, meets.at + side * meets.width / 2)
    for n, end in sorted(free):
        old = before[n]
        beside = [getattr(s, end) for s in before if s.upright == old.upright and abs(s.at - old.at) <= BESIDE * bp
                  and abs(getattr(s, end) - getattr(old, end)) <= MEET * bp]
        setattr(strokes[n], end, float(np.mean(beside)))


def _kinds(widths: np.ndarray) -> np.ndarray:
    """Each thickness replaced by that of its kind, the most common one near it. Zero stays."""
    out = widths.copy()
    left = widths > 0
    while left.any():
        logs = np.log(widths[left])
        bins = np.round((logs - logs.min()) / (KIND / 4)).astype(int)
        counts = np.convolve(np.bincount(bins), np.ones(5), "same")
        peak = logs.min() + int(np.argmax(counts)) * KIND / 4
        near = left & (np.abs(np.log(np.maximum(widths, 1e-6)) - peak) <= 2 * KIND)
        if not near.any():
            break
        out[near] = float(np.median(widths[near]))
        left &= ~near
    return out


def _seen(gray: np.ndarray, stroke: _Stroke, low: float, high: float, off: np.ndarray, ink: float) -> np.ndarray:
    """How dark it is, from paper (0) to ink (1), at SAMPLES places from low to high along a stroke's line (rows) and at
    these distances across it (columns)."""
    along = low + (high - low) * (np.arange(SAMPLES) + 0.5) / SAMPLES
    across = (stroke.at + stroke.slope * (along - (stroke.low + stroke.high) / 2))[:, None] + off
    along = np.repeat(along[:, None], len(off), axis=1)
    x, y = (across, along) if stroke.upright else (along, across)
    seen = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    paper = np.percentile(seen, 90, axis=1)[:, None]
    return np.clip((paper - seen) / np.maximum(paper - ink, 1.0), 0, 1)


def _peaks(profile: np.ndarray) -> list[tuple[int, int, int]]:
    """The strokes in a profile across a rule: where each begins, is darkest and ends."""
    tops = [i for i in range(1, len(profile) - 1)
            if profile[i] >= PEAK and profile[i] >= profile[i - 1] and profile[i] > profile[i + 1]]
    kept: list[int] = []
    for i in tops:
        if kept and profile[kept[-1]:i + 1].min() > VALLEY * min(profile[kept[-1]], profile[i]):
            kept[-1] = max(kept[-1], i, key=lambda k: profile[k])
        else:
            kept.append(i)
    parts = [0, *(a + int(np.argmin(profile[a:b + 1])) for a, b in zip(kept, kept[1:])), len(profile) - 1]
    return [(parts[n], top, parts[n + 1]) for n, top in enumerate(kept)]


def _stroke(rule: Rule) -> _Stroke:
    if rule.upright:
        low, high, a, b = rule.y0, rule.y1, rule.x0, rule.x1
    else:
        low, high, a, b = rule.x0, rule.x1, rule.y0, rule.y1
    if low > high:
        low, high, a, b = high, low, b, a
    return _Stroke(rule.upright, low, high, (a + b) / 2, (b - a) / max(high - low, 1.0), rule.thickness, rule.ink)


def _rule(stroke: _Stroke, thickness: float) -> Rule:
    a, b = stroke.across(stroke.low), stroke.across(stroke.high)
    if stroke.upright:
        return Rule(a, stroke.low, b, stroke.high, thickness, stroke.ink)
    return Rule(stroke.low, a, stroke.high, b, thickness, stroke.ink)
