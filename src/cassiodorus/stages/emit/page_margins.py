"""One size of page and even margins, for the LaTeX.

A page lies a little differently on each scan, and each scan was cut a little differently, so in the finished book the
print would jump about from page to page. Here every page gets the book's usual size, and everything on it moves
together to where print usually stands on that side of the book (left and right pages have margins of their own).
Nothing on a page changes its place against the rest.

Where a page belongs is a vote. Its printed rules, the edges its lines of text share, its running header, its first and
its last line each have a usual place on that side of the book; the page moves by the step that brings the most of them
there. Pages that have nothing in common with the others (titles, plates) move as their neighbors do.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from cassiodorus.shared.model import Book, Line, Page, RegionType

log = logging.getLogger(__name__)
# lengths in points (1/72 inch)
BIN = 0.25
SPREADS = 4.0, 2.0, 1.0, 0.6, 0.6  # how near its usual place a thing counts, from the first pass to the last
FARTHEST = 0.07  # share of the page's width or height that a page is moved by at most
LIKELY = 0.025, 0.01  # shares of width and height that such steps spread by: a page could land a line too high or low
AGREE = 1.0  # a thing within this of where most of its kind stand is in its place
USUAL = 0.2  # share of a side's pages that have something in one place, for that to be a usual place
VOTES = 0.75  # what a page's things in their usual places weigh together, at least, for it to be moved by them
LONG = 0.33  # share of the page's width or height that a rule is long enough to count at
FEW = 6  # pages of a side below which it has no usual places
SAME_SIZE = 0.08  # share by which a page's size differs from the usual one at most to be made that size
NEAR = 5  # pages before and after one that has no place of its own which tell how it moves
# What each kind of thing weighs in the vote. A chapter may begin or end on a page, and frames are not all equally
# high (those of the 1852 Missale vary by 12 points): what stands at a page's foot says less than what is at its head.
WEIGHTS = {"rule": 1.0, "left": 1.0, "right": 1.0, "header": 1.0, "first": 0.5, "last": 0.25, "low rule": 0.25}


@dataclass(frozen=True)
class Sheet:
    """A page of the finished book, in points: its size, and how far right and down its print moves on it."""

    width: float
    height: float
    right: float = 0.0
    down: float = 0.0


@dataclass(frozen=True)
class _Thing:
    kind: str
    at: float
    share: float  # of its kind's weight


def sheets(book: Book) -> dict[int, Sheet]:
    """The sheet each page of the book is printed on, by the page's index."""
    sizes = {p.index: (p.width * 72 / p.dpi, p.height * 72 / p.dpi) for p in book.pages}
    if not sizes:
        return {}
    usual = np.median(np.array(list(sizes.values())), axis=0)
    alike = [p for p in book.pages if all(abs(a - b) <= SAME_SIZE * b for a, b in zip(sizes[p.index], usual))]
    out = {i: Sheet(*size) for i, size in sizes.items()}
    moved: dict[int, list[float]] = {p.index: [0.0, 0.0] for p in alike}
    for side in (0, 1):
        pages = [p for p in alike if p.index % 2 == side]
        for axis, things in enumerate((_across, _down)):
            for i, step in _steps({p.index: things(p) for p in pages}, float(usual[axis]), LIKELY[axis]).items():
                moved[i][axis] = step
    for i, (right, down) in moved.items():
        out[i] = Sheet(float(usual[0]), float(usual[1]), right, down)
    steps = np.abs(np.array(list(moved.values()))) if moved else np.zeros((1, 2))
    log.info("emit: %d of %d pages made %.1f by %.1f pt; print moved %.1f pt across, %.1f down (median), %.1f at most",
             len(alike), len(sizes), *usual, *np.median(steps, axis=0), steps.max())
    return out


def _across(page: Page) -> list[_Thing]:
    """What tells where the page stands sideways."""
    k = 72 / page.dpi
    lines = _text(page)
    out = [_Thing(kind, at * k, 1 / len(lines)) for ln in lines
           for kind, at in (("left", ln.box.x), ("right", ln.box.right))]
    return out + _rules("rule", [(r.x0 + r.x1) / 2 * k for r in page.rules
                                 if r.upright and r.length > LONG * page.height])


def _down(page: Page) -> list[_Thing]:
    """What tells where the page stands up and down."""
    k = 72 / page.dpi
    level = [(r.y0 + r.y1) / 2 for r in page.rules if not r.upright and r.length > LONG * page.width]
    out = _rules("rule", [y * k for y in level if y < page.height / 2])
    out += _rules("low rule", [y * k for y in level if y >= page.height / 2])
    header = [_foot(ln) for r in page.regions if r.type is RegionType.RUNNING_HEADER for ln in r.lines]
    if header:
        out.append(_Thing("header", float(np.median(header)) * k, 1.0))
    if lines := [_foot(ln) for ln in _text(page)]:
        out += [_Thing("first", min(lines) * k, 1.0), _Thing("last", max(lines) * k, 1.0)]
    return out


def _steps(things: dict[int, list[_Thing]], length: float, spread_by: float) -> dict[int, float]:
    """How far each page of one side moves along one axis, so that its things stand where they usually do.

    length: the page's along that axis; spread_by: the share of it that such steps spread by."""
    if len(things) < FEW:
        return dict.fromkeys(things, 0.0)
    size = int(max((t.at for own in things.values() for t in own), default=0) / BIN) + 2
    reach = int(FARTHEST * length / BIN)
    likely = np.exp(-0.5 * (np.arange(-reach, reach + 1) * BIN / (spread_by * length)) ** 2)
    steps = dict.fromkeys(things, 0.0)
    for spread in SPREADS:
        places = _places(things, steps, size, reach, spread)
        votes = {i: _votes(own, places, reach) * likely for i, own in things.items()}
        steps = {i: (int(np.argmax(v)) - reach) * BIN if v.max() > 0 else 0.0 for i, v in votes.items()}
    peaks = {kind: _usual(things, steps, kind) for kind in WEIGHTS}
    sure = {i for i, own in things.items() if _agreed(own, steps[i], peaks) >= VOTES}
    if len(sure) < FEW:
        return dict.fromkeys(things, 0.0)
    middle = float(np.median([steps[i] for i in sure]))
    known = {i: steps[i] - middle for i in sorted(sure)}
    at = np.array(list(known))
    out = {}
    for i in things:
        near = [known[int(j)] for j in at[np.abs(at - i) <= 2 * NEAR]]  # a side has every other page
        out[i] = known[i] if i in known else float(np.median(near)) if near else 0.0
    return out


def _places(things: dict[int, list[_Thing]], steps: dict[int, float], size: int, reach: int,
            spread: float) -> dict[str, np.ndarray]:
    """For each kind of thing, how usual each place is over all pages, with room to move at both ends."""
    out: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(size + 2 * reach))
    for i, own in things.items():
        for t in own:
            out[t.kind][min(max(round((t.at + steps[i]) / BIN) + reach, 0), size + 2 * reach - 1)] += t.share
    width = max(round(spread / BIN), 1)
    bump = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    return {kind: np.convolve(seen, bump, "same") / len(things) for kind, seen in out.items()}


def _votes(own: list[_Thing], places: dict[str, np.ndarray], reach: int) -> np.ndarray:
    """What the things of a page say to each step it could move by, from -reach to +reach bins."""
    votes = np.zeros(2 * reach + 1)
    for t in own:
        at = round(t.at / BIN)
        seen = places[t.kind][at:at + 2 * reach + 1]
        votes[:len(seen)] += WEIGHTS[t.kind] * t.share * seen
    return votes


def _usual(things: dict[int, list[_Thing]], steps: dict[int, float], kind: str) -> np.ndarray:
    """The places where things of this kind stand on many pages."""
    found = sorted((t.at + steps[i], t.share) for i, own in things.items() for t in own if t.kind == kind)
    if not found:
        return np.zeros(0)
    at, share = np.array(found).T
    total = np.concatenate([[0.0], np.cumsum(share)])
    near = total[np.searchsorted(at, at + AGREE, "right")] - total[np.searchsorted(at, at - AGREE, "left")]
    pages = sum(any(t.kind == kind for t in own) for own in things.values())
    return at[near >= USUAL * pages * float(np.median(share))] if "rule" in kind else at[near >= USUAL * pages]


def _agreed(own: list[_Thing], step: float, peaks: dict[str, np.ndarray]) -> float:
    """What the things of a page weigh that stand in a usual place once it is moved."""
    out = 0.0
    for t in own:
        usual = peaks[t.kind]
        n = int(np.searchsorted(usual, t.at + step))
        if any(abs(usual[j] - t.at - step) <= AGREE for j in (n - 1, n) if 0 <= j < len(usual)):
            out += WEIGHTS[t.kind] * t.share
    return out


def _text(page: Page) -> list[Line]:
    return [ln for r in page.regions if r.type is RegionType.TEXT for ln in r.lines]


def _rules(kind: str, places: list[float]) -> list[_Thing]:
    return [_Thing(kind, at, 1 / len(places)) for at in places]


def _foot(line: Line) -> float:
    return line.baseline.y_at(line.box.x + line.box.w / 2) if line.baseline is not None else float(line.box.bottom)
