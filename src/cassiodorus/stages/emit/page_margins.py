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
BIN_WIDTH_PT = 0.25
VOTE_SPREADS_PT = 4.0, 2.0, 1.0, 0.6, 0.6  # how near its usual place a thing counts, from the first pass to the last
MAX_MOVE_SHARE = 0.07  # share of the page's width or height that a page is moved by at most
# shares of width and height that such steps spread by: a page could land a line too high or low
LIKELY_MOVE_SHARES = 0.025, 0.01
MAX_OFFSET_IN_PLACE_PT = 1.0  # a thing within this of where most of its kind stand is in its place
# share of a side's pages that have something in one place, for that to be a usual place
MIN_USUAL_PLACE_PAGES_SHARE = 0.2
# what a page's things in their usual places weigh together, at least, for it to be moved by them
MIN_WEIGHT_IN_PLACE = 0.75
MIN_RULE_LENGTH_SHARE = 0.33  # share of the page's width or height that a rule is long enough to count at
MIN_PAGES_PER_SIDE = 6  # pages of a side below which it has no usual places
MAX_SIZE_DIFFERENCE_SHARE = 0.08  # share by which a page's size differs from the usual one at most to be made that size
NEIGHBOR_PAGES_EACH_WAY = 5  # pages before and after one that has no place of its own which tell how it moves
# What each kind of thing weighs in the vote. A chapter may begin or end on a page, and frames are not all equally
# high (those of the 1852 Missale vary by 12 points): what stands at a page's foot says less than what is at its head.
VOTE_WEIGHT_BY_KIND = {"rule": 1.0, "left": 1.0, "right": 1.0, "header": 1.0, "first": 0.5, "last": 0.25,
                       "low rule": 0.25}


@dataclass(frozen=True)
class Sheet:
    """A page of the finished book, in points: its size, and how far right and down its print moves on it."""

    width: float
    height: float
    right: float = 0.0
    down: float = 0.0


def plan_sheets(book: Book) -> dict[int, Sheet]:
    """The sheet each page of the book is printed on, by the page's index."""
    sizes = {p.index: (p.width * 72 / p.dpi, p.height * 72 / p.dpi) for p in book.pages}
    if not sizes:
        return {}
    usual_size = np.median(np.array(list(sizes.values())), axis=0)
    usual_size_pages = [p for p in book.pages if all(abs(a - b) <= MAX_SIZE_DIFFERENCE_SHARE * b
                                                     for a, b in zip(sizes[p.index], usual_size))]
    page_sheets = {i: Sheet(*size) for i, size in sizes.items()}
    moves: dict[int, list[float]] = {p.index: [0.0, 0.0] for p in usual_size_pages}
    for side in (0, 1):
        side_pages = [p for p in usual_size_pages if p.index % 2 == side]
        for axis, find_landmarks in enumerate((_find_sideways_landmarks, _find_vertical_landmarks)):
            for page_idx, step in _find_steps({p.index: find_landmarks(p) for p in side_pages}, float(usual_size[axis]),
                                              LIKELY_MOVE_SHARES[axis]).items():
                moves[page_idx][axis] = step
    for page_idx, (right, down) in moves.items():
        page_sheets[page_idx] = Sheet(float(usual_size[0]), float(usual_size[1]), right, down)
    steps = np.abs(np.array(list(moves.values()))) if moves else np.zeros((1, 2))
    log.info("emit: %d of %d pages made %.1f by %.1f pt; print moved %.1f pt across, %.1f down (median), %.1f at most",
             len(usual_size_pages), len(sizes), *usual_size, *np.median(steps, axis=0), steps.max())
    return page_sheets


@dataclass(frozen=True)
class _Landmark:
    kind: str
    at: float
    share: float  # of its kind's weight


def _find_sideways_landmarks(page: Page) -> list[_Landmark]:
    """What tells where the page stands sideways."""
    points_per_pixel = 72 / page.dpi
    lines = _list_text_lines(page)
    landmarks = [_Landmark(kind, at * points_per_pixel, 1 / len(lines)) for ln in lines
                 for kind, at in (("left", ln.box.x), ("right", ln.box.right))]
    return landmarks + _build_rule_landmarks("rule", [(r.x0 + r.x1) / 2 * points_per_pixel for r in page.rules
                                                      if r.upright and r.length > MIN_RULE_LENGTH_SHARE * page.height])


def _find_vertical_landmarks(page: Page) -> list[_Landmark]:
    """What tells where the page stands up and down."""
    points_per_pixel = 72 / page.dpi
    level_rule_ys = [(r.y0 + r.y1) / 2 for r in page.rules if not r.upright
                     and r.length > MIN_RULE_LENGTH_SHARE * page.width]
    landmarks = _build_rule_landmarks("rule", [y * points_per_pixel for y in level_rule_ys if y < page.height / 2])
    landmarks += _build_rule_landmarks("low rule",
                                       [y * points_per_pixel for y in level_rule_ys if y >= page.height / 2])
    header_baselines = [_measure_baseline_y(ln) for r in page.regions if r.type is RegionType.RUNNING_HEADER
                        for ln in r.lines]
    if header_baselines:
        landmarks.append(_Landmark("header", float(np.median(header_baselines)) * points_per_pixel, 1.0))
    if baselines := [_measure_baseline_y(ln) for ln in _list_text_lines(page)]:
        landmarks += [_Landmark("first", min(baselines) * points_per_pixel, 1.0),
                      _Landmark("last", max(baselines) * points_per_pixel, 1.0)]
    return landmarks


def _find_steps(landmarks_by_page: dict[int, list[_Landmark]], length: float, spread_share: float) -> dict[int, float]:
    """How far each page of one side moves along one axis, so that its things stand where they usually do.

    length: the page's along that axis; spread_share: the share of it that such steps spread by."""
    if len(landmarks_by_page) < MIN_PAGES_PER_SIDE:
        return dict.fromkeys(landmarks_by_page, 0.0)
    bin_count = int(max((t.at for own in landmarks_by_page.values() for t in own), default=0) / BIN_WIDTH_PT) + 2
    max_step_bins = int(MAX_MOVE_SHARE * length / BIN_WIDTH_PT)
    step_likelihood = np.exp(-0.5 * (np.arange(-max_step_bins,
                                               max_step_bins + 1) * BIN_WIDTH_PT / (spread_share * length)) ** 2)
    steps = dict.fromkeys(landmarks_by_page, 0.0)
    for spread in VOTE_SPREADS_PT:
        places = _map_places(landmarks_by_page, steps, bin_count, max_step_bins, spread)
        votes = {i: _count_votes(own, places, max_step_bins) * step_likelihood for i, own in landmarks_by_page.items()}
        steps = {i: (int(np.argmax(v)) - max_step_bins) * BIN_WIDTH_PT if v.max() > 0 else 0.0
                 for i, v in votes.items()}
    usual_places = {kind: _find_usual_places(landmarks_by_page, steps, kind) for kind in VOTE_WEIGHT_BY_KIND}
    placed_pages = {i for i, own in landmarks_by_page.items() if _weigh_in_place(own, steps[i],
                                                                                 usual_places) >= MIN_WEIGHT_IN_PLACE}
    if len(placed_pages) < MIN_PAGES_PER_SIDE:
        return dict.fromkeys(landmarks_by_page, 0.0)
    median_step = float(np.median([steps[i] for i in placed_pages]))
    known_steps = {i: steps[i] - median_step for i in sorted(placed_pages)}
    known_pages = np.array(list(known_steps))
    final_steps = {}
    for page_idx in landmarks_by_page:
        neighbor_steps = [known_steps[int(j)]
                          for j in known_pages[np.abs(known_pages
                                                      - page_idx) <= 2
                                               * NEIGHBOR_PAGES_EACH_WAY]]  # a side has every other page
        final_steps[page_idx] = (known_steps[page_idx] if page_idx in known_steps else float(np.median(neighbor_steps))
                                 if neighbor_steps else 0.0)
    return final_steps


def _map_places(landmarks_by_page: dict[int, list[_Landmark]], steps: dict[int, float], bin_count: int,
                max_step_bins: int, spread: float) -> dict[str, np.ndarray]:
    """For each kind of thing, how usual each place is over all pages, with room to move at both ends."""
    place_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(bin_count + 2 * max_step_bins))
    for page_idx, landmarks in landmarks_by_page.items():
        for landmark in landmarks:
            place_counts[landmark.kind][min(max(round((landmark.at + steps[page_idx]) / BIN_WIDTH_PT) + max_step_bins,
                                                0), bin_count + 2 * max_step_bins - 1)] += landmark.share
    spread_bins = max(round(spread / BIN_WIDTH_PT), 1)
    bump = np.exp(-0.5 * (np.arange(-3 * spread_bins, 3 * spread_bins + 1) / spread_bins) ** 2)
    return {kind: np.convolve(seen, bump, "same") / len(landmarks_by_page) for kind, seen in place_counts.items()}


def _count_votes(landmarks: list[_Landmark], places: dict[str, np.ndarray], max_step_bins: int) -> np.ndarray:
    """What the things of a page say to each step it could move by, from -reach to +reach bins."""
    votes = np.zeros(2 * max_step_bins + 1)
    for landmark in landmarks:
        place_bin = round(landmark.at / BIN_WIDTH_PT)
        place_counts = places[landmark.kind][place_bin:place_bin + 2 * max_step_bins + 1]
        votes[:len(place_counts)] += VOTE_WEIGHT_BY_KIND[landmark.kind] * landmark.share * place_counts
    return votes


def _find_usual_places(landmarks_by_page: dict[int, list[_Landmark]], steps: dict[int, float], kind: str) -> np.ndarray:
    """The places where things of this kind stand on many pages."""
    found = sorted((t.at + steps[i], t.share) for i, own in landmarks_by_page.items() for t in own if t.kind == kind)
    if not found:
        return np.zeros(0)
    positions, shares = np.array(found).T
    summed_shares = np.concatenate([[0.0], np.cumsum(shares)])
    nearby_shares = (
        summed_shares[np.searchsorted(positions, positions + MAX_OFFSET_IN_PLACE_PT, "right")]
        - summed_shares[np.searchsorted(positions, positions - MAX_OFFSET_IN_PLACE_PT, "left")]
    )
    page_count = sum(any(t.kind == kind for t in own) for own in landmarks_by_page.values())
    return (positions[nearby_shares >= MIN_USUAL_PLACE_PAGES_SHARE * page_count * float(np.median(shares))]
            if "rule" in kind else positions[nearby_shares >= MIN_USUAL_PLACE_PAGES_SHARE * page_count])


def _weigh_in_place(landmarks: list[_Landmark], step: float, usual_places: dict[str, np.ndarray]) -> float:
    """What the things of a page weigh that stand in a usual place once it is moved."""
    weight = 0.0
    for landmark in landmarks:
        kind_places = usual_places[landmark.kind]
        next_idx = int(np.searchsorted(kind_places, landmark.at + step))
        if any(abs(kind_places[j] - landmark.at - step) <= MAX_OFFSET_IN_PLACE_PT for j in (next_idx - 1, next_idx)
               if 0 <= j < len(kind_places)):
            weight += VOTE_WEIGHT_BY_KIND[landmark.kind] * landmark.share
    return weight


def _build_rule_landmarks(kind: str, places: list[float]) -> list[_Landmark]:
    return [_Landmark(kind, at, 1 / len(places)) for at in places]


def _measure_baseline_y(line: Line) -> float:
    return (line.baseline.interpolate_y(line.box.x + line.box.w / 2)
            if line.baseline is not None else float(line.box.bottom))


def _list_text_lines(page: Page) -> list[Line]:
    return [ln for r in page.regions if r.type is RegionType.TEXT for ln in r.lines]
