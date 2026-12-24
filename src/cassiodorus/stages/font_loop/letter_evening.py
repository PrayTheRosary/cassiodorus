"""Even letters: the outlines of a font stood upright and set on common levels.

A rebuilt letter is the mean of its prints. Of a rare one, or of a heading's capitals, there are few, and each was
printed from metal that was worn, stood a little askew or was inked on one side. The mean keeps some of that: feet a
hundredth of the em above or below the line, stems that lean, serifs that slope. The typeface had none of it, and its
letters agree about where they stand, so the font itself tells what is right:

- stems: in an upright font, a letter whose stems lean is set upright by a shear. An italic's letters do not share one
  slant exactly, in good type either (up to 3 degrees apart), and are left as they are;
- levels: letters end, below and above, in flat strokes (serifs, bars) or in rounds and points. Type gives capitals,
  figures, tall letters, short ones and those that hang below the line a height each. Where several letters of such a
  kind end close together, that is its level, and a letter that ends near it is moved and stretched to end on it. Flat
  ends and rounds have levels of their own, since rounds reach a little farther. Flat feet by the baseline stand on it;
- flat ends are levelled, and their small bumps pressed flat;
- an accented lowercase letter is the plain letter with an accent (share_bodies).

Only small faults are mended. An end farther from its kind's levels than MAX_SNAP_DISTANCE_UPM is the letter's design
and stays, and so do marks and stops, which share no level. On 16 published fonts the median letter moves by 0 to 5
units of a thousand.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np

from cassiodorus.shared.model import ALTERNATE_CODE_POINT_OFFSET, to_alternate_character

Contours = list[list[tuple]]  # each contour's commands with their points: ("M", p), ("L", p), ("C", p, p, p)

POINTS_PER_CURVE = 8  # points a curve is measured at
# font units are thousandths of the em
MAX_STEM_DEVIATION_DEG = 6.0  # degrees off the font's lean within which an edge is a stem's...
MIN_STEM_LENGTH_UPM = 250.0  # ...and the length of such edges that tells how a letter leans
MAX_CORRECTED_LEAN_DEG = 3.0  # degrees a letter is set upright by at most
MAX_UPRIGHT_LEAN_DEG = 2.0  # degrees: a font that leans less is meant to stand upright
# how near a letter's end, and how steep in degrees, the edges are that make its end
MAX_END_DISTANCE_UPM, MAX_END_SLOPE_DEG = 32.0, 60.0
# degrees off the level that a flat end runs at most, and within which its edges agree...
MAX_FLAT_END_SLOPE_DEG, MAX_FLAT_EDGE_DEVIATION_DEG = 6.0, 3.0
# ...and the share of the end, and its width, that they make up (published fonts: from 0.58 in flat ends, but for X and
# Y; up to 0.38 in rounds, and 0.45 in Q)
MIN_FLAT_SHARE, MIN_FLAT_WIDTH_UPM = 0.4, 50.0
MIN_WIDTH_FOR_SLOPE_UPM = 140.0  # width of a flat end whose slope can be told
STEMMED_LETTERS = frozenset("BDEFHIJKLMNPRTUbdfhijklmnpqrtu14ꝑßıſ")  # letters with a stem; rounds only seem to lean
# letters that end in points below, above: some faces cut those flat
POINTED_END_LETTERS = frozenset("VWvw"), frozenset("A14")
# letters that end in a foot or flag, and in a round or point beside it
MIXED_END_LETTERS = frozenset("aduMNR"), frozenset("mnpru")
# how letters end below and above, whatever a worn print looks like: all of an upright font, the capitals of an italic
FLAT_END_LETTERS = frozenset("ABDEFHIKLMNPRTXYZfhiklmnprxz"), frozenset("BDEFHIKLMNPRTUXYZxz")
ROUND_END_LETTERS = frozenset("CGJOQSUbceostgjy"), frozenset("CGOQSaceos")
FLAGGED_LETTERS = frozenset("bdhijklmnpru")  # letters with a flag above, which slopes in many faces...
MAX_FLAT_FLAG_SLOPE_DEG = 2.0  # ...by more degrees than this: it is no flat end then
END_KINDS_BY_LETTER = {**dict.fromkeys("bdfhklßſ", ("short", "tall")), **dict.fromkeys("jp", ("hanging", "flag")),
                       **dict.fromkeys("gqy", ("hanging", "short")), **dict.fromkeys("imnru", ("short", "flag")),
                       "Q": ("", "capital"), "J": ("", "capital"), "t": ("short", "")}
# which letters end together below and above, but for capitals, figures and short letters, whose kind is the same twice
MAX_LEVELED_SLOPE = 0.05  # slope that is levelled at most
MIN_LETTERS_FOR_LEVEL = 4  # letters that end together, at least, where the typeface has a level...
LEVEL_DEVIATION_UPM = 14.0  # ...this close to it (the deviation they are counted with)
# how far rounds reach past the flat ends: at least, as a rule and at most (published fonts)
ROUND_OVERSHOOT_RANGE_UPM = 5.0, 12.0, 22.0
MAX_SNAP_DISTANCE_UPM = 32.0, 24.0  # how far from its level a flat end, or a round or point, may be to be set on it
# bumps up to the first height are pressed to this share, those above the second left alone
BUMP_PRESSING_LIMITS = 8.0, 15.0, 0.2
# an accented letter's body is as large as the plain letter, but for so much in width, where a hairline's end may have
# been lost in one of them, and in height
MAX_BODY_WIDTH_DIFFERENCE_UPM, MAX_BODY_HEIGHT_DIFFERENCE_UPM = 90.0, 40.0
# share of a letter's height that a contour must share with its largest one to be no dot or accent
MIN_BODY_OVERLAP_SHARE = 0.25


def share_bodies(letters: dict[str, Contours]) -> dict[str, Contours]:
    """The outlines with every accented lowercase letter made of the plain letter and its own accent, as type founders
    made them. Capitals keep theirs, since some were cut lower to make room for the accent, and so does a letter whose
    accent touches it or whose body is of another size than the plain letter: it is misread, or another design."""
    shared = dict(letters)
    for accented_key, contours in letters.items():
        plain = _strip_accents(accented_key)
        # a second shape goes with a second shape
        plain_key = plain if ord(accented_key[0]) < ALTERNATE_CODE_POINT_OFFSET else to_alternate_character(plain)
        if (len(plain) != 1 or not plain.islower() or plain == accented_key or plain_key not in letters
            or plain_key == accented_key):
            continue
        polylines, plain_polylines = ([_flatten_contour(c) for c in letters[key]] for key in (accented_key, plain_key))
        if not polylines or not plain_polylines:
            continue
        body_flags, plain_body_flags = _mark_body_contours(polylines), _mark_body_contours(plain_polylines)
        (x0, y0, x1, y1), (u0, v0, u1, v1) = (
            (*np.min(pts, axis=0), *np.max(pts, axis=0))
            for pts in (np.vstack(_extract_body(polylines)), np.vstack(_extract_body(plain_polylines))))
        if (all(body_flags) or abs(x1 - x0 - u1 + u0) > MAX_BODY_WIDTH_DIFFERENCE_UPM
            or max(abs(y0 - v0), abs(y1 - v1)) > MAX_BODY_HEIGHT_DIFFERENCE_UPM):
            continue
        dx = (x0 + x1 - u0 - u1) / 2
        shared[accented_key] = ([[(c[0], *((x + dx, y) for x, y in c[1:])) for c in contour]
                                 for contour, is_body in zip(letters[plain_key], plain_body_flags) if is_body]
                                + [contour for contour, is_body in zip(contours, body_flags) if not is_body])
    return shared


def even_out_letters(letters: dict[str, Contours]) -> dict[str, Contours]:
    """The outlines of one font's letters, in font units on their baseline, made even (see the module docstring)."""
    polylines = {k: _extract_body([_flatten_contour(c) for c in v]) for k, v in letters.items()
                 if any(len(c) > 1 for c in v)}
    if not polylines:
        return letters
    plain_letters = {k: _strip_accents(k) for k in polylines}
    font_lean = _measure_font_lean([body for k, body in polylines.items() if plain_letters[k][0] in STEMMED_LETTERS]
                                   or list(polylines.values()))
    shears = {}
    for key, body in polylines.items():
        lean = _measure_stem_lean(body, 0.0) if font_lean == 0 and set(plain_letters[key]) & STEMMED_LETTERS else None
        shears[key] = 0.0 if lean is None or abs(lean) > MAX_CORRECTED_LEAN_DEG else -np.tan(np.radians(lean))
        for polyline in body:
            polyline[:, 0] += shears[key] * polyline[:, 1]
    ends = {k: tuple(_measure_end(body, side, plain_letters[k], font_lean == 0) for side in (-1, 1))
            for k, body in polylines.items()}
    pointed_ends = {(k, side) for k in polylines for side in (0, 1) if plain_letters[k] in POINTED_END_LETTERS[side]}
    kinds = {k: _find_end_kinds(plain_letters[k]) for k in polylines}
    levels = {}
    for side, outward in enumerate((-1, 1)):
        for kind in {k[side] for k in kinds.values()} - {""}:
            ends_of_kind = [ends[k][side] for k in polylines if kinds[k][side] == kind]
            flat_ys, round_ys = ([e.y for e in ends_of_kind if e.flat == is_flat] for is_flat in (True, False))
            levels[side, kind, True] = _find_levels(flat_ys, side == 0 and kind != "hanging")
            levels[side, kind, False] = [_place_round_level(y, levels[side, kind, True], outward)
                                         for y in _find_levels(round_ys, False)]

    def find_goal(key: str, side: int) -> float:
        """Where the letter's end belongs. A font with few flags has them end with the other short letters."""
        end, kind = ends[key][side], kinds[key][side]
        candidate_levels = []
        for is_flat in {end.flat, True} if (key, side) in pointed_ends else {end.flat}:
            candidate_levels += levels.get((side, kind, is_flat)) or (levels.get((side, "short", is_flat), [])
                                                                      if kind == "flag" else [])
        return _snap_to_level(end, candidate_levels)

    goals = {k: (find_goal(k, 0), find_goal(k, 1)) for k in polylines}

    def move_point(key: str, point: tuple[float, float]) -> tuple[float, float]:
        bottom_end, top_end = ends[key]
        x, y = point[0] + shears[key] * point[1], point[1]
        height_share = float(np.clip((y - bottom_end.y) / max(top_end.y - bottom_end.y, 1.0), 0, 1))
        y -= (1 - height_share) * bottom_end.slope * (x - bottom_end.middle) + height_share * top_end.slope * (
            x - top_end.middle
        )
        bottom_goal, top_goal = goals[key]
        height_share = float(np.clip((y - bottom_end.y) / max(top_end.y - bottom_end.y, 1.0), 0, 1))
        y += (1 - height_share) * (bottom_goal - bottom_end.y) + height_share * (top_goal - top_end.y)
        for side, (end, goal) in enumerate(((bottom_end, bottom_goal), (top_end, top_goal))):
            if end.flat and (key, side) not in pointed_ends and end.flat_x_range[0] <= x <= end.flat_x_range[1]:
                y = float(_press_bumps(np.float64(y), goal))
        return x, y

    return {k: [[(c[0], *(move_point(k, p) for p in c[1:])) for c in contour] for contour in v] if k in polylines else v
            for k, v in letters.items()}


@dataclass
class _LetterEnd:
    """How a letter ends below or above."""

    y: float
    flat: bool
    slope: float = 0.0
    middle: float = 0.0  # the x its slope turns about
    flat_x_range: tuple[float, float] = (-np.inf, np.inf)  # the x between which it is flat


def _extract_body(polylines: list[np.ndarray]) -> list[np.ndarray]:
    """The contours of the letter itself, without a dot or an accent."""
    return [p for p, is_body in zip(polylines, _mark_body_contours(polylines)) if is_body]


def _mark_body_contours(polylines: list[np.ndarray]) -> list[bool]:
    """Which contours are of the letter itself, not of a dot or an accent."""
    y_spans = np.array([(p[:, 1].min(), p[:, 1].max()) for p in polylines])
    box_areas = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in polylines]
    low, high = y_spans[int(np.argmax(box_areas))]
    overlaps = np.minimum(y_spans[:, 1], high) - np.maximum(y_spans[:, 0], low)
    return [bool(s >= MIN_BODY_OVERLAP_SHARE * (high - low) or s > 0
                 and s >= 0.99 * np.ptp(p[:, 1]))  # a counter lies within
            for p, s in zip(polylines, overlaps)]


def _flatten_contour(contour: list[tuple]) -> np.ndarray:
    """A contour as points along it, closed."""
    t = np.linspace(0, 1, POINTS_PER_CURVE + 1)[1:, None]
    points = [np.array([contour[0][1]], float)]
    for command in contour[1:]:
        start = points[-1][-1]
        if command[0] == "C":
            a, b, c = (np.array(p, float) for p in command[1:])
            points.append((1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t ** 2 * b + t ** 3 * c)
        else:
            points.append(np.array([command[1]], float))
    points.append(points[0][:1])
    return np.vstack(points)


def _measure_font_lean(letters: list[list[np.ndarray]]) -> float:
    """The lean most stems of the font share."""
    directions = np.vstack([_measure_edges(lines)[1] for lines in letters])
    lengths = np.hypot(*directions.T)
    angles = (np.degrees(np.arctan2(directions[:, 0], directions[:, 1])) + 90) % 180 - 90
    is_near_upright = np.abs(angles) <= 30
    if not is_near_upright.any():
        return 0.0
    length_by_angle = np.bincount(np.round(angles[is_near_upright] + 30).astype(int), lengths[is_near_upright], 61)
    length_by_angle = np.convolve(length_by_angle, np.ones(3), "same")
    peak = float(np.argmax(length_by_angle) - 30)
    is_near_peak = np.abs(angles - peak) <= 3
    lean = _compute_weighted_median(angles[is_near_peak], lengths[is_near_peak])
    return 0.0 if abs(lean) < MAX_UPRIGHT_LEAN_DEG else lean


def _measure_stem_lean(polylines: list[np.ndarray], expected_lean: float) -> float | None:
    """How a letter's stems lean, in degrees to the right; None when it has none."""
    _, directions = _measure_edges(polylines)
    lengths = np.hypot(*directions.T)
    angles = np.degrees(np.arctan2(directions[:, 0], directions[:, 1]))
    angles = (angles + 90) % 180 - 90  # up or down is the same edge
    is_stem = (np.abs(angles - expected_lean) <= MAX_STEM_DEVIATION_DEG) & (lengths > 0)
    return (_compute_weighted_median(angles[is_stem], lengths[is_stem])
            if lengths[is_stem].sum() >= MIN_STEM_LENGTH_UPM else None)


def _measure_end(polylines: list[np.ndarray], side: int, plain: str = "", is_upright: bool = True) -> _LetterEnd:
    """The letter's end below (side -1) or above (side 1). plain: the letter without its accent; is_upright: the font
    is."""
    is_shape_known = is_upright or plain.isupper()
    middles, directions = _measure_edges(polylines)
    outermost_y = side * max((side * p[:, 1]).max() for p in polylines)
    edge_widths, distances = np.abs(directions[:, 0]), np.abs(middles[:, 1] - outermost_y)
    angles = np.degrees(np.arctan2(directions[:, 1] * np.sign(directions[:, 0]), edge_widths + 1e-9))
    is_near_end = (distances <= MAX_END_DISTANCE_UPM) & (np.abs(angles) <= MAX_END_SLOPE_DEG) & (edge_widths > 0)
    if not is_near_end.any() or is_shape_known and plain in ROUND_END_LETTERS[side > 0]:
        return _LetterEnd(outermost_y, False)
    x_directions = np.sign(directions[:, 0])  # the far side of a serif runs the other way round
    is_near_end &= x_directions == (1 if (edge_widths * x_directions * np.exp(-distances / 8))[is_near_end].sum() > 0
                                    else -1)
    slopes = np.arange(-MAX_FLAT_END_SLOPE_DEG, MAX_FLAT_END_SLOPE_DEG + 0.1, 0.5)
    width_by_slope = [edge_widths[is_near_end & (np.abs(angles - slope) <= MAX_FLAT_EDGE_DEVIATION_DEG)].sum()
                      for slope in slopes]
    best_idx = int(np.argmax(width_by_slope))
    is_flat = is_near_end & (np.abs(angles - slopes[best_idx]) <= MAX_FLAT_EDGE_DEVIATION_DEG)
    if width_by_slope[best_idx] < max(MIN_FLAT_SHARE * edge_widths[is_near_end].sum(), MIN_FLAT_WIDTH_UPM):
        if not (is_shape_known and plain in FLAT_END_LETTERS[side > 0]):
            return _LetterEnd(outermost_y, False)
        is_flat = is_near_end  # worn or lumpy, but flat by design
    x, y, w = *middles[is_flat].T, edge_widths[is_flat]
    if (side > 0 and plain in FLAGGED_LETTERS and abs(_compute_weighted_median(angles[is_flat],
                                                                               w)) > MAX_FLAT_FLAG_SLOPE_DEG):
        return _LetterEnd(outermost_y, False)
    middle_x = float(np.average(x, weights=w))
    if plain in MIXED_END_LETTERS[side > 0]:  # the foot is what most of the flat edges agree on
        foot_y = y[int(np.argmax((np.exp(-((y[:, None] - y) / 4) ** 2 / 2) * w).sum(axis=1)))]
        is_on_foot = np.abs(y - foot_y) <= 6
        return _LetterEnd(_compute_weighted_median(y[is_on_foot], w[is_on_foot]), True, 0.0, middle_x,
                          (float(x[is_on_foot].min()) - 20, float(x[is_on_foot].max()) + 20))
    slope = 0.0
    if np.ptp(x) >= MIN_WIDTH_FOR_SLOPE_UPM:
        x_variance = np.average((x - middle_x) ** 2, weights=w)
        slope = float(np.average((x - middle_x) * (y - np.average(y, weights=w)), weights=w) / x_variance)
        median_slope = float(np.tan(np.radians(_compute_weighted_median(angles[is_flat],
                                                                        # a u's bowl beside its foot is lower, but level
                                                                        w))))
        slope = (np.sign(slope) * min(abs(slope), abs(median_slope), MAX_LEVELED_SLOPE)
                 if slope * median_slope > 0 else 0.0)
    return _LetterEnd(_compute_weighted_median(y - slope * (x - middle_x), w), True, slope, middle_x)


def _find_end_kinds(letters: str) -> tuple[str, str]:
    """What a letter ends together with below and above; "" where nothing. A ligature does where its letters agree."""
    kinds = set()
    for letter in letters:
        kind = {"Lu": "capital", "Ll": "short", "Nd": "figure"}.get(unicodedata.category(letter), "")
        kinds.add(END_KINDS_BY_LETTER.get(letter, (kind, kind)))
    below, above = ({k[side] for k in kinds} for side in (0, 1))
    return below.pop() if len(below) == 1 else "", above.pop() if len(above) == 1 else ""


def _find_levels(ends: list[float], has_baseline: bool) -> list[float]:
    """The levels that several of the ends lie at. has_baseline: the one by the baseline is the baseline."""
    heights = np.array(ends)
    levels = []
    while len(heights) >= MIN_LETTERS_FOR_LEVEL:
        neighbor_counts = np.exp(-((heights[:, None] - heights) / LEVEL_DEVIATION_UPM) ** 2 / 2).sum(axis=0)
        if neighbor_counts.max() < MIN_LETTERS_FOR_LEVEL * 0.75:
            break
        level = float(np.median(heights[np.abs(heights
                                               - heights[int(np.argmax(neighbor_counts))]) <= 2 * LEVEL_DEVIATION_UPM]))
        levels.append(0.0 if has_baseline and abs(level) <= MAX_SNAP_DISTANCE_UPM[0] else level)
        heights = heights[np.abs(heights - level) > 3 * LEVEL_DEVIATION_UPM]
    return levels


def _place_round_level(level: float, flat_levels: list[float], side: int) -> float:
    """Where the rounds that end at a level should end: a little past the flat ends beside it."""
    nearest_flat = min(flat_levels, key=lambda y: abs(y - level), default=None)
    if nearest_flat is None or abs(nearest_flat - level) > MAX_SNAP_DISTANCE_UPM[0]:
        return level
    least, usual, most = ROUND_OVERSHOOT_RANGE_UPM
    overshoot = side * (level - nearest_flat)
    return nearest_flat + side * (usual if overshoot < least else min(overshoot, most))


def _strip_accents(key: str) -> str:
    """The letters of a glyph without their accents; a second shape's are those of the first."""
    first_shape = "".join(chr(ord(c) - ALTERNATE_CODE_POINT_OFFSET) if ord(c) >= ALTERNATE_CODE_POINT_OFFSET else c
                          for c in key)
    return "".join(c for c in unicodedata.normalize("NFD", first_shape) if not unicodedata.combining(c)) or first_shape


def _measure_edges(polylines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The middles of all edges, and their directions with their lengths."""
    middles = [(p[1:] + p[:-1]) / 2 for p in polylines]
    return np.vstack(middles), np.vstack([p[1:] - p[:-1] for p in polylines])


def _compute_weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative_weights = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative_weights, cumulative_weights[-1] / 2)])


def _snap_to_level(end: _LetterEnd, levels: list[float]) -> float:
    """Where the end belongs."""
    nearest = min(levels, key=lambda v: abs(v - end.y), default=end.y)
    return nearest if abs(nearest - end.y) <= MAX_SNAP_DISTANCE_UPM[not end.flat] else end.y


def _press_bumps(y: np.ndarray, level: float) -> np.ndarray:
    """Heights with the bumps of a flat end pressed towards its level."""
    low, high, share = BUMP_PRESSING_LIMITS
    distances = np.abs(y - level)
    pressed = np.where(distances <= low, share * distances,
                       share * low + (distances - low) * (high - share * low) / (high - low))
    return np.where(distances < high, level + np.sign(y - level) * pressed, y)
