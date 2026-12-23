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

Only small faults are mended. An end farther from its kind's levels than SNAP is the letter's design and stays, and so
do marks and stops, which share no level. On 16 published fonts the median letter moves by 0 to 5 units of a thousand.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np

from cassiodorus.shared.model import ALT_BASE, alternate

Contours = list[list[tuple]]  # each contour's commands with their points: ("M", p), ("L", p), ("C", p, p, p)

STEPS = 8  # points a curve is measured at
# font units are thousandths of the em
STEM = 6.0  # degrees off the font's lean within which an edge is a stem's...
STEM_LENGTH = 250.0  # ...and the length of such edges that tells how a letter leans
MOST_LEAN = 3.0  # degrees a letter is set upright by at most
UPRIGHT = 2.0  # degrees: a font that leans less is meant to stand upright
NEAR_END, STEEPEST = 32.0, 60.0  # how near a letter's end, and how steep in degrees, the edges are that make its end
LEVEL, STRAIGHT = 6.0, 3.0  # degrees off the level that a flat end runs at most, and within which its edges agree...
FLAT, LEAST_FLAT = 0.4, 50.0  # ...and the share of the end, and its width, that they make up (published fonts: from
# 0.58 in flat ends, but for X and Y; up to 0.38 in rounds, and 0.45 in Q)
WIDE = 140.0  # width of a flat end whose slope can be told
STEMMED = frozenset("BDEFHIJKLMNPRTUbdfhijklmnpqrtu14ꝑßıſ")  # letters with a stem; rounds only seem to lean
POINTED = frozenset("VWvw"), frozenset("A14")  # letters that end in points below, above: some faces cut those flat
MIXED = frozenset("aduMNR"), frozenset("mnpru")  # letters that end in a foot or flag, and in a round or point beside it
# how letters end below and above, whatever a worn print looks like: all of an upright font, the capitals of an italic
FLAT_ENDS = frozenset("ABDEFHIKLMNPRTXYZfhiklmnprxz"), frozenset("BDEFHIKLMNPRTUXYZxz")
ROUND_ENDS = frozenset("CGJOQSUbceostgjy"), frozenset("CGOQSaceos")
FLAGGED = frozenset("bdhijklmnpru")  # letters with a flag above, which slopes in many faces...
SLOPED = 2.0  # ...by more degrees than this: it is no flat end then
KINDS = {**dict.fromkeys("bdfhklßſ", ("short", "tall")), **dict.fromkeys("jp", ("hanging", "flag")),
         **dict.fromkeys("gqy", ("hanging", "short")), **dict.fromkeys("imnru", ("short", "flag")),
         "Q": ("", "capital"), "J": ("", "capital"), "t": ("short", "")}
# which letters end together below and above, but for capitals, figures and short letters, whose kind is the same twice
MOST_SLOPE = 0.05  # slope that is levelled at most
AGREE = 4  # letters that end together, at least, where the typeface has a level...
TOGETHER = 14.0  # ...this close to it (the deviation they are counted with)
PAST = 5.0, 12.0, 22.0  # how far rounds reach past the flat ends: at least, as a rule and at most (published fonts)
SNAP = 32.0, 24.0  # how far from its level a flat end, or a round or point, may be to be set on it
PRESSED = 8.0, 15.0, 0.2  # bumps up to the first height are pressed to this share, those above the second left alone
SAME_BODY = 40.0  # an accented letter's body is as large as the plain letter, but for so much
BODY = 0.25  # share of a letter's height that a contour must share with its largest one to be no dot or accent


@dataclass
class _End:
    """How a letter ends below or above."""

    y: float
    flat: bool
    slope: float = 0.0
    middle: float = 0.0  # the x its slope turns about
    reach: tuple[float, float] = (-np.inf, np.inf)  # the x between which it is flat


def _lines(contour: list[tuple]) -> np.ndarray:
    """A contour as points along it, closed."""
    t = np.linspace(0, 1, STEPS + 1)[1:, None]
    points = [np.array([contour[0][1]], float)]
    for command in contour[1:]:
        here = points[-1][-1]
        if command[0] == "C":
            a, b, c = (np.array(p, float) for p in command[1:])
            points.append((1 - t) ** 3 * here + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t ** 2 * b + t ** 3 * c)
        else:
            points.append(np.array([command[1]], float))
    points.append(points[0][:1])
    return np.vstack(points)


def _edges(lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The middles of all edges, and their directions with their lengths."""
    middles = [(p[1:] + p[:-1]) / 2 for p in lines]
    return np.vstack(middles), np.vstack([p[1:] - p[:-1] for p in lines])


def _in_body(lines: list[np.ndarray]) -> list[bool]:
    """Which contours are of the letter itself, not of a dot or an accent."""
    spans = np.array([(p[:, 1].min(), p[:, 1].max()) for p in lines])
    size = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in lines]
    low, high = spans[int(np.argmax(size))]
    shared = np.minimum(spans[:, 1], high) - np.maximum(spans[:, 0], low)
    return [bool(s >= BODY * (high - low) or s > 0 and s >= 0.99 * np.ptp(p[:, 1]))  # a counter lies within
            for p, s in zip(lines, shared)]


def _body(lines: list[np.ndarray]) -> list[np.ndarray]:
    """The contours of the letter itself, without a dot or an accent."""
    return [p for p, is_body in zip(lines, _in_body(lines)) if is_body]


def _median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, total[-1] / 2)])


def _lean(lines: list[np.ndarray], about: float) -> float | None:
    """How a letter's stems lean, in degrees to the right; None when it has none."""
    _, d = _edges(lines)
    length = np.hypot(*d.T)
    angle = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    angle = (angle + 90) % 180 - 90  # up or down is the same edge
    stem = (np.abs(angle - about) <= STEM) & (length > 0)
    return _median(angle[stem], length[stem]) if length[stem].sum() >= STEM_LENGTH else None


def _font_lean(letters: list[list[np.ndarray]]) -> float:
    """The lean most stems of the font share."""
    d = np.vstack([_edges(lines)[1] for lines in letters])
    length = np.hypot(*d.T)
    angle = (np.degrees(np.arctan2(d[:, 0], d[:, 1])) + 90) % 180 - 90
    near = np.abs(angle) <= 30
    if not near.any():
        return 0.0
    counts = np.bincount(np.round(angle[near] + 30).astype(int), length[near], 61)
    counts = np.convolve(counts, np.ones(3), "same")
    peak = float(np.argmax(counts) - 30)
    close = np.abs(angle - peak) <= 3
    lean = _median(angle[close], length[close])
    return 0.0 if abs(lean) < UPRIGHT else lean


def _end(lines: list[np.ndarray], side: int, plain: str = "", upright: bool = True) -> _End:
    """The letter's end below (side -1) or above (side 1). plain: the letter without its accent; upright: the font is."""
    known = upright or plain.isupper()
    middles, d = _edges(lines)
    outer = side * max((side * p[:, 1]).max() for p in lines)
    across, off = np.abs(d[:, 0]), np.abs(middles[:, 1] - outer)
    angle = np.degrees(np.arctan2(d[:, 1] * np.sign(d[:, 0]), across + 1e-9))
    near = (off <= NEAR_END) & (np.abs(angle) <= STEEPEST) & (across > 0)
    if not near.any() or known and plain in ROUND_ENDS[side > 0]:
        return _End(outer, False)
    way = np.sign(d[:, 0])  # the far side of a serif runs the other way round
    near &= way == (1 if (across * way * np.exp(-off / 8))[near].sum() > 0 else -1)
    slopes = np.arange(-LEVEL, LEVEL + 0.1, 0.5)
    alike = [across[near & (np.abs(angle - slope) <= STRAIGHT)].sum() for slope in slopes]
    best = int(np.argmax(alike))
    flat = near & (np.abs(angle - slopes[best]) <= STRAIGHT)
    if alike[best] < max(FLAT * across[near].sum(), LEAST_FLAT):
        if not (known and plain in FLAT_ENDS[side > 0]):
            return _End(outer, False)
        flat = near  # worn or lumpy, but flat by design
    x, y, w = *middles[flat].T, across[flat]
    if side > 0 and plain in FLAGGED and abs(_median(angle[flat], w)) > SLOPED:
        return _End(outer, False)
    middle = float(np.average(x, weights=w))
    if plain in MIXED[side > 0]:  # the foot is what most of the flat edges agree on
        foot = y[int(np.argmax((np.exp(-((y[:, None] - y) / 4) ** 2 / 2) * w).sum(axis=1)))]
        on = np.abs(y - foot) <= 6
        return _End(_median(y[on], w[on]), True, 0.0, middle, (float(x[on].min()) - 20, float(x[on].max()) + 20))
    slope = 0.0
    if np.ptp(x) >= WIDE:
        spread = np.average((x - middle) ** 2, weights=w)
        slope = float(np.average((x - middle) * (y - np.average(y, weights=w)), weights=w) / spread)
        own = float(np.tan(np.radians(_median(angle[flat], w))))  # a u's bowl beside its foot is lower, but level
        slope = np.sign(slope) * min(abs(slope), abs(own), MOST_SLOPE) if slope * own > 0 else 0.0
    return _End(_median(y - slope * (x - middle), w), True, slope, middle)


def _levels(ends: list[float], base: bool) -> list[float]:
    """The levels that several of the ends lie at. base: the one by the baseline is the baseline."""
    y = np.array(ends)
    levels = []
    while len(y) >= AGREE:
        near = np.exp(-((y[:, None] - y) / TOGETHER) ** 2 / 2).sum(axis=0)
        if near.max() < AGREE * 0.75:
            break
        level = float(np.median(y[np.abs(y - y[int(np.argmax(near))]) <= 2 * TOGETHER]))
        levels.append(0.0 if base and abs(level) <= SNAP[0] else level)
        y = y[np.abs(y - level) > 3 * TOGETHER]
    return levels


def _plain(key: str) -> str:
    """The letters of a glyph without their accents; a second shape's are those of the first."""
    first = "".join(chr(ord(c) - ALT_BASE) if ord(c) >= ALT_BASE else c for c in key)
    return "".join(c for c in unicodedata.normalize("NFD", first) if not unicodedata.combining(c)) or first


def _kinds(letters: str) -> tuple[str, str]:
    """What a letter ends together with below and above; "" where nothing. A ligature does where its letters agree."""
    kinds = set()
    for letter in letters:
        kind = {"Lu": "capital", "Ll": "short", "Nd": "figure"}.get(unicodedata.category(letter), "")
        kinds.add(KINDS.get(letter, (kind, kind)))
    below, above = ({k[side] for k in kinds} for side in (0, 1))
    return below.pop() if len(below) == 1 else "", above.pop() if len(above) == 1 else ""


def _past(level: float, flat: list[float], side: int) -> float:
    """Where the rounds that end at a level should end: a little past the flat ends beside it."""
    beside = min(flat, key=lambda y: abs(y - level), default=None)
    if beside is None or abs(beside - level) > SNAP[0]:
        return level
    least, usual, most = PAST
    past = side * (level - beside)
    return beside + side * (usual if past < least else min(past, most))


def _snapped(end: _End, levels: list[float]) -> float:
    """Where the end belongs."""
    near = min(levels, key=lambda v: abs(v - end.y), default=end.y)
    return near if abs(near - end.y) <= SNAP[not end.flat] else end.y


def _pressed(y: np.ndarray, level: float) -> np.ndarray:
    """Heights with the bumps of a flat end pressed towards its level."""
    low, high, share = PRESSED
    off = np.abs(y - level)
    new = np.where(off <= low, share * off, share * low + (off - low) * (high - share * low) / (high - low))
    return np.where(off < high, level + np.sign(y - level) * new, y)


def even_letters(letters: dict[str, Contours]) -> dict[str, Contours]:
    """The outlines of one font's letters, in font units on their baseline, made even (see the module docstring)."""
    lines = {k: _body([_lines(c) for c in v]) for k, v in letters.items() if any(len(c) > 1 for c in v)}
    if not lines:
        return letters
    plain = {k: _plain(k) for k in lines}
    font_lean = _font_lean([body for k, body in lines.items() if plain[k][0] in STEMMED] or list(lines.values()))
    shear = {}
    for k, body in lines.items():
        lean = _lean(body, 0.0) if font_lean == 0 and set(plain[k]) & STEMMED else None
        shear[k] = 0.0 if lean is None or abs(lean) > MOST_LEAN else -np.tan(np.radians(lean))
        for p in body:
            p[:, 0] += shear[k] * p[:, 1]
    ends = {k: tuple(_end(body, side, plain[k], font_lean == 0) for side in (-1, 1)) for k, body in lines.items()}
    points = {(k, side) for k in lines for side in (0, 1) if plain[k] in POINTED[side]}
    kinds = {k: _kinds(plain[k]) for k in lines}
    levels = {}
    for side, outward in enumerate((-1, 1)):
        for kind in {k[side] for k in kinds.values()} - {""}:
            of_kind = [ends[k][side] for k in lines if kinds[k][side] == kind]
            flat, rounds = ([e.y for e in of_kind if e.flat == is_flat] for is_flat in (True, False))
            levels[side, kind, True] = _levels(flat, side == 0 and kind != "hanging")
            levels[side, kind, False] = [_past(y, levels[side, kind, True], outward) for y in _levels(rounds, False)]

    def level(k: str, side: int) -> float:
        """Where the letter's end belongs. A font with few flags has them end with the other short letters."""
        end, kind = ends[k][side], kinds[k][side]
        there = []
        for flat in {end.flat, True} if (k, side) in points else {end.flat}:
            there += levels.get((side, kind, flat)) or (levels.get((side, "short", flat), []) if kind == "flag" else [])
        return _snapped(end, there)

    goals = {k: (level(k, 0), level(k, 1)) for k in lines}

    def moved(k: str, point: tuple[float, float]) -> tuple[float, float]:
        low, high = ends[k]
        x, y = point[0] + shear[k] * point[1], point[1]
        up = float(np.clip((y - low.y) / max(high.y - low.y, 1.0), 0, 1))
        y -= (1 - up) * low.slope * (x - low.middle) + up * high.slope * (x - high.middle)
        to_low, to_high = goals[k]
        up = float(np.clip((y - low.y) / max(high.y - low.y, 1.0), 0, 1))
        y += (1 - up) * (to_low - low.y) + up * (to_high - high.y)
        for side, (end, goal) in enumerate(((low, to_low), (high, to_high))):
            if end.flat and (k, side) not in points and end.reach[0] <= x <= end.reach[1]:
                y = float(_pressed(np.float64(y), goal))
        return x, y

    return {k: [[(c[0], *(moved(k, p) for p in c[1:])) for c in contour] for contour in v] if k in lines else v
            for k, v in letters.items()}


def share_bodies(letters: dict[str, Contours]) -> dict[str, Contours]:
    """The outlines with every accented lowercase letter made of the plain letter and its own accent, as type founders
    made them. Capitals keep theirs, since some were cut lower to make room for the accent, and so does a letter whose
    accent touches it or whose body is of another size than the plain letter: it is misread, or another design."""
    out = dict(letters)
    for k, contours in letters.items():
        plain = _plain(k)
        same = plain if ord(k[0]) < ALT_BASE else alternate(plain)  # a second shape goes with a second shape
        if len(plain) != 1 or not plain.islower() or plain == k or same not in letters or same == k:
            continue
        lines, own = ([_lines(c) for c in letters[key]] for key in (k, same))
        if not lines or not own:
            continue
        of_letter, of_plain = _in_body(lines), _in_body(own)
        (x0, y0, x1, y1), (u0, v0, u1, v1) = (
            (*np.min(pts, axis=0), *np.max(pts, axis=0))
            for pts in (np.vstack(_body(lines)), np.vstack(_body(own))))
        if all(of_letter) or max(abs(x1 - x0 - u1 + u0), abs(y0 - v0), abs(y1 - v1)) > SAME_BODY:
            continue
        dx = (x0 + x1 - u0 - u1) / 2
        out[k] = ([[(c[0], *((x + dx, y) for x, y in c[1:])) for c in contour]
                   for contour, is_body in zip(letters[same], of_plain) if is_body]
                  + [contour for contour, is_body in zip(contours, of_letter) if not is_body])
    return out
