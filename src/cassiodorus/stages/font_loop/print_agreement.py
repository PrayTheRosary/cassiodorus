"""Which of a letter's prints show the same shape, and where each lies on it.

The prints under one label are never all alike: some are other letters read wrongly, marks, letters cut in the wrong
place, and often there are two cuts of type or more (small print beside the body, small capitals, headings). Averaged
together they give a smudge. So the shape most of the prints agree on is looked for first, starting from the print that
has the most others like it and not from the mean of them all, and only what matches that shape is taken for the letter.
Prints left over that agree among themselves are the letter's second shape.

Prints are compared inside the letter's own cut: beside it stand other letters every time. They come drawn small
(average_shapes.py: the canvas reduced), as darkness in bytes, so that a sample of a book's prints can be held in memory."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

BESIDE = 1  # pixels beside a letter's cut that still count as its own
RISE = 5  # pixels up or down a print may lie off its letter's shape...
REACH = 16  # ...and to either side, when its cut is not to be trusted
NEAR = 5  # ...when it is
ALIKE = 0.8  # correlation two prints of one shape have at least, before they are aligned
LIKE_SHAPE = 0.72, 0.9  # a print belongs to a shape from a correlation between these two, by how well the others fit it
SLACK = 4.0, 0.05  # ...the median less this many standard deviations, or at least less this much
ROUNDS = 3  # of aligning to the shape and choosing its prints again
CROWD = 0.3  # share of the prints that a shape's first print is to be like
FEWEST = 3  # prints a second shape is made from
SECOND_SHARE = 0.08  # ...and the share of the letter's prints it has at least
APART = 4.2  # two shapes stand this many times their prints' spread apart (an even spread cut in two: 3.5)
TELL_APART = 5  # prints needed to tell a letter's own ink from its neighbours', of all and beside one letter...
ALWAYS = 0.75  # ...which is where this share of them are dark...
WHATEVER = 0.5  # ...and this share of those beside each letter that stands there
RIM = 4  # pixels inside the cut into which a neighbour may reach
SMALL = 8  # prints a shape is made of at most for each to be compared with the others alone
GROUPS = 4  # shapes looked for under one label, of which the font takes two
UNLIKE = 0.94  # correlation of two shapes at most for them to be two
TRAITS = 6  # directions in which prints are compared for that: those they differ in most


def _bar(scores: np.ndarray, floor: float = LIKE_SHAPE[0]) -> float:
    """The correlation from which a print belongs to a shape, by how well those that do fit it; `floor` at least."""
    middle = float(np.median(scores))
    spread = 1.48 * float(np.median(np.abs(scores - middle)))
    return float(np.clip(middle - max(SLACK[0] * spread, SLACK[1]), floor, LIKE_SHAPE[1]))


@dataclass
class Agreement:
    """What a letter's prints agree on: shapes in the prints' own small pixels."""

    shapes: list[np.ndarray]  # the letter's shape, and its second one if it has two
    spans: list[tuple[float, float]]  # the columns each one's cut covers
    group: np.ndarray  # by print: 0 or 1 for a shape, -1 for neither
    shift: np.ndarray  # by print: pixels right and down that bring it onto its shape (the nearest one)
    score: np.ndarray  # by print: its correlation with that shape there
    own: list[np.ndarray]  # by shape: where its ink may be: in its cut, and beside it where nearly all prints have ink

    def members(self) -> int:
        return int((self.group == 0).sum())

    def bar(self) -> float:
        """The correlation from which a print would belong to the letter's shape."""
        return _bar(self.score[self.group == 0])


def _moved(crop: np.ndarray, shift: np.ndarray) -> np.ndarray:
    m = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(crop, m, crop.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _between(before: float, top: float, after: float) -> float:
    """Where the peak lies between three neighbouring values, in steps from the middle one."""
    bend = before - 2 * top + after
    return float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5)) if bend < 0 else 0.0


def columns(span: tuple[float, float], width: int) -> tuple[int, int]:
    """The pixel columns in which prints are compared with a shape whose cut covers `span`."""
    lo = int(np.clip(np.floor(span[0]) - BESIDE, 0, width - 8))
    return lo, int(np.clip(np.ceil(span[1]) + BESIDE, lo + 6, width))


def fit(crop: np.ndarray, shape: np.ndarray, across: tuple[int, int], reach: int) -> tuple[float, float, float]:
    """Pixels right and down that lay the print on the shape where they correlate best, and how well they do. Only the
    shape's columns `across` count, and the print may lie up to `reach` pixels off to the side."""
    (lo, hi), height = across, crop.shape[0]
    a, b = max(lo - reach, 0), min(hi + reach, crop.shape[1])
    found = cv2.matchTemplate(crop[:, a:b], shape[RISE:height - RISE, lo:hi], cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(found)
    dx = _between(found[y, x - 1], best, found[y, x + 1]) if 0 < x < found.shape[1] - 1 else 0.0
    dy = _between(found[y - 1, x], best, found[y + 1, x]) if 0 < y < found.shape[0] - 1 else 0.0
    return lo - a - x - dx, RISE - y - dy, float(best)


def _features(crops: np.ndarray, across: tuple[int, int]) -> np.ndarray:
    """The prints' columns `across`, softened and halved, a row per print, each of mean 0 and length 1."""
    lo, hi = across
    size = max((hi - lo) // 2, 3), crops.shape[1] // 2
    rows = np.stack([cv2.resize(cv2.GaussianBlur(c[:, lo:hi], (0, 0), 1.2), size, interpolation=cv2.INTER_AREA).ravel()
                     for c in crops])
    rows -= rows.mean(axis=1, keepdims=True)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-6)


def _crowded(alike: np.ndarray) -> np.ndarray:
    """The print that has the most others like it, and those: positions in the table of correlations."""
    n = len(alike)
    if n == 1:
        return np.array([0])
    alike = alike - 2 * np.eye(n, dtype=alike.dtype)
    k = int(np.clip(round(CROWD * (n - 1)), 1, 30))
    nearest = np.partition(alike, n - k, axis=1)[:, n - k:].mean(axis=1)
    first = int(np.argmax(nearest))
    others = np.argsort(-alike[first])[:k]
    return np.concatenate(([first], others[alike[first, others] >= ALIKE]))


class _Letter:
    """A letter's prints while they are sorted out."""

    def __init__(self, crops: np.ndarray, spans: np.ndarray, trusted: np.ndarray, floor: float):
        self.floor = floor
        self.crops = [c.astype(np.float32) / 255 for c in crops]
        self.spans, self.trusted = spans, trusted  # each print's cut, in columns; is it of the usual width

    def span(self, members: np.ndarray, shift: np.ndarray) -> tuple[float, float]:
        kept = members[self.trusted[members]] if self.trusted[members].any() else members
        return tuple(np.median(self.spans[kept] + shift[kept, :1], axis=0).tolist())

    def mean(self, members: np.ndarray, shift: np.ndarray) -> np.ndarray:
        total = np.zeros_like(self.crops[0])
        for i in members:
            total += _moved(self.crops[i], shift[i])
        return total / len(members)

    def apart(self, members: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """The score of each of a few prints on the mean of the others: on one it is part of, any print fits well."""
        moved = [_moved(self.crops[i], shift[i]) for i in members]
        total, across = np.sum(moved, axis=0), columns(self.span(members, shift), self.crops[0].shape[1])
        return np.array([fit(m, (total - m) / (len(members) - 1), across, 1)[2] for m in moved])

    def lay(self, shape: np.ndarray, span: tuple[float, float], which: np.ndarray):
        """Shift and score of the prints `which` on the shape."""
        across = columns(span, shape.shape[1])
        rows = [fit(self.crops[i], shape, across, NEAR if self.trusted[i] else REACH) for i in which]
        rows = np.array(rows).reshape(-1, 3)
        return rows[:, :2], rows[:, 2]

    def own(self, members: np.ndarray, span: tuple[float, float], shift: np.ndarray,
            beside: Sequence[tuple[str, str]] | None) -> np.ndarray:
        """Where the ink of the shape these prints show is its own. Beside its cut, and just inside, that is only where
        nearly all of them are dark: the letters that stand there are others every time, but in heavy type their mean is
        dark enough to be taken for ink. The strokes of most letters before a j stand at the same distance ("ejus",
        "allelúja"): so ink must be there whatever stands beside, or nothing at a word's end. Few prints cannot tell."""
        if len(members) < TELL_APART:
            return np.ones(self.crops[0].shape, bool)
        lo, hi = columns(span, self.crops[0].shape[1])
        dark = np.zeros(self.crops[0].shape, np.float32)
        sides = [Counter(beside[i][side] for i in members) if beside is not None else Counter() for side in (0, 1)]
        by_letter = [{c: np.zeros_like(dark) for c, n in found.items() if n >= TELL_APART} for found in sides]
        for i in members:
            moved = _moved(self.crops[i], shift[i])
            inked = moved >= 0.5 * np.percentile(moved[:, lo:hi], 95)
            dark += inked
            for side, letters in enumerate(by_letter):
                if letters and beside[i][side] in letters:
                    letters[beside[i][side]] += inked
        always = dark >= ALWAYS * len(members)
        for side, letters in enumerate(by_letter):
            half = slice(None, (lo + hi) // 2) if side == 0 else slice((lo + hi) // 2, None)
            for c, part in letters.items():
                always[:, half] &= part[:, half] >= WHATEVER * sides[side][c]
        mine = cv2.dilate(always.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rim = min(RIM, (hi - lo) // 4)
        mine[:, lo + rim:hi - rim] = True
        return mine

    def gather(self, which: np.ndarray):
        """The shape most of the prints `which` agree on: (its prints, the shape, its span), with shifts and scores of
        all of `which`."""
        n = len(self.crops)
        shift, score = np.zeros((n, 2)), np.zeros(n)
        width = self.crops[0].shape[1]
        features = _features(np.stack([self.crops[i] for i in which]), columns(self.span(which, shift), width))
        members = which[_crowded(features @ features.T)]
        for turn in range(ROUNDS):
            span = self.span(members, shift)
            shape = self.mean(members, shift)
            shift[which], score[which] = self.lay(shape, span, which)
            if 1 < len(members) <= SMALL:
                score[members] = self.apart(members, shift)
            near = score[which][score[which] >= max(ALIKE, self.floor)]
            bar = _bar(near, self.floor) if near.size else 1.0
            chosen = which[score[which] >= bar]
            members = chosen if len(chosen) else which[[int(np.argmax(score[which]))]]
        return members, self.mean(members, shift), self.span(members, shift), shift, score


def _halves(features: np.ndarray) -> np.ndarray | None:
    """Whether the prints fall into two shapes: True for those of the second; None when they are one."""
    n = len(features)
    if n < 2 * FEWEST + 2:
        return None
    centred = features - features.mean(axis=0)
    sizes, axes = np.linalg.eigh(centred @ centred.T)
    traits = (axes[:, -TRAITS:] * np.sqrt(np.maximum(sizes[-TRAITS:], 0))).astype(np.float32)
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, labels, centres = cv2.kmeans(traits, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    second = labels.ravel() == 1
    if min(second.sum(), n - second.sum()) < max(FEWEST, SECOND_SHARE * n):
        return None
    along = traits @ (centres[1] - centres[0]) / max(float(np.linalg.norm(centres[1] - centres[0])), 1e-9)
    a, b = along[~second], along[second]
    spread = np.sqrt((a.var() * len(a) + b.var() * len(b)) / n)
    return second if b.mean() - a.mean() >= APART * spread else None


def alone(image: np.ndarray, span: tuple[float, float]) -> tuple[np.ndarray, tuple[int, int]]:
    """A print or a shape with paper on both sides of its cut, and the columns of the cut."""
    lo, hi = columns(span, image.shape[1])
    out = np.zeros(image.shape, np.float32)
    out[:, lo:hi] = image[:, lo:hi]
    return out, (lo, hi)


def looks_like(crop: np.ndarray, span: tuple[float, float], others: list[tuple[np.ndarray, tuple[int, int], float]],
               least: float = 0.0) -> bool:
    """Whether the print would pass for one of these letters: each its shape standing alone, the shape's columns, and
    the correlation its own prints reach; `least`: one that it must reach in any case. Compared across both their
    widths: an l is not to be found in the stem of an H."""
    mine, (lo, hi) = alone(crop.astype(np.float32) / 255, span)
    return any(fit(mine, shape, (min(lo, a), max(hi, b)), NEAR)[2] >= max(bar, least) for shape, (a, b), bar in others)


def extent(image: np.ndarray, across: tuple[int, int]) -> tuple[int, int]:
    """The first row with ink in these columns, and the row after the last."""
    dark = cv2.blur(image[:, across[0] + BESIDE:across[1] - BESIDE], (3, 1)).max(axis=1)
    rows = np.nonzero(dark >= 0.45 * dark.max())[0]
    return int(rows[0]), int(rows[-1]) + 1


def agree(crops: np.ndarray, spans: np.ndarray, trusted: np.ndarray, prefer: np.ndarray | None = None,
          strange: np.ndarray | None = None, floor: float = LIKE_SHAPE[0],
          beside: Sequence[tuple[str, str]] | None = None) -> Agreement:
    """Sort out a letter's prints. `crops`: small darkness images (n, height, width), in bytes; `spans`: the columns
    each print's cut covers; `trusted`: whether the cut has the letter's usual width; `prefer`: of two shapes the
    letter's is the one with more of these prints (a capital's: those in words with small letters), else the commoner;
    `strange`: prints that are to have no part in the shapes; `floor`: the correlation that a print must reach at least
    to belong to one; `beside`: the letters before and after each in its word."""
    letter, n = _Letter(crops, spans, trusted, floor), len(crops)
    everyone = np.arange(n)
    rest = everyone if strange is None or strange.all() else everyone[~strange]
    fewest, found = max(FEWEST, SECOND_SHARE * n), []
    while len(found) < GROUPS and (not found or len(rest) >= fewest):
        members, shape, span, shift, _ = letter.gather(rest)
        if found and len(members) < fewest:
            break
        moved = np.stack([_moved(letter.crops[i], shift[i]) for i in members])
        halves = _halves(_features(moved, columns(span, crops.shape[2])))
        parts = [members] if halves is None else [members[~halves], members[halves]]
        if len(parts) == 2:
            shapes = [letter.mean(part, shift) for part in parts]
            if fit(shapes[1], shapes[0], columns(span, crops.shape[2]), NEAR)[2] > UNLIKE:
                parts = [members]
        for part in parts:
            shape, span = letter.mean(part, shift), letter.span(part, shift)
            found.append((part, shape, span, *letter.lay(shape, span, everyone)))
        rest = np.setdiff1d(rest, members)
    found.sort(key=lambda f: -len(f[0]))
    if prefer is not None:
        found.sort(key=lambda f: -int(prefer[f[0]].sum()))
        found[1:] = sorted(found[1:], key=lambda f: -len(f[0]))
    del found[2:]
    group = np.full(n, -1)
    for g, (part, *_) in enumerate(found):
        group[part] = g
    nearest = np.where(group >= 0, group, np.argmax([f[4] for f in found], axis=0))
    shift = np.stack([f[3] for f in found])[nearest, everyone]
    score = np.stack([f[4] for f in found])[nearest, everyone]
    return Agreement([f[1] for f in found], [f[2] for f in found], group, shift, score,
                     [letter.own(f[0], f[2], shift, beside) for f in found])
