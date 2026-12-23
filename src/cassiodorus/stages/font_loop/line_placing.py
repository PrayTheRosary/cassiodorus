"""Each line set in the book's finished fonts and held against its print, letter by letter.

Where a letter stands is measured from its cut on the page, and a recognizer cuts faint, touching or smeared words in
the wrong places: "Novembris" in pale red with its N half a letter too far left. So once the fonts are built, every
letter is drawn in its font and slid along its line to where it explains the most ink, all letters of the line together:
they keep their order and, within a word, nearly the font's distances. What a letter explains is the ink of the page
less what differs from the letter, so that a letter over blank paper or over another letter's ink loses by it.

A word moves only when its letters then explain clearly more of its ink than before; the measured places are finer than
this comparison, and stay wherever the two agree. A word that explains little even so, its cuts being crowded into a
part of it ("EX DECRETO" with four letters on its C), is looked for in its whole box: spread evenly through it, and with
the font's own distances anywhere in it.

Each word is held against the print at its own height and by its own ink: a red word was printed by itself, a little
above or below the black ones of its line, and is paler than they are.

A line that its font explains poorly is also set in the book's next larger and smaller sizes of type, and is of another
size when that explains clearly more. The height of a few pale letters tells sizes apart that lie 2 pixels from each
other no better than this: "8 Junii" in a table, "Ad annulum cordis." in red. So is the size found of a line whose few
letters told none. A heading in capitals is set in each of the book's founts that has its letters in the same way, and a
letter whose font has two shapes for it takes the one that explains more, where it stands. Stage 7 sets a heading as
wide as it is printed, letter by letter about its middle, so its letters are compared so too.
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cassiodorus.shared.core.worker_processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Font, Glyph, Line, Page, Region, Word, alternate
from cassiodorus.shared.model.document import ALT_BASE
from .rendered_fonts import Faces, font_paths
from .loop_control import Placement
from .average_shapes import XHEIGHT_EM
from .text_styles import _base_and_size

log = logging.getLogger(__name__)
XH = 20  # pixels per x-height at which lines are compared
ABOVE, BELOW = 2.2, 1.0  # x-heights above and below the baseline that are compared
BAND = -1.6, 0.55  # x-heights from the baseline to the first and last row whose ink is the line's
DROP = 0.9  # x-heights above or below its line's baseline at which a word may stand
FAINT = 0.3  # share of the line's darkness that the palest word's ink has
SMOOTH = 1.0  # blur, in pixels at XH, that forgives small differences of outline
REACH = 1.5  # x-heights from its measured place within which a letter is looked for
APART = 8.0  # cost, in letters' ink, of a step between two letters one x-height off the font's; it goes by the square
WORDS_APART = 0.3  # the same between two words, whose distance only their boxes tell
AWAY = 0.15, 0.5  # what it costs at most to leave the measured place, and the x-heights off where half is due
BEYOND = 0.75  # x-heights beyond the ends of its word's box at which a letter may have ink
NEAR = 0.1  # x-heights by which two places of a letter agree
GAIN = 0.03  # share of a word's letters' ink that new places must explain beyond the old
RAISED = 0.1  # the same for a word to move up or down
CROWDED = 0.4  # share of the font's distance below which one of two letters stands on the other's print
LOST = 0.6  # share of its letters' ink that a word in its right place explains; one that does not is looked for
FOUND = 0.2  # share that a word found so must explain beyond the old
FAR = 8  # x-heights from the middle of its box within which it is looked for
SPREAD = 2.0  # x-heights that may lie between spread letters beyond the font's distances
POOR = 0.75  # share of its ink that a line of unknown size explains at least in the right one
GOOD = 0.85  # share that a line explains at least which is set in the right size for sure; others are tried otherwise
FINE = 0.95  # the same of a heading in the right fount: there are few, and many founts to try
HEADING = 3  # capitals of a line without small letters that is one
MEASURED = 5  # letters and figures of a heading that tell how wide it is printed...
STRETCHED = 0.85, 1.2  # ...and between what widths it has its font's own, as in stage 7
SIZES = 1.5  # times larger or smaller than a line's size that others tried for it may be
SAME = 0.03  # logarithm by which the heights of one size of type may differ
OTHER = 0.03  # share of the line's ink that another size must explain beyond its own...
LEAST = 0.3  # ...and at least altogether
SHORT = 8  # letters of a line that tell its size for sure
AROUND = 12  # letters around a shorter one that tell which it is likely to have
SHAPE = 0.1  # share of a letter's ink that its other shape must explain beyond its own...
NUDGE = 0.4  # ...within so many x-heights of its place
DOUBTED_LETTERS = 3  # letters of a word that is worth looking at when one of them is unlike its print
MIN_CONTRAST = 30  # gray levels between a line's paper and its ink
MIN_XH = 8  # pixels: smaller print shows too little
POOL_PAGES = 60  # pages from which a book's pages are shared among processes


def _plain(text: str) -> str:
    """The letter that a private-use character sets the second shape of; other text as it is."""
    return chr(ord(text) - ALT_BASE) if len(text) == 1 and ord(text) >= ALT_BASE else text


@dataclass(frozen=True)
class _Unit:
    """A letter, or a ligature's letters, set by itself."""

    style: str
    text: str
    origin: float  # page x
    baseline: float
    starts: bool  # it begins a word
    wide: int  # pixels of its box
    other: str = ""  # what sets the font's other shape for this letter, if it has two


@dataclass(frozen=True)
class _Row:
    """A line as a process that draws it needs it."""

    units: tuple[_Unit, ...]
    boxes: tuple[tuple[int, int], ...]  # page x of each word's box
    ends: tuple[int, int]  # page x of the line's box
    xh: float
    band: float  # x-height that the rows go by whose ink counts: the line's own, in whatever size it is tried
    beside: float | None = None  # x-height of the print around a line too short to tell its size for sure


@dataclass(frozen=True)
class _Placed:
    """A line held against its print."""

    places: tuple[float | None, ...]  # page x of the letters that move; None: it stays
    baselines: tuple[float | None, ...]  # page y of those of the letters whose word moves up or down
    texts: tuple[str, ...]  # what sets each letter: another than before when its other shape fits better
    explained: float  # share of the line's ink
    unlike: tuple[int, ...] = ()  # the letters that stand on more paper than ink: something else is printed there


class _Faces(Faces):
    """The book's fonts, to draw single letters in."""

    def __init__(self, paths: dict[str, str]) -> None:
        super().__init__(paths)
        self._drawn: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        self._widths: dict[tuple[str, str], float] = {}
        self._steps: dict[tuple[str, str, str], float] = {}

    def letter(self, style: str, text: str) -> tuple[np.ndarray, int]:
        """The letter's ink (0 to 1) at XH pixels per x-height on the rows compared, and its first column's place
        from the origin."""
        if (style, text) not in self._drawn:
            font, rows = self.font(style, round(XH / XHEIGHT_EM)), round((ABOVE + BELOW) * XH)
            image = Image.new("L", (int(font.getlength(text)) + 4 * XH, rows), 0)
            ImageDraw.Draw(image).text((2 * XH, round(ABOVE * XH)), text, font=font, fill=255, anchor="ls")
            ink = cv2.GaussianBlur(np.asarray(image, np.float32) / 255, (0, 0), SMOOTH)
            held = np.flatnonzero(ink.max(axis=0) > 0.05)
            a, b = (int(held[0]), int(held[-1]) + 1) if len(held) else (2 * XH, 2 * XH + 1)
            self._drawn[style, text] = ink[:, a:b].copy(), a - 2 * XH
        return self._drawn[style, text]

    def width(self, style: str, text: str) -> float:
        """The width of its ink in x-heights."""
        if (style, text) not in self._widths:
            x0, _, x1, _ = self.font(style, 1000).getbbox(text, anchor="ls")
            self._widths[style, text] = (x1 - x0) / 1000 / XHEIGHT_EM
        return self._widths[style, text]

    def other(self, style: str, text: str) -> str:
        """What sets the font's other shape for a letter; "" when it has one."""
        if len(text) != 1:
            return ""
        found = _plain(text) if _plain(text) != text else alternate(text)
        return found if found and self.has(style, found) else ""

    def step(self, style: str, text: str, after: str) -> float:
        """x-heights from the letter's origin to that of the letter after it."""
        if (style, text, after) not in self._steps:
            font = self.font(style, 1000)
            # two letters that this word prints apart are no ligature, whatever the font has
            both = font.getlength(text + after, features=["-liga"]) - font.getlength(after)
            self._steps[style, text, after] = both / 1000 / XHEIGHT_EM
        return self._steps[style, text, after]


def _strip(gray: np.ndarray, row: _Row) -> tuple[np.ndarray, float, np.ndarray] | None:
    """The line's ink (0 to 1) at XH pixels per x-height with its baseline level, DROP x-heights more above and below
    than are compared; the page x of its first column; and how many rows below its baseline each letter stands. None
    when the page shows too little of it."""
    scale, margin = row.xh / XH, (REACH + 1) * row.xh
    x = np.array([u.origin for u in row.units])
    y = np.array([u.baseline for u in row.units])
    slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 4 * row.xh else 0.0
    foot = float(np.median(y - slope * x))
    left = min(row.ends[0], float(x.min())) - margin
    width = round((max(row.ends[1], float(x.max())) + margin - left) / scale)
    above, below = ABOVE + DROP, BELOW + DROP
    y0 = max(int(min(foot + slope * left, foot + slope * (left + width * scale)) - (above + 1) * row.xh), 0)
    y1 = int(max(foot + slope * left, foot + slope * (left + width * scale)) + (below + 1) * row.xh)
    x0 = max(int(left) - 1, 0)
    part = gray[y0:y1, x0:int(left + width * scale) + 2]
    if min(part.shape) < 3:
        return None
    dark, paper = np.percentile(part[:, max(row.ends[0] - x0, 0):max(row.ends[1] - x0, 1)], (2, 80))
    if paper - dark < MIN_CONTRAST:
        return None
    if scale > 1.5:
        part = cv2.GaussianBlur(part, (0, 0), 0.4 * scale)
    # page x and y (pixel edges) of each strip pixel's middle, on the rows that follow the baseline
    to_page = np.array([[scale, 0, left + scale / 2 - 0.5 - x0],
                        [slope * scale, scale, foot + slope * left - above * row.xh + scale / 2 - 0.5 - y0]],
                       np.float32)
    size = width, round((above + below) * XH)
    flat = cv2.warpAffine(part, to_page, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=float(paper))
    ink = np.clip((float(paper) - flat.astype(np.float32)) / float(paper - dark), 0, 1)
    most = round(DROP * XH)
    drops = np.clip((y - slope * x - foot) / scale, -most, most)
    return cv2.GaussianBlur(ink, (0, 0), SMOOTH), left, drops


def _even_ink(strip: np.ndarray, left: float, row: _Row) -> np.ndarray:
    """The strip with every word's ink as dark as the darkest's; between words, the nearer one's measure holds."""
    scale = row.xh / XH
    top, foot = (round((ABOVE + DROP) * XH + rows * row.band / scale) for rows in BAND)
    spans = [(max(round((x0 - left) / scale), 0), max(round((x1 - left) / scale), 0)) for x0, x1 in row.boxes]
    darks = [float(np.percentile(strip[max(top, 0):foot, a:b], 98)) if a < b else 0.0 for a, b in spans]
    if max(darks) <= 0:
        return strip
    at = np.arange(strip.shape[1])
    off = np.array([np.maximum(np.maximum(a - at, at - b + 1), 0) + 0.001 * (b - a) for a, b in spans])
    dark = np.clip(np.array(darks), FAINT, 1)[off.argmin(axis=0)]
    return np.minimum(strip / dark, 1).astype(np.float32)


def _explained(strip: np.ndarray, letter: np.ndarray, first: int, around: int, reach: int, drop: int) -> np.ndarray:
    """The ink a letter explains with its origin on each column from around - reach to around + reach: the page's ink
    there less what differs from the letter. It stands `drop` rows below the line's baseline; columns beyond the strip
    are blank."""
    a, b = around - reach + first, around + reach + first + letter.shape[1]
    top = round(DROP * XH) + drop
    part = np.zeros((letter.shape[0], b - a), np.float32)
    x0, x1 = max(a, 0), min(b, strip.shape[1])
    if x0 < x1:
        part[:, x0 - a:x1 - a] = strip[top:top + letter.shape[0], x0:x1]
    return 2 * cv2.matchTemplate(part, letter, cv2.TM_CCORR)[0] - float((letter ** 2).sum())


def _best_places(gains: np.ndarray, starts: np.ndarray, steps: np.ndarray, loose: np.ndarray) -> np.ndarray:
    """The column of each letter, all together. gains: letters x columns, starts: the page column of each letter's
    first; steps: the columns from each letter to the next; loose: whether that is a step between words."""
    count, wide = gains.shape
    at = np.arange(wide)
    best, back = gains[0], np.zeros((count, wide), np.int32)
    for i in range(1, count):
        # columns: this letter's place; rows: the one's before it
        off = (starts[i] + at[None, :] - starts[i - 1] - at[:, None] - steps[i - 1]) / XH
        total = best[:, None] - (WORDS_APART if loose[i - 1] else APART) * off ** 2
        back[i] = total.argmax(axis=0)
        best = gains[i] + total[back[i], at]
    out = np.zeros(count, np.int64)
    out[-1] = int(best.argmax())
    for i in range(count - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out


def _peak(gains: np.ndarray, at: int) -> float:
    """The place of the best column, between columns, where it is a peak of what the letter explains."""
    if 0 < at < len(gains) - 1:
        a, b, c = gains[at - 1:at + 2]
        if b >= a and b >= c and a + c < 2 * b:
            return at + 0.5 * float(a - c) / float(a - 2 * b + c)
    return float(at)


def _band_ink(strip: np.ndarray, left: float, row: _Row, moved: Iterable[int]) -> float:
    """The ink on the line's own rows, between the ends of its box, in the measure of _explained. moved: by how many
    rows each word moves down; the rows it comes to are the line's too."""
    scale = row.xh / XH
    top, foot = (round((ABOVE + DROP) * XH + rows * row.band / scale) for rows in BAND)
    ends, *boxes = (tuple(max(round((x - left) / scale), 0) for x in span) for span in (row.ends, *row.boxes))
    ours = np.zeros(strip.shape, bool)
    ours[max(top, 0):foot, slice(*ends)] = True
    for box, by in zip(boxes, moved):
        ours[max(top + min(by, 0), 0):max(foot + max(by, 0), 0), slice(*box)] = True
    return max(float((strip[ours] ** 2).sum()), 1.0)


def _at(gains: np.ndarray, starts: np.ndarray, places: np.ndarray) -> float:
    """What letters explain altogether at these places."""
    columns = np.arange(gains.shape[1])
    return sum(float(np.interp(x - start, columns, gain)) for gain, start, x in zip(gains, starts, places))


def _slide(strip: np.ndarray, letters: list[tuple[np.ndarray, int]], drops: np.ndarray, around: np.ndarray, reach: int
           ) -> tuple[np.ndarray, np.ndarray]:
    """What each letter explains on the columns within reach of its place, and the first of those columns."""
    middles = np.round(around).astype(np.int64)
    return np.array([_explained(strip, ink, first, int(at), reach, int(drop))
                     for (ink, first), at, drop in zip(letters, middles, drops)]), middles - reach


def _level(strip: np.ndarray, letters: list[list[tuple[np.ndarray, int]]], drops: np.ndarray, around: np.ndarray
           ) -> int | None:
    """How many rows below the line's baseline a word stands, where its letters explain clearly more ink than where they
    were measured, each by itself; None when they do not. What fits ever better up to the last row compared is print of
    the next line. letters: the shapes that each may have."""
    most, reach = round(DROP * XH), round(REACH * XH)
    levels = np.zeros(2 * most + 1)
    before = ink = 0.0
    for shapes, drop, at in zip(letters, drops, np.round(around).astype(np.int64)):
        gains = np.full(len(levels), -np.inf)  # on each row, where the letter stands best on it
        for letter, first in shapes:
            part = strip[:letter.shape[0] + 2 * most, max(at - reach + first, 0):at + reach + first + letter.shape[1]]
            if part.shape[1] >= letter.shape[1]:
                found = 2 * cv2.matchTemplate(part, letter, cv2.TM_CCORR).max(axis=1) - float((letter ** 2).sum())
                gains = np.maximum(gains, found)
        levels += gains
        before += float(gains[int(drop) + most])
        ink += float((shapes[0][0] ** 2).sum())
    inner = levels[1:-1]
    peaks = np.where((inner >= levels[:-2]) & (inner >= levels[2:]), inner, -np.inf)
    best = int(peaks.argmax())
    return best + 1 - most if peaks[best] > before + RAISED * ink else None


def _composed(strip: np.ndarray, letters: list[tuple[np.ndarray, int]], places: Iterable[float], drops: np.ndarray
              ) -> float:
    """What the whole line explains with its letters at these places: ink under two of them counts once."""
    line = np.zeros_like(strip)
    for (ink, first), x, drop in zip(letters, places, drops):
        at, top = round(x) + first, round(DROP * XH) + int(drop)
        a, b = max(at, 0), min(at + ink.shape[1], strip.shape[1])
        if a < b:
            part = line[top:top + ink.shape[0], a:b]
            np.maximum(part, ink[:, a - at:b - at], out=part)
    return float((2 * strip * line - line ** 2).sum())


def _search(strip: np.ndarray, letters: list[tuple[np.ndarray, int]], drops: np.ndarray, steps: np.ndarray,
            box: tuple[float, float]) -> tuple[float, np.ndarray]:
    """The best places of a word's letters in its box, given in columns, wherever they were measured; and what they
    explain there."""
    (_, first), (ink, last) = letters[0], letters[-1]
    wide = float(steps.sum()) + last + ink.shape[1] - first
    room = box[1] - box[0] - wide
    unit = float((np.concatenate([i.ravel() for i, _ in letters]) ** 2).sum()) / len(letters)
    found = []
    for extra, start, reach in ((min(max(room / len(steps), 0), SPREAD * XH), box[0] - first, REACH * XH),
                                (0.0, box[0] - first + room / 2, min(max(room / 2, 0) + XH, FAR * XH))):
        apart = steps + extra
        around = start + np.concatenate([[0.0], np.cumsum(apart)])
        gains, starts = _slide(strip, letters, drops, around, round(reach))
        best = _best_places(gains / unit, starts, apart, np.zeros(len(steps), bool))
        places = np.array([starts[i] + _peak(gains[i], int(k)) for i, k in enumerate(best)])
        found.append((_at(gains, starts, places), places))
    return max(found, key=lambda one: one[0])


def _is_heading(row: _Row) -> bool:
    letters = [c for u in row.units for c in _plain(u.text)]
    return sum(map(str.isupper, letters)) >= HEADING and not any(map(str.islower, letters))


def _stretch(row: _Row, faces: _Faces) -> float:
    """How many times as wide as their font has them the letters of a heading will be set."""
    if not _is_heading(row):
        return 1.0
    ratios = [u.wide / (width * row.xh) for u in row.units
              if len(u.text) == 1 and _plain(u.text).isalnum() and (width := faces.width(u.style, u.text)) > 0.1]
    ratio = statistics.median(ratios) if len(ratios) >= MEASURED else 1.0
    return 1.0 if STRETCHED[0] <= ratio <= STRETCHED[1] else ratio


def _stretched(letter: tuple[np.ndarray, int], stretch: float) -> tuple[np.ndarray, int]:
    if stretch == 1.0:
        return letter
    ink, first = letter
    size = max(round(ink.shape[1] * stretch), 1), ink.shape[0]
    return cv2.resize(ink, size, interpolation=cv2.INTER_AREA), round(first * stretch)


def _place_once(gray: np.ndarray, row: _Row, faces: _Faces, anew: bool) -> _Placed | None:
    """Where the line's letters stand best, and which of its shapes each has there."""
    found = _strip(gray, row)
    if found is None:
        return None
    strip, left, stands = found
    strip = _even_ink(strip, left, row)
    scale = row.xh / XH
    letters, wide = [faces.letter(u.style, u.text) for u in row.units], _stretch(row, faces)
    # from a letter's place to that of one set narrower or wider about the same middle
    about = np.array([(first + ink.shape[1] / 2) * (1 - wide) for ink, first in letters])
    letters = [_stretched(letter, wide) for letter in letters]
    shapes = [[own, _stretched(faces.letter(u.style, u.other), wide)] if u.other else [own]
              for u, own in zip(row.units, letters)]
    was = np.array([(u.origin - left) / scale for u in row.units]) + about
    full = np.array([float((ink ** 2).sum()) for ink, _ in letters])
    usual = max(float(full.mean()), 1.0)
    begins = [i for i, u in enumerate(row.units) if u.starts or not i] + [len(row.units)]
    unraised = np.round(stands).astype(np.int64)
    drops = unraised.copy()
    gains, starts = _slide(strip, letters, drops, was, round(REACH * XH))
    raised = np.zeros(len(row.units), bool)
    for a, b in pairwise(begins):
        word = slice(a, b)
        if _at(gains[word], starts[word], was[word]) < GOOD * full[word].sum() \
                and (level := _level(strip, shapes[a:b], drops[word], was[word])) is not None:
            drops[word], raised[word] = level, True
    if raised.any():
        gains, starts = _slide(strip, letters, drops, was, round(REACH * XH))
    # the ends of each letter's word: beyond them stands other print
    ends = np.repeat((np.array(row.boxes) - left) / scale, np.diff(begins), axis=0)
    firsts = starts[:, None] + np.arange(gains.shape[1])[None, :] + np.array([first for _, first in letters])[:, None]
    lasts = firsts + np.array([ink.shape[1] for ink, _ in letters])[:, None]
    outside = (firsts < ends[:, :1] - BEYOND * XH) | (lasts > ends[:, 1:] + BEYOND * XH)
    gains = np.where(outside, np.minimum(gains, 0), gains)
    pairs = list(zip(row.units, row.units[1:]))
    loose = np.array([b.starts for _, b in pairs], bool)
    font = np.array([0.0 if b.starts or a.style != b.style else faces.step(a.style, a.text, b.text) * XH * wide
                     for a, b in pairs])
    steps = np.where(font > 0, font, np.diff(was))
    off = (starts[:, None] + np.arange(gains.shape[1])[None, :] - was[:, None]) / XH
    price = AWAY[0] * off ** 2 / (off ** 2 + AWAY[1] ** 2)
    best = _best_places(gains / usual - price, starts, steps, loose)
    peaks = np.array([starts[i] + _peak(gains[i], int(k)) for i, k in enumerate(best)])

    out: list[float | None] = [None] * len(row.units)
    for (a, b), box in zip(pairwise(begins), row.boxes, strict=True):
        word = slice(a, b)
        ink, before, new = float(full[word].sum()), _at(gains[word], starts[word], was[word]), None
        if anew or np.abs(peaks[word] - was[word]).max() > NEAR * XH:
            after = _at(gains[word], starts[word], peaks[word])
            if after - before > (0.0 if anew else GAIN * ink):
                new, before = peaks[word], after
        if before < LOST * ink and b - a > 1 and (font[a:b - 1] > 0).all():
            after, places = _search(strip, letters[a:b], drops[word], font[a:b - 1],
                                    ((box[0] - left) / scale, (box[1] - left) / scale))
            if after >= max(before + FOUND * ink, LOST * ink):
                new, before = places, after
        if new is not None:
            out[a:b] = [round(left + p * scale, 2) for p in (new - about[word]).tolist()]
    now = np.array([place if x is None else (x - left) / scale + off for x, place, off in zip(out, was, about)])
    explained = _composed(strip, letters, now, drops)
    if not anew and (unmoved := _composed(strip, letters, was, unraised)) >= explained:
        out, now, explained = [None] * len(row.units), was, unmoved
        drops, raised = unraised, np.zeros(len(raised), bool)
    for (a, b), box in zip(pairwise(begins), row.boxes, strict=True):
        steps = font[a:b - 1]
        if b - a > 1 and (steps > 0).all() and (np.diff(now[a:b]) < CROWDED * steps).any():
            after, places = _search(strip, letters[a:b], drops[a:b], steps,
                                    ((box[0] - left) / scale, (box[1] - left) / scale))
            if after >= GOOD * full[a:b].sum():
                now[a:b] = places
                out[a:b] = [round(left + p * scale, 2) for p in (places - about[a:b]).tolist()]
    texts = [u.text for u in row.units]
    for i, u in enumerate(row.units):
        if u.other:
            own, others = (_explained(strip, ink, first, round(now[i]), round(NUDGE * XH), int(drops[i])).max()
                           for ink, first in shapes[i])
            if others - own > SHAPE * max(full[i], float((shapes[i][1][0] ** 2).sum())):
                texts[i] = u.other
    unlike = tuple(i for i, u in enumerate(row.units) if u.text[0].isalnum() and max(
        _explained(strip, ink, first, round(now[i]), 1, int(drops[i])).max() for ink, first in shapes[i]) < 0)
    baselines = tuple(round(u.baseline + (float(drop) - float(stood)) * scale, 2) if moves else None
                      for u, drop, stood, moves in zip(row.units, drops, stands, raised))
    ink = _band_ink(strip, left, row, (drops - unraised)[begins[:-1]].tolist())
    return _Placed(tuple(out), baselines, tuple(texts), explained / ink, unlike)


def _place(gray: np.ndarray, row: _Row, faces: _Faces, anew: bool = False) -> _Placed | None:
    """Where the line's letters stand best. When `anew`, their places were measured with other letters than these: they
    move wherever that is better at all. Letters that take their other shape are placed once more with it."""
    placed = _place_once(gray, row, faces, anew)
    if placed is None or placed.texts == tuple(u.text for u in row.units):
        return placed
    units = tuple(replace(u, text=text, other="", origin=u.origin if x is None else x,
                          baseline=u.baseline if y is None else y)
                  for u, text, x, y in zip(row.units, placed.texts, placed.places, placed.baselines))
    again = _place_once(gray, replace(row, units=units), faces, anew)
    if again is None or again.explained <= placed.explained:
        return replace(placed, texts=tuple(u.text for u in row.units))
    return replace(again, places=tuple(first if x is None else x for x, first in zip(again.places, placed.places)),
                   baselines=tuple(first if y is None else y for y, first in zip(again.baselines, placed.baselines)))


def _best_size(gray: np.ndarray, sizes: tuple[_Row, ...], faces: _Faces) -> tuple[int, _Placed] | None:
    """The line in the size or fount of type that explains its ink best, and which of those that is; its own is the
    first. A short line has the size of the print around it, unless its own explains more."""
    own, at, beside = _place(gray, sizes[0], faces), 0, sizes[0].beside
    if own is None:
        return None
    for n, row in enumerate(sizes[1:], 1):
        if beside and abs(math.log(row.xh / beside)) <= SAME and (placed := _place(gray, row, faces, anew=True)):
            if placed.explained > own.explained - OTHER:
                own, at = placed, n
            break
    if own.explained >= (FINE if _is_heading(sizes[0]) else GOOD):
        return at, own
    others = [(placed.explained, n, placed) for n, row in enumerate(sizes) if n not in (0, at)
              if (placed := _place(gray, row, faces, anew=True))]
    explained, n, placed = max(others, default=(0.0, 0, own), key=lambda other: other[0])
    return (n, placed) if explained >= max(own.explained + OTHER, LEAST) else (at, own)


_faces: _Faces | None = None  # the fonts a drawing process was started with


def _share_faces(paths: dict[str, str]) -> None:
    global _faces
    _faces = _Faces(paths)


def _place_page(path: str, lines: list[tuple[_Row, ...]], faces: _Faces) -> list[tuple[int, _Placed] | None]:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return [None if gray is None else _best_size(gray, sizes, faces) for sizes in lines]


def _place_job(job: tuple[str, list[tuple[_Row, ...]]]) -> list[tuple[int, _Placed] | None]:
    return _place_page(*job, _faces)


class _Ladder:
    """The book's sizes of type: which style is a style's likeness in another size."""

    def __init__(self, book: Book, faces: _Faces) -> None:
        heights: dict[str, list[float]] = defaultdict(list)
        for page in book.pages:
            for region in page.regions:
                for line in region.lines:
                    if line.x_height:
                        for word in line.words:
                            heights[word.style_id or book.styles[0].id].append(line.x_height)
        self._faces = faces
        self.heights = {style: statistics.median(found) for style, found in heights.items()}  # each style's x-height
        self._styles: dict[str, dict[str, float]] = defaultdict(dict)  # by kind: style -> its x-height
        for style in book.styles:
            if style.id in heights and style.kin:  # of the kinds that come in several sizes
                self._styles[_base_and_size(style.id)[0]][style.id] = self.heights[style.id]

    def _in_style(self, unit: _Unit, style: str) -> _Unit:
        """The letter in another size, whose font may have no second shape for it."""
        text = unit.text if self._faces.has(style, unit.text) else _plain(unit.text)
        return replace(unit, style=style, text=text, other=self._faces.other(style, text))

    def others(self, row: _Row) -> Iterator[tuple[_Row, dict[str, str]]]:
        """The line in each of the other sizes that has all its letters, or a heading in each of the other founts, and
        which style takes the place of which."""
        if _is_heading(row):
            styles = {u.style for u in row.units}
            for style in self.heights:
                if styles != {style} and all(self._faces.has(style, _plain(u.text)) for u in row.units):
                    units = tuple(replace(u, style=style, text=_plain(u.text),
                                          other=self._faces.other(style, _plain(u.text))) for u in row.units)
                    yield replace(row, units=units), dict.fromkeys(styles, style)
            return
        kinds = {u.style: _base_and_size(u.style)[0] for u in row.units}
        if not all(kind in self._styles for kind in kinds.values()):
            return
        for height in self._styles[min(kinds.values())].values():
            if not SAME < abs(math.log(height / row.xh)) < math.log(SIZES):
                continue
            instead = {style: next((other for other, h in self._styles[kind].items()
                                    if abs(math.log(h / height)) <= SAME), None) for style, kind in kinds.items()}
            if all(instead.values()) and all(self._faces.has(instead[u.style], _plain(u.text)) for u in row.units):
                units = tuple(self._in_style(u, instead[u.style]) for u in row.units)
                yield replace(row, xh=height, units=units), instead


def _units(word: Word, usual: str, faces: _Faces) -> list[tuple[_Unit, Glyph]] | None:
    """The word's letters as they are set, each with the glyph that holds its place; None when one has none."""
    out: list[tuple[_Unit, Glyph]] = []
    for g in word.glyphs:
        style = g.style_id or word.style_id or usual
        if g.origin is None or g.baseline is None:
            if not out:
                return None
            unit, held = out[-1]
            out[-1] = _Unit(unit.style, unit.text + g.text, unit.origin, unit.baseline, unit.starts, unit.wide), held
            continue
        text = (g.variant and alternate(g.text)) or g.text
        if not faces.has(style, text):
            return None
        out.append((_Unit(style, text, g.origin, g.baseline, not out, g.box.w, faces.other(style, text)), g))
    return out if all(faces.has(u.style, u.text) for u, _ in out) else None


def _row(line: Line, usual: str, faces: _Faces, heights: dict[str, float]) -> tuple[_Row, list[Glyph]] | None:
    """The line's words that are set letter by letter, from left to right. A line of no known x-height is taken to have
    its style's of `heights`."""
    xh = line.x_height or max((heights.get(w.style_id or usual, 0.0) for w in line.words), default=0.0)
    if xh < MIN_XH:
        return None
    words = [(units, (w.box.x, w.box.right)) for w in line.words if (units := _units(w, usual, faces))]
    words.sort(key=lambda word: word[0][0][0].origin)
    if not words:
        return None
    units = [pair for word, _ in words for pair in word]
    return (_Row(tuple(u for u, _ in units), tuple(box for _, box in words), (line.box.x, line.box.right),
                 xh, xh), [g for _, g in units])


def _letters(line: Line) -> int:
    return sum(c.isalnum() for w in line.words for c in w.text)


def _sizes_beside(region: Region, usual: str, heights: dict[str, float]) -> dict[str, float]:
    """The x-height of the type around each of the region's short lines, by line: what most of the other letters in
    their block or their column of a table are printed in."""
    columns = {i: cell.column for cell in region.table.cells for i in cell.line_ids} if region.table else {}
    counts: dict[int | None, Counter] = defaultdict(Counter)
    for line in region.lines:
        for w in line.words:
            counts[columns.get(line.id)][w.style_id or usual] += len(w.text)
    out = {}
    for line in region.lines:
        if _letters(line) < SHORT:
            others = counts[columns.get(line.id)].copy()
            for w in line.words:
                others[w.style_id or usual] -= len(w.text)
            style, count = max(others.items(), key=lambda kv: (kv[1], kv[0]), default=("", 0))
            if count >= AROUND and style in heights:
                out[line.id] = heights[style]
    return out


def _answers(jobs: Iterable[tuple[str, list[tuple[_Row, ...]]]], paths: dict[str, str], pages: int, workers: int
             ) -> Iterator[list[tuple[int, _Placed] | None]]:
    if workers > 1 and pages >= POOL_PAGES:
        with process_pool(workers, _share_faces, paths) as pool:
            yield from in_order(pool, _place_job, jobs, 2 * workers)
    else:
        faces = _Faces(paths)
        yield from (_place_page(path, lines, faces) for path, lines in jobs)


def _doubted(row: _Row, placed: _Placed) -> list[str]:
    """The line's words of three letters or more that hold a letter unlike the print it stands on."""
    begins = [i for i, u in enumerate(row.units) if u.starts or not i] + [len(row.units)]
    found = ("".join(_plain(u.text) for u in row.units[a:b]) for a, b in pairwise(begins)
             if any(a <= i < b for i in placed.unlike))
    return [word for word in found if sum(map(str.isalnum, word)) >= DOUBTED_LETTERS]


def place_letters(book: Book, fonts: list[Font], workspace: Workspace, workers: int = 1) -> Placement:
    """Moves the letters whose word lies better elsewhere on its line, and sets lines that fit another size of type
    better in that."""
    began = time.monotonic()
    done = Placement()
    paths = font_paths(book, fonts, workspace)
    if not paths:
        return done
    faces = _Faces(paths)
    ladder, usual = _Ladder(book, faces), book.styles[0].id

    def rows_of(page: Page) -> Iterator[tuple[Line, _Row, list[Glyph]]]:
        for region in page.regions:
            if region.type in TEXT_REGIONS and region.fallback_image is None:
                beside = _sizes_beside(region, usual, ladder.heights)
                for line in region.lines:
                    if found := _row(line, usual, faces, ladder.heights):
                        yield line, replace(found[0], beside=beside.get(line.id)), found[1]

    jobs = ((str(workspace.to_absolute(page.images.gray)), [(row, *(other for other, _ in ladder.others(row)))
                                                            for _, row, _ in rows_of(page)]) for page in book.pages)
    raised = resized = 0
    shares: list[float] = []
    for page, answers in zip(book.pages, _answers(jobs, paths, len(book.pages), workers)):
        for (line, row, glyphs), answer in zip(list(rows_of(page)), answers, strict=True):
            if answer is None:
                continue
            size, placed = answer
            shares.append(placed.explained)
            done.words += sum(u.starts for u in row.units)
            done.doubted += ((page.index, line.id, word) for word in _doubted(row, placed))
            if not line.x_height:
                if placed.explained < POOR:
                    continue  # a type the book has no font of, or no type at all
                line.x_height = row.xh
            if size:
                other, instead = list(ladder.others(row))[size - 1]
                line.x_height = other.xh
                for word in line.words:
                    word.style_id = instead.get(word.style_id or usual, word.style_id)
                    for g in word.glyphs:
                        g.style_id = instead.get(g.style_id, g.style_id) if g.style_id else None
                resized += 1
            for unit, glyph, x, y, text in zip(row.units, glyphs, placed.places, placed.baselines, placed.texts):
                glyph.variant = int(text == alternate(glyph.text))
                if x is not None:
                    glyph.origin = x
                    done.moved += unit.starts
                if y is not None:
                    glyph.baseline = y
                    raised += unit.starts
    log.info("placing: %d words moved along their line and %d up or down, and %d lines set in another size, of %d, "
             "which explain %.3f of their ink at the median; %d words stand on other print (%.1f s)", done.moved,
             raised, resized, len(shares), statistics.median(shares) if shares else 0.0, len(done.doubted),
             time.monotonic() - began)
    return done
