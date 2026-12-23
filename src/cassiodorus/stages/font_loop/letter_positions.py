"""Where each letter of a font stands on its page: its origin and its baseline, for stage 7 to set it there.

A print's place is measured by aligning it to its letter's average shape. Metal type stands unevenly, by about 0.02
x-heights up and down and along the line, and that is what most of the measured differences are: taken from the left
and the right half of a letter apart, or from its upper and its lower, they agree. So a letter stands where it measured.
But a few are measured wrong (a thin letter aligned onto the next one's stem, a print cut with ink of its neighbour),
and set so, they dance on the line:

- up and down, one that lies too far from the level of its word is brought back to it: the median of what its letters
  measure, of LEVEL_LETTERS at least, a short word's with its neighbours'. The words of a line may stand at different
  heights, red ones being printed by themselves, but they share their tilt;
- along the line, the letters of a word may have wider gaps between them than the font's advances (and the word's own
  letterspacing) say, as between the syllables of chant, but not much narrower ones: type does not overlap. So the most
  letters that stand so are taken as measured well, and the others are put between them by the advances. A line whose
  letters stand otherwise than the font's advances altogether is printed in another face than most of its size: there
  they may be farther off.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .font_file import _left_bearing, _Spacing
from .average_shapes import CANVAS_XH, UPM, XHEIGHT_EM, _is_alt, _Print, _Shape

LEVEL_LETTERS = 4  # letters that tell how far a word stands off its line's baseline
TILT_LETTERS = 12  # letters that tell how a line is tilted against its baseline
OFF = 0.12  # x-heights by which a gap between two letters measured well may differ from the font's
GAP = 0.9  # letters that a wider gap between two letters must save
SURE = 1 / 3  # share of a word's letters that must stand well together; else none is taken as measured well
WRONG = 0.001  # how much the measured place of the other letters counts, that of one measured well counting 1
STIFF = 0.1  # how much the font's advances count
UNEVEN = 0.06  # x-heights off its word's level at which half of a letter's distance from it is kept
FITS = 0.04, 0.8  # x-heights, or pixels, by which a line's steps between letters differ from the font's when it fits
MISFIT = 4.0  # times farther that they differ at most in a line printed in another face
LINE_STEPS = 6  # steps between letters for which the line's letterspacing counts in a word's
BATCH = 4096  # words placed at once


def _advance(shapes: dict[str, _Shape], spacing: _Spacing, label: str, after: str | None) -> float:
    """The pen's move from one glyph's origin to the next's in the font, in font units, with kerning."""
    s = shapes[label]
    return (_left_bearing(spacing, label) + (s.x_max - s.x_min) + spacing.rsb.get(label, 0.08 * XHEIGHT_EM * UPM)
            + (spacing.kerning.get((label, after), 0.0) if after else 0.0))


def _words_of_lines(words: list[list[_Print]]) -> list[list[int]]:
    """The words of each line, by number, from left to right."""
    lines: dict[int, list[int]] = defaultdict(list)
    for n, word in enumerate(words):
        if word:
            lines[id(word[0].line)].append(n)
    return [sorted(line, key=lambda n: words[n][0].x0) for line in lines.values()]


def _tilt(offs: list[np.ndarray], at: list[np.ndarray]) -> float:
    """How much farther below its baseline a line stands with each x-height along it, as the letters of its words tell
    (the median between any two of a word; words may stand at different heights)."""
    slopes, reach = [], []
    for off, x in zip(offs, at):
        i, j = np.triu_indices(len(x), 1)
        far = np.abs(x[j] - x[i]) > 1
        slopes.append((off[j] - off[i])[far] / (x[j] - x[i])[far])
        reach.append(np.abs(x[j] - x[i])[far])
    slope, weight = np.concatenate(slopes), np.concatenate(reach)
    if sum(map(len, offs)) < TILT_LETTERS or not len(slope):
        return 0.0
    order = np.argsort(slope)
    along = np.cumsum(weight[order])
    return float(slope[order][np.searchsorted(along, along[-1] / 2)])


def _levels(words: list[list[_Print]], lines: list[list[int]]) -> list[np.ndarray]:
    """How far below its line's baseline each word stands at each of its letters, in x-heights: as LEVEL_LETTERS letters
    or more tell, its own and, for a short word, those of the words nearest to it."""
    out = [np.zeros(len(word)) for word in words]
    for line in lines:
        at = [np.array([p.centre / p.xh for p in words[n]]) for n in line]
        offs = [np.array([-p.shift[1] / CANVAS_XH for p in words[n]]) for n in line]
        tilt = _tilt(offs, at)
        offs = [off - tilt * x for off, x in zip(offs, at)]
        for k, n in enumerate(line):
            told, a, b = [offs[k]], k - 1, k + 1
            while sum(map(len, told)) < LEVEL_LETTERS and (a >= 0 or b < len(line)):
                told += ([offs[a]] if a >= 0 else []) + ([offs[b]] if b < len(line) else [])
                a, b = a - 1, b + 1
            out[n] = float(np.median(np.concatenate(told))) + tilt * at[k]
    return out


def _letterspacing(gaps: list[np.ndarray], lines: list[list[int]]) -> list[float]:
    """How much wider than the font's each word is spaced, a letter, in x-heights: gaps has each word's steps between
    letters less the font's. A short word's few steps count with those of its line. Type is not spaced closer by more
    than OFF: such letters were cut out of a part of their word."""
    out = [0.0] * len(gaps)
    for line in lines:
        every = np.concatenate([gaps[n] for n in line])
        every = every[np.isfinite(every)]
        usual = float(np.median(every)) if len(every) >= LINE_STEPS else 0.0
        for n in line:
            own = gaps[n][np.isfinite(gaps[n])]
            if len(own):
                out[n] = max((float(np.median(own)) * len(own) + usual * LINE_STEPS) / (len(own) + LINE_STEPS), -OFF)
    return out


def _misfits(gaps: list[np.ndarray], wider: list[float], lines: list[list[int]], heights: list[float]) -> list[float]:
    """How much farther each word's letters stand from the font's advances than where they fit; 1 where they do."""
    out = [1.0] * len(gaps)
    for line in lines:
        off = np.concatenate([gaps[n] - wider[n] for n in line])
        off = np.abs(off[np.isfinite(off)])
        if len(off) >= LINE_STEPS:
            fits, usual = max(FITS[0], FITS[1] / heights[line[0]]), 1.48 * float(np.median(off))
            for n in line:
                out[n] = min(max(usual / fits, 1.0), MISFIT)
    return out


def _uneven(off: np.ndarray) -> np.ndarray:
    """How far off its word's level each letter stands, by how far it measured: little less, unless it is too far."""
    return off / (1 + (off / UNEVEN) ** 4)


def _measured_well(places: np.ndarray, steps: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Which letters of each word stand as type can (words x letters): the most whose gaps are the font's or wider.
    off: by how much less a gap may be, for each word."""
    count, size = places.shape
    known, linked = np.isfinite(places), np.isfinite(steps)
    # how far each letter stands from where the font's advances alone would put it, and the unknown steps before it
    along = np.concatenate([np.zeros((count, 1)), np.cumsum(np.where(linked, steps, 0.0), axis=1)], axis=1)
    moved = np.where(known, places, 0.0) - along
    breaks = np.concatenate([np.zeros((count, 1), int), np.cumsum(~linked, axis=1)], axis=1)
    best, back = known.astype(float), np.full((count, size), -1)
    for j in range(1, size):
        for i in range(j):
            more, free = moved[:, j] - moved[:, i], breaks[:, j] > breaks[:, i]
            total = best[:, i] + 1 - GAP * (~free & (more > off))
            better = known[:, i] & known[:, j] & (free | (more >= -off)) & (total > best[:, j])
            best[better, j], back[better, j] = total[better], i
    out, at, rows = np.zeros((count, size), bool), best.argmax(axis=1), np.arange(count)
    while (going := at >= 0).any():
        out[rows[going], at[going]] = True
        at = np.where(going, back[rows, at], -1)
    out &= known
    return out & (out.sum(axis=1) >= SURE * known.sum(axis=1))[:, None]


def _held(places: np.ndarray, steps: np.ndarray, misfit: np.ndarray) -> np.ndarray:
    """The letters' places in words of one length, those measured wrong put between the others. places: words x
    letters, where the prints stand (NaN: not measured); steps: from each letter to the next (NaN: not known);
    misfit: how badly the steps fit each word (_misfits)."""
    known, linked = np.isfinite(places), np.isfinite(steps)
    m, s = np.where(known, places, 0.0), np.where(linked, steps, 0.0)
    count, size = m.shape
    well = _measured_well(places, steps, OFF * misfit)
    weight = np.where(well, 1.0, WRONG)
    gap = well[:, :-1] & well[:, 1:] & (np.diff(m) - s > OFF * misfit[:, None])
    link = STIFF / misfit[:, None] ** 2 * (linked & ~gap)
    along = np.concatenate([np.zeros((count, 1)), np.cumsum(s, axis=1)], axis=1)
    middle = along + np.nanmedian(np.where(known, m - along, np.nan), axis=1, keepdims=True)
    a, k, d = np.zeros((count, size, size)), np.arange(size - 1), np.arange(size)
    a[:, d, d] += weight
    a[:, k, k] += link
    a[:, k + 1, k + 1] += link
    a[:, k, k + 1] -= link
    a[:, k + 1, k] -= link
    push = weight * np.where(known, m, middle)
    push[:, :-1] -= link * s
    push[:, 1:] += link * s
    return np.linalg.solve(a, push[..., None])[..., 0]


def set_origins(words: list[list[_Print]], shapes: dict[str, _Shape], spacing: _Spacing) -> None:
    """Each print's glyph origin on the page, and the baseline it stands on, on the book's Glyph. A ligature's later
    letters get none (they are set with the first), nor do letters the font lacks."""
    lines = _words_of_lines(words)
    places, steps = [], []
    for word in words:
        drawn = [s if (s := shapes.get(p.key)) is not None and s.contours else None for p in word]
        # the font draws the outline with its leftmost ink at the left bearing: its origin lies that far left of the ink
        places.append(np.array([p.page_x(s.canvas_u(s.x_min - _left_bearing(spacing, p.key))) / p.xh if s else np.nan
                                for p, s in zip(word, drawn)]))
        steps.append(np.array([_advance(shapes, spacing, a.key, b.key) / UPM / XHEIGHT_EM if s else np.nan
                               for a, b, s in zip(word, word[1:], drawn)]))
    gaps = [np.diff(m) - s for m, s in zip(places, steps)]
    wider = _letterspacing(gaps, lines)
    misfit = _misfits(gaps, wider, lines, [word[0].xh if word else 1.0 for word in words])
    alike: dict[int, list[int]] = defaultdict(list)  # words by length
    for n, m in enumerate(places):
        if np.isfinite(m).any():
            alike[len(m)].append(n)
    for size, members in alike.items():
        for start in range(0, len(members), BATCH):
            some = members[start:start + BATCH]
            m = np.array([places[n] for n in some])
            if size > 1:
                first = np.nanmin(m, axis=1, keepdims=True)
                held = first + _held(m - first, np.array([steps[n] + wider[n] for n in some]),
                                     np.array([misfit[n] for n in some]))
            else:
                held = m
            for n, xs in zip(some, held):
                places[n] = np.where(np.isfinite(places[n]), xs, np.nan)
    for word, xs, level in zip(words, places, _levels(words, lines)):
        offs = level + _uneven(np.array([-p.shift[1] / CANVAS_XH for p in word]) - level)
        for p, x, off in zip(word, xs.tolist(), offs.tolist()):
            if not p.glyphs:
                continue
            first, known = p.glyphs[0], x == x
            line_y = p.base.y_at(p.centre) if p.base else float(p.line.box.bottom)
            first.origin = round(x * p.xh, 2) if known else None
            first.baseline = round(line_y + off * p.xh, 2) if known else None
            first.variant = int(known and _is_alt(p.key))
            for g in p.glyphs[1:]:
                g.origin = g.baseline = None
                g.variant = 0
