"""Where each letter of a font stands on its page: its origin and its baseline, for stage 7 to set it there.

A print's place is measured by aligning it to its letter's average shape. That errs by about 0.012 x-heights for most
letters, as much as metal type really stands unevenly, and by far more for a few (a thin letter aligned onto the next
one's stem, a print cut with ink of its neighbour). Set as measured, letters dance on the line. So:

- a word stands on its line's baseline, moved by one amount for all its letters: the median of what they measure, of
  LEVEL_LETTERS at least, a short word's with its neighbours';
- along the line each letter is held to its neighbours by the font's advances, plus the word's own letterspacing, and
  to its print; the less, the farther its print lies from where the other letters put it. A line whose letters stand
  otherwise than the font's advances altogether is printed in another face than most of its size: there they count less.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .fontfile import _left_bearing, _Spacing
from .shapes import CANVAS_XH, UPM, XHEIGHT_EM, _is_alt, _Print, _Shape

LEVEL_LETTERS = 12  # letters that tell how far a word stands off its line's baseline
STIFF = 4.0  # how many times as much the font's advances count as one letter's measured place
DOUBT = 0.06  # x-heights off where its neighbours put it at which a letter's own print counts a quarter
FITS = 0.04, 0.8  # x-heights, or pixels, by which a line's steps between letters differ from the font's when it fits
ROUNDS = 5  # times the letters are weighed and placed again
LINE_STEPS = 6  # steps between letters for which the line's letterspacing counts in a word's
BATCH = 4096  # words placed at once
LEAST = 1e-6  # what a letter counts at least, so that every word has a place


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


def _levels(words: list[list[_Print]], lines: list[list[int]]) -> list[float]:
    """How far below its line's baseline each word stands, in x-heights: as LEVEL_LETTERS letters or more tell, its own
    and, for a short word, those of the words nearest to it."""
    out = [0.0] * len(words)
    for line in lines:
        offs = [[-p.shift[1] / CANVAS_XH for p in words[n]] for n in line]
        for k, n in enumerate(line):
            told, a, b = list(offs[k]), k - 1, k + 1
            while len(told) < LEVEL_LETTERS and (a >= 0 or b < len(line)):
                told += (offs[a] if a >= 0 else []) + (offs[b] if b < len(line) else [])
                a, b = a - 1, b + 1
            out[n] = float(np.median(told))
    return out


def _letterspacing(gaps: list[np.ndarray], lines: list[list[int]]) -> list[float]:
    """How much wider than the font's each word is spaced, a letter, in x-heights: gaps has each word's steps between
    letters less the font's. A short word's few steps count with those of its line."""
    out = [0.0] * len(gaps)
    for line in lines:
        every = np.concatenate([gaps[n] for n in line])
        every = every[np.isfinite(every)]
        usual = float(np.median(every)) if len(every) >= LINE_STEPS else 0.0
        for n in line:
            own = gaps[n][np.isfinite(gaps[n])]
            if len(own):
                out[n] = (float(np.median(own)) * len(own) + usual * LINE_STEPS) / (len(own) + LINE_STEPS)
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
                out[n] = max(usual / fits, 1.0)
    return out


def _held(places: np.ndarray, steps: np.ndarray, misfit: np.ndarray) -> np.ndarray:
    """The letters' places in words of one length, each held to its print and to its neighbours. places: words x
    letters, where the prints stand (NaN: not measured); steps: from each letter to the next (NaN: not known);
    misfit: how badly the steps fit each word (_misfits)."""
    known, linked = np.isfinite(places), np.isfinite(steps)
    m, s = np.where(known, places, 0.0), np.where(linked, steps, 0.0)
    count, size = m.shape
    pull = np.zeros((count, size, size))
    k = np.arange(size - 1)
    link = STIFF / misfit[:, None] ** 2 * linked
    pull[:, k, k] += link
    pull[:, k + 1, k + 1] += link
    pull[:, k, k + 1] -= link
    pull[:, k + 1, k] -= link
    push = np.zeros((count, size))
    push[:, :-1] -= link * s
    push[:, 1:] += link * s
    along = np.concatenate([np.zeros((count, 1)), np.cumsum(s, axis=1)], axis=1)
    out = along + np.nanmedian(np.where(known, m - along, np.nan), axis=1, keepdims=True)
    d = np.arange(size)
    for _ in range(ROUNDS):
        weight = np.where(known, 1.0 / (1.0 + ((m - out) / (DOUBT * misfit[:, None])) ** 2) ** 2, 0.0) + LEAST
        a = pull.copy()
        a[:, d, d] += weight
        out = np.linalg.solve(a, (push + weight * np.where(known, m, out))[..., None])[..., 0]
    return out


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
        for p, x in zip(word, xs.tolist()):
            if not p.glyphs:
                continue
            first, known = p.glyphs[0], x == x
            line_y = p.base.y_at(p.centre) if p.base else float(p.line.box.bottom)
            first.origin = round(x * p.xh, 2) if known else None
            first.baseline = round(line_y + level * p.xh, 2) if known else None
            first.variant = int(known and _is_alt(p.key))
            for g in p.glyphs[1:]:
                g.origin = g.baseline = None
                g.variant = 0
