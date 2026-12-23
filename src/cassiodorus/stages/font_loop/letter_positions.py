"""Where each letter of a font stands on its page: its origin and its baseline, for stage 7 to set it there.

A print's place is measured by aligning it to its letter's average shape. Metal type stands unevenly, by about 0.02
x-heights up and down and along the line, and that is what most of the measured differences are: taken from the left
and the right half of a letter apart, or from its upper and its lower, they agree. So a letter stands where it measured.
But a few are measured wrong (a thin letter aligned onto the next one's stem, a print cut with ink of its neighbour),
and set so, they dance on the line:

- up and down, one that lies too far from the level of its word is brought back to it: the median of what its letters
  measure, of MIN_LETTERS_FOR_LEVEL at least, a short word's with its neighbours'. The words of a line may stand at
  different heights, red ones being printed by themselves, but they share their tilt;
- along the line, the letters of a word may have wider gaps between them than the font's advances (and the word's own
  letterspacing) say, as between the syllables of chant, but not much narrower ones: type does not overlap. So the most
  letters that stand so are taken as measured well, and the others are put between them by the advances. A line whose
  letters stand otherwise than the font's advances altogether is printed in another face than most of its size: there
  they may be farther off.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .font_file import _get_left_bearing, _Spacing
from .average_shapes import CANVAS_XHEIGHT_PX, UNITS_PER_EM, XHEIGHT_EM, _is_alternate, _Print, _Shape

MIN_LETTERS_FOR_LEVEL = 4  # letters that tell how far a word stands off its line's baseline
MIN_LETTERS_FOR_TILT = 12  # letters that tell how a line is tilted against its baseline
# x-heights by which a gap between two letters measured well may differ from the font's
MAX_GAP_DEVIATION_X_HEIGHTS = 0.12
WIDER_GAP_COST_LETTERS = 0.9  # letters that a wider gap between two letters must save
# share of a word's letters that must stand well together; else none is taken as measured well
MIN_WELL_MEASURED_SHARE = 1 / 3
# how much the measured place of the other letters counts, that of one measured well counting 1
WRONG_PLACE_WEIGHT = 0.001
ADVANCE_WEIGHT = 0.1  # how much the font's advances count
HALF_KEPT_OFFSET_X_HEIGHTS = 0.06  # x-heights off its word's level at which half of a letter's distance from it is kept
# x-heights, or pixels, by which a line's steps between letters differ from the font's when it fits
FITTING_DEVIATION_X_HEIGHTS_PX = 0.04, 0.8
MAX_MISFIT_RATIO = 4.0  # times farther that they differ at most in a line printed in another face
LINE_SPACING_WEIGHT_STEPS = 6  # steps between letters for which the line's letterspacing counts in a word's
WORDS_PER_BATCH = 4096  # words placed at once


def set_origins(words: list[list[_Print]], shapes: dict[str, _Shape], spacing: _Spacing) -> None:
    """Each print's glyph origin on the page, and the baseline it stands on, on the book's Glyph. A ligature's later
    letters get none (they are set with the first), nor do letters the font lacks."""
    lines = _group_words_by_line(words)
    places, steps = [], []
    for word in words:
        drawn_shapes = [shape if (shape := shapes.get(p.key)) is not None and shape.contours else None for p in word]
        # the font draws the outline with its leftmost ink at the left bearing: its origin lies that far left of the ink
        places.append(np.array([p.to_page_x(s.to_canvas_u(s.x_min - _get_left_bearing(spacing, p.key))) / p.xh
                                if s else np.nan for p, s in zip(word, drawn_shapes)]))
        steps.append(np.array([_compute_advance(shapes, spacing, a.key, b.key) / UNITS_PER_EM / XHEIGHT_EM
                               if s else np.nan for a, b, s in zip(word, word[1:], drawn_shapes)]))
    gaps = [np.diff(m) - s for m, s in zip(places, steps)]
    letterspacing = _measure_letterspacing(gaps, lines)
    misfits = _measure_misfits(gaps, letterspacing, lines, [word[0].xh if word else 1.0 for word in words])
    words_by_length: dict[int, list[int]] = defaultdict(list)  # words by length
    for word_idx, measured in enumerate(places):
        if np.isfinite(measured).any():
            words_by_length[len(measured)].append(word_idx)
    for letter_count, word_idxs in words_by_length.items():
        for start in range(0, len(word_idxs), WORDS_PER_BATCH):
            batch = word_idxs[start:start + WORDS_PER_BATCH]
            measured = np.array([places[n] for n in batch])
            if letter_count > 1:
                first = np.nanmin(measured, axis=1, keepdims=True)
                corrected = first + _correct_places(measured - first,
                                                    np.array([steps[n] + letterspacing[n] for n in batch]),
                                                    np.array([misfits[n] for n in batch]))
            else:
                corrected = measured
            for word_idx, word_xs in zip(batch, corrected):
                places[word_idx] = np.where(np.isfinite(places[word_idx]), word_xs, np.nan)
    for word, word_xs, level in zip(words, places, _measure_word_levels(words, lines)):
        offsets = level + _limit_unevenness(np.array([-p.shift[1] / CANVAS_XHEIGHT_PX for p in word]) - level)
        for print_, x, offset in zip(word, word_xs.tolist(), offsets.tolist()):
            if not print_.glyphs:
                continue
            first, is_known = print_.glyphs[0], x == x
            baseline_y = print_.base.interpolate_y(print_.center_x) if print_.base else float(print_.line.box.bottom)
            first.origin = round(x * print_.xh, 2) if is_known else None
            first.baseline = round(baseline_y + offset * print_.xh, 2) if is_known else None
            first.variant = int(is_known and _is_alternate(print_.key))
            for glyph in print_.glyphs[1:]:
                glyph.origin = glyph.baseline = None
                glyph.variant = 0


def _group_words_by_line(words: list[list[_Print]]) -> list[list[int]]:
    """The words of each line, by number, from left to right."""
    lines: dict[int, list[int]] = defaultdict(list)
    for word_idx, word in enumerate(words):
        if word:
            lines[id(word[0].line)].append(word_idx)
    return [sorted(line, key=lambda n: words[n][0].x0) for line in lines.values()]


def _measure_letterspacing(gaps: list[np.ndarray], lines: list[list[int]]) -> list[float]:
    """How much wider than the font's each word is spaced, a letter, in x-heights: gaps has each word's steps between
    letters less the font's. A short word's few steps count with those of its line. Type is not spaced closer by more
    than MAX_GAP_DEVIATION_X_HEIGHTS: such letters were cut out of a part of their word."""
    letterspacing = [0.0] * len(gaps)
    for line in lines:
        line_gaps = np.concatenate([gaps[n] for n in line])
        line_gaps = line_gaps[np.isfinite(line_gaps)]
        line_spacing = float(np.median(line_gaps)) if len(line_gaps) >= LINE_SPACING_WEIGHT_STEPS else 0.0
        for word_idx in line:
            word_gaps = gaps[word_idx][np.isfinite(gaps[word_idx])]
            if len(word_gaps):
                letterspacing[word_idx] = max((float(np.median(word_gaps)) * len(word_gaps) + line_spacing
                                               * LINE_SPACING_WEIGHT_STEPS)
                                              / (len(word_gaps) + LINE_SPACING_WEIGHT_STEPS),
                                              -MAX_GAP_DEVIATION_X_HEIGHTS)
    return letterspacing


def _measure_misfits(gaps: list[np.ndarray], letterspacing: list[float], lines: list[list[int]],
                     xheights: list[float]) -> list[float]:
    """How much farther each word's letters stand from the font's advances than where they fit; 1 where they do."""
    misfits = [1.0] * len(gaps)
    for line in lines:
        deviations = np.concatenate([gaps[n] - letterspacing[n] for n in line])
        deviations = np.abs(deviations[np.isfinite(deviations)])
        if len(deviations) >= LINE_SPACING_WEIGHT_STEPS:
            fitting_deviation, line_deviation = max(FITTING_DEVIATION_X_HEIGHTS_PX[0],
                                                    FITTING_DEVIATION_X_HEIGHTS_PX[1]
                                                    / xheights[line[0]]), 1.48 * float(np.median(deviations))
            for word_idx in line:
                misfits[word_idx] = min(max(line_deviation / fitting_deviation, 1.0), MAX_MISFIT_RATIO)
    return misfits


def _correct_places(places: np.ndarray, steps: np.ndarray, misfit: np.ndarray) -> np.ndarray:
    """The letters' places in words of one length, those measured wrong put between the others. places: words x
    letters, where the prints stand (NaN: not measured); steps: from each letter to the next (NaN: not known);
    misfit: how badly the steps fit each word (_measure_misfits)."""
    is_known, is_linked = np.isfinite(places), np.isfinite(steps)
    known_places, known_steps = np.where(is_known, places, 0.0), np.where(is_linked, steps, 0.0)
    word_count, letter_count = known_places.shape
    is_well_measured = _find_well_measured(places, steps, MAX_GAP_DEVIATION_X_HEIGHTS * misfit)
    weights = np.where(is_well_measured, 1.0, WRONG_PLACE_WEIGHT)
    is_wide_gap = is_well_measured[:, :-1] & is_well_measured[:, 1:] & (np.diff(known_places) - known_steps
                                                                        > MAX_GAP_DEVIATION_X_HEIGHTS * misfit[:, None])
    link_weights = ADVANCE_WEIGHT / misfit[:, None] ** 2 * (is_linked & ~is_wide_gap)
    advanced = np.concatenate([np.zeros((word_count, 1)), np.cumsum(known_steps, axis=1)], axis=1)
    expected_places = advanced + np.nanmedian(np.where(is_known, known_places - advanced, np.nan), axis=1,
                                              keepdims=True)
    matrix, k, d = np.zeros((word_count, letter_count,
                             letter_count)), np.arange(letter_count - 1), np.arange(letter_count)
    matrix[:, d, d] += weights
    matrix[:, k, k] += link_weights
    matrix[:, k + 1, k + 1] += link_weights
    matrix[:, k, k + 1] -= link_weights
    matrix[:, k + 1, k] -= link_weights
    right_side = weights * np.where(is_known, known_places, expected_places)
    right_side[:, :-1] -= link_weights * known_steps
    right_side[:, 1:] += link_weights * known_steps
    return np.linalg.solve(matrix, right_side[..., None])[..., 0]


def _find_well_measured(places: np.ndarray, steps: np.ndarray, tolerance: np.ndarray) -> np.ndarray:
    """Which letters of each word stand as type can (words x letters): the most whose gaps are the font's or wider.
    tolerance: by how much less a gap may be, for each word."""
    word_count, letter_count = places.shape
    is_known, is_linked = np.isfinite(places), np.isfinite(steps)
    # how far each letter stands from where the font's advances alone would put it, and the unknown steps before it
    advanced = np.concatenate([np.zeros((word_count, 1)), np.cumsum(np.where(is_linked, steps, 0.0), axis=1)], axis=1)
    displacements = np.where(is_known, places, 0.0) - advanced
    unknown_steps = np.concatenate([np.zeros((word_count, 1), int), np.cumsum(~is_linked, axis=1)], axis=1)
    best_totals, previous_letters = is_known.astype(float), np.full((word_count, letter_count), -1)
    for j in range(1, letter_count):
        for i in range(j):
            widening, is_unlinked = displacements[:, j] - displacements[:, i], unknown_steps[:, j] > unknown_steps[:, i]
            totals = best_totals[:, i] + 1 - WIDER_GAP_COST_LETTERS * (~is_unlinked & (widening > tolerance))
            is_better = is_known[:, i] & is_known[:, j] & (is_unlinked
                                                           | (widening >= -tolerance)) & (totals > best_totals[:, j])
            best_totals[is_better, j], previous_letters[is_better, j] = totals[is_better], i
    is_well_measured, letter_idxs, word_idxs = np.zeros((word_count, letter_count),
                                                        bool), best_totals.argmax(axis=1), np.arange(word_count)
    while (is_tracing := letter_idxs >= 0).any():
        is_well_measured[word_idxs[is_tracing], letter_idxs[is_tracing]] = True
        letter_idxs = np.where(is_tracing, previous_letters[word_idxs, letter_idxs], -1)
    is_well_measured &= is_known
    return is_well_measured & (is_well_measured.sum(axis=1) >= MIN_WELL_MEASURED_SHARE * is_known.sum(axis=1))[:, None]


def _measure_word_levels(words: list[list[_Print]], lines: list[list[int]]) -> list[np.ndarray]:
    """How far below its line's baseline each word stands at each of its letters, in x-heights: as MIN_LETTERS_FOR_LEVEL
    letters or more tell, its own and, for a short word, those of the words nearest to it."""
    levels = [np.zeros(len(word)) for word in words]
    for line in lines:
        positions = [np.array([p.center_x / p.xh for p in words[n]]) for n in line]
        offsets = [np.array([-p.shift[1] / CANVAS_XHEIGHT_PX for p in words[n]]) for n in line]
        tilt = _measure_tilt(offsets, positions)
        offsets = [off - tilt * x for off, x in zip(offsets, positions)]
        for rank, word_idx in enumerate(line):
            nearby_offsets, left, right = [offsets[rank]], rank - 1, rank + 1
            while sum(map(len, nearby_offsets)) < MIN_LETTERS_FOR_LEVEL and (left >= 0 or right < len(line)):
                nearby_offsets += ([offsets[left]] if left >= 0 else []) + ([offsets[right]]
                                                                            if right < len(line) else [])
                left, right = left - 1, right + 1
            levels[word_idx] = float(np.median(np.concatenate(nearby_offsets))) + tilt * positions[rank]
    return levels


def _measure_tilt(offsets: list[np.ndarray], positions: list[np.ndarray]) -> float:
    """How much farther below its baseline a line stands with each x-height along it, as the letters of its words tell
    (the median between any two of a word; words may stand at different heights)."""
    word_slopes, word_distances = [], []
    for word_offsets, x in zip(offsets, positions):
        i, j = np.triu_indices(len(x), 1)
        is_far = np.abs(x[j] - x[i]) > 1
        word_slopes.append((word_offsets[j] - word_offsets[i])[is_far] / (x[j] - x[i])[is_far])
        word_distances.append(np.abs(x[j] - x[i])[is_far])
    slopes, distances = np.concatenate(word_slopes), np.concatenate(word_distances)
    if sum(map(len, offsets)) < MIN_LETTERS_FOR_TILT or not len(slopes):
        return 0.0
    order = np.argsort(slopes)
    cumulative_distances = np.cumsum(distances[order])
    return float(slopes[order][np.searchsorted(cumulative_distances, cumulative_distances[-1] / 2)])


def _compute_advance(shapes: dict[str, _Shape], spacing: _Spacing, label: str, next_label: str | None) -> float:
    """The pen's move from one glyph's origin to the next's in the font, in font units, with kerning."""
    shape = shapes[label]
    return (_get_left_bearing(spacing, label) + (shape.x_max - shape.x_min) + spacing.rsb.get(label,
                                                                                              0.08 * XHEIGHT_EM
                                                                                              * UNITS_PER_EM)
            + (spacing.kerning.get((label, next_label), 0.0) if next_label else 0.0))


def _limit_unevenness(offsets: np.ndarray) -> np.ndarray:
    """How far off its word's level each letter stands, by how far it measured: little less, unless it is too far."""
    return offsets / (1 + (offsets / HALF_KEPT_OFFSET_X_HEIGHTS) ** 4)
