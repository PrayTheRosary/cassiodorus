"""Which of a letter's prints show the same shape, and where each lies on it.

The prints under one label are never all alike: some are other letters read wrongly, marks, letters cut in the wrong
place, and often there are two cuts of type or more (small print beside the body, small capitals, headings). Averaged
together they give a smudge. So the shape most of the prints agree on is looked for first, starting from the print that
has the most others like it and not from the mean of them all, and only what matches that shape is taken for the letter.
Prints left over that agree among themselves are the letter's second shape.

Prints are compared inside the letter's own cut: beside it stand other letters every time. They come drawn small
(average_shapes.py: the canvas reduced), as darkness in bytes, so that a sample of a book's prints can be held in
memory."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

CUT_MARGIN_PX = 1  # pixels beside a letter's cut that still count as its own
MAX_SHIFT_Y_PX = 5  # pixels up or down a print may lie off its letter's shape...
MAX_SHIFT_X_UNTRUSTED_PX = 16  # ...and to either side, when its cut is not to be trusted
MAX_SHIFT_X_TRUSTED_PX = 5  # ...when it is
MIN_UNALIGNED_CORRELATION = 0.8  # correlation two prints of one shape have at least, before they are aligned
# a print belongs to a shape from a correlation between these two, by how well the others fit it
MIN_MAX_SCORE_BAR = 0.72, 0.9
SCORE_BAR_SLACK = 4.0, 0.05  # ...the median less this many standard deviations, or at least less this much
ALIGNMENT_ROUNDS = 3  # of aligning to the shape and choosing its prints again
SEED_NEIGHBORS_SHARE = 0.3  # share of the prints that a shape's first print is to be like
MIN_SECOND_SHAPE_PRINTS = 3  # prints a second shape is made from
MIN_SECOND_SHAPE_SHARE = 0.08  # ...and the share of the letter's prints it has at least
# two shapes stand this many times their prints' spread apart (an even spread cut in two: 3.5)
MIN_SHAPE_SEPARATION_SPREADS = 4.2
# prints needed to tell a letter's own ink from its neighbours', of all and beside one letter...
MIN_PRINTS_FOR_OWN_INK = 5
MIN_DARK_SHARE = 0.75  # ...which is where this share of them are dark...
MIN_DARK_SHARE_PER_NEIGHBOR = 0.5  # ...and this share of those beside each letter that stands there
NEIGHBOR_RIM_PX = 4  # pixels inside the cut into which a neighbour may reach
MAX_PRINTS_FOR_LEAVE_ONE_OUT = 8  # prints a shape is made of at most for each to be compared with the others alone
MAX_SHAPES_SOUGHT = 4  # shapes looked for under one label, of which the font takes two
MAX_TWO_SHAPES_CORRELATION = 0.94  # correlation of two shapes at most for them to be two
PRINCIPAL_DIRECTION_COUNT = 6  # directions in which prints are compared for that: those they differ in most


@dataclass
class PrintAgreement:
    """What a letter's prints agree on: shapes in the prints' own small pixels."""

    shapes: list[np.ndarray]  # the letter's shape, and its second one if it has two
    spans: list[tuple[float, float]]  # the columns each one's cut covers
    group: np.ndarray  # by print: 0 or 1 for a shape, -1 for neither
    shift: np.ndarray  # by print: pixels right and down that bring it onto its shape (the nearest one)
    score: np.ndarray  # by print: its correlation with that shape there
    # by shape: where its ink may be: in its cut, and beside it where nearly all prints have ink
    own_area: list[np.ndarray]

    def members(self) -> int:
        return int((self.group == 0).sum())

    def bar(self) -> float:
        """The correlation from which a print would belong to the letter's shape."""
        return _compute_score_bar(self.score[self.group == 0])


def find_agreement(crops: np.ndarray, spans: np.ndarray, is_trusted: np.ndarray, prefer: np.ndarray | None = None,
                   strange: np.ndarray | None = None, floor: float = MIN_MAX_SCORE_BAR[0],
                   beside: Sequence[tuple[str, str]] | None = None) -> PrintAgreement:
    """Sort out a letter's prints. `crops`: small darkness images (n, height, width), in bytes; `spans`: the columns
    each print's cut covers; `is_trusted`: whether the cut has the letter's usual width; `prefer`: of two shapes the
    letter's is the one with more of these prints (a capital's: those in words with small letters), else the commoner;
    `strange`: prints that are to have no part in the shapes; `floor`: the correlation that a print must reach at least
    to belong to one; `beside`: the letters before and after each in its word."""
    letter_prints, print_count = _LetterPrints(crops, spans, is_trusted, floor), len(crops)
    all_idxs = np.arange(print_count)
    remaining = all_idxs if strange is None or strange.all() else all_idxs[~strange]
    min_prints, found_shapes = max(MIN_SECOND_SHAPE_PRINTS, MIN_SECOND_SHAPE_SHARE * print_count), []
    while len(found_shapes) < MAX_SHAPES_SOUGHT and (not found_shapes or len(remaining) >= min_prints):
        members, shape, span, shift, _ = letter_prints.gather_shape(remaining)
        if found_shapes and len(members) < min_prints:
            break
        moved = np.stack([_shift_image(letter_prints.crops[i], shift[i]) for i in members])
        is_second = _find_second_shape(_extract_features(moved, find_compared_columns(span, crops.shape[2])))
        parts = [members] if is_second is None else [members[~is_second], members[is_second]]
        if len(parts) == 2:
            two_shapes = [letter_prints.mean(part, shift) for part in parts]
            if fit_print(two_shapes[1], two_shapes[0], find_compared_columns(span, crops.shape[2]),
                         MAX_SHIFT_X_TRUSTED_PX)[2] > MAX_TWO_SHAPES_CORRELATION:
                parts = [members]
        for part in parts:
            shape, span = letter_prints.mean(part, shift), letter_prints.span(part, shift)
            found_shapes.append((part, shape, span, *letter_prints.fit_prints(shape, span, all_idxs)))
        remaining = np.setdiff1d(remaining, members)
    found_shapes.sort(key=lambda f: -len(f[0]))
    if prefer is not None:
        found_shapes.sort(key=lambda f: -int(prefer[f[0]].sum()))
        found_shapes[1:] = sorted(found_shapes[1:], key=lambda f: -len(f[0]))
    del found_shapes[2:]
    group = np.full(print_count, -1)
    for group_idx, (part, *_) in enumerate(found_shapes):
        group[part] = group_idx
    nearest = np.where(group >= 0, group, np.argmax([f[4] for f in found_shapes], axis=0))
    shift = np.stack([f[3] for f in found_shapes])[nearest, all_idxs]
    score = np.stack([f[4] for f in found_shapes])[nearest, all_idxs]
    return PrintAgreement([f[1] for f in found_shapes], [f[2] for f in found_shapes], group, shift, score,
                          [letter_prints.own_area(f[0], f[2], shift, beside) for f in found_shapes])


def is_like_other_letter(crop: np.ndarray, span: tuple[float, float],
                         other_letters: list[tuple[np.ndarray, tuple[int, int], float]],
                         min_score: float = 0.0) -> bool:
    """Whether the print would pass for one of these letters: each its shape standing alone, the shape's columns, and
    the correlation its own prints reach; `min_score`: one that it must reach in any case. Compared across both their
    widths: an l is not to be found in the stem of an H."""
    isolated, (left, right) = isolate_cut(crop.astype(np.float32) / 255, span)
    return any(fit_print(isolated, shape, (min(left, a), max(right, b)),
                         MAX_SHIFT_X_TRUSTED_PX)[2] >= max(bar, min_score) for shape, (a, b), bar in other_letters)


def isolate_cut(image: np.ndarray, span: tuple[float, float]) -> tuple[np.ndarray, tuple[int, int]]:
    """A print or a shape with paper on both sides of its cut, and the columns of the cut."""
    left, right = find_compared_columns(span, image.shape[1])
    isolated = np.zeros(image.shape, np.float32)
    isolated[:, left:right] = image[:, left:right]
    return isolated, (left, right)


def find_compared_columns(span: tuple[float, float], width: int) -> tuple[int, int]:
    """The pixel columns in which prints are compared with a shape whose cut covers `span`."""
    left = int(np.clip(np.floor(span[0]) - CUT_MARGIN_PX, 0, width - 8))
    return left, int(np.clip(np.ceil(span[1]) + CUT_MARGIN_PX, left + 6, width))


def fit_print(crop: np.ndarray, shape: np.ndarray, shape_columns: tuple[int, int],
              max_shift_x: int) -> tuple[float, float, float]:
    """Pixels right and down that lay the print on the shape where they correlate best, and how well they do. Only the
    shape's columns `shape_columns` count, and the print may lie up to `max_shift_x` pixels off to the side."""
    (left, right), height = shape_columns, crop.shape[0]
    search_left, search_right = max(left - max_shift_x, 0), min(right + max_shift_x, crop.shape[1])
    correlations = cv2.matchTemplate(crop[:, search_left:search_right],
                                     shape[MAX_SHIFT_Y_PX:height - MAX_SHIFT_Y_PX, left:right], cv2.TM_CCOEFF_NORMED)
    _, best_score, _, (x, y) = cv2.minMaxLoc(correlations)
    dx = (_find_subpixel_peak(correlations[y, x - 1], best_score, correlations[y, x + 1])
          if 0 < x < correlations.shape[1] - 1 else 0.0)
    dy = (_find_subpixel_peak(correlations[y - 1, x], best_score, correlations[y + 1, x])
          if 0 < y < correlations.shape[0] - 1 else 0.0)
    return left - search_left - x - dx, MAX_SHIFT_Y_PX - y - dy, float(best_score)


def find_ink_rows(image: np.ndarray, cut_columns: tuple[int, int]) -> tuple[int, int]:
    """The first row with ink in these columns, and the row after the last."""
    row_darkness = cv2.blur(image[:, cut_columns[0] + CUT_MARGIN_PX:cut_columns[1] - CUT_MARGIN_PX], (3, 1)).max(axis=1)
    ink_rows = np.nonzero(row_darkness >= 0.45 * row_darkness.max())[0]
    return int(ink_rows[0]), int(ink_rows[-1]) + 1


class _LetterPrints:
    """A letter's prints while they are sorted out."""

    def __init__(self, crops: np.ndarray, spans: np.ndarray, is_trusted: np.ndarray, floor: float):
        self.floor = floor
        self.crops = [c.astype(np.float32) / 255 for c in crops]
        self.spans, self.is_trusted = spans, is_trusted  # each print's cut, in columns; is it of the usual width

    def span(self, members: np.ndarray, shift: np.ndarray) -> tuple[float, float]:
        kept = members[self.is_trusted[members]] if self.is_trusted[members].any() else members
        return tuple(np.median(self.spans[kept] + shift[kept, :1], axis=0).tolist())

    def mean(self, members: np.ndarray, shift: np.ndarray) -> np.ndarray:
        total = np.zeros_like(self.crops[0])
        for i in members:
            total += _shift_image(self.crops[i], shift[i])
        return total / len(members)

    def score_leave_one_out(self, members: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """The score of each of a few prints on the mean of the others: on one it is part of, any print fits well."""
        moved = [_shift_image(self.crops[i], shift[i]) for i in members]
        total, compared_columns = np.sum(moved, axis=0), find_compared_columns(self.span(members, shift),
                                                                               self.crops[0].shape[1])
        return np.array([fit_print(m, (total - m) / (len(members) - 1), compared_columns, 1)[2] for m in moved])

    def fit_prints(self, shape: np.ndarray, span: tuple[float, float], print_idxs: np.ndarray):
        """Shift and score of the prints `print_idxs` on the shape."""
        compared_columns = find_compared_columns(span, shape.shape[1])
        fits = [fit_print(self.crops[i], shape, compared_columns, MAX_SHIFT_X_TRUSTED_PX
                          if self.is_trusted[i] else MAX_SHIFT_X_UNTRUSTED_PX) for i in print_idxs]
        fits = np.array(fits).reshape(-1, 3)
        return fits[:, :2], fits[:, 2]

    def own_area(self, members: np.ndarray, span: tuple[float, float], shift: np.ndarray,
                 beside: Sequence[tuple[str, str]] | None) -> np.ndarray:
        """Where the ink of the shape these prints show is its own. Beside its cut, and just inside, that is only where
        nearly all of them are dark_count: the letters that stand there are others every time, but in heavy type their
        mean is dark enough to be taken for ink. The strokes of most letters before a j stand at the same distance
        ("ejus", "allelúja"): so ink must be there whatever stands beside, or nothing at a word's end. Few prints cannot
        tell."""
        if len(members) < MIN_PRINTS_FOR_OWN_INK:
            return np.ones(self.crops[0].shape, bool)
        left, right = find_compared_columns(span, self.crops[0].shape[1])
        dark_count = np.zeros(self.crops[0].shape, np.float32)
        neighbor_counts = [Counter(beside[i][side] for i in members) if beside is not None else Counter()
                           for side in (0, 1)]
        dark_by_letter = [{c: np.zeros_like(dark_count) for c, n in found.items() if n >= MIN_PRINTS_FOR_OWN_INK}
                          for found in neighbor_counts]
        for print_idx in members:
            moved = _shift_image(self.crops[print_idx], shift[print_idx])
            is_dark = moved >= 0.5 * np.percentile(moved[:, left:right], 95)
            dark_count += is_dark
            for side, letters in enumerate(dark_by_letter):
                if letters and beside[print_idx][side] in letters:
                    letters[beside[print_idx][side]] += is_dark
        is_always_dark = dark_count >= MIN_DARK_SHARE * len(members)
        for side, letters in enumerate(dark_by_letter):
            half_columns = slice(None, (left + right) // 2) if side == 0 else slice((left + right) // 2, None)
            for letter, letter_dark_count in letters.items():
                is_always_dark[:, half_columns] &= (
                    letter_dark_count[:, half_columns] >= MIN_DARK_SHARE_PER_NEIGHBOR * neighbor_counts[side][letter]
                )
        is_own = cv2.dilate(is_always_dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rim = min(NEIGHBOR_RIM_PX, (right - left) // 4)
        is_own[:, left + rim:right - rim] = True
        return is_own

    def gather_shape(self, print_idxs: np.ndarray):
        """The shape most of the prints `print_idxs` agree on: (its prints, the shape, its span), with shifts and scores
        of all of `print_idxs`."""
        print_count = len(self.crops)
        shift, score = np.zeros((print_count, 2)), np.zeros(print_count)
        width = self.crops[0].shape[1]
        features = _extract_features(np.stack([self.crops[i] for i in print_idxs]),
                                     find_compared_columns(self.span(print_idxs, shift), width))
        members = print_idxs[_find_seed_prints(features @ features.T)]
        for turn in range(ALIGNMENT_ROUNDS):
            span = self.span(members, shift)
            shape = self.mean(members, shift)
            shift[print_idxs], score[print_idxs] = self.fit_prints(shape, span, print_idxs)
            if 1 < len(members) <= MAX_PRINTS_FOR_LEAVE_ONE_OUT:
                score[members] = self.score_leave_one_out(members, shift)
            near_scores = score[print_idxs][score[print_idxs] >= max(MIN_UNALIGNED_CORRELATION, self.floor)]
            score_bar = _compute_score_bar(near_scores, self.floor) if near_scores.size else 1.0
            chosen = print_idxs[score[print_idxs] >= score_bar]
            members = chosen if len(chosen) else print_idxs[[int(np.argmax(score[print_idxs]))]]
        return members, self.mean(members, shift), self.span(members, shift), shift, score


def _extract_features(crops: np.ndarray, compared_columns: tuple[int, int]) -> np.ndarray:
    """The prints' columns `compared_columns`, softened and halved, a row per print, each of mean 0 and length 1."""
    left, right = compared_columns
    size = max((right - left) // 2, 3), crops.shape[1] // 2
    features = np.stack([cv2.resize(cv2.GaussianBlur(c[:, left:right], (0, 0), 1.2), size,
                                    interpolation=cv2.INTER_AREA).ravel()
                         for c in crops])
    features -= features.mean(axis=1, keepdims=True)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)


def _find_seed_prints(correlations: np.ndarray) -> np.ndarray:
    """The print that has the most others like it, and those: positions in the table of correlations."""
    print_count = len(correlations)
    if print_count == 1:
        return np.array([0])
    correlations = correlations - 2 * np.eye(print_count, dtype=correlations.dtype)
    neighbor_count = int(np.clip(round(SEED_NEIGHBORS_SHARE * (print_count - 1)), 1, 30))
    mean_nearest = np.partition(correlations, print_count - neighbor_count,
                                axis=1)[:, print_count - neighbor_count:].mean(axis=1)
    seed = int(np.argmax(mean_nearest))
    neighbors = np.argsort(-correlations[seed])[:neighbor_count]
    return np.concatenate(([seed], neighbors[correlations[seed, neighbors] >= MIN_UNALIGNED_CORRELATION]))


def _find_second_shape(features: np.ndarray) -> np.ndarray | None:
    """Whether the prints fall into two shapes: True for those of the second; None when they are one."""
    print_count = len(features)
    if print_count < 2 * MIN_SECOND_SHAPE_PRINTS + 2:
        return None
    centered = features - features.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered @ centered.T)
    traits = (eigenvectors[:, -PRINCIPAL_DIRECTION_COUNT:]
              * np.sqrt(np.maximum(eigenvalues[-PRINCIPAL_DIRECTION_COUNT:], 0))).astype(np.float32)
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, labels, centers = cv2.kmeans(traits, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    is_second = labels.ravel() == 1
    if min(is_second.sum(), print_count - is_second.sum()) < max(MIN_SECOND_SHAPE_PRINTS,
                                                                 MIN_SECOND_SHAPE_SHARE * print_count):
        return None
    positions = traits @ (centers[1] - centers[0]) / max(float(np.linalg.norm(centers[1] - centers[0])), 1e-9)
    first_positions, second_positions = positions[~is_second], positions[is_second]
    spread = np.sqrt((first_positions.var() * len(first_positions) + second_positions.var() * len(second_positions))
                     / print_count)
    return (is_second if second_positions.mean() - first_positions.mean() >= MIN_SHAPE_SEPARATION_SPREADS * spread
            else None)


def _shift_image(crop: np.ndarray, shift: np.ndarray) -> np.ndarray:
    m = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(crop, m, crop.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _compute_score_bar(scores: np.ndarray, floor: float = MIN_MAX_SCORE_BAR[0]) -> float:
    """The correlation from which a print belongs to a shape, by how well those that do fit it; `floor` at least."""
    middle = float(np.median(scores))
    spread = 1.48 * float(np.median(np.abs(scores - middle)))
    return float(np.clip(middle - max(SCORE_BAR_SLACK[0] * spread, SCORE_BAR_SLACK[1]), floor, MIN_MAX_SCORE_BAR[1]))


def _find_subpixel_peak(before: float, peak: float, after: float) -> float:
    """Where the peak lies between three neighbouring values, in steps from the middle one."""
    curvature = before - 2 * peak + after
    return float(np.clip(0.5 * (before - after) / curvature, -0.5, 0.5)) if curvature < 0 else 0.0
