"""An averaged letter without the scan's blur, so that its outline runs where the print's edge was.

The mean of a letter's prints is as soft as the scan, and softer where they never line up exactly. No single darkness
cuts it right: on a sharp scan the level that fits the black-and-white page gives letters that are too fat, and on a
soft one strokes thinner than the blur never get dark enough to be kept at all. So the blur is taken out first
(Richardson and Lucy's method: the ink that, blurred again, gives the mean), and the letter is cut at half darkness. How
wide the blur is, the steepest edges of the font's letters tell: the edge of a straight stem is a step in the print.

Half of what darkness? Each line's paper and ink were set to 0 and 1 before its prints were averaged (shapes.py), its
ink by its darkest pixels. On a sharp scan with wide strokes solid ink is paler than those, about 0.95, and red ink
among black 0.6. It is measured where a letter has strokes so wide that the blur does not reach their middle: there the
mean is as dark as solid ink, but for the little that the letter's own shape, once found, says the blur has taken. No
ink is darker than solid, which keeps the sharpening from making thin strokes thinner still.

On a soft scan of light type no pixel is as dark as solid ink would be, and the measure gives up to 1.15. Simulated
pages bear that out, but real ones do not: there it made the strokes thinner than the page's own (two German books, line
ink IoU 0.730 against 0.756 and 0.785 against 0.794), so solid ink is never taken for darker than a line's darkest
pixels."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

STEEPEST = 97  # percentile of the slopes along a letter's edge taken for that of a straight stem
EDGE = 0.4, 0.6  # darkness between which its edge is looked at
FINER = 4  # the letter is enlarged for that: an edge between two pixels leaves none of them half dark
SMOOTHED = 0.7  # sigma of the smoothing before slopes are measured, so that noise does not count as an edge
MEASURING = SMOOTHED ** 2 + 1 / 3 / FINER ** 2  # what measuring adds to the square of the blur: that, and the
# distance over which a slope is taken
ROUNDS = 20  # after which the ink changes little
NOTHING = 1e-4  # darkness added everywhere, so that nothing is divided by zero
SOLID = 0.85  # share of solid ink's darkness that the blur leaves where a letter's own is measured
FEW_PIXELS = 60  # of such darkness: a letter with fewer has no stroke wide enough
FULL = 0.5, 1.0  # what solid ink may measure, against the darkest pixels of its line
TURNS = 3  # of measuring solid ink, each with the letters' shapes that the last one gives
PALER = 0.12  # share by which a letter's own ink is paler or darker than the font's for that to be its color


def blur_of(mean: np.ndarray) -> float:
    """The blur along an averaged letter's edges in pixels: a Gaussian's sigma; 0 when it has no edges."""
    large = cv2.resize(mean.astype(np.float32), None, fx=FINER, fy=FINER, interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(large, (0, 0), SMOOTHED * FINER)
    slope = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 8
    edge = slope[(soft > EDGE[0]) & (soft < EDGE[1])]
    if not edge.size:
        return 0.0
    seen = 1 / (np.percentile(edge, STEEPEST) * np.sqrt(2 * np.pi)) / FINER
    return float(np.sqrt(max(seen ** 2 - MEASURING, 0)))


def usual_blur(means: Iterable[np.ndarray]) -> float:
    """The blur of a font's averaged letters: they were all scanned alike."""
    found = [b for mean in means if (b := blur_of(mean)) > 0]
    return float(np.median(found)) if found else 0.0


def sharpen(mean: np.ndarray, blur: float, full: float = 1.0, rounds: int = ROUNDS) -> np.ndarray:
    """The averaged letter without its blur: the ink that, blurred, gives it, from 0 for paper to 1 for solid ink, which
    has the darkness `full` in the mean. Its edges are at a half. `blur`: as blur_of measures it."""
    seen = np.clip(mean / full, 0, None).astype(np.float32) + NOTHING
    if blur <= 0:
        return np.minimum(seen, 1)
    ink, blur = np.minimum(seen, 1), blur * full  # an edge up to solid ink's darkness is as much steeper
    for _ in range(rounds):
        again = cv2.GaussianBlur(ink, (0, 0), blur) + NOTHING
        ink = np.minimum(ink * cv2.GaussianBlur(seen / again, (0, 0), blur), 1)
    return ink


def solid_ink(mean: np.ndarray, blur: float, full: float = 1.0) -> float | None:
    """How dark solid ink is in an averaged letter, starting from a guess; None when no stroke is wide enough."""
    shape = (sharpen(mean, blur, full, ROUNDS // 2) >= 0.5).astype(np.float32)
    left = cv2.GaussianBlur(shape, (0, 0), max(blur * full, 0.3))
    inside = left > SOLID
    return float(np.median(mean[inside] / left[inside])) if inside.sum() >= FEW_PIXELS else None


def usual_ink(means: list[np.ndarray], blur: float) -> float:
    """How dark solid ink is in a font's averaged letters."""
    full = 1.0
    for _ in range(TURNS):
        found = [f for mean in means if (f := solid_ink(mean, blur, full)) is not None]
        if not found:
            break
        full = float(np.clip(np.median(found), *FULL))
    return full


def own_ink(mean: np.ndarray, blur: float, usual: float) -> float:
    """How dark solid ink is in one letter: the font's usual ink, unless this letter's is clearly another."""
    full = usual
    for _ in range(TURNS - 1):
        full = float(np.clip(solid_ink(mean, blur, full) or usual, *FULL))
    return full if abs(full / usual - 1) > PALER else usual
