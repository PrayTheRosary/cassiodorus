"""An averaged letter without the scan's blur, so that its outline runs where the print's edge was.

The mean of a letter's prints is as soft as the scan, and softer where they never line up exactly. No single darkness
cuts it right: on a sharp scan the level that fits the black-and-white page gives letters that are too fat, and on a
soft one strokes thinner than the blur never get dark enough to be kept at all. So the blur is taken out first
(Richardson and Lucy's method: the ink that, blurred again, gives the mean), and the letter is cut at half darkness. How
wide the blur is, the steepest edges of the font's letters tell: the edge of a straight stem is a step in the print.

Half of what darkness? Each line's paper and ink were set to 0 and 1 before its prints were averaged
(average_shapes.py), its ink by its darkest pixels. On a sharp scan with wide strokes solid ink is paler than those,
about 0.95, and red ink among black 0.6. It is measured where a letter has strokes so wide that the blur does not reach
their middle: there the mean is as dark as solid ink, but for the little that the letter's own shape, once found, says
the blur has taken. No ink is darker than solid, which keeps the sharpening from making thin strokes thinner still.

All letters of a font are cut at one level. Some measure paler than others where many of their prints are red, but with
a level of their own they came out bolder than their neighbours (e, s and t beside u and n in the 1852 Missale).

On a soft scan of light type no pixel is as dark as solid ink would be, and the measure gives up to 1.15. Simulated
pages bear that out, but real ones do not: there it made the strokes thinner than the page's own (two German books, line
ink IoU 0.730 against 0.756 and 0.785 against 0.794), so solid ink is never taken for darker than a line's darkest
pixels."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

STEM_SLOPE_PERCENTILE = 97  # percentile of the slopes along a letter's edge taken for that of a straight stem
MIN_MAX_EDGE_DARKNESS = 0.4, 0.6  # darkness between which its edge is looked at
EDGE_ENLARGEMENT = 4  # the letter is enlarged for that: an edge between two pixels leaves none of them half dark
SMOOTHING_SIGMA_PX = 0.7  # sigma of the smoothing before slopes are measured, so that noise does not count as an edge
# what measuring adds to the square of the blur: that, and the
MEASURING_BLUR_VARIANCE = SMOOTHING_SIGMA_PX ** 2 + 1 / 3 / EDGE_ENLARGEMENT ** 2
# distance over which a slope is taken
DEBLUR_ROUNDS = 20  # after which the ink changes little
DARKNESS_EPSILON = 1e-4  # darkness added everywhere, so that nothing is divided by zero
MIN_SOLID_INK_SHARE = 0.85  # share of solid ink's darkness that the blur leaves where a letter's own is measured
MIN_SOLID_PIXELS = 60  # of such darkness: a letter with fewer has no stroke wide enough
MIN_MAX_SOLID_INK = 0.5, 1.0  # what solid ink may measure, against the darkest pixels of its line
SOLID_INK_ROUNDS = 3  # of measuring solid ink, each with the letters' shapes that the last one gives


def measure_usual_ink(means: list[np.ndarray], blur: float) -> float:
    """How dark solid ink is in a font's averaged letters."""
    solid_ink = 1.0
    for _ in range(SOLID_INK_ROUNDS):
        measured = [f for mean in means if (f := measure_solid_ink(mean, blur, solid_ink)) is not None]
        if not measured:
            break
        solid_ink = float(np.clip(np.median(measured), *MIN_MAX_SOLID_INK))
    return solid_ink


def measure_solid_ink(mean: np.ndarray, blur: float, guessed_ink: float = 1.0) -> float | None:
    """How dark solid ink is in an averaged letter, starting from a guess; None when no stroke is wide enough."""
    sharp_shape = (sharpen(mean, blur, guessed_ink, DEBLUR_ROUNDS // 2) >= 0.5).astype(np.float32)
    blurred_shape = cv2.GaussianBlur(sharp_shape, (0, 0), max(blur * guessed_ink, 0.3))
    is_solid = blurred_shape > MIN_SOLID_INK_SHARE
    return float(np.median(mean[is_solid] / blurred_shape[is_solid])) if is_solid.sum() >= MIN_SOLID_PIXELS else None


def sharpen(mean: np.ndarray, blur: float, solid_ink: float = 1.0, rounds: int = DEBLUR_ROUNDS) -> np.ndarray:
    """The averaged letter without its blur: the ink that, blurred, gives it, from 0 for paper to 1 for solid ink, which
    has the darkness `solid_ink` in the mean. Its edges are at a half. `blur`: as measure_blur measures it."""
    blurred_ink = np.clip(mean / solid_ink, 0, None).astype(np.float32) + DARKNESS_EPSILON
    if blur <= 0:
        return np.minimum(blurred_ink, 1)
    ink, blur = np.minimum(blurred_ink, 1), blur * solid_ink  # an edge up to solid ink's darkness is as much steeper
    for _ in range(rounds):
        reblurred_ink = cv2.GaussianBlur(ink, (0, 0), blur) + DARKNESS_EPSILON
        ink = np.minimum(ink * cv2.GaussianBlur(blurred_ink / reblurred_ink, (0, 0), blur), 1)
    return ink


def measure_usual_blur(means: Iterable[np.ndarray]) -> float:
    """The blur of a font's averaged letters: they were all scanned alike."""
    blurs = [b for mean in means if (b := measure_blur(mean)) > 0]
    return float(np.median(blurs)) if blurs else 0.0


def measure_blur(mean: np.ndarray) -> float:
    """The blur along an averaged letter's edges in pixels: a Gaussian's sigma; 0 when it has no edges."""
    enlarged = cv2.resize(mean.astype(np.float32), None, fx=EDGE_ENLARGEMENT, fy=EDGE_ENLARGEMENT,
                          interpolation=cv2.INTER_CUBIC)
    smoothed = cv2.GaussianBlur(enlarged, (0, 0), SMOOTHING_SIGMA_PX * EDGE_ENLARGEMENT)
    slopes = np.hypot(cv2.Sobel(smoothed, cv2.CV_32F, 1, 0), cv2.Sobel(smoothed, cv2.CV_32F, 0, 1)) / 8
    edge_slopes = slopes[(smoothed > MIN_MAX_EDGE_DARKNESS[0]) & (smoothed < MIN_MAX_EDGE_DARKNESS[1])]
    if not edge_slopes.size:
        return 0.0
    measured_sigma = 1 / (np.percentile(edge_slopes, STEM_SLOPE_PERCENTILE) * np.sqrt(2 * np.pi)) / EDGE_ENLARGEMENT
    return float(np.sqrt(max(measured_sigma ** 2 - MEASURING_BLUR_VARIANCE, 0)))
