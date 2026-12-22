"""An averaged letter without the scan's blur, so that its outline runs where the print's edge was.

The mean of a letter's prints is as soft as the scan, and softer where they never line up exactly. No single darkness
cuts it right: on a sharp scan the level that fits the black-and-white page gives letters that are too fat, and on a
soft one strokes thinner than the blur never get dark enough to be kept at all. So the blur is taken out first
(Richardson and Lucy's method: the ink that, blurred again, gives the mean), and the letter is cut at half darkness.
How wide the blur is, the steepest edges of the font's letters tell: the edge of a straight stem is a step in the print.

Full ink is dark 1: each line's paper and ink were set to 0 and 1 before its prints were averaged (shapes.py). Reading
that level from the letters instead (from their darkest parts, or together with the blur from how well the cut letter,
blurred again, gives the mean) was better on clean pages set in a known font and worse on soft ones, where a pale wide
stroke and a dark thin one look alike: IoU with the font 0.81 to 0.82, against 0.83 for this."""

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
ROUNDS = 40  # after which the ink changes little
NOTHING = 1e-4  # darkness added everywhere, so that nothing is divided by zero
OVERSHOOT = 3.0  # darkness a sharpened letter may reach at most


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


def sharpen(mean: np.ndarray, blur: float) -> np.ndarray:
    """The averaged letter without its blur: the ink that, blurred, gives it. Its edges are at half darkness."""
    seen = np.clip(mean, 0, None).astype(np.float32) + NOTHING
    ink = seen.copy()
    for _ in range(ROUNDS if blur > 0 else 0):
        again = cv2.GaussianBlur(ink, (0, 0), blur) + NOTHING
        ink = np.clip(ink * cv2.GaussianBlur(seen / again, (0, 0), blur), 0, OVERSHOOT)
    return ink
