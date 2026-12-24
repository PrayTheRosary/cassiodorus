"""The rows of print that stand one above the other in a block that nobody has read.

The ink of each pixel row is counted: between two rows of print there is a valley, in which only the tails and the tops
of some letters stand. Large type has no such valley, however high it is.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_ROW_DISTANCE_LINE_HEIGHTS = 0.6  # line heights between the densest pixel rows of two rows of print
# ink in the valley between two rows, as a share of the fainter one's densest pixel row. In the 1852 Missale rows of
# print stay under 0.35 but for a few, and the letters of large titles over 0.65
MAX_VALLEY_SHARE = 0.4
MIN_ROW_DENSITY_SHARE = 0.15  # a row's densest pixel row, as a share of the block's: fainter ones are dirt
PROFILE_BLUR_LINE_HEIGHTS = 0.08


def find_stacked_rows(ink: np.ndarray, line_height: float) -> list[tuple[int, int]]:
    """The first and last pixel row (exclusive) of each row of print in a block's ink, without the paper around it."""
    inked_rows = np.flatnonzero(ink.any(axis=1))
    if not len(inked_rows):
        return []
    profile = _measure_profile(ink, line_height)
    cuts, densest_row = [0], None
    for peak in _find_peaks(profile, line_height):
        if densest_row is None:
            densest_row = peak
            continue
        valley = densest_row + int(np.argmin(profile[densest_row:peak + 1]))
        if profile[valley] <= MAX_VALLEY_SHARE * min(profile[densest_row], profile[peak]):
            cuts.append(valley)
            densest_row = peak
        elif profile[peak] > profile[densest_row]:
            densest_row = peak
    rows = []
    for top, bottom in zip(cuts, [*cuts[1:], len(ink)]):
        inked = inked_rows[(inked_rows >= top) & (inked_rows < bottom)]
        rows.append((int(inked[0]), int(inked[-1]) + 1))
    return rows


def _measure_profile(ink: np.ndarray, line_height: float) -> np.ndarray:
    """How much ink each pixel row has, evened out a little."""
    counts = ink.sum(axis=1).astype(np.float64)
    return cv2.GaussianBlur(counts[:, None], (1, 0), sigmaX=1, sigmaY=max(PROFILE_BLUR_LINE_HEIGHTS * line_height, 0.5),
                            borderType=cv2.BORDER_CONSTANT)[:, 0]


def _find_peaks(profile: np.ndarray, line_height: float) -> list[int]:
    """The densest pixel rows, at least a row's distance apart, from the top."""
    peaks: list[int] = []
    for y in np.argsort(-profile, kind="stable"):
        if profile[y] < MIN_ROW_DENSITY_SHARE * profile.max():
            break
        if all(abs(y - peak) >= MIN_ROW_DISTANCE_LINE_HEIGHTS * line_height for peak in peaks):
            peaks.append(int(y))
    return sorted(peaks)
