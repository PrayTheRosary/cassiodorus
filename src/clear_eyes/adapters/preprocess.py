"""Stage 1 with OpenCV, NumPy and scikit-image: grayscale, scale, deskew, black-and-white copy.

Scale: small print on low-resolution scans is enlarged so its letters reach about TARGET_LETTER pixels
(Tesseract reads best between roughly 20 and 40); large print is left alone.

After this stage every coordinate refers to the cleaned (deskewed) page, not the master: the master
is kept untouched for provenance, and gray and bilevel share one frame.
Spread splitting, dewarping and edge cropping are not done yet (see the README's open items).
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from ..model import Page
from ..workspace import Workspace

MAX_SKEW_DEG = 4.0
TARGET_LETTER = 0  # median letter height to scale up to, in pixels; 0 = never scale (see OpenCvPreprocessor)
MAX_SCALE = 3.0


def letter_height(gray: np.ndarray) -> float:
    """Median height of letter-sized ink blobs: between x-height and cap height for running text."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h = stats[1:, cv2.CC_STAT_HEIGHT]
    w = stats[1:, cv2.CC_STAT_WIDTH]
    keep = (h >= 4) & (h <= gray.shape[0] / 20) & (w <= 3 * h) & (w >= 2)
    return float(np.median(h[keep])) if keep.sum() >= 50 else 0.0


def _binary_for_skew(gray: np.ndarray) -> np.ndarray:
    scale = 1000.0 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return ink


def estimate_skew(gray: np.ndarray) -> float:
    """Angle in degrees that makes text lines horizontal: the rotation maximizing row-profile variance."""
    ink = _binary_for_skew(gray)
    h, w = ink.shape
    center = (w / 2, h / 2)

    def sharpness(angle: float) -> float:
        rot = cv2.warpAffine(ink, cv2.getRotationMatrix2D(center, angle, 1.0), (w, h), flags=cv2.INTER_NEAREST)
        return float(np.var(rot.sum(axis=1, dtype=np.float64)))

    coarse = max(np.arange(-MAX_SKEW_DEG, MAX_SKEW_DEG + 0.01, 0.5), key=sharpness)
    return float(max(np.arange(coarse - 0.5, coarse + 0.51, 0.05), key=sharpness))


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sauvola(gray: np.ndarray, dpi: float) -> np.ndarray:
    window = int(round(dpi / 12)) | 1  # about 2 mm: a few stroke widths, smaller than a line
    t = threshold_sauvola(gray, window_size=max(window, 15), k=0.2)
    return np.where(gray > t, 255, 0).astype(np.uint8)


class OpenCvPreprocessor:
    name = "opencv-scale-deskew-sauvola"

    def __init__(self, target_letter: float = TARGET_LETTER):
        self.target_letter = target_letter

    def process(self, page: Page, workspace: Workspace) -> list[Page]:
        master = workspace.abs(page.images.master)
        gray = cv2.imread(str(master), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"OpenCV could not read {master}")
        if self.target_letter:
            letters = letter_height(gray)
            if letters and letters < self.target_letter:
                factor = min(self.target_letter / letters, MAX_SCALE)
                gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
                page.dpi *= factor
        angle = estimate_skew(gray)
        if abs(angle) >= 0.05:
            gray = rotate(gray, angle)
        out = master.parent
        cv2.imwrite(str(out / "gray.png"), gray)
        cv2.imwrite(str(out / "bilevel.png"), sauvola(gray, page.dpi))
        page.images.gray = workspace.rel(out / "gray.png")
        page.images.bilevel = workspace.rel(out / "bilevel.png")
        page.height, page.width = gray.shape
        return [page]
