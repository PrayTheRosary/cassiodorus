"""Stage 1 with OpenCV and NumPy: grayscale, scale, deskew, even out uneven lighting,
black-and-white copy.

Scale: small print on low-resolution scans is enlarged so its letters reach about TARGET_LETTER pixels
(Tesseract reads best between roughly 20 and 40); large print is left alone.

After this stage every coordinate refers to the cleaned (deskewed) page, not the master: the master
is kept untouched for provenance, and gray and bilevel share one frame.
Spread splitting, dewarping and edge cropping are not done yet (see the README's open items).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page

MAX_SKEW_DEG = 4.0
TARGET_LETTER = 0  # median letter height to scale up to, in pixels; 0 = never scale (see OpenCvPreprocessor)
MAX_SCALE = 3.0
MIN_ROTATION = 0.15  # degrees of skew below which the page is not rotated: smaller skew drifts a few pixels
# across a column, which Tesseract absorbs, while rotating resamples every pixel (Missale sample: 0.05° rotations
# cost 1 to 4 points of CER; dev, 850 pages: 0.15 a little better than 0.2, 4.421% -> 4.419%)
FLATTEN_SPREAD = 40  # gray levels of background variation above which the lighting is evened out (dev:
# one photographed Vietnamese book at 68; all other books 34 or less)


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


def _background(gray: np.ndarray) -> np.ndarray:
    """The paper without its ink, at a quarter of the size: a closing wider than a letter removes the
    dark text and keeps the slow changes of lighting."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(small.shape) // 25 | 1
    return cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))


def uneven(gray: np.ndarray, spread: float = FLATTEN_SPREAD) -> bool:
    """Whether the paper's brightness varies by more than FLATTEN_SPREAD gray levels across the central
    80% of the page (5th to 95th percentile): a photographed page under uneven light."""
    bg = _background(gray)
    h, w = bg.shape
    middle = bg[h // 10: h * 9 // 10, w // 10: w * 9 // 10]
    return float(np.percentile(middle, 95) - np.percentile(middle, 5)) > spread


def flatten(gray: np.ndarray) -> np.ndarray:
    """Divide the page by its background, so the paper is evenly white and ink keeps its contrast."""
    bg = cv2.GaussianBlur(_background(gray).astype(np.float32), (0, 0), 3)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)


def sauvola(gray: np.ndarray, dpi: float, k: float = 0.2) -> np.ndarray:
    """Sauvola thresholding: a pixel is paper when brighter than mean * (1 + k * (std / 127.5 - 1)) over
    a window around it. The local mean and spread come from OpenCV box filters in float64: the same
    pixels as scikit-image's threshold_sauvola, which on 8 threads ran 4 times slower than on one
    (its scratch arrays, 45 MB each per page, fought over memory); this is 5 times faster there."""
    window = max(int(round(dpi / 12)) | 1, 15)  # about 2 mm: a few stroke widths, smaller than a line
    size, border = (window, window), cv2.BORDER_REFLECT_101
    mean = cv2.boxFilter(gray, cv2.CV_64F, size, borderType=border)
    t = cv2.sqrBoxFilter(gray, cv2.CV_64F, size, borderType=border)  # mean square, then the threshold
    t -= mean * mean  # in place from here: a large page's float64 arrays are hundreds of MB each
    np.clip(t, 0, None, out=t)
    np.sqrt(t, out=t)
    t /= 127.5
    t -= 1
    t *= k
    t += 1
    t *= mean
    return (gray > t).astype(np.uint8) * np.uint8(255)


def _write_if_changed(path: Path, image: np.ndarray) -> None:
    """Write a PNG only when its bytes differ: an unchanged file keeps its time, so the Tesseract reads
    cached beside it (valid while newer than the image) are reused when a stage reruns."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"OpenCV could not encode {path.name}")
    data = encoded.tobytes()
    if path.exists() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.write_bytes(data)


@dataclass(frozen=True)
class OpenCvPreprocessor:
    target_letter: float = TARGET_LETTER
    min_rotation: float = MIN_ROTATION
    flatten_spread: float = FLATTEN_SPREAD
    name = "opencv-scale-deskew-sauvola"

    def process(self, page: Page, workspace: Workspace) -> list[Page]:
        """The page with cleaned images: written beside its master, under names fixed by the page."""
        master = workspace.abs(page.images.master)
        gray = cv2.imread(str(master), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"OpenCV could not read {master}")
        dpi = page.dpi
        if self.target_letter:
            letters = letter_height(gray)
            if letters and letters < self.target_letter:
                factor = min(self.target_letter / letters, MAX_SCALE)
                gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
                dpi *= factor
        angle = estimate_skew(gray)
        if abs(angle) >= self.min_rotation:
            gray = rotate(gray, angle)
        if uneven(gray, self.flatten_spread):  # Tesseract's own global threshold loses text at the dark side of such pages
            gray = flatten(gray)
        out = master.parent
        _write_if_changed(out / "gray.png", gray)
        _write_if_changed(out / "bilevel.png", sauvola(gray, dpi))
        images = replace(page.images, gray=workspace.rel(out / "gray.png"), bilevel=workspace.rel(out / "bilevel.png"))
        height, width = gray.shape
        return [replace(page, images=images, width=width, height=height, dpi=dpi)]
