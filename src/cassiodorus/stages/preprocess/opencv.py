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
BED_LEVEL = 0.55  # share of the paper's gray level under which an area is scanner bed, not paper
BED_BAND = 0.15  # share of the scan's height and width, at each side, that bed may cover
GLARE_LEVEL = 1.25  # share of the paper's gray level over which an area is a white background, not paper
SKEW_SIZE = 1500  # longer side, in pixels, of the page skew is measured on
SKEW_BORDER = 0.08, 0.1  # share of the height and of the width left out at each side
SKEW_EDGES = 40_000  # stroke edges used, an even sample of more
SKEW_MIN_EDGES = 500  # with fewer there is too little print to tell
SKEW_APART = 0.6  # degrees from the best angle at which another counts as a different answer
SKEW_LEAD = 1.06  # the best angle must score this many times any different one (dev, 444 pages of the 16 books
# whose rotation changed: about 1,200 errors fewer than with 1.02, most on photographed, curved pages; 1.05 to 1.065 alike)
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


def scanner_bed(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Where the scan shows the bed around the page, and the paper's gray level. A dark bed: dark areas, wider
    than print, that touch the scan's edge and lie wholly in its outer BED_BAND. One that reaches further in may
    be a picture printed to the edge: it is left alone. A white bed: areas much lighter than the paper, which
    nothing printed is (but in a sharpened scan the paper beside each letter is: narrow areas are left alone)."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    paper = float(np.percentile(small[h // 5: h * 4 // 5, w // 5: w * 4 // 5], 85))
    k = max(h, w) // 150 | 1  # closes the strokes of letters, not a strip of bed
    dark = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) < BED_LEVEL * paper
    n, labels = cv2.connectedComponents(dark.astype(np.uint8))
    dy, dx = int(h * BED_BAND), int(w * BED_BAND)
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    bed = np.zeros(n, bool)
    bed[edge] = True
    bed[np.unique(labels[dy:h - dy, dx:w - dx])] = False
    bed[0] = False  # the background: what is not dark
    light = cv2.morphologyEx((small > GLARE_LEVEL * paper).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    grown = cv2.dilate(bed[labels].astype(np.uint8) | light, np.ones((k, k), np.uint8))  # with the page edge's shadow
    return cv2.resize(grown, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool), paper


def clear_bed(gray: np.ndarray) -> np.ndarray:
    """The page with its scanner bed painted as paper. Once a page is rotated its bed is no longer upright,
    and Tesseract's layout then takes the whole page for one picture and loses words. A white bed beside
    toned paper is worse: Tesseract's threshold parts the white from the paper, the page is all ink to it and
    nothing is read."""
    bed, paper = scanner_bed(gray)
    if bed.any():
        gray = gray.copy()
        gray[bed] = round(paper)
    return gray


def _stroke_edges(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tops and bottoms of the strokes in the middle of the page (the borders hold scanner bed, page edge
    and gutter): each one's row, to a fraction of a pixel (where the gray level crosses from paper to ink),
    its column counted from the centre, and whether it is a top."""
    scale = SKEW_SIZE / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    h, w = small.shape
    dy, dx = int(h * SKEW_BORDER[0]), int(w * SKEW_BORDER[1])
    small = small[dy:h - dy, dx:w - dx]
    level, _ = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    level += 0.5  # between two gray levels: no pixel sits on it
    above, below = small[:-1].astype(np.float32), small[1:].astype(np.float32)
    y, x = np.nonzero((above < level) != (below < level))
    if len(y) > SKEW_EDGES:
        some = np.linspace(0, len(y) - 1, SKEW_EDGES).astype(np.int64)
        y, x = y[some], x[some]
    a, b = above[y, x], below[y, x]
    return y + (a - level) / (a - b), x - small.shape[1] / 2, b < a


def measure_skew(gray: np.ndarray) -> tuple[float, float]:
    """Angle in degrees that makes text lines horizontal, and how clearly it wins: its score over the best
    score of any angle more than SKEW_APART away (1 = no better; 0 = too little print to tell).

    At the right angle the tops of a line's strokes fall on the same few rows, and so do the bottoms:
    the score is the sum of squares of the counts per row, tops and bottoms apart. Each edge is shared
    between the two rows it lies between and rows count with their neighbours; with whole rows, 0
    degrees wins on pages tilted a little. The idea is papero-engine's; the code is ours."""
    rows, cols, tops = _stroke_edges(gray)
    if len(rows) < SKEW_MIN_EDGES:
        return 0.0, 0.0
    pad = int(np.abs(cols).max() * np.tan(np.radians(MAX_SKEW_DEG + 0.2))) + 3
    n = int(rows.max()) + 2 * pad + 2
    offset = pad + tops * n  # tops are counted in rows of their own

    def score(angle: float) -> float:
        at = rows + offset - cols * np.tan(np.radians(angle))
        row = at.astype(np.int64)
        part = at - row
        count = np.bincount(row, 1 - part, 2 * n + 1) + np.bincount(row + 1, part, 2 * n + 1)
        return float(count @ count + 2 * (count[1:] @ count[:-1]))

    coarse = np.linspace(-MAX_SKEW_DEG, MAX_SKEW_DEG, round(20 * MAX_SKEW_DEG) + 1)
    scores = np.array([score(a) for a in coarse])
    fine = np.clip(coarse[scores.argmax()] + np.arange(-10, 11) / 100, -MAX_SKEW_DEG, MAX_SKEW_DEG)
    found = [score(a) for a in fine]
    best = float(fine[int(np.argmax(found))])
    return best, max(found) / float(scores[np.abs(coarse - best) > SKEW_APART].max())


def estimate_skew(gray: np.ndarray) -> float:
    """Angle in degrees that makes text lines horizontal; 0 when no angle clearly wins (engravings,
    title pages, warped pages)."""
    angle, lead = measure_skew(gray)
    return angle if lead >= SKEW_LEAD else 0.0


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
        if not uneven(gray, self.flatten_spread):  # in shadow, paper is as dark as a scanner bed
            gray = clear_bed(gray)
        angle = estimate_skew(gray)
        if abs(angle) < self.min_rotation:
            angle = 0.0
        else:
            gray = rotate(gray, angle)
        if uneven(gray, self.flatten_spread):  # Tesseract's own global threshold loses text at the dark side of such pages
            gray = flatten(gray)
        out = master.parent
        _write_if_changed(out / "gray.png", gray)
        _write_if_changed(out / "bilevel.png", sauvola(gray, dpi))
        images = replace(page.images, gray=workspace.rel(out / "gray.png"), bilevel=workspace.rel(out / "bilevel.png"))
        height, width = gray.shape
        return [replace(page, images=images, width=width, height=height, dpi=dpi, rotation=angle)]
