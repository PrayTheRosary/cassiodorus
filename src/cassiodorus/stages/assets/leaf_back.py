"""Print of a leaf's other side that shows through the paper: found by the page that is printed there.

By its tone it cannot be told from an engraving's fine hatching. But the other side of the leaf is the page before or
after, so a faint mark is show-through where that page, mirrored and laid under this one, has ink."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page

SEARCH_REDUCTION = 4  # times smaller than the page are the images in which the back is searched
MAX_TURN_DEG = 1.0  # the two sides of a leaf are straightened one by one, and may be turned this much to each other
TURN_STEP_DEG = 0.25
MAX_FIT_ROUNDS = 60
FIT_BLUR_PX = 5  # pixels of the reduced images
PAPER_BRIGHTNESS_PERCENTILE = 90
MAX_INK_BRIGHTNESS_SHARE = 0.68  # share of the paper's brightness under which it is ink of this side
MAX_FAINT_BRIGHTNESS_SHARE = 0.96  # ...and under which something shows on the paper
MAX_MARK_DARKNESS_GRAY_LEVELS = 80  # darker marks count no more than this in the search
STROKE_EDGE_MM = 0.35  # around ink: its soft edge, which stays
SHOW_THROUGH_BLUR_MM = 0.5  # print that shows through is this much wider than it is printed
GROUND_REACH_MM = 1.3  # how far around a mark its ground is measured
MAX_GROUND_DARKNESS_GRAY_LEVELS = 8  # a darker ground is shading of this side
CELL_MM = 2.0  # the back's print is looked for in cells of this size
MIN_PRINT_IN_CELL_SHARE = 0.05
MIN_VISIBLE_DARKNESS_GRAY_LEVELS = 1  # by which paper with print behind it is darker than the paper beside it
MIN_VISIBLE_CELLS = 20
MIN_VISIBLE_SHARE = 0.45  # share of the back's print that shows, from which that page is the back
MM_PER_INCH = 25.4


@dataclass(frozen=True)
class LeafBack:
    """The page on the other side of a leaf, and how it lies under this one."""

    bilevel: str  # its cleaned page, relative to the workspace root
    transform: np.ndarray  # 2 x 3, from its mirrored pixels to those of this page
    visible_share: float  # of its print on this page's bare paper


def find_leaf_back(page: Page, neighbors: list[Page], workspace: Workspace) -> LeafBack | None:
    """The one of the neighboring pages that shows through this page; None when none does."""
    tone, ink = _load_tone(page, workspace), _load_ink(page.images.bilevel, workspace)
    if tone is None or ink is None or ink.shape != tone.shape:
        return None
    is_paper = _measure_ink_distance(ink) > STROKE_EDGE_MM * page.dpi / MM_PER_INCH
    is_faint = is_paper & (tone < MAX_FAINT_BRIGHTNESS_SHARE * 255)
    marks = _reduce(np.where(is_faint, np.minimum(255 - tone, MAX_MARK_DARKNESS_GRAY_LEVELS), 0))
    if not marks.any():
        return None
    backs = []
    for neighbor in neighbors:
        back_ink = _load_ink(neighbor.images.bilevel, workspace)
        for transform in _lay_under(marks, _reduce(is_paper) > 0.9, back_ink) if back_ink is not None else []:
            print_behind = _mirror_print(back_ink, transform, tone.shape)
            visible_share = _measure_visible_share(tone, is_paper, print_behind, page.dpi)
            backs.append(LeafBack(neighbor.images.bilevel, transform, visible_share))
    best = max(backs, key=lambda back: back.visible_share, default=None)
    return best if best is not None and best.visible_share >= MIN_VISIBLE_SHARE else None


def find_show_through(page: Page, back: LeafBack, workspace: Workspace) -> np.ndarray:
    """Where the back of the leaf shows through the page: faint marks on the back's print. Ink of this side stays with
    its soft edge, and so does shading, which goes on beside that print."""
    tone, back_ink = _load_tone(page, workspace), _load_ink(back.bilevel, workspace)
    is_ink = tone < MAX_INK_BRIGHTNESS_SHARE * 255
    is_paper = _measure_ink_distance(is_ink) > STROKE_EDGE_MM * page.dpi / MM_PER_INCH
    print_behind = _mirror_print(back_ink, back.transform, tone.shape)
    is_near_print, ground_darkness = _measure_ground(tone, is_paper, print_behind, page.dpi)
    return is_near_print & is_paper & (ground_darkness < MAX_GROUND_DARKNESS_GRAY_LEVELS)


def _measure_visible_share(tone: np.ndarray, is_paper: np.ndarray, print_behind: np.ndarray, dpi: float) -> float:
    """The share of the cells with print behind bare paper in which the paper is darker on that print than right beside
    it; 0 when they are too few. (Another page of the book has its lines at the same heights, but other letters.)"""
    is_beside = is_paper & ~print_behind & (
        _measure_ink_distance(print_behind) <= SHOW_THROUGH_BLUR_MM * dpi / MM_PER_INCH)
    cell_px = max(round(CELL_MM * dpi / MM_PER_INCH), 1)
    size = (max(tone.shape[1] // cell_px, 1), max(tone.shape[0] // cell_px, 1))
    shares, darkness = [], []
    for area in (print_behind & is_paper, is_beside):
        shares.append(cv2.resize(area.astype(np.float32), size, interpolation=cv2.INTER_AREA))
        total = cv2.resize(np.where(area, 255 - tone, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        darkness.append(total / np.maximum(shares[-1], 1e-6))
    is_measured = np.minimum(*shares) >= MIN_PRINT_IN_CELL_SHARE
    if is_measured.sum() < MIN_VISIBLE_CELLS:
        return 0.0
    return float((darkness[0] - darkness[1] > MIN_VISIBLE_DARKNESS_GRAY_LEVELS)[is_measured].mean())


def _measure_ground(tone: np.ndarray, is_paper: np.ndarray, print_behind: np.ndarray,
                    dpi: float) -> tuple[np.ndarray, np.ndarray]:
    """Which pixels are on or beside the print behind the page, as wide as it shows, and how dark the paper around each
    pixel is without that print."""
    is_near_print = _measure_ink_distance(print_behind) <= SHOW_THROUGH_BLUR_MM * dpi / MM_PER_INCH
    is_ground = (is_paper & ~is_near_print).astype(np.float32)
    reach = 2 * round(GROUND_REACH_MM * dpi / MM_PER_INCH) + 1
    ground = cv2.blur((255 - tone) * is_ground, (reach, reach))
    return is_near_print, ground / np.maximum(cv2.blur(is_ground, (reach, reach)), 0.02)


def _mirror_print(back_ink: np.ndarray, transform: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The back's print where it lies behind a page of this shape."""
    return cv2.warpAffine(back_ink[:, ::-1].astype(np.uint8), transform, shape[::-1]) > 0


def _lay_under(marks: np.ndarray, is_paper: np.ndarray, back_ink: np.ndarray) -> list[np.ndarray]:
    """How the mirrored back can lie under a page's faint marks (reduced, as is_paper): turned and shifted as a whole,
    and fitted closely from there, which can lose its way where few marks show."""
    back = _reduce(back_ink[:, ::-1])
    transforms = [_find_rough_place(marks, back)]
    try:
        _, fitted = cv2.findTransformECC(
            back, marks, transforms[0].copy(), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, MAX_FIT_ROUNDS, 1e-5), is_paper.astype(np.uint8),
            FIT_BLUR_PX)
        transforms.append(fitted)
    except cv2.error:  # these two have nothing in common
        pass
    return [_enlarge_transform(transform) for transform in transforms]


def _enlarge_transform(reduced: np.ndarray) -> np.ndarray:
    """The transform between two full images from that between the reduced ones, whose pixels' centers lie elsewhere."""
    center = np.full(2, (SEARCH_REDUCTION - 1) / 2)
    transform = reduced.copy()
    transform[:, 2] = SEARCH_REDUCTION * reduced[:, 2] + center - reduced[:, :2] @ center
    return transform


def _find_rough_place(marks: np.ndarray, back: np.ndarray) -> np.ndarray:
    """The turn and shift of the back with which it is most like the marks (by their Fourier transforms)."""
    height, width = marks.shape
    size = (cv2.getOptimalDFTSize(height + back.shape[0]), cv2.getOptimalDFTSize(width + back.shape[1]))
    marks_spectrum = np.fft.rfft2(marks - marks.mean(), size)
    best_likeness, best_transform = -1.0, np.eye(2, 3, dtype=np.float32)
    for turn in np.arange(-MAX_TURN_DEG, MAX_TURN_DEG + TURN_STEP_DEG / 2, TURN_STEP_DEG):
        transform = cv2.getRotationMatrix2D((back.shape[1] / 2, back.shape[0] / 2), turn, 1)
        turned = cv2.warpAffine(back, transform, back.shape[::-1])
        turned -= turned.mean()
        likeness = np.fft.irfft2(marks_spectrum * np.conj(np.fft.rfft2(turned, size)), size)
        y, x = np.unravel_index(np.argmax(likeness), likeness.shape)
        if likeness[y, x] > best_likeness:
            transform[:, 2] += (x if x < width else x - size[1], y if y < height else y - size[0])
            best_likeness, best_transform = likeness[y, x], transform.astype(np.float32)
    return best_transform


def _load_tone(page: Page, workspace: Workspace) -> np.ndarray | None:
    """The cleaned grayscale page, its paper white."""
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE) if page.images.gray else None
    if gray is None:
        return None
    paper = max(float(np.percentile(gray[::4, ::4], PAPER_BRIGHTNESS_PERCENTILE)), 1.0)
    return np.minimum(gray * np.float32(255 / paper), 255)


def _load_ink(bilevel: str, workspace: Workspace) -> np.ndarray | None:
    image = cv2.imread(str(workspace.to_absolute(bilevel)), cv2.IMREAD_GRAYSCALE) if bilevel else None
    return None if image is None else image < 128


def _measure_ink_distance(ink: np.ndarray) -> np.ndarray:
    """Each pixel's distance from the nearest ink, in pixels."""
    if not ink.any():
        return np.full(ink.shape, np.inf, np.float32)
    return cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)


def _reduce(image: np.ndarray) -> np.ndarray:
    height, width = (max(side // SEARCH_REDUCTION, 1) for side in image.shape)
    whole = image[:height * SEARCH_REDUCTION, :width * SEARCH_REDUCTION]
    return cv2.resize(whole.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
