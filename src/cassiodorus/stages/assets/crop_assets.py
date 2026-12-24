"""The cropper: a region's box cut out of the page (OpenCV): in color where the scan is, else from the cleaned
grayscale image, without the print of the leaf's other side."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Page
from cassiodorus.stages.preprocess.clean_pages import flatten
from .leaf_back import LeafBack, find_show_through
from .page_color import load_color_page

PAPER_PERCENTILE = 90  # of a page's pixels, channel by channel: its paper
MIN_PAPER_GRAY_LEVEL = 150  # a page whose lightest parts are darker on average shows no paper: a plate to its edges
MIN_WHITENED_SIZE_PX = 4  # pixels: paper is measured at a quarter of the size, where less than this is nothing
# a gray page this light was made white by stage 1; a second time would lighten parts of its pictures
MIN_WHITE_PAPER_GRAY_LEVEL = 250
INK_EDGE_PX = 2  # pixels around ink that are kept with it
INK_TINT_BLUR_PX = 1.2  # pixels a page is blurred by before its tints are measured
MIN_INK_CHROMA = 28  # difference between a pixel's strongest and weakest channel, of 255, for it to be colored ink...
MIN_FAINT_INK_CHROMA = 14  # ...and beside colored ink...
MAX_FAINT_INK_DISTANCE_PX = 20  # ...at most this many pixels away
MAX_WRITING_INK_SHARE = 0.165  # share of a written page that is ink, at most; engravings have 0.18 to 0.25
MIN_COLORED_INK_AREA_PX = 60  # pixels: smaller spots of color are paper


class AssetCropper:
    """Crops in the frame of the cleaned images, which every region's box is in. Pages come one after another,
    so the last page's image is kept for its next region."""

    name = "opencv-crop"

    def __init__(self, leaf_backs: dict[int, LeafBack] | None = None) -> None:
        """leaf_backs: by page index, the pages that show through others."""
        self._leaf_backs = leaf_backs or {}
        self._last: tuple[Path, int, np.ndarray] | None = None
        self._last_show_through: np.ndarray | None = None  # of the same page

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], destination: Path, workspace: Workspace,
             print_only: bool = False, ink_only: bool = False) -> Path:
        """print_only: the box holds print on paper, not a picture whose light parts have tones of their own.
        ink_only: if it holds writing and not a plate, only its ink is kept, without the paper's stains and
        show-through."""
        image = self._load_page_image(page, workspace)
        x, y, w, h = box_xywh
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, image.shape[1]), min(y + h, image.shape[0])
        if x1 <= x0 or y1 <= y0:
            raise RuntimeError(f"page {page.index}: box {box_xywh} lies outside the page")
        part = image[y0:y1, x0:x1]
        if print_only and part.ndim == 3:
            part = _whiten_paper(part)  # its own corner of the page may be darker than the page's paper
        if ink_only and part.ndim == 3:
            bilevel = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
            is_ink = bilevel[y0:y1, x0:x1] < 128
            if is_ink.mean() <= MAX_WRITING_INK_SHARE:
                part = _clear_paper(part, is_ink)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(destination), part)
        return destination

    def clear(self, layer: Path, boxes: list[Box], destination: Path) -> Path | None:
        """The layer without its pieces of ink that lie in one of the boxes (in its own pixels): the drop caps that are
        set as text. None when nothing is left of it."""
        image = cv2.imread(str(layer), cv2.IMREAD_UNCHANGED)
        alpha = (image[..., 3] > 0).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(alpha, connectivity=8)
        x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
        is_removed = np.zeros(len(stats), bool)
        for b in boxes:  # the layer's ink is a pixel wider than the print's
            is_removed |= (x >= b.x - 2) & (y >= b.y - 2) & (x + w <= b.right + 2) & (y + h <= b.bottom + 2)
        is_removed[0] = False  # not ink
        if not (alpha[~is_removed[labels]]).any():
            return None
        image[is_removed[labels]] = (255, 255, 255, 0)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(destination), image)
        return destination

    def finish_layer(self, page: Page, layer: Path, box_xywh: tuple[int, int, int, int], destination: Path,
                     workspace: Workspace) -> Path | None:
        """A transparent layer of the page (stage 3's pictures and decoration, in gray) with the page's colors, and
        without what shows through; None when it stays as it is."""
        image, mask = self._load_page_image(page, workspace), cv2.imread(str(layer), cv2.IMREAD_UNCHANGED)
        x, y, w, h = box_xywh
        rows, columns = slice(max(y, 0), y + h), slice(max(x, 0), x + w)
        crop, show_through = image[rows, columns], self._last_show_through
        if mask is None or mask.ndim != 3 or mask.shape[2] != 4 or crop.shape[:2] != mask.shape[:2]:
            return None
        if image.ndim != 3:
            if show_through is None or not show_through[rows, columns].any():
                return None
            crop = np.where(show_through[rows, columns][..., None], 255, mask[..., :3])
        destination.parent.mkdir(parents=True, exist_ok=True)
        colors = np.where(mask[..., 3:] > 0, crop, 255).astype(np.uint8)  # the page under the rest would weigh 9 MB
        cv2.imwrite(str(destination), np.dstack((colors, mask[..., 3])))
        return destination

    def _load_page_image(self, page: Page, workspace: Workspace) -> np.ndarray:
        if self._last is None or self._last[:2] != (workspace.root, page.index):
            image = load_color_page(page, workspace)
            if image is None:
                image = cv2.imread(str(workspace.to_absolute(page.images.gray or page.images.master)),
                                   cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise RuntimeError(f"page {page.index}: no image to crop from")
            if image.ndim == 3 or np.percentile(image[::4, ::4], PAPER_PERCENTILE) < MIN_WHITE_PAPER_GRAY_LEVEL:
                image = _whiten_paper(image)
            back = self._leaf_backs.get(page.index)
            self._last_show_through = None if back is None else find_show_through(page, back, workspace)
            if self._last_show_through is not None and self._last_show_through.shape == image.shape[:2]:
                image = image.copy()
                image[self._last_show_through] = 255
            else:
                self._last_show_through = None
            self._last = workspace.root, page.index, image
        return self._last[2]


def _whiten_paper(image: np.ndarray) -> np.ndarray:
    """The page with its paper made white everywhere, whatever its stains and shadows, so that a picture cut from
    it has no ground of its own on the finished page; as it is when it shows no paper, or is a speck."""
    if min(image.shape[:2]) < MIN_WHITENED_SIZE_PX:
        return image
    paper = np.percentile(image[::4, ::4], PAPER_PERCENTILE, axis=(0, 1))
    return flatten(image) if paper.mean() >= MIN_PAPER_GRAY_LEVEL else image


def _clear_paper(image: np.ndarray, is_ink: np.ndarray) -> np.ndarray:
    """The color image in white but for its ink: what the bilevel page has as ink, and colored ink too faint for that.
    Colored ink fades more than black does; where some is, fainter ink beside it is taken for ink as well."""
    blurred = cv2.GaussianBlur(image, (0, 0), INK_TINT_BLUR_PX)
    is_colored = _has_ink_tint(blurred, MIN_INK_CHROMA)
    strokes = cv2.morphologyEx(is_colored.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # no specks
    is_near_colored = _widen(strokes, MAX_FAINT_INK_DISTANCE_PX)
    is_colored |= _has_ink_tint(blurred, MIN_FAINT_INK_CHROMA) & is_near_colored
    _, labels, stats, _ = cv2.connectedComponentsWithStats(is_colored.astype(np.uint8), connectivity=8)
    is_large = stats[:, cv2.CC_STAT_AREA] >= MIN_COLORED_INK_AREA_PX
    is_large[0] = False  # not colored
    is_kept = _widen(is_ink | is_large[labels], INK_EDGE_PX)
    return np.where(is_kept[..., None], image, 255).astype(np.uint8)


def _has_ink_tint(image: np.ndarray, min_chroma: int) -> np.ndarray:
    """Which pixels of a color image (blue, green, red) are tinted, and not in the brown of paper and its stains."""
    blue, green, red = (image[..., channel].astype(np.int16) for channel in range(3))
    is_brown = (red >= green) & (green >= blue) & (2 * (green - blue) > red - green)
    return (np.ptp(image, axis=2) > min_chroma) & ~is_brown


def _widen(mask: np.ndarray, margin_px: int) -> np.ndarray:
    side = 2 * margin_px + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((side, side), np.uint8)) > 0
