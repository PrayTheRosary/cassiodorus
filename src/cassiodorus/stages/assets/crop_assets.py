"""The cropper: a region's box cut out of the page (OpenCV): in color where the scan is, else from the cleaned
grayscale image."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Page
from cassiodorus.stages.preprocess.clean_pages import flatten
from .page_color import color_page

PAPER_PERCENTILE = 90  # of a page's pixels, channel by channel: its paper
PAPER_LEVEL = 150  # a page whose lightest parts are darker on average shows no paper: a plate to its edges
SPECK = 4  # pixels: paper is measured at a quarter of the size, where less than this is nothing
PAPER_WHITE = 250  # a gray page this light was made white by stage 1; a second time would lighten parts of its pictures


def _whitened(image: np.ndarray) -> np.ndarray:
    """The page with its paper made white everywhere, whatever its stains and shadows, so that a picture cut from
    it has no ground of its own on the finished page; as it is when it shows no paper, or is a speck."""
    if min(image.shape[:2]) < SPECK:
        return image
    paper = np.percentile(image[::4, ::4], PAPER_PERCENTILE, axis=(0, 1))
    return flatten(image) if paper.mean() >= PAPER_LEVEL else image


class OpenCvCropper:
    """Crops in the frame of the cleaned images, which every region's box is in. Pages come one after another,
    so the last page's image is kept for its next region."""

    name = "opencv-crop"

    def __init__(self) -> None:
        self._last: tuple[Path, int, np.ndarray] | None = None

    def _image(self, page: Page, workspace: Workspace) -> np.ndarray:
        if self._last is None or self._last[:2] != (workspace.root, page.index):
            image = color_page(page, workspace)
            if image is None:
                image = cv2.imread(str(workspace.to_absolute(page.images.gray or page.images.master)), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise RuntimeError(f"page {page.index}: no image to crop from")
            if image.ndim == 3 or np.percentile(image[::4, ::4], PAPER_PERCENTILE) < PAPER_WHITE:
                image = _whitened(image)
            self._last = workspace.root, page.index, image
        return self._last[2]

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], dest: Path, workspace: Workspace,
             print_only: bool = False) -> Path:
        """print_only: the box holds print on paper, not a picture whose light parts have tones of their own."""
        image = self._image(page, workspace)
        x, y, w, h = box_xywh
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, image.shape[1]), min(y + h, image.shape[0])
        if x1 <= x0 or y1 <= y0:
            raise RuntimeError(f"page {page.index}: box {box_xywh} lies outside the page")
        part = image[y0:y1, x0:x1]
        if print_only and part.ndim == 3:
            part = _whitened(part)  # its own corner of the page may be darker than the page's paper
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), part)
        return dest

    def clear(self, layer: Path, boxes: list[Box], dest: Path) -> Path | None:
        """The layer without its pieces of ink that lie in one of the boxes (in its own pixels): the drop caps that are
        set as text. None when nothing is left of it."""
        image = cv2.imread(str(layer), cv2.IMREAD_UNCHANGED)
        alpha = (image[..., 3] > 0).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(alpha, connectivity=8)
        x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
        gone = np.zeros(len(stats), bool)
        for b in boxes:  # the layer's ink is a pixel wider than the print's
            gone |= (x >= b.x - 2) & (y >= b.y - 2) & (x + w <= b.right + 2) & (y + h <= b.bottom + 2)
        gone[0] = False  # not ink
        if not (alpha[~gone[labels]]).any():
            return None
        image[gone[labels]] = (255, 255, 255, 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), image)
        return dest

    def color_layer(self, page: Page, layer: Path, box_xywh: tuple[int, int, int, int], dest: Path,
                    workspace: Workspace) -> Path | None:
        """A transparent layer of the page (stage 3's decoration, in gray) with the page's colors under its
        transparency; None when the page or the layer has no such thing."""
        image, mask = self._image(page, workspace), cv2.imread(str(layer), cv2.IMREAD_UNCHANGED)
        x, y, w, h = box_xywh
        crop = image[max(y, 0):y + h, max(x, 0):x + w]
        if image.ndim != 3 or mask is None or mask.ndim != 3 or mask.shape[2] != 4 or crop.shape[:2] != mask.shape[:2]:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        shown = np.where(mask[..., 3:] > 0, crop, 255).astype(np.uint8)  # the page under the rest would weigh 9 MB
        cv2.imwrite(str(dest), np.dstack((shown, mask[..., 3])))
        return dest
