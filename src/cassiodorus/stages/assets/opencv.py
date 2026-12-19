"""The cropper: a region's box cut out of the page's cleaned grayscale image (OpenCV)."""

from __future__ import annotations

from pathlib import Path

import cv2

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page


class OpenCvCropper:
    """Crops from the cleaned grayscale image, whose coordinates every region's box is in."""

    name = "opencv-crop"

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], dest: Path, workspace: Workspace) -> Path:
        image = cv2.imread(str(workspace.abs(page.images.gray or page.images.master)), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"page {page.index}: no image to crop from")
        x, y, w, h = box_xywh
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, image.shape[1]), min(y + h, image.shape[0])
        if x1 <= x0 or y1 <= y0:
            raise RuntimeError(f"page {page.index}: box {box_xywh} lies outside the page")
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), image[y0:y1, x0:x1])
        return dest
