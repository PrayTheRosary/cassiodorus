"""A page in color, in the frame of its cleaned images.

Stage 1 makes a gray copy of each page and everything up to here reads that. The colors are still in the master
image: turned and scaled the way stage 1 did it, every box found since fits it.
"""

from __future__ import annotations

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page
from cassiodorus.stages.preprocess.clean_pages import straighten

MAX_GRAY_CHANNEL_SPREAD = 16  # color channels never further apart than this: a gray scan


def scale_to_white(image: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """The image as it would look on white paper: each channel over the paper's (BGR). Takes out the scan's
    color cast and the paper's yellow."""
    return np.minimum(image * (255.0 / np.maximum(paper, 1.0)).astype(np.float32), 255.0).astype(np.float32)


def load_color_page(page: Page, workspace: Workspace) -> np.ndarray | None:
    """The master as an 8-bit BGR image in the cleaned page's frame; None for a gray scan."""
    image = cv2.imread(str(workspace.to_absolute(page.images.master)), cv2.IMREAD_COLOR)
    if image is None:
        return None
    sample = image[::4, ::4]
    if int((sample.max(2) - sample.min(2)).max()) <= MAX_GRAY_CHANNEL_SPREAD:
        return None
    if image.shape[:2] != (page.height, page.width):
        image = cv2.resize(image, (page.width, page.height), interpolation=cv2.INTER_CUBIC)  # as stage 1 enlarges it
    return straighten(image, page.rotation, page.lean, page.curl)
