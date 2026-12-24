"""Pictures of a page before and after: its scan, and the same page of the finished PDF."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

REVIEW_DPI = 170  # resolution at which a finished page is drawn for review
REVIEW_WIDTH_PX = 1100  # width at which both pictures are shown: small print stays legible


def find_master(work_folder: Path, page: int) -> Path | None:
    return next(iter(sorted((work_folder / "pages" / f"{page:04d}").glob("master.*"))), None)


def read_picture(path: Path) -> np.ndarray:
    """The image file in color (blue, green, red)."""
    picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if picture is None:
        raise RuntimeError(f"cannot read {path}")
    return picture


def draw_finished_page(pdf: Path, page: int, dpi: float = REVIEW_DPI) -> np.ndarray:
    """A page of the PDF, counted from 0, in color."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["pdftocairo", "-f", str(page + 1), "-l", str(page + 1), "-r", str(dpi), "-png", "-singlefile",
                        str(pdf), str(Path(folder) / "page")], check=True, capture_output=True)
        return read_picture(Path(folder) / "page.png")


def encode_for_review(picture: np.ndarray) -> bytes:
    """The picture as a JPEG of the review's width."""
    height = round(picture.shape[0] * REVIEW_WIDTH_PX / picture.shape[1])
    resized = cv2.resize(picture, (REVIEW_WIDTH_PX, height), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def place_side_by_side(scan: np.ndarray, finished: np.ndarray) -> np.ndarray:
    """Both pictures at the finished page's height, the scan on the left."""
    width = round(scan.shape[1] * finished.shape[0] / scan.shape[0])
    return np.hstack([cv2.resize(scan, (width, finished.shape[0]), interpolation=cv2.INTER_AREA), finished])
