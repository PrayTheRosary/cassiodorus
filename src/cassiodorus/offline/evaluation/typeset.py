"""How closely the typeset pages match the scan: compiles a run's LaTeX and compares each text line's ink.

For every text line of MIN_CHARS characters or more, the line's band of the typeset page is laid over the
scan's: IoU is the ink both share over the ink either has; F1 counts ink within a pixel of the other's as
matched. At 66 px x-height a 1 px shift costs about 0.07 IoU, so IoU mostly measures placement."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Book, Page

MIN_CHARS = 20
MARGIN = 10  # pixels around a line's box
NEAR = np.ones((3, 3), np.uint8)


@dataclass(frozen=True)
class TypesetScore:
    lines: int
    iou: float  # medians over the lines
    f1: float


def _compile(latex: Path) -> Path:
    """book.pdf, made anew from book.tex (twice: the first run writes what the second reads)."""
    pdf = latex / "book.pdf"
    pdf.unlink(missing_ok=True)
    for _ in range(2):
        done = subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=latex, capture_output=True)
    if not pdf.exists():
        raise RuntimeError(f"LuaLaTeX made no PDF (exit {done.returncode}); see {latex / 'book.log'}")
    return pdf


def _render(pdf: Path, page: Page, number: int, folder: Path) -> np.ndarray:
    # pdftocairo, not pdftoppm: pdftoppm draws text 1 px higher than placed
    out = folder / f"p{number}"
    subprocess.run(["pdftocairo", "-f", str(number), "-l", str(number), "-r", str(page.dpi), "-gray", "-png",
                    "-singlefile", str(pdf), str(out)], check=True, capture_output=True)
    return cv2.imread(f"{out}.png", cv2.IMREAD_GRAYSCALE)


def line_overlap(scan: np.ndarray, ours: np.ndarray) -> tuple[float, float]:
    """(IoU, F1 at 1 px) of two boolean ink images of the same size."""
    iou = (scan & ours).sum() / max((scan | ours).sum(), 1)
    precision = (ours & (cv2.dilate(scan.astype(np.uint8), NEAR) > 0)).sum() / max(ours.sum(), 1)
    recall = (scan & (cv2.dilate(ours.astype(np.uint8), NEAR) > 0)).sum() / max(scan.sum(), 1)
    return float(iou), float(2 * precision * recall / max(precision + recall, 1e-9))


def score_typeset(book: Book, work: Path) -> TypesetScore:
    """Compile the run's LaTeX (stage 7 must have run) and score its text lines against the scan."""
    pdf = _compile(work / "out" / "latex")
    scores = []
    with tempfile.TemporaryDirectory() as tmp:
        for number, page in enumerate(book.pages, 1):
            scan = cv2.imread(str(work / page.images.bilevel), cv2.IMREAD_GRAYSCALE)
            ours = _render(pdf, page, number, Path(tmp))
            h, w = min(scan.shape[0], ours.shape[0]), min(scan.shape[1], ours.shape[1])
            for region in page.regions:
                if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                    continue
                for line in region.lines:
                    if len(line.text) < MIN_CHARS:
                        continue
                    b = line.box
                    band = (slice(max(b.y - MARGIN, 0), min(b.bottom + MARGIN, h)),
                            slice(max(b.x - MARGIN, 0), min(b.right + MARGIN, w)))
                    scores.append(line_overlap(scan[band] < 128, ours[band] < 128))
    if not scores:
        return TypesetScore(0, 0.0, 0.0)
    iou, f1 = np.median(np.array(scores), axis=0)
    return TypesetScore(len(scores), float(iou), float(f1))
