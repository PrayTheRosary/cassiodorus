"""How closely the typeset pages match the scan: compiles a run's LaTeX and compares each word's ink.

LaTeX sets the text in boxes, so a word stands near its print and not on it. Every word of the scan is looked for on
the typeset page around its place (REACH), and two things are told apart: how well its letters fit once ours are laid on
the printed ones (IoU: the ink both share over the ink either has), which measures the fonts, and how far they stood
apart, which measures the setting. A word that fits nowhere near its place is lost.

The scan's ink is taken twice: from the black-and-white page, and from the gray one, cut half way between the
line's paper and ink. On sharp gray scans the black-and-white page holds up to a quarter more ink, so against it
a font that is too fat scores better than the right one. `weight` is our ink over the gray page's."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Page
from cassiodorus.stages.font_loop.average_shapes import _darkness

MIN_CHARS = 2  # letters of a word that is scored
REACH = 12.0, 6.0  # points sideways, and up and down, within which a word is looked for
FOUND = 0.35  # IoU from which on it is found
STRAY = 0.05  # IoU that a place loses at the end of REACH: of two that fit alike, the nearer one is meant


@dataclass(frozen=True)
class TypesetScore:
    words: int
    iou: float = 0.0  # medians over the words that are found, laid on their print
    iou_gray: float = 0.0  # against the gray page's ink
    weight: float = 0.0  # our ink, as a multiple of the gray page's
    aside: float = 0.0  # points that they stand beside their print,
    above: float = 0.0  # and above or below it
    lost: float = 0.0  # share of all words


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


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """The ink that both have over the ink that either has."""
    return float((a & b).sum() / max((a | b).sum(), 1))


def word_place(printed: np.ndarray, ours: np.ndarray) -> tuple[float, int, int]:
    """Where a word's ink fits best on a larger part of our page with its place in the middle: IoU, and how many pixels
    to the right and down from there."""
    h, w = printed.shape
    ours = ours.astype(np.float32)
    shared = cv2.matchTemplate(ours, printed.astype(np.float32), cv2.TM_CCORR)
    held = cv2.boxFilter(ours, -1, (w, h), normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    iou = shared / np.maximum(held[:shared.shape[0], :shared.shape[1]] + printed.sum() - shared, 1)
    down, right = (np.arange(n) - n // 2 for n in iou.shape)
    away = np.maximum(np.abs(right)[None] / max(right[-1], 1), np.abs(down)[:, None] / max(down[-1], 1))
    y, x = np.unravel_index(np.argmax(iou - STRAY * away), iou.shape)
    return float(iou[y, x]), int(right[x]), int(down[y])


def word_score(scan: np.ndarray, gray: np.ndarray, ours: np.ndarray, box: Box, half: float,
               reach: tuple[int, int]) -> tuple[float, float, float, int, int] | None:
    """One word's IoU, IoU on the gray page, weight, and place (pixels right and down), given pages of the same size and
    the gray between its paper and ink; None without print."""
    rows, columns = slice(box.y, box.bottom), slice(box.x, box.right)
    printed = scan[rows, columns] < 128
    if not printed.any():
        return None
    (x, y), (h, w) = reach, ours.shape
    around = np.full((box.h + 2 * y, box.w + 2 * x), False)
    top, left = box.y - y, box.x - x
    part = ours[max(top, 0):min(box.bottom + y, h), max(left, 0):min(box.right + x, w)] < 128
    around[max(-top, 0):max(-top, 0) + part.shape[0], max(-left, 0):max(-left, 0) + part.shape[1]] = part
    iou, right, down = word_place(printed, around)
    laid = around[y + down:y + down + box.h, x + right:x + right + box.w]
    on_gray = gray[rows, columns] < half
    return iou, _overlap(on_gray, laid), float(laid.sum() / max(on_gray.sum(), 1)), right, down


def _page_scores(book_page: Page, scan: np.ndarray, gray: np.ndarray, ours: np.ndarray) -> list[tuple[float, ...]]:
    """The words' scores, their places in points."""
    k, (h, w), out = 72 / book_page.dpi, scan.shape, []
    whole = np.full((h, w), 255, np.uint8)
    part = ours[:h, :w]
    whole[:part.shape[0], :part.shape[1]] = part
    reach = round(REACH[0] / k), round(REACH[1] / k)
    for region in book_page.regions:
        if region.type not in TEXT_REGIONS or region.fallback_image is not None:
            continue
        for line in region.lines:
            half = sum(_darkness(gray, line.box)) / 2
            for word in line.words:
                x, y = max(word.box.x, 0), max(word.box.y, 0)
                box = Box(x, y, min(word.box.right, w) - x, min(word.box.bottom, h) - y)
                if len(word.text) < MIN_CHARS or box.w < 2 or box.h < 2:
                    continue
                if score := word_score(scan, gray, whole, box, half, reach):
                    out.append((*score[:3], abs(score[3]) * k, abs(score[4]) * k))
    return out


def score_typeset(book: Book, work: Path) -> TypesetScore:
    """Compile the run's LaTeX (stage 7 must have run) and score its words against the scan."""
    pdf = _compile(work / "out" / "latex")
    scores = []
    with tempfile.TemporaryDirectory() as tmp:
        for number, page in enumerate(book.pages, 1):
            scan = cv2.imread(str(work / page.images.bilevel), cv2.IMREAD_GRAYSCALE)
            gray = cv2.imread(str(work / page.images.gray), cv2.IMREAD_GRAYSCALE)
            scores += _page_scores(page, scan, gray, _render(pdf, page, number, Path(tmp)))
    found = np.array([s for s in scores if s[0] >= FOUND])
    if not len(found):
        return TypesetScore(len(scores), lost=float(bool(scores)))
    return TypesetScore(len(scores), *np.median(found, axis=0).tolist(), 1 - len(found) / len(scores))
