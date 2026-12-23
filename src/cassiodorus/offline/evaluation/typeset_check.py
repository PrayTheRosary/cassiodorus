"""How closely the typeset pages match the scan: compiles a run's LaTeX and compares each word's ink.

LaTeX sets the text in boxes, so a word stands near its print and not on it. Every word of the scan is looked for on
the typeset page around its place (SEARCH_REACH_PT), and two things are told apart: how well its letters fit once ours
are laid on the printed ones (IoU: the ink both share over the ink either has), which measures the fonts, and how far
they stood apart, which measures the setting. A word that fits nowhere near its place is lost.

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
from cassiodorus.stages.font_loop.average_shapes import _measure_paper_and_ink

MIN_WORD_CHARS = 2  # letters of a word that is scored
SEARCH_REACH_PT = 12.0, 6.0  # points sideways, and up and down, within which a word is looked for
MIN_FOUND_IOU = 0.35  # IoU from which on it is found
# IoU that a place loses at the end of SEARCH_REACH_PT: of two that fit alike, the nearer one is meant
MAX_DISTANCE_PENALTY_IOU = 0.05


@dataclass(frozen=True)
class TypesetScore:
    words: int
    iou: float = 0.0  # medians over the words that are found, laid on their print
    iou_gray: float = 0.0  # against the gray page's ink
    weight: float = 0.0  # our ink, as a multiple of the gray page's
    aside: float = 0.0  # points that they stand beside their print,
    above: float = 0.0  # and above or below it
    lost: float = 0.0  # share of all words


def score_typeset(book: Book, work: Path) -> TypesetScore:
    """Compile the run's LaTeX (stage 7 must have run) and score its words against the scan."""
    pdf = _compile_pdf(work / "out" / "latex")
    scores = []
    with tempfile.TemporaryDirectory() as image_dir:
        for number, page in enumerate(book.pages, 1):
            scan = cv2.imread(str(work / page.images.bilevel), cv2.IMREAD_GRAYSCALE)
            gray = cv2.imread(str(work / page.images.gray), cv2.IMREAD_GRAYSCALE)
            scores += _score_page_words(page, scan, gray, _render_page(pdf, page, number, Path(image_dir)))
    found_scores = np.array([s for s in scores if s[0] >= MIN_FOUND_IOU])
    if not len(found_scores):
        return TypesetScore(len(scores), lost=float(bool(scores)))
    return TypesetScore(len(scores), *np.median(found_scores, axis=0).tolist(), 1 - len(found_scores) / len(scores))


def score_word(scan: np.ndarray, gray: np.ndarray, ours: np.ndarray, box: Box, ink_threshold: float,
               reach: tuple[int, int]) -> tuple[float, float, float, int, int] | None:
    """One word's IoU, IoU on the gray page, weight, and place (pixels right and down), given pages of the same size and
    the gray between its paper and ink; None without print."""
    rows, columns = slice(box.y, box.bottom), slice(box.x, box.right)
    printed = scan[rows, columns] < 128
    if not printed.any():
        return None
    (reach_x, reach_y), (h, w) = reach, ours.shape
    surroundings = np.full((box.h + 2 * reach_y, box.w + 2 * reach_x), False)
    top, left = box.y - reach_y, box.x - reach_x
    part = ours[max(top, 0):min(box.bottom + reach_y, h), max(left, 0):min(box.right + reach_x, w)] < 128
    surroundings[max(-top, 0):max(-top, 0) + part.shape[0], max(-left, 0):max(-left, 0) + part.shape[1]] = part
    iou, right, down = find_word_place(printed, surroundings)
    laid_ink = surroundings[reach_y + down:reach_y + down + box.h, reach_x + right:reach_x + right + box.w]
    gray_ink = gray[rows, columns] < ink_threshold
    return iou, _measure_overlap(gray_ink, laid_ink), float(laid_ink.sum() / max(gray_ink.sum(), 1)), right, down


def find_word_place(printed: np.ndarray, ours: np.ndarray) -> tuple[float, int, int]:
    """Where a word's ink fits best on a larger part of our page with its place in the middle: IoU, and how many pixels
    to the right and down from there."""
    h, w = printed.shape
    ours = ours.astype(np.float32)
    shared = cv2.matchTemplate(ours, printed.astype(np.float32), cv2.TM_CCORR)
    our_ink = cv2.boxFilter(ours, -1, (w, h), normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    iou = shared / np.maximum(our_ink[:shared.shape[0], :shared.shape[1]] + printed.sum() - shared, 1)
    down, right = (np.arange(n) - n // 2 for n in iou.shape)
    distance = np.maximum(np.abs(right)[None] / max(right[-1], 1), np.abs(down)[:, None] / max(down[-1], 1))
    y, x = np.unravel_index(np.argmax(iou - MAX_DISTANCE_PENALTY_IOU * distance), iou.shape)
    return float(iou[y, x]), int(right[x]), int(down[y])


def _compile_pdf(latex_dir: Path) -> Path:
    """book.pdf, made anew from book.tex (twice: the first run writes what the second reads)."""
    pdf = latex_dir / "book.pdf"
    pdf.unlink(missing_ok=True)
    for _ in range(2):
        result = subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=latex_dir,
                                capture_output=True)
    if not pdf.exists():
        raise RuntimeError(f"LuaLaTeX made no PDF (exit {result.returncode}); see {latex_dir / 'book.log'}")
    return pdf


def _score_page_words(book_page: Page, scan: np.ndarray, gray: np.ndarray, ours: np.ndarray) -> list[tuple[float, ...]]:
    """The words' scores, their places in points."""
    points_per_pixel, (h, w), scores = 72 / book_page.dpi, scan.shape, []
    our_page = np.full((h, w), 255, np.uint8)
    part = ours[:h, :w]
    our_page[:part.shape[0], :part.shape[1]] = part
    reach = round(SEARCH_REACH_PT[0] / points_per_pixel), round(SEARCH_REACH_PT[1] / points_per_pixel)
    for region in book_page.regions:
        if region.type not in TEXT_REGIONS or region.fallback_image is not None:
            continue
        for line in region.lines:
            ink_threshold = sum(_measure_paper_and_ink(gray, line.box)) / 2
            for word in line.words:
                x, y = max(word.box.x, 0), max(word.box.y, 0)
                box = Box(x, y, min(word.box.right, w) - x, min(word.box.bottom, h) - y)
                if len(word.text) < MIN_WORD_CHARS or box.w < 2 or box.h < 2:
                    continue
                if score := score_word(scan, gray, our_page, box, ink_threshold, reach):
                    scores.append((*score[:3], abs(score[3]) * points_per_pixel, abs(score[4]) * points_per_pixel))
    return scores


def _measure_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """The ink that both have over the ink that either has."""
    return float((a & b).sum() / max((a | b).sum(), 1))


def _render_page(pdf: Path, page: Page, number: int, folder: Path) -> np.ndarray:
    # pdftocairo, not pdftoppm: pdftoppm draws text 1 px higher than placed
    image_base = folder / f"p{number}"
    subprocess.run(["pdftocairo", "-f", str(number), "-l", str(number), "-r", str(page.dpi), "-gray", "-png",
                    "-singlefile", str(pdf), str(image_base)], check=True, capture_output=True)
    return cv2.imread(f"{image_base}.png", cv2.IMREAD_GRAYSCALE)
