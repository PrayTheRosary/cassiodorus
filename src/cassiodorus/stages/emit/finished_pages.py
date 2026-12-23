"""The finished PDF held against the scan: is every piece of print on its page, near its place, and nothing else?

The ink check (ink_check.py) asks whether each piece of the scan's ink is held by the book model. It cannot see what
LaTeX makes of that: a line that runs out of its box, an image left out, a letter the font lacks. So the finished pages
are drawn and laid on the scanned ones, each scan moved as its page was (correction_summary.py), and what has no
counterpart nearby is sorted into three lists:

- **missing**: print of the scan that the page does not show;
- **added**: ink of the page that is not on the scan;
- **displaced**: print that stands on the page, but farther from its place than letters in a line of plain text do.

What stage 3 set aside as dirt is left out, and so are pieces too small to be more than a point or an accent."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Page

log = logging.getLogger(__name__)
DRAWN_DPI = 120  # resolution at which pages are compared
# distances in points (1/72 inch)
NEARBY_PT = 2.4  # ink within this of ink on the other page has a counterpart
JOINING_REACH_PT = 1.5  # pieces of ink this close to each other are one
SEARCH_REACH_PT = 14.0, 9.0  # how far sideways, and up and down, displaced print is looked for
MIN_PIECE_INK_PT2 = 16.0  # ink, in square points, of a piece that counts: half a letter of heading, a short word
MIN_PIECE_LENGTH_PT = 8.0  # ...and its longer side
MIN_DISPLACED_IOU = 0.35  # share of ink in common from which print beside its place is the same print
MIN_SCANNED_INK_SHARE = 0.4  # share of a small pixel that is ink on the scan for it to be ink
MAX_PAPER_GRAY_LEVEL = 200  # gray level of the drawn page below which a pixel shows something
MAX_REPORTED_PIECES = 10  # pieces of each kind that are listed for a page


@dataclass
class FinishedPage:
    """How a page of the PDF differs from its scan. Boxes are x, y, width, height in points on the finished page."""

    page: int
    missing_ink: float = 0.0  # square points
    added_ink: float = 0.0
    missing: list[list[float]] = field(default_factory=list)  # the largest first
    added: list[list[float]] = field(default_factory=list)
    displaced: list[dict] = field(default_factory=list)  # {"box", "moved_pt"}, the farthest first


def typeset_book(latex_dir: Path) -> Path:
    """book.pdf made from book.tex, unless the one that is there is newer."""
    pdf = latex_dir / "book.pdf"
    if pdf.exists() and pdf.stat().st_mtime > (latex_dir / "book.tex").stat().st_mtime:
        return pdf
    pdf.unlink(missing_ok=True)
    result = subprocess.run(["lualatex", "-interaction=nonstopmode", "book.tex"], cwd=latex_dir, capture_output=True)
    if not pdf.exists():
        raise RuntimeError(f"LuaLaTeX made no PDF (exit {result.returncode}); see {latex_dir / 'book.log'}")
    return pdf


def check_finished_pages(book: Book, workspace: Workspace, pdf: Path, workers: int = 1) -> dict:
    """Compares every page of the finished PDF with its scan. Stage 7 must have run: its report says where the print
    of each page moved."""
    moves = read_page_moves(workspace.root)
    pdf_page_numbers = {page.index: number for number, page in enumerate(book.pages, 1)}
    with tempfile.TemporaryDirectory() as image_dir:
        def compare(page: Page) -> FinishedPage | None:
            scanned_ink = read_scanned_ink(page, workspace)
            if scanned_ink is None:
                return None
            drawn = draw_pdf_page(pdf, pdf_page_numbers[page.index], DRAWN_DPI, Path(image_dir))
            return compare_page(page.index, move_ink(scanned_ink, moves.get(page.index, (0.0, 0.0)), drawn.shape),
                                drawn < MAX_PAPER_GRAY_LEVEL)

        pages = [p for p in map_pages(workers, "finished pages", book.pages, compare) if p is not None]
    summary = summarize_pages(pages)
    log.info("finished pages: of %d, print is missing on %d, added on %d, displaced on %d", len(pages),
             *(len(summary[kind]) for kind in ("missing", "added", "displaced")))
    return summary


def read_page_moves(work_folder: Path) -> dict[int, tuple[float, float]]:
    """How far right and down each page's print moved for even margins, in points, by the report of stage 7."""
    report = json.loads((work_folder / "out" / "report" / "report.json").read_text())
    return {s["page"]: tuple(s["moved_pt"]) for s in (report.get("corrections") or {}).get("sheets", [])}


def compare_page(page_index: int, scanned: np.ndarray, drawn: np.ndarray) -> FinishedPage:
    """What of the scan's ink and of the drawn page's (bool, one size, DRAWN_DPI) has no counterpart on the other."""
    points_per_pixel = 72 / DRAWN_DPI
    finished_page, displaced = FinishedPage(page_index), []
    for own_ink, other_ink, direction in ((scanned, drawn, 1), (drawn, scanned, -1)):
        for x, y, w, h, piece_ink in _find_unmatched_pieces(own_ink, other_ink):
            box = [round(v * points_per_pixel, 1) for v in (x, y, w, h)]
            iou, right, down = _find_counterpart(own_ink, other_ink, x, y, w, h)
            if iou >= MIN_DISPLACED_IOU:
                moved = [round(direction * v * points_per_pixel, 1) for v in (right, down)]
                displaced.append({"box": box, "moved_pt": moved})
            elif direction == 1:
                finished_page.missing.append(box)
                finished_page.missing_ink += piece_ink * points_per_pixel ** 2
            else:
                finished_page.added.append(box)
                finished_page.added_ink += piece_ink * points_per_pixel ** 2
    finished_page.displaced = sorted(displaced, key=lambda d: -max(map(abs, d["moved_pt"])))
    return finished_page


def summarize_pages(pages: list[FinishedPage]) -> dict:
    """The pages with something amiss, by kind, the worst first."""
    def list_pieces(page: int, pieces: list[list[float]], ink: float) -> dict:
        return {"page": page, "ink_pt2": round(ink, 1), "pieces": len(pieces), "largest": pieces[:MAX_REPORTED_PIECES]}

    missing = [list_pieces(p.page, p.missing, p.missing_ink) for p in pages if p.missing]
    added = [list_pieces(p.page, p.added, p.added_ink) for p in pages if p.added]
    displaced = [{"page": p.page, "pieces": len(p.displaced), "farthest": p.displaced[:MAX_REPORTED_PIECES]}
                 for p in pages if p.displaced]
    return {"pages": len(pages), "missing": sorted(missing, key=lambda row: -row["ink_pt2"]),
            "added": sorted(added, key=lambda row: -row["ink_pt2"]),
            "displaced": sorted(displaced, key=lambda row: -max(map(abs, row["farthest"][0]["moved_pt"])))}


def read_scanned_ink(page: Page, workspace: Workspace) -> np.ndarray | None:
    """The cleaned page's ink without what was set aside as dirt (bool, at DRAWN_DPI); None without its image."""
    bilevel = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE) \
        if page.images.bilevel else None
    if bilevel is None:
        return None
    ink = (bilevel < 128).astype(np.float32)
    dirt = cv2.imread(str(workspace.to_absolute(page.images.dirt)), cv2.IMREAD_GRAYSCALE) if page.images.dirt else None
    if dirt is not None and dirt.shape == ink.shape:
        ink[dirt > 0] = 0
    scale = DRAWN_DPI / page.dpi
    size = max(round(ink.shape[1] * scale), 1), max(round(ink.shape[0] * scale), 1)
    return cv2.resize(ink, size, interpolation=cv2.INTER_AREA) >= MIN_SCANNED_INK_SHARE


def move_ink(ink: np.ndarray, moved_pt: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    """A page's ink moved right and down by so many points, on a page of another shape."""
    right, down = (round(v * DRAWN_DPI / 72) for v in moved_pt)
    moved = np.zeros(shape, bool)
    height, width = min(ink.shape[0], shape[0] - down), min(ink.shape[1], shape[1] - right)
    top, left = max(-down, 0), max(-right, 0)
    if height > top and width > left:
        moved[top + down:height + down, left + right:width + right] = ink[top:height, left:width]
    return moved


def draw_pdf_page(pdf: Path, number: int, dpi: float, folder: Path) -> np.ndarray:
    """A page of the PDF, counted from 1, in gray levels."""
    # pdftocairo, not pdftoppm: pdftoppm draws text 1 px higher than placed
    image_base = folder / f"p{number}"
    subprocess.run(["pdftocairo", "-f", str(number), "-l", str(number), "-r", str(dpi), "-gray", "-png",
                    "-singlefile", str(pdf), str(image_base)], check=True, capture_output=True)
    image_path = Path(f"{image_base}.png")
    drawn = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    image_path.unlink()
    return drawn


def find_ink_place(printed: np.ndarray, ours: np.ndarray, max_distance_penalty: float) -> tuple[float, int, int]:
    """Where a piece of print fits best on a larger part of another page with its place in the middle: IoU, and how many
    pixels to the right and down from there. max_distance_penalty: the IoU that a place loses at the edge of that part:
    of two that fit alike, the nearer one is meant."""
    h, w = printed.shape
    ours = ours.astype(np.float32)
    shared = cv2.matchTemplate(ours, printed.astype(np.float32), cv2.TM_CCORR)
    our_ink = cv2.boxFilter(ours, -1, (w, h), normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    iou = shared / np.maximum(our_ink[:shared.shape[0], :shared.shape[1]] + printed.sum() - shared, 1)
    down, right = (np.arange(n) - n // 2 for n in iou.shape)
    distance = np.maximum(np.abs(right)[None] / max(right[-1], 1), np.abs(down)[:, None] / max(down[-1], 1))
    y, x = np.unravel_index(np.argmax(iou - max_distance_penalty * distance), iou.shape)
    return float(iou[y, x]), int(right[x]), int(down[y])


def _find_unmatched_pieces(own_ink: np.ndarray, other_ink: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Pieces of ink with none of the other page's nearby: x, y, width, height and pixels of ink, the largest first."""
    lone_ink = own_ink & ~(cv2.dilate(other_ink.astype(np.uint8), _make_disk(NEARBY_PT)) > 0)
    joined = cv2.dilate(lone_ink.astype(np.uint8), _make_disk(JOINING_REACH_PT))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    ink_counts = np.bincount(labels[lone_ink], minlength=len(stats))
    pixels_per_point = DRAWN_DPI / 72
    is_large = (ink_counts >= MIN_PIECE_INK_PT2 * pixels_per_point ** 2) \
        & (stats[:, 2:4].max(axis=1) >= MIN_PIECE_LENGTH_PT * pixels_per_point)
    return [(*map(int, stats[i, :4]), int(ink_counts[i])) for i in sorted(np.flatnonzero(is_large),
                                                                         key=lambda i: -ink_counts[i])]


def _find_counterpart(own_ink: np.ndarray, other_ink: np.ndarray, x: int, y: int, w: int,
                      h: int) -> tuple[float, int, int]:
    """Where on the other page the ink in this box stands instead: IoU, and pixels to the right and down."""
    reach_x, reach_y = (round(v * DRAWN_DPI / 72) for v in SEARCH_REACH_PT)
    padded = cv2.copyMakeBorder(other_ink.astype(np.uint8), reach_y, reach_y, reach_x, reach_x, cv2.BORDER_CONSTANT)
    return find_ink_place(own_ink[y:y + h, x:x + w], padded[y:y + h + 2 * reach_y, x:x + w + 2 * reach_x], 0.05)


def _make_disk(radius_pt: float) -> np.ndarray:
    side = 2 * round(radius_pt * DRAWN_DPI / 72) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
