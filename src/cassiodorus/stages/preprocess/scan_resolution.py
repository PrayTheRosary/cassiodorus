"""The scan's true resolution, when the one it claims cannot be right.

Many scans claim a default (72, 100, 300 or 600 dpi) that has nothing to do with the scanner: their pages would be 40
inches high, or no larger than a playing card. The resolution gives the finished pages their size and the
black-and-white copy its window. Printed letters and book pages vary little in size, so both tell it roughly."""

from __future__ import annotations

import math
import statistics
from dataclasses import replace

import cv2

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page
from .clean_pages import letter_height

SAMPLE = 12  # pages measured, evenly through the book
LETTERS_AT_MOST = 2.9  # mm: usual height of a page's letters over which the claim is false (70 corpus books: believable
# claims give 0.95 to 2.5 mm on pages from 5.9 inches high, false ones over 3.3 mm or pages under 4.3 inches)
PAGE_HEIGHTS = 4.5, 24.0  # inches
USUAL_LETTERS, USUAL_PAGE = 1.78, 7.9  # medians of the believable books, in mm and inches: estimated from both, their
# resolution comes out 11% off at the median, and within 26% for nine in ten
SAME_SIZE = 1.2  # pages whose heights in pixels differ by less than this factor were scanned alike...
OTHER_CLAIM = 1.5  # ...so a claim this many times another page's is false


def believable(dpi: float, letters: float, height: float) -> bool:
    """Whether letters and a page of these heights in pixels fit the resolution; letters 0: not known."""
    low, high = PAGE_HEIGHTS
    return letters / dpi * 25.4 <= LETTERS_AT_MOST and low <= height / dpi <= high


def estimate_dpi(letters: float, height: float) -> float:
    """The resolution at which letters and page would have their usual sizes; from the page alone when the letters'
    height is not known (0)."""
    by_page = height / USUAL_PAGE
    return math.sqrt(by_page * letters * 25.4 / USUAL_LETTERS) if letters else by_page


def sound_resolutions(pages: list[Page], workspace: Workspace, workers: int, given: float = 0) -> tuple[list[Page], str]:
    """The pages with a resolution that can be true, and what was changed ("": nothing). given: the resolution the
    user states for every page."""
    if given:
        return [replace(page, dpi=given) for page in pages], ""
    if not pages:
        return pages, ""

    def letters(page: Page) -> float:
        gray = cv2.imread(str(workspace.to_absolute(page.images.master)), cv2.IMREAD_GRAYSCALE)
        return letter_height(gray) if gray is not None else 0.0

    some = pages[::math.ceil(len(pages) / SAMPLE)]
    measured = [h for h in map_pages(workers, "resolution", some, letters) if h]
    size = statistics.median(measured) if measured else 0.0
    claimed, height = statistics.median(p.dpi for p in pages), statistics.median(p.height for p in pages)
    if not believable(claimed, size, height):
        dpi = round(estimate_dpi(size, height))
        return ([replace(page, dpi=float(dpi)) for page in pages],
                f"the scan claims {claimed:.0f} dpi, which would make its pages {height / claimed:.0f} inches high: "
                f"taken as {dpi} dpi (state the true one with preprocess.dpi)")
    out = [replace(p, dpi=claimed) if max(p.height, height) < SAME_SIZE * min(p.height, height)
           and max(p.dpi, claimed) > OTHER_CLAIM * min(p.dpi, claimed) else p for p in pages]
    changed = sum(a is not b for a, b in zip(out, pages))
    return out, f"{changed} pages claim another resolution than the book's {claimed:.0f} dpi: ignored" if changed else ""
