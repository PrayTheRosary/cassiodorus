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
from .clean_pages import measure_letter_height

MAX_SAMPLED_PAGES = 12  # pages measured, evenly through the book
# mm: usual height of a page's letters over which the claim is false (70 corpus books: believable claims give 0.95 to
# 2.5 mm on pages from 5.9 inches high, false ones over 3.3 mm or pages under 4.3 inches)
MAX_LETTER_HEIGHT_MM = 2.9
MIN_MAX_PAGE_HEIGHT_INCHES = 4.5, 24.0  # inches
# medians of the believable books, in mm and inches: estimated from both, their
USUAL_LETTER_HEIGHT_MM, USUAL_PAGE_HEIGHT_INCHES = 1.78, 7.9
# resolution comes out 11% off at the median, and within 26% for nine in ten
MAX_SAME_SIZE_RATIO = 1.2  # pages whose heights in pixels differ by less than this factor were scanned alike...
MIN_FALSE_CLAIM_RATIO = 1.5  # ...so a claim this many times another page's is false


def correct_resolutions(pages: list[Page], workspace: Workspace, workers: int,
                        given_dpi: float = 0) -> tuple[list[Page], str]:
    """The pages with a resolution that can be true, and what was changed ("": nothing). given_dpi: the resolution the
    user states for every page."""
    if given_dpi:
        return [replace(page, dpi=given_dpi) for page in pages], ""
    if not pages:
        return pages, ""

    def measure_letters(page: Page) -> float:
        gray = cv2.imread(str(workspace.to_absolute(page.images.master)), cv2.IMREAD_GRAYSCALE)
        return measure_letter_height(gray) if gray is not None else 0.0

    sampled_pages = pages[::math.ceil(len(pages) / MAX_SAMPLED_PAGES)]
    letter_heights = [h for h in map_pages(workers, "resolution", sampled_pages, measure_letters) if h]
    letter_height_px = statistics.median(letter_heights) if letter_heights else 0.0
    claimed_dpi, page_height_px = statistics.median(p.dpi for p in pages), statistics.median(p.height for p in pages)
    if not is_believable_resolution(claimed_dpi, letter_height_px, page_height_px):
        dpi = round(estimate_dpi(letter_height_px, page_height_px))
        return (
            [replace(page, dpi=float(dpi)) for page in pages],
            f"the scan claims {claimed_dpi:.0f} dpi, which would make its pages "
            f"{page_height_px / claimed_dpi:.0f} inches high: "
            f"taken as {dpi} dpi (state the true one with preprocess.dpi)",
        )
    corrected_pages = [replace(p, dpi=claimed_dpi) if max(p.height,
                                                          page_height_px) < MAX_SAME_SIZE_RATIO * min(p.height,
                                                                                                      page_height_px)
                       and max(p.dpi, claimed_dpi) > MIN_FALSE_CLAIM_RATIO * min(p.dpi, claimed_dpi) else p
                       for p in pages]
    changed_count = sum(a is not b for a, b in zip(corrected_pages, pages))
    return corrected_pages, (
        f"{changed_count} pages claim another resolution than the book's {claimed_dpi:.0f} dpi: ignored"
        if changed_count
        else ""
    )


def is_believable_resolution(dpi: float, letter_height_px: float, page_height_px: float) -> bool:
    """Whether letters and a page of these heights in pixels fit the resolution; letters 0: not known."""
    low, high = MIN_MAX_PAGE_HEIGHT_INCHES
    return letter_height_px / dpi * 25.4 <= MAX_LETTER_HEIGHT_MM and low <= page_height_px / dpi <= high


def estimate_dpi(letter_height_px: float, page_height_px: float) -> float:
    """The resolution at which letters and page would have their usual sizes; from the page alone when the letters'
    height is not known (0)."""
    dpi_by_page = page_height_px / USUAL_PAGE_HEIGHT_INCHES
    return (math.sqrt(dpi_by_page * letter_height_px * 25.4 / USUAL_LETTER_HEIGHT_MM)
            if letter_height_px else dpi_by_page)
