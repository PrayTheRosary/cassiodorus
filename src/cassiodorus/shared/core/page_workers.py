"""Page-by-page work, several pages at once."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

log = logging.getLogger(__name__)
P, T = TypeVar("P"), TypeVar("T")  # a page, or its number; what comes of the work on it
PROGRESS_LINES_PER_STAGE = 20  # page-progress log lines per stage


def map_pages(workers: int, label: str, pages: Sequence[P], work: Callable[[P], T]) -> list[T]:
    """`work` on every page, `workers` at a time (threads: the tools run outside Python); results in page
    order, whatever order they finish in."""
    start = time.monotonic()
    results: list[T | None] = [None] * len(pages)
    if workers <= 1 or len(pages) <= 1:
        for page_idx, page in enumerate(pages):
            results[page_idx] = work(page)
            _log_progress(label, page_idx + 1, len(pages), start)
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, page): i for i, page in enumerate(pages)}
        for done_pages, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            _log_progress(label, done_pages, len(pages), start)
    return results


def _log_progress(label: str, done_pages: int, total_pages: int, start: float) -> None:
    step = max(1, total_pages // PROGRESS_LINES_PER_STAGE)
    if done_pages % step and done_pages != total_pages:
        return
    seconds_per_page = (time.monotonic() - start) / done_pages
    log.info("%s: %d/%d pages, %.1f s/page, about %.0f min left", label, done_pages, total_pages, seconds_per_page,
             seconds_per_page * (total_pages - done_pages) / 60)
