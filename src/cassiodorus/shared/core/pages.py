"""Page-by-page work, several pages at once."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

from cassiodorus.shared.model import Page

log = logging.getLogger(__name__)
T = TypeVar("T")
PROGRESS_STEPS = 20  # page-progress log lines per stage


def _progress(label: str, done: int, total: int, start: float) -> None:
    step = max(1, total // PROGRESS_STEPS)
    if done % step and done != total:
        return
    rate = (time.monotonic() - start) / done
    log.info("%s: %d/%d pages, %.1f s/page, about %.0f min left", label, done, total, rate,
             rate * (total - done) / 60)


def map_pages(workers: int, label: str, pages: list[Page], work: Callable[[Page], T]) -> list[T]:
    """`work` on every page, `workers` at a time (threads: the tools run outside Python); results in page
    order, whatever order they finish in."""
    start = time.monotonic()
    results: list[T | None] = [None] * len(pages)
    if workers <= 1 or len(pages) <= 1:
        for i, page in enumerate(pages):
            results[i] = work(page)
            _progress(label, i + 1, len(pages), start)
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, page): i for i, page in enumerate(pages)}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            _progress(label, done, len(pages), start)
    return results
