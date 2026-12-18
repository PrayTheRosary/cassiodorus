"""Stage 2, layout: the book probe, then each page's regions and their reading order."""

from __future__ import annotations

import logging

from ..core.pages import map_pages
from ..core.run import RunEnv, add_flag, stage
from ..model import Book, Box, Region, RegionType

log = logging.getLogger(__name__)


@stage(2, "layout", "1")
def find_regions(book: Book, env: RunEnv) -> Book:
    analyzers = [a for a in env.tools.layout if a.kind in env.profile.allowed and a.available()]
    if analyzers and hasattr(analyzers[0], "prepare"):  # book-level decisions before the pages
        log.info("layout: probing the book (typeface, languages, models)")
        for note in analyzers[0].prepare(book, env.workspace):
            log.info("layout: %s", note)
            add_flag(book, -1, note)
    if analyzers:
        regions = map_pages(env.workers, "layout", book.pages, lambda page: analyzers[0].analyze(page, env.workspace))
        for page, found in zip(book.pages, regions):
            page.regions = found
    else:  # whole page as one region: it will fall back to an image
        for page in book.pages:
            page.regions = [Region(f"p{page.index:04d}-r0", RegionType.UNKNOWN, Box(0, 0, page.width, page.height),
                                   reading_order=0)]
    if not analyzers:
        add_flag(book, -1, "layout skipped: no layout analyzer chosen; pages kept whole")
    return book
