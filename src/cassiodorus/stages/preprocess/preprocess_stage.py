"""Stage 1, preprocess: cleaned page images for the readers (level, flat, evenly lit and clear of the scan's dark
edges)."""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.run_settings import Settings
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import Book, Flag
from .clean_pages import MIN_FLATTEN_SPREAD_GRAY_LEVELS, MIN_ROTATION_DEG, TARGET_LETTER_HEIGHT_PX, PageCleaner
from .scan_resolution import correct_resolutions

log = logging.getLogger(__name__)


@stage(1, "preprocess", "1", reads=("preprocess",))
def clean_pages(book: Book, environment: RunEnvironment) -> Book:
    settings = environment.tools.settings
    if settings.get("preprocess.enabled", "1") != "1":
        pages = [replace(page, images=replace(page.images, gray=page.images.gray or page.images.master,
                                              bilevel=page.images.bilevel or page.images.master))
                 for page in book.pages]
        return add_flags(replace(book, pages=pages), Flag(-1, "preprocessing skipped (preprocess.enabled=0)"))
    pages, note = correct_resolutions(book.pages, environment.workspace, environment.workers,
                                      float(settings.get("preprocess.dpi", 0)))
    if note:
        log.warning("preprocess: %s", note)
        book = add_flags(book, Flag(-1, note))
    cleaner = _build_page_cleaner(settings)
    processed = map_pages(environment.workers, "preprocess", pages,
                          lambda page: cleaner.process(page, environment.workspace))
    pages = [replace(page, index=i) for i, page in enumerate(out for outs in processed for out in outs)]
    return replace(book, pages=pages)


def _build_page_cleaner(settings: Settings) -> PageCleaner:
    return PageCleaner(float(settings.get("preprocess.target_letter", TARGET_LETTER_HEIGHT_PX)),
                       float(settings.get("preprocess.min_rotation", MIN_ROTATION_DEG)),
                       float(settings.get("preprocess.flatten_spread", MIN_FLATTEN_SPREAD_GRAY_LEVELS)))
