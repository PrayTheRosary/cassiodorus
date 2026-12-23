"""Stage 1, preprocess: cleaned page images for the readers (level, flat, evenly lit and clear of the scan's dark
edges)."""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import Book, Flag
from .scan_resolution import correct_resolutions

log = logging.getLogger(__name__)


@stage(1, "preprocess", "1", slots=("preprocessor",), reads=("preprocess",))
def clean_pages(book: Book, environment: RunEnvironment) -> Book:
    preprocessor = environment.tools.preprocessor
    if preprocessor is None:
        pages = [replace(page, images=replace(page.images, gray=page.images.gray or page.images.master,
                                              bilevel=page.images.bilevel or page.images.master))
                 for page in book.pages]
        return add_flags(replace(book, pages=pages), Flag(-1, "preprocessing skipped: no preprocessor chosen"))
    pages, note = correct_resolutions(book.pages, environment.workspace, environment.workers,
                                      float(environment.tools.settings.get("preprocess.dpi", 0)))
    if note:
        log.warning("preprocess: %s", note)
        book = add_flags(book, Flag(-1, note))
    processed = map_pages(environment.workers, "preprocess", pages,
                          lambda page: preprocessor.process(page, environment.workspace))
    pages = [replace(page, index=i) for i, page in enumerate(out for outs in processed for out in outs)]
    return replace(book, pages=pages)
