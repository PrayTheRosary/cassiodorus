"""Stage 1, preprocess: cleaned page images for the readers (deskewed, evened out, split spreads)."""

from __future__ import annotations

from ..core.pages import map_pages
from ..core.run import RunEnv, add_flag, stage
from ..model import Book


@stage(1, "preprocess", "1")
def clean_pages(book: Book, env: RunEnv) -> Book:
    pre = env.tools.preprocessor
    if pre is None:
        for page in book.pages:
            page.images.gray = page.images.gray or page.images.master
            page.images.bilevel = page.images.bilevel or page.images.master
        add_flag(book, -1, "preprocessing skipped: no preprocessor chosen")
        return book
    processed = map_pages(env.workers, "preprocess", book.pages, lambda page: pre.process(page, env.workspace))
    pages = [out for outs in processed for out in outs]
    for i, page in enumerate(pages):
        page.index = i
    book.pages = pages
    return book
