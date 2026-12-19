"""Stage 1, preprocess: cleaned page images for the readers (deskewed, evened out, split spreads)."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.core.pages import map_pages
from cassiodorus.shared.core.run import RunEnv, stage, with_flags
from cassiodorus.shared.model import Book, Flag


@stage(1, "preprocess", "1", slots=("preprocessor",), reads=("preprocess",))
def clean_pages(book: Book, env: RunEnv) -> Book:
    pre = env.tools.preprocessor
    if pre is None:
        pages = [replace(page, images=replace(page.images, gray=page.images.gray or page.images.master,
                                              bilevel=page.images.bilevel or page.images.master))
                 for page in book.pages]
        return with_flags(replace(book, pages=pages), Flag(-1, "preprocessing skipped: no preprocessor chosen"))
    processed = map_pages(env.workers, "preprocess", book.pages, lambda page: pre.process(page, env.workspace))
    pages = [replace(page, index=i) for i, page in enumerate(out for outs in processed for out in outs)]
    return replace(book, pages=pages)
