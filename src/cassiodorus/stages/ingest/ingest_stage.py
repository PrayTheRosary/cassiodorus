"""Stage 0, ingest: the source's page images, at their native resolution, as the book's pages."""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.stage_runner import MissingTool, RunEnvironment, stage
from cassiodorus.shared.model import Book, Page, PageImages

log = logging.getLogger(__name__)


@stage(0, "ingest", "1", slots=("page_extractor",))
def extract_pages(book: Book, environment: RunEnvironment) -> Book:
    extractor = environment.tools.page_extractor
    if extractor is None:
        raise MissingTool("stage 0 needs a page extractor (source -> native page images); none chosen yet")
    workspace = environment.workspace
    log.info("ingest: extracting page images from %s", workspace.source.name)
    pages = [Page(index=i, width=p.width, height=p.height, dpi=p.dpi,
                  images=PageImages(master=workspace.to_relative(p.image)))
             for i, p in enumerate(extractor.extract(workspace.source, workspace, environment.workers))]
    log.info("ingest: %d pages", len(pages))
    return replace(book, pages=pages)
