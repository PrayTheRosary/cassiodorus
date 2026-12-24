"""Stage 0, ingest: the source's page images, at their native resolution, as the book's pages."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.core.stage_runner import RunEnvironment, add_flags, stage
from cassiodorus.shared.model import Book, Flag, Page, PageImages
from .page_sources import extract_source_pages
from .reused_letters import measure_letter_reuse

log = logging.getLogger(__name__)


@stage(0, "ingest", "1")
def extract_pages(book: Book, environment: RunEnvironment) -> Book:
    workspace = environment.workspace
    log.info("ingest: extracting page images from %s", workspace.source.name)
    pages = [Page(index=i, width=p.width, height=p.height, dpi=p.dpi,
                  images=PageImages(master=workspace.to_relative(p.image)))
             for i, p in enumerate(extract_source_pages(workspace.source, workspace, environment.workers))]
    log.info("ingest: %d pages", len(pages))
    return _warn_of_reused_letters(replace(book, pages=pages), workspace.source)


def _warn_of_reused_letters(book: Book, source: Path) -> Book:
    if source.suffix.lower() != ".pdf" or not (reuse := measure_letter_reuse(source)).is_lossy():
        return book
    reason = (f"the PDF shows {reuse.marks} marks with {reuse.pictures} stored pictures: letters that look alike, such "
              "as c and e, may have been swapped when it was made; the page photographs it was made from are better")
    log.warning("ingest: %s", reason)
    return add_flags(book, Flag(0, "whole book: " + reason))
