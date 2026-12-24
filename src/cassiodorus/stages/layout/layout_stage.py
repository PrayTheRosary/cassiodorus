"""Stage 2, layout: the book probe, then each page's regions and their reading order."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Protocol

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import bind_to_book
from cassiodorus.shared.model import Book, Box, Flag, Page, Region, RegionType

log = logging.getLogger(__name__)


class LayoutAnalyzer(Protocol):
    """Stage 2: find regions, their types and reading order on a preprocessed page."""

    name: str
    kind: BackendKind

    def is_available(self) -> bool: ...

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]: ...

    # Optional, for analyzers that decide how the book is read:
    # `probe(book, workspace, workers) -> (Decisions | None, notes)` runs once before the pages (typeface,
    #   languages, models); the notes become report flags;
    # `bind_to_book(decisions) -> analyzer` the analyzer bound to those decisions;
    # `prepare_pages(pages, workspace) -> notes` reads all pages at once before analyze() (Kraken).


@stage(2, "layout", "2", slots=("layout",), reads=("tesseract", "first_read", "kraken"))
def find_regions(book: Book, environment: RunEnvironment) -> Book:
    analyzers = [a for a in environment.tools.layout if a.kind in environment.profile.allowed and a.is_available()]
    if not analyzers:  # whole page as one region: it will fall back to an image
        pages = [replace(page, regions=[Region(f"p{page.index:04d}-r0", RegionType.UNKNOWN,
                                               Box(0, 0, page.width, page.height), reading_order=0)])
                 for page in book.pages]
        return add_flags(replace(book, pages=pages),
                         Flag(-1, "layout skipped: no layout analyzer chosen; pages kept whole"))
    analyzer, notes = analyzers[0], []
    if hasattr(analyzer, "probe"):  # book-level decisions before the pages
        log.info("layout: probing the book (typeface, languages, models)")
        decisions, notes = analyzer.probe(book, environment.workspace, environment.workers)
        if decisions is not None:
            book = replace(book, decisions=decisions, languages=book.languages or list(decisions.languages))
        analyzer = bind_to_book(analyzer, decisions)
    if hasattr(analyzer, "prepare_pages"):
        notes = notes + analyzer.prepare_pages(book.pages, environment.workspace)
    for note in notes:
        log.info("layout: %s", note)
    page_regions = map_pages(environment.workers, "layout", book.pages,
                             lambda page: analyzer.analyze(page, environment.workspace))
    pages = [replace(page, regions=found) for page, found in zip(book.pages, page_regions)]
    return add_flags(replace(book, pages=pages), *(Flag(-1, note) for note in notes))
