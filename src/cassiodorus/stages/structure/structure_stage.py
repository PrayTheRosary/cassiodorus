"""Stage 5, structure: page furniture (running headers, page numbers) and, later, the book's structure."""

from __future__ import annotations

from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import Book, Flag
from .page_furniture import arrange_regions


@stage(5, "structure", "2", reads=("structure",))
def mark_structure(book: Book, environment: RunEnvironment) -> Book:
    if environment.tools.settings.get("structure.enabled", "1") != "1":
        return add_flags(book, Flag(-1, "structure skipped (structure.enabled=0)"))
    return arrange_regions(book)
