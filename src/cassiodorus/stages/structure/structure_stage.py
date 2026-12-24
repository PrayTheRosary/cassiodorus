"""Stage 5, structure: page furniture (running headers, page numbers) and, later, the book's structure."""

from __future__ import annotations

from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import Book, Flag


@stage(5, "structure", "2", slots=("structure",))
def mark_structure(book: Book, environment: RunEnvironment) -> Book:
    if environment.tools.structure is None:
        return add_flags(book, Flag(-1, "structure skipped: no structure analyzer chosen"))
    return environment.tools.structure.analyze(book, environment.workspace)
