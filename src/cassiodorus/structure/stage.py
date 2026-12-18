"""Stage 5, structure: page furniture (running headers, page numbers) and, later, the book's structure."""

from __future__ import annotations

from ..core.run import RunEnv, add_flag, stage
from ..model import Book


@stage(5, "structure", "1")
def mark_structure(book: Book, env: RunEnv) -> Book:
    if env.tools.structure is None:
        add_flag(book, -1, "structure skipped: no structure analyzer chosen")
        return book
    env.tools.structure.analyze(book, env.workspace)
    return book
