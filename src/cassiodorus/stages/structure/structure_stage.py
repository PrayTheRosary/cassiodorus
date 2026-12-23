"""Stage 5, structure: page furniture (running headers, page numbers) and, later, the book's structure."""

from __future__ import annotations

from cassiodorus.shared.core.stage_runner import RunEnv, stage, with_flags
from cassiodorus.shared.model import Book, Flag


@stage(5, "structure", "2", slots=("structure",))
def mark_structure(book: Book, env: RunEnv) -> Book:
    if env.tools.structure is None:
        return with_flags(book, Flag(-1, "structure skipped: no structure analyzer chosen"))
    return env.tools.structure.analyze(book, env.workspace)
