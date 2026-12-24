"""Sidecars: files that a stage leaves beside its book.json, with what a later stage needs and a book has no place for.

A stage names the sidecars it reads (`@stage(..., sidecars=(DOUBTFUL_BLOCKS,))`). What they hold is then a part of its
input like the book itself: when one changes, the stage runs again.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .workspace import Workspace


@dataclass(frozen=True)
class Sidecar:
    """One such file: the stage that writes it, and its name."""

    stage_number: int
    stage_name: str
    file_name: str

    def find_path(self, workspace: Workspace) -> Path:
        return workspace.make_stage_folder(self.stage_number, self.stage_name) / self.file_name

    def write(self, workspace: Workspace, content: str) -> None:
        path = self.find_path(workspace)
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(path)  # atomic: an interrupted stage never leaves half of it

    def read(self, workspace: Workspace) -> str:
        return self.find_path(workspace).read_text(encoding="utf-8")
