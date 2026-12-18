"""Run the stages in order, resuming from cached stage outputs.

A stage is skipped when its manifest shows the same input (hash of the previous stage's book.json),
the same stage version and the same profile. Under a profile without network access, every stage
runs inside the network guard.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

from .config import Profile
from .model import Book, dump_book, load_book
from .netguard import no_network
from .stages import STAGES, Context, MissingTool, Stage
from .tools import Toolkit
from .workspace import StageManifest, Workspace, create_workspace, sha256_file, sha256_source


@dataclass
class StageOutcome:
    number: int
    name: str
    status: str  # "ran" | "cached" | "blocked"
    detail: str = ""


def _book_path(ws: Workspace, stage: Stage) -> Path:
    return ws.stage_dir(stage.number, stage.name) / "book.json"


def _input(ws: Workspace, index: int) -> tuple[Book, str]:
    """The book a stage starts from, and the hash that identifies it."""
    if index == 0:
        source_hash = sha256_source(ws.source)
        return Book(id=source_hash[:16], source_pdf=ws.rel(ws.source), source_sha256=source_hash), source_hash
    prev = _book_path(ws, STAGES[index - 1])
    if not prev.exists():
        raise MissingTool(f"stage {index} needs stage {index - 1}'s output; run from an earlier stage")
    return load_book(prev), sha256_file(prev)


def run_pipeline(source: Path, work_dir: Path, profile: Profile, tools: Toolkit,
                 first: int = 0, last: int = len(STAGES) - 1, force: bool = False) -> list[StageOutcome]:
    ws = create_workspace(work_dir, source)
    outcomes: list[StageOutcome] = []
    for index in range(first, last + 1):
        stage = STAGES[index]
        try:
            book, input_hash = _input(ws, index)
        except MissingTool as e:
            outcomes.append(StageOutcome(stage.number, stage.name, "blocked", str(e)))
            break
        wanted = StageManifest(stage.name, stage.version, input_hash, profile.name, "")
        cached = ws.read_manifest(stage.number, stage.name)
        out_path = _book_path(ws, stage)
        if not force and cached is not None and cached.matches(wanted) and out_path.exists():
            outcomes.append(StageOutcome(stage.number, stage.name, "cached"))
            continue
        guard = no_network() if not profile.allow_network else contextlib.nullcontext()
        try:
            with guard:
                stage.run(Context(book, ws, profile, tools))
        except MissingTool as e:
            outcomes.append(StageOutcome(stage.number, stage.name, "blocked", str(e)))
            break
        dump_book(book, out_path)
        ws.write_manifest(stage.number, stage.name, StageManifest(
            stage.name, stage.version, input_hash, profile.name, sha256_file(out_path)))
        outcomes.append(StageOutcome(stage.number, stage.name, "ran"))
    return outcomes
