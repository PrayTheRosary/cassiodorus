"""Running a stage: the result cache, the --from/--to range, the network guard, timing and logs.

A stage is a function `(book, env) -> book` decorated with `@stage(number, name, version, ...)`.
pipeline.py calls the stages in order, each on the previous one's result. What passes between them is a BookReference:
a stage's output file, with the book itself when it was just made. A stage whose cached output was made from the same
input (the book, and the sidecars it reads) under the same key is not run and its output is not loaded: the next stage
gets the file, and loads it only if it has to run. A stage's key: the profile, the stage's version, the code it can
run (core/code_fingerprint.py), the tools in the slots it uses with their setup and models (core/tool_identity.py),
and the settings sections it reads.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from cassiodorus.shared.model import Book, Flag, dump_book, load_book
from .run_profiles import Profile
from .code_fingerprint import hash_stage_code
from .tool_identity import describe
from .memory_guard import read_peak_memory_bytes, reset_peak_memory
from .network_guard import block_network
from .stage_sidecar import Sidecar
from .workspace import StageManifest, Workspace, hash_file, hash_source

if TYPE_CHECKING:
    from cassiodorus.toolkit import Toolkit

log = logging.getLogger(__name__)


class MissingTool(RuntimeError):
    """A stage cannot run: a program it needs is not installed."""


@dataclass(frozen=True)
class RunEnvironment:
    """What every stage may use besides the book: the work folder, the run profile, the tools."""

    workspace: Workspace
    profile: Profile
    tools: Toolkit
    workers: int = 1  # pages read at once in the page-by-page stages (threads: the tools run outside Python)


@dataclass
class StageOutcome:
    number: int
    name: str
    status: str  # "ran" | "cached" | "blocked" | "outdated": kept by --from, though other code or settings made it
    detail: str = ""


@dataclass
class Run:
    """One run's range and cache key, and what each stage did."""

    workspace: Workspace
    first: int
    last: int
    force: bool = False
    outcomes: list[StageOutcome] = field(default_factory=list)

    @property
    def is_blocked(self) -> bool:
        return any(o.status == "blocked" for o in self.outcomes)

    def start(self) -> BookReference:
        """The empty book stage 0 starts from, identified by the source's hash."""
        workspace = self.workspace

        def make_empty_book() -> Book:
            source_hash = hash_source(workspace.source)
            return Book(id=source_hash[:16], source_pdf=workspace.to_relative(workspace.source),
                        source_sha256=source_hash)

        return BookReference(self, None, make=make_empty_book, hasher=lambda: hash_source(workspace.source))


@dataclass
class BookReference:
    """A stage's result as the next stage receives it: its file, its book if in memory, or neither
    (the stage was outside the run's range and has no output yet)."""

    run: Run
    path: Path | None
    book: Book | None = None
    make: Callable[[], Book] | None = None  # builds the book when there is no file (stage 0's input)
    hasher: Callable[[], str] | None = None

    @property
    def missing(self) -> bool:
        return self.path is None and self.book is None and self.make is None

    def compute_hash(self) -> str:
        return self.hasher() if self.hasher else hash_file(self.path)

    def load(self) -> Book:
        if self.book is None:
            self.book = self.make() if self.make else load_book(self.path)
        return self.book


def stage(number: int, name: str, version: str, slots: tuple[str, ...] = (), reads: tuple[str, ...] = (),
          sidecars: tuple[Sidecar, ...] = ()):
    """Make `fn(book, env) -> book` a pipeline stage taking and returning a BookReference. slots: the toolkit
    slots it uses; reads: the settings sections it reads; sidecars: the files of earlier stages it reads. Bump
    `version` when the stage's behaviour changes in a way its key does not see (a new version of an outside
    program, say)."""

    def wrap(stage_function: Callable[[Book, RunEnvironment], Book]) -> Callable[[BookReference,
                                                                                  RunEnvironment], BookReference]:
        package = stage_function.__module__.split(".")[2]  # cassiodorus.stages.<package>.stage

        def build_key(environment: RunEnvironment) -> str:
            return "|".join((describe(environment.profile),
                             hash_stage_code(package, environment.tools.list_modules(slots)),
                             environment.tools.describe(slots), environment.tools.settings.describe(reads)))

        @functools.wraps(stage_function)
        def run_stage(previous: BookReference, environment: RunEnvironment) -> BookReference:
            run, workspace = previous.run, environment.workspace
            book_path = workspace.make_stage_folder(number, name) / "book.json"
            if run.is_blocked or number > run.last:
                return previous
            if number < run.first:
                kept_manifest = workspace.read_manifest(number, name)
                if kept_manifest is not None and kept_manifest.profile != build_key(environment):
                    run.outcomes.append(StageOutcome(number, name, "outdated",
                                                     "kept, but made by other code, tools or settings"))
                    log.warning("stage %d %s: kept, but other code, tools or settings made it", number, name)
                return BookReference(run, book_path if book_path.exists() else None)

            def block(detail: str) -> BookReference:
                run.outcomes.append(StageOutcome(number, name, "blocked", detail))
                log.warning("stage %d %s blocked: %s", number, name, detail)
                return previous

            if previous.missing:
                return block(f"stage {number} needs stage {number - 1}'s output; run from an earlier stage")
            missing_sidecar = next((s for s in sidecars if not s.find_path(workspace).exists()), None)
            if missing_sidecar is not None:
                return block(f"stage {number} needs {missing_sidecar.file_name} of stage "
                             f"{missing_sidecar.stage_number} {missing_sidecar.stage_name}; run from that stage "
                             "(--force if it counts as unchanged)")
            input_hash = _hash_input(previous, [s.find_path(workspace) for s in sidecars])
            stage_key = build_key(environment)
            wanted_manifest = StageManifest(name, version, input_hash, stage_key, "")
            cached_manifest = workspace.read_manifest(number, name)
            if (not run.force and cached_manifest is not None and cached_manifest.matches(wanted_manifest)
                and book_path.exists()):
                run.outcomes.append(StageOutcome(number, name, "cached"))
                log.info("stage %d %s: unchanged, cached result reused", number, name)
                return BookReference(run, book_path)
            book = previous.load()
            log.info("stage %d %s: running%s", number, name, f" on {len(book.pages)} pages" if book.pages else "")
            network_guard = block_network() if not environment.profile.can_use_network else contextlib.nullcontext()
            reset_peak_memory()
            start = time.monotonic()
            try:
                with network_guard:
                    book = stage_function(book, environment)
            except MissingTool as e:
                return block(str(e))
            cost = f"{time.monotonic() - start:.1f} s, peak memory {read_peak_memory_bytes() / 2**30:.1f} GB"
            log.info("stage %d %s: done in %s", number, name, cost)
            dump_book(book, book_path)
            workspace.write_manifest(number, name, StageManifest(name, version, input_hash, stage_key,
                                                                 hash_file(book_path)))
            run.outcomes.append(StageOutcome(number, name, "ran", cost))
            return BookReference(run, book_path, book)

        run_stage.number, run_stage.name, run_stage.version = number, name, version
        run_stage.slots, run_stage.reads = slots, reads
        return run_stage

    return wrap


def add_flags(book: Book, *flags: Flag) -> Book:
    """The book with these flags added after its own."""
    for flag in flags:
        log.debug("flag p%s %s: %s", flag.page, flag.region_id, flag.reason)
    return replace(book, flags=[*book.flags, *flags])


def _hash_input(previous: BookReference, sidecar_paths: list[Path]) -> str:
    """The hash of what a stage is given: the book, and the sidecars it reads."""
    if not sidecar_paths:
        return previous.compute_hash()
    hashes = [previous.compute_hash(), *(hash_file(path) for path in sidecar_paths)]
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()
