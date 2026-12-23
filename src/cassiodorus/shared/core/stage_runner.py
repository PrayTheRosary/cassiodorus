"""Running a stage: the result cache, the --from/--to range, the network guard, timing and logs.

A stage is a function `(book, env) -> book` decorated with `@stage(number, name, version, ...)`.
pipeline.py calls the stages in order, each on the previous one's result. What passes between them is a
BookRef: a stage's output file, with the book itself when it was just made. A stage whose cached output
was made from the same input under the same key is not run and its output is not loaded: the next stage
gets the file, and loads it only if it has to run. A stage's key: the profile, the stage's version, the
code it can run (core/code_fingerprint.py), the tools in the slots it uses with their setup and models
(core/tool_identity.py), and the settings sections it reads.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from cassiodorus.shared.model import Book, Flag, dump_book, load_book
from .run_profiles import Profile
from .code_fingerprint import stage_code
from .tool_identity import describe
from .memory_guard import peak_bytes, reset_peak
from .network_guard import no_network
from .workspace import StageManifest, Workspace, sha256_file, sha256_source

if TYPE_CHECKING:
    from cassiodorus.toolkit import Toolkit

log = logging.getLogger(__name__)


class MissingTool(RuntimeError):
    """A stage cannot run: a tool it needs is not chosen, or its input is missing."""


@dataclass(frozen=True)
class RunEnv:
    """What every stage may use besides the book: the work folder, the run profile, the tools."""

    workspace: Workspace
    profile: Profile
    tools: Toolkit
    workers: int = 1  # pages read at once in the page-by-page stages (threads: the tools run outside Python)


@dataclass
class StageOutcome:
    number: int
    name: str
    status: str  # "ran" | "cached" | "blocked"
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
    def blocked(self) -> bool:
        return any(o.status == "blocked" for o in self.outcomes)

    def start(self) -> BookRef:
        """The empty book stage 0 starts from, identified by the source's hash."""
        ws = self.workspace

        def empty() -> Book:
            source_hash = sha256_source(ws.source)
            return Book(id=source_hash[:16], source_pdf=ws.rel(ws.source), source_sha256=source_hash)

        return BookRef(self, None, make=empty, hasher=lambda: sha256_source(ws.source))


@dataclass
class BookRef:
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

    def hash(self) -> str:
        return self.hasher() if self.hasher else sha256_file(self.path)

    def load(self) -> Book:
        if self.book is None:
            self.book = self.make() if self.make else load_book(self.path)
        return self.book


def with_flags(book: Book, *flags: Flag) -> Book:
    """The book with these flags added after its own."""
    for f in flags:
        log.debug("flag p%s %s: %s", f.page, f.region_id, f.reason)
    return replace(book, flags=[*book.flags, *flags])


def stage(number: int, name: str, version: str, slots: tuple[str, ...] = (), reads: tuple[str, ...] = ()):
    """Make `fn(book, env) -> book` a pipeline stage taking and returning a BookRef. slots: the toolkit
    slots it uses; reads: the settings sections it reads. Bump `version` when the stage's behaviour
    changes in a way its key does not see (a new version of an outside program, say)."""

    def wrap(fn: Callable[[Book, RunEnv], Book]) -> Callable[[BookRef, RunEnv], BookRef]:
        package = fn.__module__.split(".")[2]  # cassiodorus.stages.<package>.stage

        def key(env: RunEnv) -> str:
            return "|".join((describe(env.profile), stage_code(package, env.tools.modules(slots)), env.tools.describe(slots),
                             env.tools.settings.describe(reads)))

        @functools.wraps(fn)
        def run_stage(src: BookRef, env: RunEnv) -> BookRef:
            run, ws = src.run, env.workspace
            out = ws.stage_dir(number, name) / "book.json"
            if run.blocked or number > run.last:
                return src
            if number < run.first:
                return BookRef(run, out if out.exists() else None)

            def block(detail: str) -> BookRef:
                run.outcomes.append(StageOutcome(number, name, "blocked", detail))
                log.warning("stage %d %s blocked: %s", number, name, detail)
                return src

            if src.missing:
                return block(f"stage {number} needs stage {number - 1}'s output; run from an earlier stage")
            input_hash = src.hash()
            stage_key = key(env)
            wanted = StageManifest(name, version, input_hash, stage_key, "")
            cached = ws.read_manifest(number, name)
            if not run.force and cached is not None and cached.matches(wanted) and out.exists():
                run.outcomes.append(StageOutcome(number, name, "cached"))
                log.info("stage %d %s: unchanged, cached result reused", number, name)
                return BookRef(run, out)
            book = src.load()
            log.info("stage %d %s: running%s", number, name, f" on {len(book.pages)} pages" if book.pages else "")
            guard = no_network() if not env.profile.allow_network else contextlib.nullcontext()
            reset_peak()
            start = time.monotonic()
            try:
                with guard:
                    book = fn(book, env)
            except MissingTool as e:
                return block(str(e))
            cost = f"{time.monotonic() - start:.1f} s, peak memory {peak_bytes() / 2**30:.1f} GB"
            log.info("stage %d %s: done in %s", number, name, cost)
            dump_book(book, out)
            ws.write_manifest(number, name, StageManifest(name, version, input_hash, stage_key, sha256_file(out)))
            run.outcomes.append(StageOutcome(number, name, "ran", cost))
            return BookRef(run, out, book)

        run_stage.number, run_stage.name, run_stage.version = number, name, version
        run_stage.slots, run_stage.reads = slots, reads
        return run_stage

    return wrap
