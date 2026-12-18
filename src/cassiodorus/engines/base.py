"""Backend interfaces. Each recognizing job is defined by what it does, not by who does it.

A local tool, our own model on a rented GPU and an external API all implement the same protocol and
return the same RegionRead, so the router can try them in turn and the judge can compare them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..core.config import BackendKind
from ..model import Line, Notation, Page, Provenance, Region, RegionType, Word
from ..core.workspace import Workspace


@dataclass
class RegionRead:
    region_id: str
    confidence: float  # 0..1, the backend's own estimate
    provenance: Provenance
    lines: list[Line] = field(default_factory=list)  # text regions: with word and glyph boxes
    notation: Notation | None = None  # math, music, chant regions


@runtime_checkable
class LayoutAnalyzer(Protocol):
    """Stage 2: find regions, their types and reading order on a preprocessed page."""

    name: str
    kind: BackendKind

    def available(self) -> bool: ...

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]: ...

    # Optional: `prepare(book, workspace) -> list[str]` runs once before the pages, for book-level
    # decisions (typeface, language, model); the strings it returns become report flags.


@runtime_checkable
class Recognizer(Protocol):
    """Stage 3: read one region. Text recognizers must return a box and confidence per glyph."""

    name: str
    kind: BackendKind
    region_types: frozenset[RegionType]
    scripts: frozenset[str]  # ISO 15924 codes; empty = any (notation recognizers)

    def available(self) -> bool: ...

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead: ...

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        """Read these words again as `script`: one Word back per word given, same order and boxes."""


@runtime_checkable
class Judge(Protocol):
    """Render a read and compare it with the scan; 0..1, higher = closer. Settles backend disagreements."""

    def score(self, page: Page, region: Region, read: RegionRead, workspace: Workspace) -> float: ...
