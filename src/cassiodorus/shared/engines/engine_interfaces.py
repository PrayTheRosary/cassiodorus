"""Backend interfaces. Each recognizing job is defined by what it does, not by who does it.

A local tool, our own model on a rented GPU and an external API all implement the same protocol and
return the same RegionRead, so the router can try them in turn and the judge can compare them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, TypeVar, runtime_checkable

from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Decisions, Line, Notation, Page, Provenance, Region, RegionType, Word

T = TypeVar("T")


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

    def is_available(self) -> bool: ...

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]: ...

    # Optional, for analyzers that decide how the book is read:
    # `probe(book, workspace, workers) -> (Decisions | None, notes)` runs once before the pages (typeface,
    #   languages, models); the notes become report flags;
    # `bind_to_book(decisions) -> analyzer` the analyzer bound to those decisions;
    # `prepare_pages(pages, workspace) -> notes` reads all pages at once before analyze() (Kraken).


@runtime_checkable
class Recognizer(Protocol):
    """Stage 3: read one region. Text recognizers must return a box and confidence per glyph."""

    name: str
    kind: BackendKind
    region_types: frozenset[RegionType]
    scripts: frozenset[str]  # ISO 15924 codes; empty = any (notation recognizers)

    def is_available(self) -> bool: ...

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead: ...

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        """Read these words again as `script`: one Word back per word given, same order and boxes."""

    # Optional: `bind_to_book(decisions) -> recognizer`, the recognizer bound to the book probe's decisions;
    # `read_alone(page, image, area, name, workspace) -> list[Line]`, the words in a gray image (an array) of the one
    #   line of print that stands in an area of the page, for print that was left out (first_read/unclaimed_print.py);
    # `read_entry(image, x, y, block=False) -> list[list[Line]]`, several readings of a table's entry, from a gray image
    #   whose corner is at x, y on the page; block: one reading of an entry of several lines
    # (first_read/table_reading.py).


@runtime_checkable
class PageReader(Protocol):
    """A second reader of lines that are already found and read: it sees the page and returns text only, no places."""

    name: str
    kind: BackendKind

    def is_available(self) -> bool: ...

    def reads(self, languages: list[str]) -> bool: ...

    def read_lines(self, page: Page, lines: list[Line], languages: list[str], workspace: Workspace,
                   threads: int = 1) -> dict[str, tuple[str, list[float]]]:
        """Line id -> its text and a confidence for each character of it."""

    def close(self) -> None:
        """Lets go of what it holds, such as a graphics card; the next read_lines takes it again."""


@runtime_checkable
class Judge(Protocol):
    """Render a read and compare it with the scan; 0..1, higher = closer. Settles backend disagreements."""

    def score(self, page: Page, region: Region, read: RegionRead, workspace: Workspace) -> float: ...


def bind_to_book(tool: T, decisions: Decisions | None) -> T:
    """The tool bound to the book probe's decisions (script, languages, models); tools that do not read
    with them are returned as they are."""
    bind = getattr(tool, "bind_to_book", None)
    return bind(decisions) if bind is not None else tool
