"""Interfaces for the non-recognizer tools each stage needs, and the Toolkit that carries a run's choices.

Every slot starts empty. A stage with an empty slot degrades instead of blocking (see each stage),
except ingest: without a page extractor there is nothing to work on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .backends import Judge, LayoutAnalyzer, Recognizer
from .model import Book, Page, Region
from .typography import TypographyParts
from .workspace import Workspace


@dataclass
class ExtractedPage:
    image: Path  # written inside the workspace
    width: int
    height: int
    dpi: float


class PageExtractor(Protocol):
    """Stage 0: pull each page's scan out of the PDF at native resolution (no resampling)."""

    name: str

    def extract(self, pdf: Path, workspace: Workspace) -> list[ExtractedPage]: ...


class Preprocessor(Protocol):
    """Stage 1: split spreads, deskew, dewarp, crop; write gray and bilevel copies. May return 2 pages for 1."""

    name: str

    def process(self, page: Page, workspace: Workspace) -> list[Page]: ...


class ScriptTagger(Protocol):
    """Stage 3: first estimate of each word's script and typeface (Latn, Latf, Grek, Cyrl, Hebr) from pixels.

    Only a first estimate: the typography loop re-decides every word with the rebuilt fonts as evidence.
    """

    name: str

    def region_script(self, page: Page, region: Region, workspace: Workspace) -> str | None:
        """Before reading: the region's main script, so it reaches a recognizer for it."""

    def tag_words(self, page: Page, region: Region, workspace: Workspace) -> None:
        """After reading: set Word.script on each word from its pixels."""


class StructureAnalyzer(Protocol):
    """Stage 5: headings, paragraphs, footnotes, line-end hyphens, running headers, cross-page joins."""

    name: str

    def analyze(self, book: Book, workspace: Workspace) -> None: ...


class Cropper(Protocol):
    """Stage 6: cut a box out of a page image into a standalone image file."""

    name: str

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], dest: Path, workspace: Workspace) -> Path: ...


@dataclass
class Toolkit:
    page_extractor: PageExtractor | None = None
    preprocessor: Preprocessor | None = None
    layout: list[LayoutAnalyzer] = field(default_factory=list)
    script_tagger: ScriptTagger | None = None
    recognizers: list[Recognizer] = field(default_factory=list)
    judge: Judge | None = None
    typography: TypographyParts | None = None
    structure: StructureAnalyzer | None = None
    cropper: Cropper | None = None


def default_toolkit() -> Toolkit:
    """The tools chosen so far. Empty until the cost/benefit review settles each slot."""
    return Toolkit()
