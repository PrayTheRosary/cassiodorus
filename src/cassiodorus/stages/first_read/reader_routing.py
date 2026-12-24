"""Choose which backends read a region, in which order, and which answer wins.

Order: local, then rented GPU, then API, limited to what the profile allows. The next backend is
tried only while the best confidence is under the profile's escalation threshold. Of several answers
the most confident one wins. If it is still under the fallback threshold, the router returns None and
the caller keeps the region as an image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from cassiodorus.shared.core.run_profiles import BackendKind, Profile
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import RegionRead
from cassiodorus.shared.model import Page, Region, RegionType, Word

_BACKEND_ORDER = {BackendKind.LOCAL: 0, BackendKind.GPU: 1, BackendKind.API: 2}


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


@dataclass
class RoutedRead:
    read: RegionRead
    tried: list[str]


@dataclass
class RoutedWords:
    words: list[Word]
    backend: str
    tried: list[str]


class Router:
    def __init__(self, recognizers: list[Recognizer], profile: Profile):
        self.recognizers = recognizers
        self.profile = profile

    def list_candidates(self, region: Region, script: str | None = None) -> list[Recognizer]:
        """Recognizers allowed by the profile that read this region type in `script` (default: the region's)."""
        wanted_script = script or region.script
        region_type = region.type if script is None else RegionType.TEXT
        allowed = [r for r in self.recognizers
                   if r.kind in self.profile.allowed
                   and region_type in r.region_types
                   and (not r.scripts or wanted_script is None or wanted_script in r.scripts)
                   and r.is_available()]
        return sorted(allowed, key=lambda r: _BACKEND_ORDER[r.kind])

    def can_read_script(self, backend: str, script: str) -> bool:
        """Whether the named backend reads `script`; unknown backends and script-agnostic ones count as yes."""
        recognizer = next((r for r in self.recognizers if r.name == backend), None)
        return recognizer is None or not recognizer.scripts or script in recognizer.scripts

    def read(self, page: Page, region: Region, workspace: Workspace,
             min_confidence: float | None = None) -> RoutedRead | None:
        """The best answer, or None when its confidence is under min_confidence (default: the fallback threshold)."""
        reads: list[RegionRead] = []
        tried: list[str] = []
        for recognizer in self.list_candidates(region):
            tried.append(recognizer.name)
            reads.append(recognizer.recognize(page, region, workspace))
            if max(r.confidence for r in reads) >= self.profile.escalate_below:
                break
        if not reads:
            return None
        best = max(reads, key=lambda r: r.confidence)
        if best.confidence < (self.profile.fallback_below if min_confidence is None else min_confidence):
            return None
        return RoutedRead(best, tried)

    def reread(self, page: Page, region: Region, words: list[Word], script: str,
               workspace: Workspace) -> RoutedWords | None:
        """Read words again in `script`, escalating like read(); None when no allowed backend reads it well."""
        best: RoutedWords | None = None
        tried: list[str] = []
        for recognizer in self.list_candidates(region, script):
            tried.append(recognizer.name)
            new_words = recognizer.reread(page, region, words, script, workspace)
            if best is None or _average_confidence(new_words) > _average_confidence(best.words):
                best = RoutedWords(new_words, recognizer.name, tried)
            if _average_confidence(new_words) >= self.profile.escalate_below:
                break
        if best is None or _average_confidence(best.words) < self.profile.fallback_below:
            return None
        best.tried = tried
        return best


def _average_confidence(words: list[Word]) -> float:
    return sum(w.confidence for w in words) / len(words) if words else 0.0
