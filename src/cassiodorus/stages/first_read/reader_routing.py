"""Choose which backends read a region, in which order, and which answer wins.

Order: local, then rented GPU, then API, limited to what the profile allows. The next backend is
tried only while the best confidence is under the profile's escalation threshold. When several
answers exist and a judge is available, the judge's render-and-compare score decides. If the best
answer is still under the fallback threshold, the router returns None and the caller keeps the
region as an image.
"""

from __future__ import annotations

from dataclasses import dataclass

from cassiodorus.shared.core.run_profiles import BackendKind, Profile
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import Judge, RegionRead, Recognizer
from cassiodorus.shared.model import Page, Region, RegionType, Word

_ORDER = {BackendKind.LOCAL: 0, BackendKind.GPU: 1, BackendKind.API: 2}


@dataclass
class RoutedRead:
    read: RegionRead
    tried: list[str]
    judged: bool


@dataclass
class RoutedWords:
    words: list[Word]
    backend: str
    tried: list[str]


def _mean_confidence(words: list[Word]) -> float:
    return sum(w.confidence for w in words) / len(words) if words else 0.0


class Router:
    def __init__(self, recognizers: list[Recognizer], profile: Profile, judge: Judge | None = None):
        self.recognizers = recognizers
        self.profile = profile
        self.judge = judge

    def candidates(self, region: Region, script: str | None = None) -> list[Recognizer]:
        """Recognizers allowed by the profile that read this region type in `script` (default: the region's)."""
        wanted = script or region.script
        region_type = region.type if script is None else RegionType.TEXT
        ok = [r for r in self.recognizers
              if r.kind in self.profile.allowed
              and region_type in r.region_types
              and (not r.scripts or wanted is None or wanted in r.scripts)
              and r.available()]
        return sorted(ok, key=lambda r: _ORDER[r.kind])

    def reads_script(self, backend: str, script: str) -> bool:
        """Whether the named backend reads `script`; unknown backends and script-agnostic ones count as yes."""
        rec = next((r for r in self.recognizers if r.name == backend), None)
        return rec is None or not rec.scripts or script in rec.scripts

    def read(self, page: Page, region: Region, workspace: Workspace, at_least: float | None = None) -> RoutedRead | None:
        """The best answer, or None when its confidence is under at_least (default: the fallback threshold)."""
        reads: list[RegionRead] = []
        tried: list[str] = []
        for rec in self.candidates(region):
            tried.append(rec.name)
            reads.append(rec.recognize(page, region, workspace))
            if max(r.confidence for r in reads) >= self.profile.escalate_below:
                break
        if not reads:
            return None
        judged = self.judge is not None and len(reads) > 1
        if judged:
            best = max(reads, key=lambda r: self.judge.score(page, region, r, workspace))
        else:
            best = max(reads, key=lambda r: r.confidence)
        if best.confidence < (self.profile.fallback_below if at_least is None else at_least):
            return None
        return RoutedRead(best, tried, judged)

    def reread(self, page: Page, region: Region, words: list[Word], script: str,
               workspace: Workspace) -> RoutedWords | None:
        """Read words again in `script`, escalating like read(); None when no allowed backend reads it well."""
        best: RoutedWords | None = None
        tried: list[str] = []
        for rec in self.candidates(region, script):
            tried.append(rec.name)
            got = rec.reread(page, region, words, script, workspace)
            if best is None or _mean_confidence(got) > _mean_confidence(best.words):
                best = RoutedWords(got, rec.name, tried)
            if _mean_confidence(got) >= self.profile.escalate_below:
                break
        if best is None or _mean_confidence(best.words) < self.profile.fallback_below:
            return None
        best.tried = tried
        return best
