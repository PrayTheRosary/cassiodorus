"""Stand-in tools for tests, which implement the engines' interfaces without looking at pixels, and blank scans."""

from __future__ import annotations

import socket
from pathlib import Path

from PIL import Image

from cassiodorus.shared.engines.engine_interfaces import RegionRead
from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.model import Baseline, Box, Glyph, Line, LineEnd, Page, Provenance, Region, RegionType, Word
from cassiodorus.shared.core.workspace import Workspace


def make_line(line_id: str, words: list[str], x: int, y: int, end: LineEnd = LineEnd.NONE) -> Line:
    out, cx = [], x
    for text in words:
        w = 40 * len(text)
        glyphs = [Glyph(ch, Box(cx + 40 * i, y, 40, 60)) for i, ch in enumerate(text)]
        out.append(Word(text, Box(cx, y, w, 60), 0.95, None, glyphs))
        cx += w + 30
    return Line(line_id, Box(x, y, cx - 30 - x, 60), out, Baseline(((x, y + 48), (cx - 30, y + 48))), line_end=end)


def write_scans(folder: Path, page_count: int = 1) -> Path:
    """A folder of blank scans, as a source of pages on which the stand-in tools find and read text."""
    folder.mkdir()
    for page_idx in range(page_count):
        Image.new("L", (2400, 3600), 255).save(folder / f"{page_idx}.png", dpi=(400, 400))
    return folder


class FakeLayout:
    name, kind = "fake-layout", BackendKind.LOCAL

    def is_available(self) -> bool:
        return True

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        p = page.index
        return [
            Region(f"p{p}-body", RegionType.TEXT, Box(200, 300, 2000, 400), reading_order=0, script="Latn"),
            Region(f"p{p}-greek", RegionType.TEXT, Box(200, 800, 2000, 100), reading_order=1, script="Grek"),
            Region(f"p{p}-fig", RegionType.FIGURE, Box(200, 1000, 1000, 800), reading_order=2),
        ]


class FakeRecognizer:
    """Reads every region as the same two lines, or as `lines` when given; rereads words via `rereads`."""

    def __init__(self, name: str, kind: BackendKind, confidence: float, network: bool = False,
                 scripts: frozenset[str] = frozenset({"Latn"}), lines: list[list[str]] | None = None,
                 rereads: dict[str, str] | None = None):
        self.name, self.kind, self.confidence, self.network = name, kind, confidence, network
        self.region_types = frozenset({RegionType.TEXT})
        self.scripts = scripts
        self.lines, self.rereads = lines, rereads or {}
        self.calls = 0
        self.reread_calls: list[tuple[str, list[str]]] = []

    def is_available(self) -> bool:
        return True

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        self.calls += 1
        if self.network:
            socket.create_connection(("example.org", 443), timeout=1)
        if self.lines is not None:
            lines = [make_line(f"{region.id}-l{i}", words, 200, 300 + 100 * i) for i, words in enumerate(self.lines)]
        else:
            lines = [make_line(f"{region.id}-l0", ["Ancient", "pre-"], 200, 300, LineEnd.WORD_BREAK),
                     make_line(f"{region.id}-l1", ["ſervation", "&", "ẞ", "résumé"], 200, 400)]
        return RegionRead(region.id, self.confidence, Provenance("first_read", self.name), lines=lines)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        self.reread_calls.append((script, [w.text for w in words]))
        return [Word(self.rereads.get(w.text, w.text), w.box, self.confidence, w.style_id, w.glyphs) for w in words]
