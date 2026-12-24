"""Stand-in tools for tests: they implement the interfaces without touching pixels."""

from __future__ import annotations

import shutil
from dataclasses import replace
import socket
from pathlib import Path

from cassiodorus.shared.engines.engine_interfaces import RegionRead
from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.model import Baseline, Box, Glyph, Line, LineEnd, Page, Provenance, Region, RegionType, Word
from cassiodorus.stages.ingest.page_sources import ExtractedPage
from cassiodorus.shared.core.workspace import Workspace


def make_line(line_id: str, words: list[str], x: int, y: int, end: LineEnd = LineEnd.NONE) -> Line:
    out, cx = [], x
    for text in words:
        w = 40 * len(text)
        glyphs = [Glyph(ch, Box(cx + 40 * i, y, 40, 60)) for i, ch in enumerate(text)]
        out.append(Word(text, Box(cx, y, w, 60), 0.95, None, glyphs))
        cx += w + 30
    return Line(line_id, Box(x, y, cx - 30 - x, 60), out, Baseline(((x, y + 48), (cx - 30, y + 48))), line_end=end)


class FakeExtractor:
    name = "fake-extractor"

    def __init__(self, pages: int = 2):
        self.pages = pages

    def extract(self, pdf: Path, workspace: Workspace, workers: int = 1) -> list[ExtractedPage]:
        out = []
        for i in range(self.pages):
            p = workspace.make_page_folder(i) / "master.png"
            p.write_bytes(b"not really an image")
            out.append(ExtractedPage(p, 2400, 3600, 400.0))
        return out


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


class FakeTagger:
    """Labels words by their text, from a fixed table."""

    name = "fake-tagger"

    def __init__(self, scripts: dict[str, str]):
        self.scripts = scripts

    def region_script(self, page: Page, region: Region, workspace: Workspace) -> str | None:
        return None

    def tag_words(self, page: Page, region: Region, workspace: Workspace) -> Region:
        lines = [replace(line, words=[replace(w, script=self.scripts.get(w.text, w.script)) for w in line.words])
                 for line in region.lines]
        return replace(region, lines=lines)


class FakeCropper:
    name = "fake-cropper"

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], destination: Path, workspace: Workspace,
             print_only: bool = False, ink_only: bool = False) -> Path:
        shutil.copyfile(workspace.to_absolute(page.images.master), destination)
        return destination

    def clear(self, layer: Path, boxes: list[Box], destination: Path) -> Path | None:
        shutil.copyfile(layer, destination)
        return destination

    def color_layer(self, page: Page, layer: Path, box_xywh: tuple[int, int, int, int], destination: Path,
                    workspace: Workspace) -> Path | None:
        return None
