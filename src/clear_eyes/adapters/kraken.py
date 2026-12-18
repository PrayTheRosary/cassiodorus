"""Layout and recognition with Kraken (baseline segmentation + a recognition model), on the GPU if present.

Kraken runs as a separate program from its own environment (.venv-kraken: Python 3.12, PyTorch for
ROCm), like Tesseract. Loading a model and the GPU takes seconds, so the whole book is read in one
Kraken run during prepare(); analyze() and recognize() then only parse that run's ALTO files.

The typeface comes from the Tesseract book probe (the same session), which picks the Kraken model:
KRAKEN_MODELS maps a script to a model file under models/kraken/.
"""

from __future__ import annotations

import os
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from ..backends.base import RegionRead
from ..config import BackendKind
from ..model import Baseline, Book, Box, Glyph, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from ..workspace import Workspace
from .tesseract import TesseractLayout, TesseractSession

KRAKEN = Path(__file__).resolve().parents[3] / ".venv-kraken" / "bin" / "kraken"
MODELS = Path(__file__).resolve().parents[3] / "models" / "kraken"
KRAKEN_MODELS = {"Latn": "catmus-print-large.mlmodel", "Latf": "austriannewspapers.mlmodel"}
ALTO = "{http://www.loc.gov/standards/alto/ns-v4#}"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _box(el: ET.Element) -> Box:
    return Box(int(float(el.get("HPOS", 0))), int(float(el.get("VPOS", 0))),
               max(int(float(el.get("WIDTH", 1))), 1), max(int(float(el.get("HEIGHT", 1))), 1))


def _baseline(el: ET.Element) -> Baseline | None:
    nums = [int(float(v)) for v in (el.get("BASELINE") or "").replace(",", " ").split()]
    pts = tuple(zip(nums[0::2], nums[1::2]))
    return Baseline(pts) if len(pts) >= 2 else None


def _line(el: ET.Element, line_id: str) -> Line | None:
    words = []
    for s in el.iter(f"{ALTO}String"):
        glyphs = [Glyph(_nfc(g.get("CONTENT", "")), _box(g), float(g.get("GC", 1.0)))
                  for g in s.iter(f"{ALTO}Glyph") if g.get("CONTENT")]
        text = _nfc(s.get("CONTENT", ""))
        if text.strip():
            words.append(Word(text, _box(s), float(s.get("WC", 1.0)), glyphs=glyphs))
    return Line(line_id, _box(el), words, _baseline(el)) if words else None


def parse_alto(path: Path, prefix: str) -> list[tuple[Box, list[Line]]]:
    """Text blocks in Kraken's reading order: (box, lines). Lines outside any block form their own block."""
    root = ET.parse(path).getroot()
    blocks = []
    space = root.find(f".//{ALTO}PrintSpace")
    if space is None:
        return blocks
    for b, child in enumerate(space):
        tag = child.tag.removeprefix(ALTO)
        line_els = list(child.iter(f"{ALTO}TextLine")) if tag == "TextBlock" else (
            [child] if tag == "TextLine" else [])
        lines = [ln for ln in (_line(el, f"{prefix}-b{b}-l{i}") for i, el in enumerate(line_els)) if ln]
        if lines:
            box = _box(child) if tag == "TextBlock" else lines[0].box
            blocks.append((box, lines))
    return blocks


def _mean_confidence(lines: list[Line]) -> float:
    chars = [(len(w.text), w.confidence) for ln in lines for w in ln.words]
    total = sum(n for n, _ in chars)
    return sum(n * c for n, c in chars) / total if total else 0.0


class KrakenLayout:
    """Tesseract's book probe for the typeface, then Kraken segmentation and recognition of every page."""

    kind = BackendKind.LOCAL
    name = "kraken-layout"

    def __init__(self, session: TesseractSession, device: str = "cuda:0"):
        self.session, self.device = session, device
        self.probe = TesseractLayout(session)
        self.page_reads: dict[str, dict[str, list[Line]]] = {}
        self.model = ""

    def available(self) -> bool:
        return KRAKEN.exists()

    def _alto(self, page: Page, workspace: Workspace) -> Path:
        return workspace.page_dir(page.index) / f"kraken-{Path(self.model).stem}.xml"

    def prepare(self, book: Book, workspace: Workspace) -> list[str]:
        notes = self.probe.prepare(book, workspace)
        script = self.session.book_script
        self.model = KRAKEN_MODELS.get(script, KRAKEN_MODELS["Latn"])
        todo = [p for p in book.pages if not self._alto(p, workspace).exists()]
        if todo:
            pairs = [a for p in todo for a in ("-i", str(workspace.abs(p.images.gray)), str(self._alto(p, workspace)))]
            env = {**os.environ, "OMP_NUM_THREADS": "2"}
            done = subprocess.run([str(KRAKEN), "-d", self.device, *pairs, "-a", "segment", "-bl", "ocr", "-m",
                                   str(MODELS / self.model)], capture_output=True, text=True, env=env)
            if done.returncode != 0:
                raise RuntimeError(f"kraken failed: {done.stderr.strip()[-500:]}")
        return notes + [f"kraken model {self.model} for script {script}"]

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        prefix = f"p{page.index:04d}"
        regions, reads = [], {}
        for order, (box, lines) in enumerate(parse_alto(self._alto(page, workspace), prefix)):
            region = Region(f"{prefix}-r{order}", RegionType.TEXT, box, reading_order=order,
                            script=self.session.book_script)
            regions.append(region)
            reads[region.id] = lines
        self.page_reads[page.images.gray] = reads
        return regions


class KrakenRecognizer:
    """Returns the lines Kraken read during prepare(); it reads nothing on its own."""

    kind = BackendKind.LOCAL
    region_types = TEXT_REGIONS | {RegionType.UNKNOWN}

    def __init__(self, layout: KrakenLayout, script: str):
        self.layout, self.script, self.scripts = layout, script, frozenset({script})
        self.name = f"kraken-{script}"

    def available(self) -> bool:
        return self.layout.available()

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        lines = self.layout.page_reads.get(page.images.gray, {}).get(region.id, [])
        return RegionRead(region.id, _mean_confidence(lines),
                          Provenance("recognize", self.name, model=self.layout.model), lines=lines)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return words  # word-level re-reading is not offered by this adapter yet
