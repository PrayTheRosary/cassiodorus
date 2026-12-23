"""Layout and recognition with Kraken (baseline segmentation + a recognition model), on the GPU if present.

Kraken runs as a separate program from its own environment (.venv-kraken: Python 3.12, PyTorch for
ROCm), like Tesseract. Loading a model and the GPU takes seconds, so the whole book is read in one
Kraken run (KrakenLayout.prepare_pages); analyze() and recognize() then only parse that run's ALTO files.

The typeface comes from the Tesseract book probe, which picks the Kraken model:
KRAKEN_MODELS maps a script to a model file under models/kraken/.
"""

from __future__ import annotations

import difflib
import functools
import logging
import os
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.gpu import gpu_env
from cassiodorus.shared.core.workspace import Workspace, is_current
from cassiodorus.shared.model import Baseline, Book, Box, Decisions, Glyph, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from cassiodorus.shared.text.lexicon import known, lexicon
from .engine_interfaces import RegionRead
from .kraken_lines import KRAKEN, MODELS, KrakenLineReader, KrakenPool, _nfc
from .tesseract_models import LANGUAGE_MODELS, book_script
from .book_probe import probe_book
from .tesseract_reader import TesseractConfig, TesseractRecognizer

log = logging.getLogger(__name__)

KRAKEN_MODELS = {"Latn": "catmus-print-large.mlmodel", "Latf": "austriannewspapers.mlmodel"}
# Languages whose books the second reader leaves alone, per script: measured worse on dev (CATMuS lacks
# Polish letters; Romanian 2.35% -> 2.91%).
SKIP_LANGUAGES = {"Latn": {"pl", "ro"}}
ALTO = "{http://www.loc.gov/standards/alto/ns-v4#}"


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
    return _parse_alto(ET.parse(path).getroot(), prefix)


@functools.lru_cache(maxsize=64)
def _alto_blocks(data: bytes, prefix: str) -> dict[str, tuple[Box, list[Line]]]:
    """A page's Kraken read: region id -> (box, lines). Parsed once per page: layout and every region's
    recognizer ask for the same page."""
    return {f"{prefix}-r{order}": block for order, block in enumerate(_parse_alto(ET.fromstring(data), prefix))}


def _parse_alto(root: ET.Element, prefix: str) -> list[tuple[Box, list[Line]]]:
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


@dataclass(frozen=True)
class KrakenLayout:
    """Tesseract's book probe for the typeface, then Kraken segmentation and recognition of every page."""

    config: TesseractConfig = TesseractConfig()
    device: str = "cuda:0"
    decisions: Decisions | None = None
    kind = BackendKind.LOCAL
    name = "kraken-layout"

    @property
    def model(self) -> str:
        return KRAKEN_MODELS.get(book_script(self.decisions), KRAKEN_MODELS["Latn"])

    def available(self) -> bool:
        return KRAKEN.exists()

    def model_files(self) -> list[Path]:
        return [MODELS / m for m in KRAKEN_MODELS.values()]

    def probe(self, book: Book, workspace: Workspace, workers: int = 1) -> tuple[Decisions | None, list[str]]:
        return probe_book(self.config, book, workspace, workers)

    def for_book(self, decisions: Decisions | None) -> KrakenLayout:
        return replace(self, decisions=decisions)

    def _alto(self, page: Page, workspace: Workspace) -> Path:
        return workspace.page_dir(page.index) / f"kraken-{Path(self.model).stem}.xml"

    def page_blocks(self, page: Page, workspace: Workspace) -> dict[str, tuple[Box, list[Line]]]:
        """The page's blocks as Kraken read them in prepare_pages(): region id -> (box, lines)."""
        return _alto_blocks(self._alto(page, workspace).read_bytes(), f"p{page.index:04d}")

    def prepare_pages(self, pages: list[Page], workspace: Workspace) -> list[str]:
        """Read every page not read yet in one Kraken run (loading the model and the GPU takes seconds);
        each page's read is kept as an ALTO file named after the model."""
        script = book_script(self.decisions)
        todo = [p for p in pages if not is_current(self._alto(p, workspace), workspace.to_absolute(p.images.gray),
                                                      [MODELS / self.model])]
        if todo:
            pairs = [a for p in todo for a in ("-i", str(workspace.to_absolute(p.images.gray)), str(self._alto(p, workspace)))]
            device, env = gpu_env(self.device, {**os.environ, "OMP_NUM_THREADS": "2"})
            done = subprocess.run([str(KRAKEN), "-d", device, *pairs, "-a", "segment", "-bl", "ocr", "-m",
                                   str(MODELS / self.model)], capture_output=True, text=True, env=env)
            if done.returncode != 0:
                raise RuntimeError(f"kraken failed: {done.stderr.strip()[-500:]}")
        return [f"kraken model {self.model} for script {script}"]

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        script = book_script(self.decisions)
        return [Region(region_id, RegionType.TEXT, box, reading_order=order, script=script)
                for order, (region_id, (box, _)) in enumerate(self.page_blocks(page, workspace).items())]


@dataclass(frozen=True)
class KrakenRecognizer:
    """Returns the lines Kraken read in the layout's prepare_pages(); it reads nothing on its own."""

    layout: KrakenLayout
    script: str
    kind = BackendKind.LOCAL
    region_types = TEXT_REGIONS | {RegionType.UNKNOWN}

    @property
    def name(self) -> str:
        return f"kraken-{self.script}"

    @property
    def scripts(self) -> frozenset[str]:
        return frozenset({self.script})

    def available(self) -> bool:
        return self.layout.available()

    def for_book(self, decisions: Decisions | None) -> KrakenRecognizer:
        return replace(self, layout=self.layout.for_book(decisions))

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        _, lines = self.layout.page_blocks(page, workspace).get(region.id, (None, []))
        model = Path(self.layout._alto(page, workspace)).stem.removeprefix("kraken-")
        return RegionRead(region.id, _mean_confidence(lines), Provenance("first_read", self.name, model=model),
                          lines=lines)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return words  # word-level re-reading is not offered by this adapter yet


def _plausibility(text: str, lexicons: list[frozenset[str]]) -> int:
    hits, total = known(text, lexicons)
    return hits - (total - hits)


def merge_words(first: Line, other: Line, lexicons: list[frozenset[str]]) -> tuple[Line, int]:
    """First's words, except where the two readings differ and other's words there are more plausible
    (dictionary words; ties keep first). Returns the line and the number of words taken from other."""
    a, b = first.words, other.words
    matcher = difflib.SequenceMatcher(None, [w.text for w in a], [w.text for w in b], autojunk=False)
    out, taken = [], 0
    for op, i0, i1, j0, j1 in matcher.get_opcodes():
        mine, theirs = a[i0:i1], b[j0:j1]
        if op != "equal" and theirs and _plausibility(" ".join(w.text for w in theirs), lexicons) > \
                _plausibility(" ".join(w.text for w in mine), lexicons):
            out.extend(theirs)
            taken += len(theirs)
        else:
            out.extend(mine)
    return Line(first.id, first.box, out, first.baseline, first.direction, first.script, first.line_end), taken


@dataclass(frozen=True)
class SecondReader:
    """Wraps a recognizer: Kraken re-reads each of its lines; where the readings differ, the words with
    more dictionary words (known minus unknown, in the book's languages) are kept; ties keep the first."""

    primary: TesseractRecognizer
    device: str = "cuda:0"
    models: dict[str, str] = field(default_factory=dict)  # script -> model file under models/kraken/,
    # replacing KRAKEN_MODELS' choice
    decisions: Decisions | None = None
    pool: KrakenPool | None = None  # the run's Kraken workers (toolkit.open_resources)
    kind = BackendKind.LOCAL

    @property
    def name(self) -> str:
        return f"{self.primary.name}+kraken"

    @property
    def region_types(self) -> frozenset[RegionType]:
        return self.primary.region_types

    @property
    def scripts(self) -> frozenset[str]:
        return self.primary.scripts

    def available(self) -> bool:
        return self.primary.available() and KRAKEN.exists()

    def for_book(self, decisions: Decisions | None) -> SecondReader:
        return replace(self, primary=self.primary.for_book(decisions), decisions=decisions)

    def model_files(self) -> list[Path]:
        return [MODELS / m for m in {**KRAKEN_MODELS, **self.models}.values()]

    def read_alone(self, page: Page, image: np.ndarray, area: Box, name: str, workspace: Workspace) -> list[Line]:
        return self.primary.read_alone(page, image, area, name, workspace)

    def _model(self, script: str) -> str:
        return {**KRAKEN_MODELS, **self.models}.get(script, self.models.get("Latn", KRAKEN_MODELS["Latn"]))

    def _reader(self, script: str) -> KrakenLineReader:
        if self.pool is None:
            raise RuntimeError("the Kraken second reader needs the run's resources (tools.open_resources)")
        return self.pool.reader(self._model(script), self.device)

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        first = self.primary.recognize(page, region, workspace)
        if not first.lines:
            return first
        languages = tuple(self.decisions.languages) if self.decisions else ()
        lexicons = [lexicon(LANGUAGE_MODELS[lang]) for lang in languages if lang in LANGUAGE_MODELS]
        if not any(lexicons):
            return first
        script = region.script or book_script(self.decisions) or "Latn"
        if set(languages) & SKIP_LANGUAGES.get(script, set()):
            return first
        others = self._reader(script).read(self.primary.config.image_path(page, workspace), first.lines)
        chosen, switched = [], 0
        for ln in first.lines:
            other = others.get(ln.id)
            merged, taken = merge_words(ln, other, lexicons) if other is not None else (ln, 0)
            chosen.append(merged)
            switched += taken
        provenance = Provenance("first_read", self.name, model=f"{self.primary.model}+{self._model(script)} "
                                f"({switched} words from kraken)")
        return RegionRead(region.id, first.confidence, provenance, lines=chosen)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return self.primary.reread(page, region, words, script, workspace)
