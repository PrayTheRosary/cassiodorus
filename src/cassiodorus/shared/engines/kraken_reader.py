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
from cassiodorus.shared.core.gpu import build_gpu_environment
from cassiodorus.shared.core.workspace import Workspace, is_current
from cassiodorus.shared.model import (
    Baseline,
    Book,
    Box,
    Decisions,
    Glyph,
    Line,
    Page,
    Provenance,
    Region,
    RegionType,
    TEXT_REGIONS,
    Word,
)
from cassiodorus.shared.text.lexicon import count_known_words, load_lexicon
from .engine_interfaces import RegionRead
from .kraken_lines import KRAKEN_PROGRAM, KRAKEN_MODELS_DIR, KrakenLineReader, KrakenPool, _normalize_nfc
from .tesseract_models import LANGUAGE_MODELS, get_book_script
from .book_probe import probe_book
from .tesseract_reader import TesseractConfig, TesseractRecognizer

log = logging.getLogger(__name__)

KRAKEN_MODELS = {"Latn": "catmus-print-large.mlmodel", "Latf": "austriannewspapers.mlmodel"}
# Languages whose books the second reader leaves alone, per script: measured worse on dev (CATMuS lacks
# Polish letters; Romanian 2.35% -> 2.91%).
SKIP_LANGUAGES = {"Latn": {"pl", "ro"}}
ALTO_NAMESPACE = "{http://www.loc.gov/standards/alto/ns-v4#}"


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
        return KRAKEN_MODELS.get(get_book_script(self.decisions), KRAKEN_MODELS["Latn"])

    def is_available(self) -> bool:
        return KRAKEN_PROGRAM.exists()

    def model_files(self) -> list[Path]:
        return [KRAKEN_MODELS_DIR / m for m in KRAKEN_MODELS.values()]

    def probe(self, book: Book, workspace: Workspace, workers: int = 1) -> tuple[Decisions | None, list[str]]:
        return probe_book(self.config, book, workspace, workers)

    def bind_to_book(self, decisions: Decisions | None) -> KrakenLayout:
        return replace(self, decisions=decisions)

    def read_page_blocks(self, page: Page, workspace: Workspace) -> dict[str, tuple[Box, list[Line]]]:
        """The page's blocks as Kraken read them in prepare_pages(): region id -> (box, lines)."""
        return _parse_page_blocks(self._get_alto_path(page, workspace).read_bytes(), f"p{page.index:04d}")

    def prepare_pages(self, pages: list[Page], workspace: Workspace) -> list[str]:
        """Read every page not read yet in one Kraken run (loading the model and the GPU takes seconds);
        each page's read is kept as an ALTO file named after the model."""
        script = get_book_script(self.decisions)
        unread_pages = [p for p in pages if not is_current(self._get_alto_path(p, workspace),
                                                           workspace.to_absolute(p.images.gray),
                                                              [KRAKEN_MODELS_DIR / self.model])]
        if unread_pages:
            file_arguments = [a for p in unread_pages for a in ("-i", str(workspace.to_absolute(p.images.gray)),
                                                                str(self._get_alto_path(p, workspace)))]
            device, environment = build_gpu_environment(self.device, {**os.environ, "OMP_NUM_THREADS": "2"})
            result = subprocess.run([str(KRAKEN_PROGRAM), "-d", device, *file_arguments, "-a", "segment", "-bl", "ocr",
                                     "-m", str(KRAKEN_MODELS_DIR / self.model)], capture_output=True, text=True,
                                    env=environment)
            if result.returncode != 0:
                raise RuntimeError(f"kraken failed: {result.stderr.strip()[-500:]}")
        return [f"kraken model {self.model} for script {script}"]

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        script = get_book_script(self.decisions)
        return [Region(region_id, RegionType.TEXT, box, reading_order=order, script=script)
                for order, (region_id, (box, _)) in enumerate(self.read_page_blocks(page, workspace).items())]

    def _get_alto_path(self, page: Page, workspace: Workspace) -> Path:
        return workspace.make_page_folder(page.index) / f"kraken-{Path(self.model).stem}.xml"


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

    def is_available(self) -> bool:
        return self.layout.is_available()

    def bind_to_book(self, decisions: Decisions | None) -> KrakenRecognizer:
        return replace(self, layout=self.layout.bind_to_book(decisions))

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        _, lines = self.layout.read_page_blocks(page, workspace).get(region.id, (None, []))
        model = Path(self.layout._get_alto_path(page, workspace)).stem.removeprefix("kraken-")
        return RegionRead(region.id, _compute_mean_confidence(lines), Provenance("first_read", self.name, model=model),
                          lines=lines)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return words  # word-level re-reading is not offered by this adapter yet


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

    def is_available(self) -> bool:
        return self.primary.is_available() and KRAKEN_PROGRAM.exists()

    def bind_to_book(self, decisions: Decisions | None) -> SecondReader:
        return replace(self, primary=self.primary.bind_to_book(decisions), decisions=decisions)

    def model_files(self) -> list[Path]:
        return [KRAKEN_MODELS_DIR / m for m in {**KRAKEN_MODELS, **self.models}.values()]

    def read_alone(self, page: Page, image: np.ndarray, area: Box, name: str, workspace: Workspace) -> list[Line]:
        return self.primary.read_alone(page, image, area, name, workspace)

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        first = self.primary.recognize(page, region, workspace)
        if not first.lines:
            return first
        languages = tuple(self.decisions.languages) if self.decisions else ()
        lexicons = [load_lexicon(LANGUAGE_MODELS[lang]) for lang in languages if lang in LANGUAGE_MODELS]
        if not any(lexicons):
            return first
        script = region.script or get_book_script(self.decisions) or "Latn"
        if set(languages) & SKIP_LANGUAGES.get(script, set()):
            return first
        kraken_reads = self._get_line_reader(script).read(self.primary.config.get_image_path(page, workspace),
                                                          first.lines)
        merged_lines, switched_count = [], 0
        for line in first.lines:
            kraken_line = kraken_reads.get(line.id)
            merged_line, taken = merge_words(line, kraken_line, lexicons) if kraken_line is not None else (line, 0)
            merged_lines.append(merged_line)
            switched_count += taken
        provenance = Provenance("first_read", self.name, model=f"{self.primary.model}+{self._pick_model(script)} "
                                f"({switched_count} words from kraken)")
        return RegionRead(region.id, first.confidence, provenance, lines=merged_lines)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return self.primary.reread(page, region, words, script, workspace)

    def _pick_model(self, script: str) -> str:
        return {**KRAKEN_MODELS, **self.models}.get(script, self.models.get("Latn", KRAKEN_MODELS["Latn"]))

    def _get_line_reader(self, script: str) -> KrakenLineReader:
        if self.pool is None:
            raise RuntimeError("the Kraken second reader needs the run's resources (tools.open_resources)")
        return self.pool.get_reader(self._pick_model(script), self.device)


def merge_words(first: Line, other: Line, lexicons: list[frozenset[str]]) -> tuple[Line, int]:
    """First's words, except where the two readings differ and other's words there are more plausible
    (dictionary words; ties keep first). Returns the line and the number of words taken from other."""
    first_words, other_words = first.words, other.words
    matcher = difflib.SequenceMatcher(None, [w.text for w in first_words], [w.text for w in other_words],
                                      autojunk=False)
    merged, taken = [], 0
    for operation, i0, i1, j0, j1 in matcher.get_opcodes():
        mine, theirs = first_words[i0:i1], other_words[j0:j1]
        if operation != "equal" and theirs and _score_plausibility(" ".join(w.text for w in theirs), lexicons) > \
                _score_plausibility(" ".join(w.text for w in mine), lexicons):
            merged.extend(theirs)
            taken += len(theirs)
        else:
            merged.extend(mine)
    return Line(first.id, first.box, merged, first.baseline, first.direction, first.script, first.line_end), taken


def parse_alto(path: Path, prefix: str) -> list[tuple[Box, list[Line]]]:
    """Text blocks in Kraken's reading order: (box, lines). Lines outside any block form their own block."""
    return _parse_alto(ET.parse(path).getroot(), prefix)


@functools.lru_cache(maxsize=64)
def _parse_page_blocks(alto_bytes: bytes, prefix: str) -> dict[str, tuple[Box, list[Line]]]:
    """A page's Kraken read: region id -> (box, lines). Parsed once per page: layout and every region's
    recognizer ask for the same page."""
    return {f"{prefix}-r{order}": block for order, block in enumerate(_parse_alto(ET.fromstring(alto_bytes), prefix))}


def _parse_alto(root: ET.Element, prefix: str) -> list[tuple[Box, list[Line]]]:
    blocks = []
    print_space = root.find(f".//{ALTO_NAMESPACE}PrintSpace")
    if print_space is None:
        return blocks
    for block_idx, element in enumerate(print_space):
        tag = element.tag.removeprefix(ALTO_NAMESPACE)
        line_elements = list(element.iter(f"{ALTO_NAMESPACE}TextLine")) if tag == "TextBlock" else (
            [element] if tag == "TextLine" else [])
        lines = [ln for ln in (_parse_line(el, f"{prefix}-b{block_idx}-l{i}") for i, el in enumerate(line_elements))
                 if ln]
        if lines:
            box = _parse_box(element) if tag == "TextBlock" else lines[0].box
            blocks.append((box, lines))
    return blocks


def _parse_line(element: ET.Element, line_id: str) -> Line | None:
    words = []
    for string_element in element.iter(f"{ALTO_NAMESPACE}String"):
        glyphs = [Glyph(_normalize_nfc(g.get("CONTENT", "")), _parse_box(g), float(g.get("GC", 1.0)))
                  for g in string_element.iter(f"{ALTO_NAMESPACE}Glyph") if g.get("CONTENT")]
        text = _normalize_nfc(string_element.get("CONTENT", ""))
        if text.strip():
            words.append(Word(text, _parse_box(string_element), float(string_element.get("WC", 1.0)), glyphs=glyphs))
    return Line(line_id, _parse_box(element), words, _parse_baseline(element)) if words else None


def _compute_mean_confidence(lines: list[Line]) -> float:
    word_confidences = [(len(w.text), w.confidence) for ln in lines for w in ln.words]
    total = sum(n for n, _ in word_confidences)
    return sum(n * c for n, c in word_confidences) / total if total else 0.0


def _score_plausibility(text: str, lexicons: list[frozenset[str]]) -> int:
    known_count, total = count_known_words(text, lexicons)
    return known_count - (total - known_count)


def _parse_box(element: ET.Element) -> Box:
    return Box(int(float(element.get("HPOS", 0))), int(float(element.get("VPOS", 0))),
               max(int(float(element.get("WIDTH", 1))), 1), max(int(float(element.get("HEIGHT", 1))), 1))


def _parse_baseline(element: ET.Element) -> Baseline | None:
    numbers = [int(float(v)) for v in (element.get("BASELINE") or "").replace(",", " ").split()]
    points = tuple(zip(numbers[0::2], numbers[1::2]))
    return Baseline(points) if len(points) >= 2 else None
