"""Layout and recognition with Kraken (baseline segmentation + a recognition model), on the GPU if present.

Kraken runs as a separate program from its own environment (.venv-kraken: Python 3.12, PyTorch for
ROCm), like Tesseract. Loading a model and the GPU takes seconds, so the whole book is read in one
Kraken run during prepare(); analyze() and recognize() then only parse that run's ALTO files.

The typeface comes from the Tesseract book probe (the same session), which picks the Kraken model:
KRAKEN_MODELS maps a script to a model file under models/kraken/.
"""

from __future__ import annotations

import atexit
import difflib
import json
import logging
import os
import subprocess
import threading
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from ..backends.base import RegionRead
from ..config import BackendKind
from ..gpu import gpu_env
from ..model import Baseline, Book, Box, Glyph, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from ..workspace import Workspace
from ..lexicon import known, lexicon
from .tesseract import LANGUAGE_MODELS, TesseractLayout, TesseractSession

log = logging.getLogger(__name__)

KRAKEN = Path(__file__).resolve().parents[3] / ".venv-kraken" / "bin" / "kraken"
MODELS = Path(__file__).resolve().parents[3] / "models" / "kraken"
KRAKEN_MODELS = {"Latn": "catmus-print-large.mlmodel", "Latf": "austriannewspapers.mlmodel"}
# Languages whose books the second reader leaves alone, per script: measured worse on dev (CATMuS lacks
# Polish letters; Romanian 2.35% -> 2.91%).
SKIP_LANGUAGES = {"Latn": {"pl", "ro"}}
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
        self.page_reads: dict[str, dict[str, tuple[Box, list[Line]]]] = {}
        self.model = ""

    def available(self) -> bool:
        return KRAKEN.exists()

    def _alto(self, page: Page, workspace: Workspace) -> Path:
        model = self.model or KRAKEN_MODELS.get(self.session.book_script, KRAKEN_MODELS["Latn"])
        return workspace.page_dir(page.index) / f"kraken-{Path(model).stem}.xml"

    def page_blocks(self, page: Page, workspace: Workspace) -> dict[str, tuple[Box, list[Line]]]:
        """The page's blocks as Kraken read them in prepare(): region id -> (box, lines); rebuilt from the
        page's ALTO file when a stage runs in another process."""
        if page.images.gray not in self.page_reads:
            prefix = f"p{page.index:04d}"
            self.page_reads[page.images.gray] = {
                f"{prefix}-r{order}": (box, lines)
                for order, (box, lines) in enumerate(parse_alto(self._alto(page, workspace), prefix))}
        return self.page_reads[page.images.gray]

    def prepare(self, book: Book, workspace: Workspace) -> list[str]:
        notes = self.probe.prepare(book, workspace)
        script = self.session.book_script
        self.model = KRAKEN_MODELS.get(script, KRAKEN_MODELS["Latn"])
        todo = [p for p in book.pages if not self._alto(p, workspace).exists()]
        if todo:
            pairs = [a for p in todo for a in ("-i", str(workspace.abs(p.images.gray)), str(self._alto(p, workspace)))]
            device, env = gpu_env(self.device, {**os.environ, "OMP_NUM_THREADS": "2"})
            done = subprocess.run([str(KRAKEN), "-d", device, *pairs, "-a", "segment", "-bl", "ocr", "-m",
                                   str(MODELS / self.model)], capture_output=True, text=True, env=env)
            if done.returncode != 0:
                raise RuntimeError(f"kraken failed: {done.stderr.strip()[-500:]}")
        return notes + [f"kraken model {self.model} for script {script}"]

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        return [Region(region_id, RegionType.TEXT, box, reading_order=order, script=self.session.book_script)
                for order, (region_id, (box, _)) in enumerate(self.page_blocks(page, workspace).items())]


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
        _, lines = self.layout.page_blocks(page, workspace).get(region.id, (None, []))
        model = Path(self.layout._alto(page, workspace)).stem.removeprefix("kraken-")
        return RegionRead(region.id, _mean_confidence(lines), Provenance("recognize", self.name, model=model),
                          lines=lines)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return words  # word-level re-reading is not offered by this adapter yet


WORKER = Path(__file__).resolve().parent / "kraken_worker.py"


class KrakenLineReader:
    """A Kraken worker process for one model: reads given lines of a page image."""

    def __init__(self, model: str, device: str):
        self.model, self.device = model, device
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()  # one request at a time over the pipe, whichever page thread asks

    def _start(self) -> subprocess.Popen:
        device, env = gpu_env(self.device, {**os.environ, "OMP_NUM_THREADS": "2"})
        proc = subprocess.Popen([str(KRAKEN.with_name("python")), "-I", str(WORKER), str(MODELS / self.model), device],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                env=env)
        if not json.loads(proc.stdout.readline() or "{}").get("ready"):
            raise RuntimeError(f"kraken worker for {self.model} did not start")
        return proc

    def read(self, image: Path, lines: list[Line]) -> dict[str, Line]:
        job = {"image": str(image), "lines": [_kraken_line(ln) for ln in lines]}
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                log.info("kraken: starting a worker for %s on %s", self.model, self.device)
                self._proc = self._start()
            self._proc.stdin.write(json.dumps(job) + "\n")
            self._proc.stdin.flush()
            reply = json.loads(self._proc.stdout.readline() or '{"error": "worker ended"}')
        if "error" in reply:
            raise RuntimeError(f"kraken worker: {reply['error']}")
        by_id = {ln.id: ln for ln in lines}
        return {i: _from_kraken(by_id[i], r) for i, r in reply["lines"].items() if i in by_id}


_READERS: dict[tuple[str, str], KrakenLineReader] = {}
_READERS_LOCK = threading.Lock()


def _close_readers() -> None:
    for reader in _READERS.values():
        if reader._proc is not None and reader._proc.poll() is None:
            reader._proc.terminate()


def line_reader(model: str, device: str) -> KrakenLineReader:
    """The process's one reader for a model: every book's toolkit shares it, so worker processes do not
    pile up (each holds GPU queues; too many hung the GPU)."""
    with _READERS_LOCK:
        if not _READERS:
            atexit.register(_close_readers)
        if (model, device) not in _READERS:
            _READERS[model, device] = KrakenLineReader(model, device)
        return _READERS[model, device]


def _kraken_line(ln: Line) -> dict:
    b = ln.box
    if ln.baseline and len(ln.baseline.points) >= 2:
        base = [list(p) for p in ln.baseline.points]
    else:
        y = b.bottom - b.h // 5
        base = [[b.x, y], [b.right, y]]
    return {"id": ln.id, "baseline": base, "boundary": [[b.x, b.y], [b.right, b.y], [b.right, b.bottom], [b.x, b.bottom]]}


def _from_kraken(original: Line, r: dict) -> Line:
    """The line with Kraken's words: split at spaces, glyph boxes from Kraken's character cuts."""
    words, chars = [], list(zip(r["text"], r["confidences"], r["boxes"]))
    run: list = []
    for item in chars + [(" ", 1.0, None)]:
        if item[0] != " ":
            run.append(item)
            continue
        if run:
            glyphs = [Glyph(c, Box(x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)), conf) for c, conf, (x0, y0, x1, y1) in run]
            x0, y0 = min(g.box.x for g in glyphs), min(g.box.y for g in glyphs)
            x1, y1 = max(g.box.right for g in glyphs), max(g.box.bottom for g in glyphs)
            words.append(Word(_nfc("".join(c for c, _, _ in run)), Box(x0, y0, x1 - x0, y1 - y0),
                              sum(g.confidence for g in glyphs) / len(glyphs), glyphs=glyphs))
            run = []
    return Line(original.id, original.box, words, original.baseline, original.direction, original.script, original.line_end)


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


class SecondReader:
    """Wraps a recognizer: Kraken re-reads each of its lines; where the readings differ, the words with
    more dictionary words (known minus unknown, in the book's languages) are kept; ties keep the first."""

    kind = BackendKind.LOCAL

    def __init__(self, primary, session: TesseractSession, device: str = "cuda:0",
                 models: dict[str, str] | None = None):
        """models: script -> model file under models/kraken/, replacing KRAKEN_MODELS' choice."""
        self.primary, self.session, self.device = primary, session, device
        self.models = models or {}
        self.region_types, self.scripts = primary.region_types, primary.scripts
        self.name = f"{primary.name}+kraken"

    def available(self) -> bool:
        return self.primary.available() and KRAKEN.exists()

    def _model(self, script: str) -> str:
        return {**KRAKEN_MODELS, **self.models}.get(script, self.models.get("Latn", KRAKEN_MODELS["Latn"]))

    def _reader(self, script: str) -> KrakenLineReader:
        return line_reader(self._model(script), self.device)

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        first = self.primary.recognize(page, region, workspace)
        if not first.lines:
            return first
        languages = self.session.probe.languages if self.session.probe else ()
        lexicons = [lexicon(LANGUAGE_MODELS[lang]) for lang in languages if lang in LANGUAGE_MODELS]
        if not any(lexicons):
            return first
        script = region.script or self.session.book_script or "Latn"
        if set(languages) & SKIP_LANGUAGES.get(script, set()):
            return first
        others = self._reader(script).read(self.session.image_path(page, workspace), first.lines)
        chosen, switched = [], 0
        for ln in first.lines:
            other = others.get(ln.id)
            merged, taken = merge_words(ln, other, lexicons) if other is not None else (ln, 0)
            chosen.append(merged)
            switched += taken
        provenance = Provenance("recognize", self.name, model=f"{self.primary.model}+{self._model(script)} "
                                f"({switched} words from kraken)")
        return RegionRead(region.id, first.confidence, provenance, lines=chosen)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        return self.primary.reread(page, region, words, script, workspace)
