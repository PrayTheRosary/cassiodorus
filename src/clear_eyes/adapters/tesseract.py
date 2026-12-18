"""Layout (stage 2) and text recognition (stage 3) with the Tesseract command-line program.

One full-page Tesseract run per page and model gives both the regions and their text; the layout
analyzer and the recognizer for the same model share that run through a TesseractSession. A
recognizer for a different model (Fraktur after Latin, say) reads each region again from a crop.
Output is hOCR with character boxes, so every word comes back with glyph boxes and confidences.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ..backends.base import RegionRead
from ..config import BackendKind
from ..model import Baseline, Box, Glyph, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from ..workspace import Workspace

XHTML = "{http://www.w3.org/1999/xhtml}"
CROP_MARGIN = 12  # pixels around a region crop: Tesseract misreads letters touching the edge
LINE_CLASSES = {"ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"}


def _title(el: ET.Element) -> dict[str, list[str]]:
    out = {}
    for part in (el.get("title") or "").split(";"):
        bits = part.split()
        if bits:
            out[bits[0]] = bits[1:]
    return out


def _box(values: list[str], dx: int = 0, dy: int = 0) -> Box:
    x0, y0, x1, y1 = (int(v) for v in values[:4])
    return Box(x0 + dx, y0 + dy, max(x1 - x0, 1), max(y1 - y0, 1))


def _classes(el: ET.Element) -> set[str]:
    return set((el.get("class") or "").split())


def _word(el: ET.Element, dx: int, dy: int) -> Word | None:
    t = _title(el)
    glyphs = []
    for c in el.iter(f"{XHTML}span"):
        if "ocrx_cinfo" not in _classes(c):
            continue
        ct = _title(c)
        text = "".join(c.itertext())
        if text and "x_bboxes" in ct:
            glyphs.append(Glyph(text, _box(ct["x_bboxes"], dx, dy), float(ct.get("x_conf", ["0"])[0]) / 100))
    text = "".join(g.text for g in glyphs) if glyphs else "".join(el.itertext()).strip()
    if not text.strip() or "bbox" not in t:
        return None
    return Word(text, _box(t["bbox"], dx, dy), float(t.get("x_wconf", ["0"])[0]) / 100, glyphs=glyphs)


def _line(el: ET.Element, line_id: str, dx: int, dy: int) -> Line | None:
    t = _title(el)
    words = [w for w in (_word(s, dx, dy) for s in el if "ocrx_word" in _classes(s)) if w]
    if not words or "bbox" not in t:
        return None
    box = _box(t["bbox"], dx, dy)
    baseline = None
    if "baseline" in t:
        slope, offset = float(t["baseline"][0]), float(t["baseline"][1])
        y0 = box.bottom + offset
        baseline = Baseline(((box.x, round(y0)), (box.right, round(y0 + slope * box.w))))
    return Line(line_id, box, words, baseline)


def _region_type(lines: list[ET.Element]) -> RegionType:
    kinds = {c for el in lines for c in _classes(el) & LINE_CLASSES}
    if kinds == {"ocr_header"}:
        return RegionType.HEADING
    if kinds == {"ocr_caption"}:
        return RegionType.CAPTION
    return RegionType.TEXT


def parse_hocr(hocr: str, id_prefix: str, dx: int = 0, dy: int = 0) -> list[tuple[Box, RegionType, list[Line]]]:
    """Blocks of an hOCR page in Tesseract's reading order: (box, type, lines)."""
    root = ET.fromstring(hocr)
    blocks = []
    for b, area in enumerate(el for el in root.iter(f"{XHTML}div") if "ocr_carea" in _classes(el)):
        line_els = [el for el in area.iter(f"{XHTML}span") if _classes(el) & LINE_CLASSES]
        lines = [ln for ln in (_line(el, f"{id_prefix}-b{b}-l{i}", dx, dy) for i, el in enumerate(line_els)) if ln]
        if lines:
            blocks.append((_box(_title(area)["bbox"], dx, dy), _region_type(line_els), lines))
    return blocks


def _mean_confidence(lines: list[Line]) -> float:
    chars = [(len(w.text), w.confidence) for ln in lines for w in ln.words]
    total = sum(n for n, _ in chars)
    return sum(n * c for n, c in chars) / total if total else 0.0


@dataclass
class TesseractSession:
    """Shared by the layout analyzer and recognizers: runs Tesseract and remembers page-level reads."""

    image: str = "gray"  # which page image Tesseract reads: "gray" or "bilevel"
    page_reads: dict[tuple[str, str], dict[str, list[Line]]] = field(default_factory=dict)

    def available(self) -> bool:
        return shutil.which("tesseract") is not None

    def version(self) -> str:
        out = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout
        return out.split("\n", 1)[0].removeprefix("tesseract ").strip()

    def image_path(self, page: Page, workspace: Workspace) -> Path:
        rel = getattr(page.images, self.image) or page.images.gray or page.images.master
        return workspace.abs(rel)

    def hocr(self, image: Path, model: str, psm: int) -> str:
        cached = image.with_name(f"{image.stem}.tess-{model}-psm{psm}.hocr")
        if cached.exists() and cached.stat().st_mtime >= image.stat().st_mtime:
            return cached.read_text()
        env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        done = subprocess.run(["tesseract", str(image), "stdout", "-l", model, "--psm", str(psm),
                               "-c", "hocr_char_boxes=1", "hocr"], capture_output=True, text=True, env=env)
        if done.returncode != 0:
            raise RuntimeError(f"tesseract failed on {image.name}: {done.stderr.strip()[:300]}")
        cached.write_text(done.stdout)
        return done.stdout

    def read_crop(self, page: Page, box: Box, model: str, psm: int, tag: str,
                  workspace: Workspace) -> tuple[str, int, int]:
        """Run Tesseract on a crop of the page image; returns the hOCR and the crop's offset."""
        image = cv2.imread(str(self.image_path(page, workspace)), cv2.IMREAD_GRAYSCALE)
        h, w = image.shape
        x0, y0 = max(box.x - CROP_MARGIN, 0), max(box.y - CROP_MARGIN, 0)
        x1, y1 = min(box.right + CROP_MARGIN, w), min(box.bottom + CROP_MARGIN, h)
        crops = workspace.page_dir(page.index) / "crops"
        crops.mkdir(exist_ok=True)
        path = crops / f"{tag}.png"
        if not path.exists():
            cv2.imwrite(str(path), image[y0:y1, x0:x1])
        return self.hocr(path, model, psm), x0, y0


class TesseractLayout:
    """Regions and their reading order from Tesseract's own page segmentation (psm 3)."""

    kind = BackendKind.LOCAL

    def __init__(self, session: TesseractSession, model: str = "Latin"):
        self.session, self.model = session, model
        self.name = f"tesseract-layout-{model}"

    def available(self) -> bool:
        return self.session.available()

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        image = self.session.image_path(page, workspace)
        prefix = f"p{page.index:04d}"
        regions, reads = [], {}
        for order, (box, rtype, lines) in enumerate(parse_hocr(self.session.hocr(image, self.model, 3), prefix)):
            region = Region(f"{prefix}-r{order}", rtype, box, reading_order=order)
            regions.append(region)
            reads[region.id] = lines
        self.session.page_reads[(str(image), self.model)] = reads
        return regions


class TesseractRecognizer:
    """Text of one region with one Tesseract model ("Latin", "Fraktur", ...), with glyph boxes."""

    kind = BackendKind.LOCAL
    region_types = TEXT_REGIONS | {RegionType.UNKNOWN}

    def __init__(self, session: TesseractSession, model: str, scripts: frozenset[str]):
        self.session, self.model, self.scripts = session, model, scripts
        self.name = f"tesseract-{model}"

    def available(self) -> bool:
        return self.session.available()

    def _provenance(self) -> Provenance:
        return Provenance("recognize", self.name, model=self.model, version=self.session.version())

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        image = self.session.image_path(page, workspace)
        cached = self.session.page_reads.get((str(image), self.model), {}).get(region.id)
        if cached is None:
            hocr, dx, dy = self.session.read_crop(page, region.box, self.model, 6, region.id, workspace)
            cached = [ln for _, _, lines in parse_hocr(hocr, f"{region.id}-{self.model}", dx, dy) for ln in lines]
        return RegionRead(region.id, _mean_confidence(cached), self._provenance(), lines=cached)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        out = []
        for i, word in enumerate(words):
            hocr, dx, dy = self.session.read_crop(page, word.box, self.model, 8,
                                                  f"{region.id}-w{word.box.x}-{word.box.y}-{i}", workspace)
            got = [w for _, _, lines in parse_hocr(hocr, "w", dx, dy) for ln in lines for w in ln.words]
            if got:
                text = " ".join(w.text for w in got)
                glyphs = [g for w in got for g in w.glyphs]
                conf = sum(w.confidence for w in got) / len(got)
                out.append(Word(text, word.box, conf, word.style_id, glyphs, script, word.language))
            else:
                out.append(Word(word.text, word.box, 0.0, word.style_id, word.glyphs, script, word.language))
        return out


def has_model(model: str) -> bool:
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout
    return model in {line.strip() for line in out.splitlines()[1:]}

