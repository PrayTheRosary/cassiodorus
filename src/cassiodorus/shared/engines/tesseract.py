"""Layout (stage 2) and text recognition (stage 3) with Tesseract, run in process through tesserocr.

The book probe (probe.py) picks the book's models first (models.py). One full-page Tesseract run per page
then gives both the regions and their text: the layout analyzer and the recognizer for the book's script
share its cached hOCR (hocr.py reads it). A recognizer for another script reads a region again from a
crop. Output is hOCR with character boxes, so every word comes back with glyph boxes and confidences.

Each worker thread keeps its Tesseract models loaded between pages (API_MODELS_PER_THREAD), so a page
read no longer pays for starting a program and loading a model. The hOCR written is byte for byte what
the tesseract program writes for the same image, model and settings, so cached reads stay valid.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

import cv2

from cassiodorus.shared.core.config import BackendKind
from cassiodorus.shared.core.workspace import Workspace, is_current
from cassiodorus.shared.model import Book, Box, Decisions, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from .base import RegionRead
from .hocr import mean_confidence, parse_hocr
from .models import LANGUAGE_MODELS, SCRIPT_MODELS, SYSTEM_TESSDATA, book_models, book_script
from .probe import LATIN_LANGUAGE_PROBES, NON_LATIN_PROBES, probe_book


log = logging.getLogger(__name__)
CROP_MARGIN = 12  # pixels around a region crop: Tesseract misreads letters touching the edge


def _import_tesserocr():
    # libtesseract parallelizes with OpenMP, which reads OMP_THREAD_LIMIT once, when it is loaded. The
    # pipeline runs pages in parallel instead, so Tesseract gets one thread, as the tesseract program
    # did. The variable is put back so that programs started later (the Kraken worker) keep theirs.
    before = os.environ.get("OMP_THREAD_LIMIT")
    os.environ["OMP_THREAD_LIMIT"] = "1"
    try:
        import tesserocr
    finally:
        if before is None:
            os.environ.pop("OMP_THREAD_LIMIT", None)
        else:
            os.environ["OMP_THREAD_LIMIT"] = before
    return tesserocr


tesserocr = _import_tesserocr()
API_MODELS_PER_THREAD = 2  # Tesseract models kept loaded by each worker thread (100-300 MB each)
HOCR_VARIABLES = (("tessedit_create_hocr", "1"), ("hocr_font_info", "0"), ("hocr_char_boxes", "1"))
_HOCR_TAIL = " </body>\n</html>\n"
_threads = threading.local()


@functools.lru_cache(maxsize=1)
def tesseract_available() -> bool:
    return bool(tesserocr.get_languages()[1])


@functools.lru_cache(maxsize=1)
def tesseract_version() -> str:
    return tesserocr.tesseract_version().split("\n", 1)[0].removeprefix("tesseract ").strip()


def _hocr_head() -> str:
    # the document head the tesseract program writes around a page's hOCR (configs/hocr, hocr_font_info 0)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"\n'
            '    "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
            ' <head>\n  <title></title>\n'
            '  <meta http-equiv="Content-Type" content="text/html;charset=utf-8"/>\n'
            f"  <meta name='ocr-system' content='tesseract {tesseract_version()}' />\n"
            "  <meta name='ocr-capabilities' content='ocr_page ocr_carea ocr_par ocr_line ocrx_word ocrp_wconf'/>\n"
            " </head>\n <body>\n")


def _hocr_escape(text: str) -> str:
    # Tesseract's HOcrEscape
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))


def _api(model: str, tessdata: str):
    """This thread's Tesseract handle for the model, loaded on first use; the least recently used model
    is unloaded past API_MODELS_PER_THREAD. A handle is never shared between threads."""
    apis = _threads.__dict__.setdefault("apis", OrderedDict())
    key = (model, tessdata)
    api = apis.pop(key, None)
    if api is None:
        where = {"path": str(Path(tessdata).resolve()) + "/"} if tessdata else {}
        api = tesserocr.PyTessBaseAPI(lang=model, **where)
        for name, value in HOCR_VARIABLES:
            if not api.SetVariable(name, value):
                raise RuntimeError(f"tesseract has no variable {name}")
        while len(apis) >= API_MODELS_PER_THREAD:
            apis.popitem(last=False)[1].End()
    apis[key] = api
    return api


CAPITALS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def read_capital(image, model: str, tessdata: str = "") -> str:
    """The one capital letter (A-Z) in a grayscale image (a uint8 array), as Tesseract reads a single
    character (psm 10); "" when it reads none or more than one. Uses its own handle per thread, so the
    letter whitelist never reaches the handles that read text."""
    apis = _threads.__dict__.setdefault("capital_apis", {})
    api = apis.get((model, tessdata))
    if api is None:
        where = {"path": str(Path(tessdata).resolve()) + "/"} if tessdata else {}
        api = apis[(model, tessdata)] = tesserocr.PyTessBaseAPI(lang=model, psm=10, **where)
        api.SetVariable("tessedit_char_whitelist", CAPITALS)
    height, width = image.shape[:2]
    api.SetImageBytes(image.tobytes(), width, height, 1, width)
    text = api.GetUTF8Text().strip()
    return text if len(text) == 1 and text in CAPITALS else ""


def read_hocr(image: Path, model: str, psm: int, tessdata: str = "") -> str:
    """Tesseract's hOCR of an image file, as `tesseract IMAGE stdout -l MODEL --psm PSM -c hocr_char_boxes=1
    hocr` writes it."""
    api = _api(model, tessdata)
    api.SetPageSegMode(psm)
    api.SetImageFile(str(image))
    body = api.GetHOCRText(0)
    body = body.replace("title='image \"unknown\";", f"title='image \"{_hocr_escape(str(image))}\";", 1)
    return _hocr_head() + body + _HOCR_TAIL


@functools.lru_cache(maxsize=64)
def _blocks(hocr: str, prefix: str) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
    """A page read's blocks with their region ids. Parsed once per page read: layout and every region's
    recognizer ask for the same page."""
    return tuple((f"{prefix}-r{order}", box, rtype, lines)
                 for order, (box, rtype, lines) in enumerate(parse_hocr(hocr, prefix)))


@dataclass(frozen=True)
class TesseractConfig:
    """How Tesseract is run for a book: which image, which models. Its reads are cached beside the image."""

    image: str = "gray"  # which page image Tesseract reads: "gray" or "bilevel"
    mode: str = "lang+script"  # one of MODEL_MODES, or a pick_model spec of them; lang+script scored best on
    # dev (bench mode-*), except where our fine-tuned script model knows the language (Vietnamese)
    fraktur: str = "Fraktur"  # Tesseract script model for Fraktur books
    latin: str = "Latin"  # Tesseract script model for Antiqua books
    frk: bool = True  # add Tesseract's frk model to the Fraktur model for German
    tessdata: str = ""  # folder of .traineddata models; "" = Tesseract's own

    def image_path(self, page: Page, workspace: Workspace) -> Path:
        rel = getattr(page.images, self.image) or page.images.gray or page.images.master
        return workspace.abs(rel)

    def _file(self, model: str) -> Path:
        return (Path(self.tessdata) if self.tessdata else SYSTEM_TESSDATA) / f"{model}.traineddata"

    def model_files(self) -> list[Path]:
        """Every model a book may be read with: which ones is decided by the book probe."""
        chosen = {item.split(":")[-1] for spec in (self.latin, self.fraktur) for item in spec.split(",")}
        return [self._file(m) for m in sorted(chosen | {"frk"} | set(LANGUAGE_MODELS.values())
                                              | set(SCRIPT_MODELS.values()) | set(LATIN_LANGUAGE_PROBES)
                                              | set(NON_LATIN_PROBES))]

    def hocr(self, image: Path, model: str, psm: int) -> str:
        """Tesseract's hOCR of the image; kept beside it, under a name made of the model and settings, and
        reused while newer than the image and the model files."""
        models = f"-{hashlib.sha256(self.tessdata.encode()).hexdigest()[:8]}" if self.tessdata else ""
        cached = image.with_name(f"{image.stem}.tess-{model}{models}-psm{psm}.hocr")
        if is_current(cached, image, [self._file(name) for name in model.split("+")]):
            log.debug("tesseract %s -l %s psm %d: cached", image.name, model, psm)
            return cached.read_text()
        start = time.monotonic()
        try:
            hocr = read_hocr(image, model, psm, self.tessdata)
        except RuntimeError as e:
            raise RuntimeError(f"tesseract failed on {image.name}: {e}") from e
        partial = cached.with_name(cached.name + ".part")  # a run stopped mid-write leaves no cut-off cache
        partial.write_text(hocr)
        os.replace(partial, cached)
        log.debug("tesseract %s -l %s psm %d: %.1f s", image.parent.name + "/" + image.name, model, psm,
                  time.monotonic() - start)
        return hocr

    def page_blocks(self, page: Page, workspace: Workspace,
                    model: str) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
        """The page's blocks from one full-page read (psm 3): (region id, box, type, lines)."""
        return _blocks(self.hocr(self.image_path(page, workspace), model, 3), f"p{page.index:04d}")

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


@dataclass(frozen=True)
class TesseractLayout:
    """Book probe, then regions and their reading order from Tesseract's page segmentation (psm 3)."""

    config: TesseractConfig = TesseractConfig()
    decisions: Decisions | None = None
    kind = BackendKind.LOCAL
    name = "tesseract-layout"

    def available(self) -> bool:
        return tesseract_available()

    def probe(self, book: Book, workspace: Workspace, workers: int = 1) -> tuple[Decisions | None, list[str]]:
        return probe_book(self.config, book, workspace, workers)

    def for_book(self, decisions: Decisions | None) -> TesseractLayout:
        return replace(self, decisions=decisions)

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        script = book_script(self.decisions)
        blocks = self.config.page_blocks(page, workspace, book_models(self.decisions)[script])
        return [Region(region_id, rtype, box, reading_order=order, script=script)
                for order, (region_id, box, rtype, _) in enumerate(blocks)]


@dataclass(frozen=True)
class TesseractRecognizer:
    """Text of one region in one script, with the book's Tesseract model for that script and glyph boxes."""

    config: TesseractConfig
    script: str
    decisions: Decisions | None = None
    kind = BackendKind.LOCAL
    region_types = TEXT_REGIONS | {RegionType.UNKNOWN}

    @property
    def name(self) -> str:
        return f"tesseract-{self.script}"

    @property
    def scripts(self) -> frozenset[str]:
        return frozenset({self.script})

    @property
    def model(self) -> str:
        return book_models(self.decisions)[self.script]

    def available(self) -> bool:
        return tesseract_available()

    def for_book(self, decisions: Decisions | None) -> TesseractRecognizer:
        return replace(self, decisions=decisions)

    def _provenance(self) -> Provenance:
        return Provenance("recognize", self.name, model=self.model, version=tesseract_version())

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        cached = None
        page_model = book_models(self.decisions)[book_script(self.decisions)]
        if self.model == page_model:  # the model layout read the page with
            cached = next((lines for rid, _, _, lines in self.config.page_blocks(page, workspace, page_model)
                           if rid == region.id), None)
        if not cached:  # not read with the page, or the page read found no lines in it: read the block alone
            hocr, dx, dy = self.config.read_crop(page, region.box, self.model, 6, region.id, workspace)
            cached = [ln for _, _, lines in parse_hocr(hocr, f"{region.id}-{self.model}", dx, dy) for ln in lines]
        return RegionRead(region.id, mean_confidence(cached), self._provenance(), lines=cached)

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        out = []
        for i, word in enumerate(words):
            hocr, dx, dy = self.config.read_crop(page, word.box, self.model, 8,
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
