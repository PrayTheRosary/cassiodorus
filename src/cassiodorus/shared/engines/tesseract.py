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
import numpy as np

from cassiodorus.shared.core.config import BackendKind
from cassiodorus.shared.core.workspace import Workspace, is_current
from cassiodorus.shared.model import Book, Box, Decisions, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from .base import RegionRead
from .captions import Beside, captions_beside, with_captions
from .columns import Part, page_parts
from .footnotes import footnotes_last
from .hocr import mean_confidence, parse_hocr, within
from .models import LANGUAGE_MODELS, SCRIPT_MODELS, SYSTEM_TESSDATA, book_models, book_script
from .probe import LATIN_LANGUAGE_PROBES, NON_LATIN_PROBES, probe_book
from .staves import Staff, find_staves, without_staves
from .unread import add_lines, confident, line_height, unread_areas


log = logging.getLogger(__name__)
STAFF_MARGIN = 3  # pixels around the ink of a staff that are taken off the page with it: its gray edges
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
APART_LESS_SURE = 0.05  # confidence that a caption and the text beside it may lose when each is read alone: a cut
# through words loses far more
HOCR_VARIABLES = (("tessedit_create_hocr", "1"), ("hocr_font_info", "0"), ("hocr_char_boxes", "1"))
_HOCR_TAIL = " </body>\n</html>\n"
_threads = threading.local()


@functools.lru_cache(maxsize=1)
def tesseract_available() -> bool:
    return bool(tesserocr.get_languages()[1])


@functools.lru_cache(maxsize=1)
def tesseract_version() -> str:
    return tesserocr.tesseract_version().split("\n", 1)[0].removeprefix("tesseract ").strip()


def _ocr_system() -> str:
    """The line of a page's hOCR that names the Tesseract that read it."""
    return f"  <meta name='ocr-system' content='tesseract {tesseract_version()}' />\n"


def _hocr_head() -> str:
    # the document head the tesseract program writes around a page's hOCR (configs/hocr, hocr_font_info 0)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"\n'
            '    "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
            ' <head>\n  <title></title>\n'
            '  <meta http-equiv="Content-Type" content="text/html;charset=utf-8"/>\n'
            + _ocr_system() +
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


def read_array(image: np.ndarray, model: str, psm: int, tessdata: str = "") -> str:
    """Tesseract's hOCR of a grayscale image that is no file, such as an entry of a table; it is not kept."""
    api = _api(model, tessdata)
    api.SetPageSegMode(psm)
    height, width = image.shape
    api.SetImageBytes(np.ascontiguousarray(image).tobytes(), width, height, 1, width)
    api.SetSourceResolution(300)
    return _hocr_head() + api.GetHOCRText(0) + _HOCR_TAIL


Read = tuple[str, Box | None]  # an image's hOCR and the area it shows inside a margin of paper; None: the whole page


def _parse(read: Read, prefix: str) -> list[tuple[Box, RegionType, list[Line]]]:
    hocr, area = read
    if area is None:
        return parse_hocr(hocr, prefix)
    return within(parse_hocr(hocr, prefix, area.x - CROP_MARGIN, area.y - CROP_MARGIN), area)


def _write_alone(path: Path, image: np.ndarray) -> None:
    """Writes part of a page on a margin of paper; a file that shows the same keeps its time, and so its cached read."""
    m = CROP_MARGIN
    image = cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_CONSTANT, value=float(np.percentile(image, 75)))
    old = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
    if old is None or not np.array_equal(old, image):
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), image)


@functools.lru_cache(maxsize=64)
def _staves(bilevel: Path, changed: int) -> tuple[Staff, ...]:
    """The page's staves of music, which no reader of text shall see."""
    return tuple(find_staves((cv2.imread(str(bilevel), cv2.IMREAD_GRAYSCALE) < 128).view(np.uint8)))


def _ink(bilevel: Path, changed: int) -> np.ndarray:
    """The page's ink (uint8, 1 for ink) without staves."""
    ink = (cv2.imread(str(bilevel), cv2.IMREAD_GRAYSCALE) < 128).view(np.uint8)
    return without_staves(ink, _staves(bilevel, changed), 0)


def _gray(bilevel: Path, source: Path, changed: int) -> np.ndarray:
    """The page image that is read, without staves."""
    gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    return without_staves(gray, _staves(bilevel, changed), float(np.percentile(gray[::4, ::4], 75)), STAFF_MARGIN)


@functools.lru_cache(maxsize=64)
def _parts(bilevel: Path, source: Path, changed: int) -> tuple[tuple[Part, Path], ...]:
    """The parts of a page to read one after the other, each with its image: the page's own when it is whole and has no
    staves. Found once for the layout and all of its regions; changed: when the black-and-white image was last
    written."""
    parts = page_parts(_ink(bilevel, changed))
    if len(parts) == 1 and not _staves(bilevel, changed):
        return ((parts[0], source),)
    gray = _gray(bilevel, source, changed)
    out = []
    for n, part in enumerate(parts):
        b = part.box
        path = bilevel.parent / "crops" / f"part{n}-{b.x}-{b.y}-{b.w}-{b.h}.png"
        _write_alone(path, part.cut(gray, np.percentile(gray[b.y:b.bottom, b.x:b.right], 75)))
        out.append((part, path))
    return tuple(out)


@functools.lru_cache(maxsize=64)
def _unread(bilevel: Path, source: Path, changed: int, reads: tuple[Read, ...]) -> tuple[tuple[int, Box, Path], ...]:
    """Where each part of the page holds print that its read left out: (part, area on the page, its image)."""
    image, gray = _ink(bilevel, changed), None
    out = []
    parts = _parts(bilevel, source, changed)
    read = [[ln for _, _, found in _parse((hocr, area and Box(0, 0, area.w, area.h)), "part") for ln in found]
            for hocr, area in reads]
    everything = [ln for lines in read for ln in lines]
    for n, ((part, _), lines) in enumerate(zip(parts, read)):
        x, y = part.box.x, part.box.y
        areas, other = unread_areas(part.cut(image, 0), lines, line_height(lines, everything))
        if areas and gray is None:
            gray = _gray(bilevel, source, changed)
        for a in areas:
            on_page = Box(a.x + x, a.y + y, a.w, a.h)
            paper = np.percentile(gray[on_page.y:on_page.bottom, on_page.x:on_page.right], 75)
            crop = replace(part, box=on_page).cut(gray, paper)
            crop[cv2.dilate(other[a.y:a.bottom, a.x:a.right].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = paper
            path = bilevel.parent / "crops" / f"unread-{on_page.x}-{on_page.y}-{a.w}-{a.h}.png"
            _write_alone(path, crop)
            out.append((n, on_page, path))
    return tuple(out)


@functools.lru_cache(maxsize=64)
def _blocks(parts: tuple[Part, ...], reads: tuple[Read, ...], again: tuple[tuple[int, Read], ...],
            prefix: str) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
    """A page's blocks with their region ids, from the reads of its parts and of the areas those left out (each
    with its part's number). Parsed once per page: layout and every region's recognizer ask for the same page."""
    read_parts = []
    for n, (part_of_page, read) in enumerate(zip(parts, reads)):
        areas = [confident([ln for _, _, lines in _parse(area, f"{prefix}-u{i}") for ln in lines])
                 for i, (part, area) in enumerate(again) if part == n]
        blocks = add_lines(_parse(read, f"{prefix}-c{n}" if len(reads) > 1 else prefix), areas)
        read_parts.append((part_of_page, blocks))
    return tuple((f"{prefix}-r{order}", box, rtype, lines)
                 for order, (box, rtype, lines) in enumerate(footnotes_last(read_parts)))


@functools.lru_cache(maxsize=64)
def _beside(bilevel: Path, source: Path, changed: int, parts: tuple[Part, ...], reads: tuple[Read, ...],
            again: tuple[tuple[int, Read], ...], prefix: str) -> tuple[tuple[Beside, Path, Path], ...]:
    """Where a caption and the text beside it were read as one, with an image of each side."""
    blocks = [(box, rtype, lines) for _, box, rtype, lines in _blocks(parts, reads, again, prefix)]
    lines = [ln for _, _, found in blocks for ln in found]
    ink = _ink(bilevel, changed)
    out = []
    for found in captions_beside(ink, blocks, line_height(lines, lines)):
        gray, paths = _gray(bilevel, source, changed), []
        for b in (found.left, found.right):
            paths.append(bilevel.parent / "crops" / f"beside-{b.x}-{b.y}-{b.w}-{b.h}.png")
            _write_alone(paths[-1], gray[b.y:b.bottom, b.x:b.right])
        out.append((found, *paths))
    return tuple(out)


@functools.lru_cache(maxsize=64)
def _blocks_apart(parts: tuple[Part, ...], reads: tuple[Read, ...], again: tuple[tuple[int, Read], ...],
                  sides: tuple[tuple[Beside, Read, Read], ...], prefix: str
                  ) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
    """The page's blocks with captions and the text beside them apart, unless reading each alone was clearly less sure
    than both together: then the cut went through words."""
    blocks = [(box, rtype, lines) for _, box, rtype, lines in _blocks(parts, reads, again, prefix)]
    kept = []
    for n, (found, *read) in enumerate(sides):
        area = found.left.union(found.right)
        mixed = [ln for _, _, lines in blocks for ln in lines if area.y <= ln.box.y + ln.box.h / 2 < area.bottom
                 and ln.box.x < area.right and ln.box.right > area.x]
        left, right = ([ln for _, _, lines in _parse(r, f"{prefix}-s{n}{side}") for ln in lines]
                       for side, r in zip("lr", read))
        if left and right and mean_confidence(left + right) >= mean_confidence(mixed) - APART_LESS_SURE:
            kept.append((found, left, right))
    return tuple((f"{prefix}-r{order}", box, rtype, lines)
                 for order, (box, rtype, lines) in enumerate(with_captions(blocks, kept)))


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

    def program_version(self) -> str:
        return f"tesseract {tesseract_version()}"

    def hocr(self, image: Path, model: str, psm: int) -> str:
        """Tesseract's hOCR of the image; kept beside it, under a name made of the model and settings, and
        reused while newer than the image and the model files and made by this version of Tesseract."""
        models = f"-{hashlib.sha256(self.tessdata.encode()).hexdigest()[:8]}" if self.tessdata else ""
        cached = image.with_name(f"{image.stem}.tess-{model}{models}-psm{psm}.hocr")
        if is_current(cached, image, [self._file(name) for name in model.split("+")]):
            hocr = cached.read_text()
            if _ocr_system() in hocr:
                log.debug("tesseract %s -l %s psm %d: cached", image.name, model, psm)
                return hocr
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
        """The page's blocks (region id, box, type, lines) from one read of the full page (psm 3), or one of
        each part when printed rules part its columns (columns.py), without its staves of music (staves.py), with
        what those left out (unread.py). A
        caption that was read together with the text beside it is read again, each alone (captions.py)."""
        source, prefix = self.image_path(page, workspace), f"p{page.index:04d}"
        if not page.images.bilevel:
            whole = Part(Box(0, 0, page.width, page.height))
            return _blocks((whole,), ((self.hocr(source, model, 3), None),), (), prefix)
        bilevel = workspace.abs(page.images.bilevel)
        seen = bilevel, source, bilevel.stat().st_mtime_ns
        parts = _parts(*seen)
        if parts[0][1] != source:  # psm 4: a single column, of text of any sizes
            reads = tuple((self.hocr(path, model, 3 if part.box.w == page.width else 4), part.box)
                          for part, path in parts)
        else:
            reads = ((self.hocr(source, model, 3), None),)
        again = tuple((n, (self.hocr(path, model, 6), area)) for n, area, path in _unread(*seen, reads))
        read = tuple(part for part, _ in parts), reads, again
        if len(parts) > 1:
            return _blocks(*read, prefix)
        sides = tuple((found, (self.hocr(left, model, 6), found.left), (self.hocr(right, model, 6), found.right))
                      for found, left, right in _beside(*seen, *read, prefix))
        return _blocks_apart(*read, sides, prefix) if sides else _blocks(*read, prefix)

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

    def read_alone(self, page: Page, image: np.ndarray, area: Box, name: str, workspace: Workspace) -> list[Line]:
        """The words in an image (gray) of the one line of print that stands in an area of the page."""
        path = workspace.page_dir(page.index) / "crops" / f"{name}.png"
        _write_alone(path, image)
        read = self.config.hocr(path, self.model, 7), area
        return [ln for _, _, lines in _parse(read, f"p{page.index:04d}-{name}") for ln in lines]

    def read_entry(self, image: np.ndarray, x: int, y: int, block: bool = False) -> list[list[Line]]:
        """What a table's entry says, from a gray image of it alone whose corner is at x, y on the page, read in several
        ways, the usual one first. block: it may have several lines, and is read once."""
        def read(model: str, psm: int) -> list[Line]:
            hocr = read_array(image, model, psm, self.config.tessdata)
            return [ln for _, _, lines in parse_hocr(hocr, "entry", x, y) for ln in lines]

        if block:
            return [read(self.model, 6)]
        plain = SCRIPT_MODELS["Latn"]  # reads figures too, whatever the book's typeface
        reads = [read(self.model, 7), read(self.model, 8)] + ([read(plain, 7)] if plain != self.model else [])
        if sum(len(w.text) for ln in reads[0] for w in ln.words) <= 1:
            reads += [read(model, 10) for model in dict.fromkeys((self.model, plain))]
        return reads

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
