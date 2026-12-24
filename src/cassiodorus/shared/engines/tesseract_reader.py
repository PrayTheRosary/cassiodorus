"""Layout (stage 2) and text recognition (stage 3) with Tesseract, run in process through tesserocr.

The book probe (book_probe.py) picks the book's models first (tesseract_models.py). One full-page Tesseract run per page
then gives both the regions and their text: the layout analyzer and the recognizer for the book's script
share its cached hOCR (hocr_parser.py reads it). A recognizer for another script reads a region again from a
crop. Output is hOCR with character boxes, so every word comes back with glyph boxes and confidences.

Each worker thread keeps its Tesseract models loaded between pages (MAX_MODELS_PER_THREAD), so a page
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

from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.workspace import Workspace, is_current
from cassiodorus.shared.model import (
    Book,
    Box,
    Decisions,
    Line,
    Page,
    Provenance,
    Region,
    RegionType,
    TEXT_REGIONS,
    Word,
)
from .engine_interfaces import RegionRead
from .side_captions import SideBySideTexts, find_side_captions, split_off_captions
from .ruled_columns import PagePart, split_page_into_parts
from .footnotes import move_footnotes_last
from .hocr_parser import compute_mean_confidence, parse_hocr, clip_blocks
from .tesseract_models import (
    LANGUAGE_MODELS,
    SCRIPT_MODELS,
    SYSTEM_TESSDATA_FOLDER,
    get_models_by_script,
    get_book_script,
)
from .book_probe import LATIN_LANGUAGE_PROBES, NON_LATIN_PROBES, probe_book
from .music_staves import Staff, find_staves, remove_staves
from .unread_print import add_lines, keep_confident_lines, measure_line_height, find_unread_areas


log = logging.getLogger(__name__)
STAFF_MARGIN_PX = 3  # pixels around the ink of a staff that are taken off the page with it: its gray edges
CROP_MARGIN_PX = 12  # pixels around a region crop: Tesseract misreads letters touching the edge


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
MAX_MODELS_PER_THREAD = 2  # Tesseract models kept loaded by each worker thread (100-300 MB each)
# confidence that a caption and the text beside it may lose when each is read alone: a cut
MAX_SPLIT_CONFIDENCE_LOSS = 0.05
# through words loses far more
HOCR_VARIABLES = (("tessedit_create_hocr", "1"), ("hocr_font_info", "0"), ("hocr_char_boxes", "1"))
_HOCR_TAIL = " </body>\n</html>\n"
_thread_state = threading.local()


CAPITALS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


ImageRead = tuple[str,
                  Box | None]  # an image's hOCR and the area it shows inside a margin of paper; None: the whole page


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

    def get_image_path(self, page: Page, workspace: Workspace) -> Path:
        relative_path = getattr(page.images, self.image) or page.images.gray or page.images.master
        return workspace.to_absolute(relative_path)

    def model_files(self) -> list[Path]:
        """Every model a book may be read with: which ones is decided by the book probe."""
        chosen = {item.split(":")[-1] for spec in (self.latin, self.fraktur) for item in spec.split(",")}
        return [self._get_model_path(m) for m in sorted(chosen | {"frk"} | set(LANGUAGE_MODELS.values())
                                                        | set(SCRIPT_MODELS.values()) | set(LATIN_LANGUAGE_PROBES)
                                                        | set(NON_LATIN_PROBES))]

    def program_version(self) -> str:
        return f"tesseract {get_tesseract_version()}"

    def get_hocr(self, image: Path, model: str, psm: int) -> str:
        """Tesseract's hOCR of the image; kept beside it, under a name made of the model and settings, and
        reused while newer than the image and the model files and made by this version of Tesseract."""
        tessdata_suffix = f"-{hashlib.sha256(self.tessdata.encode()).hexdigest()[:8]}" if self.tessdata else ""
        cache_path = image.with_name(f"{image.stem}.tess-{model}{tessdata_suffix}-psm{psm}.hocr")
        if is_current(cache_path, image, [self._get_model_path(name) for name in model.split("+")]):
            hocr = cache_path.read_text()
            if _build_ocr_system_line() in hocr:
                log.debug("tesseract %s -l %s psm %d: cached", image.name, model, psm)
                return hocr
        start = time.monotonic()
        try:
            hocr = read_hocr(image, model, psm, self.tessdata)
        except RuntimeError as e:
            raise RuntimeError(f"tesseract failed on {image.name}: {e}") from e
        partial_path = cache_path.with_name(cache_path.name
                                            + ".part")  # a run stopped mid-write leaves no cut-off cache
        partial_path.write_text(hocr)
        os.replace(partial_path, cache_path)
        log.debug("tesseract %s -l %s psm %d: %.1f s", image.parent.name + "/" + image.name, model, psm,
                  time.monotonic() - start)
        return hocr

    def read_page_blocks(self, page: Page, workspace: Workspace,
                         model: str) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
        """The page's blocks (region id, box, type, lines) from one read of the full page (psm 3), or one of
        each part when printed rules part its columns (ruled_columns.py), without its staves of music (music_staves.py),
        with what those left out (unread_print.py). A
        caption that was read together with the text beside it is read again, each alone (side_captions.py)."""
        source, prefix = self.get_image_path(page, workspace), f"p{page.index:04d}"
        if not page.images.bilevel:
            whole_page = PagePart(Box(0, 0, page.width, page.height))
            return _build_blocks((whole_page,), ((self.get_hocr(source, model, 3), None),), (), prefix)
        bilevel = workspace.to_absolute(page.images.bilevel)
        page_files = bilevel, source, bilevel.stat().st_mtime_ns
        parts = _cut_page_parts(*page_files)
        if parts[0][1] != source:  # psm 4: a single column, of text of any sizes
            part_reads = tuple((self.get_hocr(path, model, 3 if part.box.w == page.width else 4), part.box)
                               for part, path in parts)
        else:
            part_reads = ((self.get_hocr(source, model, 3), None),)
        area_reads = tuple((n, (self.get_hocr(path, model, 6), area))
                           for n, area, path in _cut_unread_areas(*page_files, part_reads))
        page_reads = tuple(part for part, _ in parts), part_reads, area_reads
        if len(parts) > 1:
            return _build_blocks(*page_reads, prefix)
        sides = tuple((found, (self.get_hocr(left, model, 6), found.left),
                       (self.get_hocr(right, model, 6), found.right))
                      for found, left, right in _cut_side_captions(*page_files, *page_reads, prefix))
        return _build_separated_blocks(*page_reads, sides, prefix) if sides else _build_blocks(*page_reads, prefix)

    def read_crop(self, page: Page, box: Box, model: str, psm: int, tag: str,
                  workspace: Workspace) -> tuple[str, int, int]:
        """Run Tesseract on a crop of the page image; returns the hOCR and the crop's offset."""
        image = cv2.imread(str(self.get_image_path(page, workspace)), cv2.IMREAD_GRAYSCALE)
        h, w = image.shape
        x0, y0 = max(box.x - CROP_MARGIN_PX, 0), max(box.y - CROP_MARGIN_PX, 0)
        x1, y1 = min(box.right + CROP_MARGIN_PX, w), min(box.bottom + CROP_MARGIN_PX, h)
        crops_dir = workspace.make_page_folder(page.index) / "crops"
        crops_dir.mkdir(exist_ok=True)
        crop_path = crops_dir / f"{tag}.png"
        if not crop_path.exists():
            cv2.imwrite(str(crop_path), image[y0:y1, x0:x1])
        return self.get_hocr(crop_path, model, psm), x0, y0

    def _get_model_path(self, model: str) -> Path:
        return (Path(self.tessdata) if self.tessdata else SYSTEM_TESSDATA_FOLDER) / f"{model}.traineddata"


@dataclass(frozen=True)
class TesseractLayout:
    """Book probe, then regions and their reading order from Tesseract's page segmentation (psm 3)."""

    config: TesseractConfig = TesseractConfig()
    decisions: Decisions | None = None
    kind = BackendKind.LOCAL
    name = "tesseract-layout"

    def is_available(self) -> bool:
        return is_tesseract_available()

    def probe(self, book: Book, workspace: Workspace, workers: int = 1) -> tuple[Decisions | None, list[str]]:
        return probe_book(self.config, book, workspace, workers)

    def bind_to_book(self, decisions: Decisions | None) -> TesseractLayout:
        return replace(self, decisions=decisions)

    def analyze(self, page: Page, workspace: Workspace) -> list[Region]:
        script = get_book_script(self.decisions)
        blocks = self.config.read_page_blocks(page, workspace, get_models_by_script(self.decisions)[script])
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
        return get_models_by_script(self.decisions)[self.script]

    def is_available(self) -> bool:
        return is_tesseract_available()

    def bind_to_book(self, decisions: Decisions | None) -> TesseractRecognizer:
        return replace(self, decisions=decisions)

    def recognize(self, page: Page, region: Region, workspace: Workspace) -> RegionRead:
        region_lines = None
        page_model = get_models_by_script(self.decisions)[get_book_script(self.decisions)]
        if self.model == page_model:  # the model layout read the page with
            region_lines = next((lines for rid, _, _, lines in self.config.read_page_blocks(page, workspace, page_model)
                                 if rid == region.id), None)
        if not region_lines:  # not read with the page, or the page read found no lines in it: read the block alone
            hocr, dx, dy = self.config.read_crop(page, region.box, self.model, 6, region.id, workspace)
            region_lines = [ln for _, _, lines in parse_hocr(hocr, f"{region.id}-{self.model}", dx, dy) for ln in lines]
        return RegionRead(region.id, compute_mean_confidence(region_lines), self._build_provenance(),
                          lines=region_lines)

    def read_alone(self, page: Page, image: np.ndarray, area: Box, name: str, workspace: Workspace) -> list[Line]:
        """The words in an image (gray) of the one line of print that stands in an area of the page."""
        path = workspace.make_page_folder(page.index) / "crops" / f"{name}.png"
        _write_part_image(path, image)
        image_read = self.config.get_hocr(path, self.model, 7), area
        return [ln for _, _, lines in _parse_read(image_read, f"p{page.index:04d}-{name}") for ln in lines]

    def read_entry(self, image: np.ndarray, x: int, y: int, block: bool = False) -> list[list[Line]]:
        """What a table's entry says, from a gray image of it alone whose corner is at x, y on the page, read in several
        ways, the usual one first. block: it may have several lines, and is read once."""
        def read_lines(model: str, psm: int) -> list[Line]:
            hocr = read_array(image, model, psm, self.config.tessdata)
            return [ln for _, _, lines in parse_hocr(hocr, "entry", x, y) for ln in lines]

        if block:
            return [read_lines(self.model, 6)]
        latin_model = SCRIPT_MODELS["Latn"]  # reads figures too, whatever the book's typeface
        reads = [read_lines(self.model, 7), read_lines(self.model, 8)] + ([read_lines(latin_model, 7)]
                                                                          if latin_model != self.model else [])
        if sum(len(w.text) for ln in reads[0] for w in ln.words) <= 1:
            reads += [read_lines(model, 10) for model in dict.fromkeys((self.model, latin_model))]
        return reads

    def reread(self, page: Page, region: Region, words: list[Word], script: str, workspace: Workspace) -> list[Word]:
        reread_words = []
        for word_idx, word in enumerate(words):
            hocr, dx, dy = self.config.read_crop(page, word.box, self.model, 8,
                                                 f"{region.id}-w{word.box.x}-{word.box.y}-{word_idx}", workspace)
            found_words = [w for _, _, lines in parse_hocr(hocr, "w", dx, dy) for ln in lines for w in ln.words]
            if found_words:
                text = " ".join(w.text for w in found_words)
                glyphs = [g for w in found_words for g in w.glyphs]
                confidence = sum(w.confidence for w in found_words) / len(found_words)
                reread_words.append(Word(text, word.box, confidence, word.style_id, glyphs, script, word.language))
            else:
                reread_words.append(Word(word.text, word.box, 0.0, word.style_id, word.glyphs, script, word.language))
        return reread_words

    def _build_provenance(self) -> Provenance:
        return Provenance("first_read", self.name, model=self.model, version=get_tesseract_version())


def read_array(image: np.ndarray, model: str, psm: int, tessdata: str = "") -> str:
    """Tesseract's hOCR of a grayscale image that is no file, such as an entry of a table; it is not kept."""
    api = _get_api(model, tessdata)
    api.SetPageSegMode(psm)
    height, width = image.shape
    api.SetImageBytes(np.ascontiguousarray(image).tobytes(), width, height, 1, width)
    api.SetSourceResolution(300)
    return _build_hocr_head() + api.GetHOCRText(0) + _HOCR_TAIL


@functools.lru_cache(maxsize=1)
def is_tesseract_available() -> bool:
    return bool(tesserocr.get_languages()[1])


@functools.lru_cache(maxsize=1)
def get_tesseract_version() -> str:
    return tesserocr.tesseract_version().split("\n", 1)[0].removeprefix("tesseract ").strip()


def read_capital(image, model: str, tessdata: str = "") -> str:
    """The one capital letter (A-Z) in a grayscale image (a uint8 array), as Tesseract reads a single
    character (psm 10); "" when it reads none or more than one. Uses its own handle per thread, so the
    letter whitelist never reaches the handles that read text."""
    loaded_apis = _thread_state.__dict__.setdefault("capital_apis", {})
    api = loaded_apis.get((model, tessdata))
    if api is None:
        data_options = {"path": str(Path(tessdata).resolve()) + "/"} if tessdata else {}
        api = loaded_apis[(model, tessdata)] = tesserocr.PyTessBaseAPI(lang=model, psm=10, **data_options)
        api.SetVariable("tessedit_char_whitelist", CAPITALS)
    height, width = image.shape[:2]
    api.SetImageBytes(image.tobytes(), width, height, 1, width)
    text = api.GetUTF8Text().strip()
    return text if len(text) == 1 and text in CAPITALS else ""


def read_hocr(image: Path, model: str, psm: int, tessdata: str = "") -> str:
    """Tesseract's hOCR of an image file, as `tesseract IMAGE stdout -l MODEL --psm PSM -c hocr_char_boxes=1
    hocr` writes it."""
    api = _get_api(model, tessdata)
    api.SetPageSegMode(psm)
    api.SetImageFile(str(image))
    body = api.GetHOCRText(0)
    body = body.replace("title='image \"unknown\";", f"title='image \"{_escape_hocr(str(image))}\";", 1)
    return _build_hocr_head() + body + _HOCR_TAIL


@functools.lru_cache(maxsize=64)
def _cut_unread_areas(bilevel: Path, source: Path, changed: int,
                      reads: tuple[ImageRead, ...]) -> tuple[tuple[int, Box, Path], ...]:
    """Where each part of the page holds print that its read left unread_images: (part, area on the page, its image)."""
    page_ink, gray = _load_ink(bilevel, changed), None
    unread_images = []
    parts = _cut_page_parts(bilevel, source, changed)
    part_lines = [[ln for _, _, found in _parse_read((hocr, area and Box(0, 0, area.w, area.h)), "part")
                   for ln in found]
                  for hocr, area in reads]
    page_lines = [ln for lines in part_lines for ln in lines]
    for part_idx, ((part, _), lines) in enumerate(zip(parts, part_lines)):
        x, y = part.box.x, part.box.y
        areas, other_ink = find_unread_areas(part.cut(page_ink, 0), lines, measure_line_height(lines, page_lines))
        if areas and gray is None:
            gray = _load_gray(bilevel, source, changed)
        for area in areas:
            page_area = Box(area.x + x, area.y + y, area.w, area.h)
            paper = np.percentile(gray[page_area.y:page_area.bottom, page_area.x:page_area.right], 75)
            crop = replace(part, box=page_area).cut(gray, paper)
            crop[cv2.dilate(other_ink[area.y:area.bottom, area.x:area.right].astype(np.uint8),
                            np.ones((5, 5), np.uint8)) > 0] = paper
            path = bilevel.parent / "crops" / f"unread-{page_area.x}-{page_area.y}-{area.w}-{area.h}.png"
            _write_part_image(path, crop)
            unread_images.append((part_idx, page_area, path))
    return tuple(unread_images)


@functools.lru_cache(maxsize=64)
def _cut_page_parts(bilevel: Path, source: Path, changed: int) -> tuple[tuple[PagePart, Path], ...]:
    """The parts of a page to read one after the other, each with its image: the page's own when it is whole and has no
    staves. Found once for the layout and all of its regions; changed: when the black-and-white image was last
    written."""
    parts = split_page_into_parts(_load_ink(bilevel, changed))
    if len(parts) == 1 and not _find_page_staves(bilevel, changed):
        return ((parts[0], source),)
    gray = _load_gray(bilevel, source, changed)
    part_images = []
    for part_idx, part in enumerate(parts):
        box = part.box
        path = bilevel.parent / "crops" / f"part{part_idx}-{box.x}-{box.y}-{box.w}-{box.h}.png"
        _write_part_image(path, part.cut(gray, np.percentile(gray[box.y:box.bottom, box.x:box.right], 75)))
        part_images.append((part, path))
    return tuple(part_images)


@functools.lru_cache(maxsize=64)
def _cut_side_captions(bilevel: Path, source: Path, changed: int, parts: tuple[PagePart, ...],
                       reads: tuple[ImageRead, ...], area_reads: tuple[tuple[int, ImageRead], ...],
                       prefix: str) -> tuple[tuple[SideBySideTexts, Path, Path], ...]:
    """Where a caption and the text beside it were read as one, with an image of each side."""
    blocks = [(box, rtype, lines) for _, box, rtype, lines in _build_blocks(parts, reads, area_reads, prefix)]
    lines = [ln for _, _, found in blocks for ln in found]
    ink = _load_ink(bilevel, changed)
    side_images = []
    for texts in find_side_captions(ink, blocks, measure_line_height(lines, lines)):
        gray, paths = _load_gray(bilevel, source, changed), []
        for box in (texts.left, texts.right):
            paths.append(bilevel.parent / "crops" / f"beside-{box.x}-{box.y}-{box.w}-{box.h}.png")
            _write_part_image(paths[-1], gray[box.y:box.bottom, box.x:box.right])
        side_images.append((texts, *paths))
    return tuple(side_images)


@functools.lru_cache(maxsize=64)
def _build_separated_blocks(parts: tuple[PagePart, ...], reads: tuple[ImageRead, ...],
                            area_reads: tuple[tuple[int, ImageRead], ...],
                            sides: tuple[tuple[SideBySideTexts, ImageRead, ImageRead], ...], prefix: str
                            ) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
    """The page's blocks with captions and the text beside them apart, unless reading each alone was clearly less sure
    than both together: then the cut went through words."""
    blocks = [(box, rtype, lines) for _, box, rtype, lines in _build_blocks(parts, reads, area_reads, prefix)]
    kept_sides = []
    for pair_idx, (texts, *side_reads) in enumerate(sides):
        area = texts.left.union(texts.right)
        mixed_lines = [ln for _, _, lines in blocks for ln in lines if area.y <= ln.box.y + ln.box.h / 2 < area.bottom
                       and ln.box.x < area.right and ln.box.right > area.x]
        left_lines, right_lines = ([ln for _, _, lines in _parse_read(r, f"{prefix}-s{pair_idx}{side}") for ln in lines]
                                   for side, r in zip("lr", side_reads))
        if (left_lines and right_lines
            and compute_mean_confidence(left_lines + right_lines) >= compute_mean_confidence(mixed_lines)
            - MAX_SPLIT_CONFIDENCE_LOSS):
            kept_sides.append((texts, left_lines, right_lines))
    return tuple((f"{prefix}-r{order}", box, rtype, lines)
                 for order, (box, rtype, lines) in enumerate(split_off_captions(blocks, kept_sides)))


@functools.lru_cache(maxsize=64)
def _build_blocks(parts: tuple[PagePart, ...], reads: tuple[ImageRead, ...],
                  area_reads: tuple[tuple[int, ImageRead], ...],
                  prefix: str) -> tuple[tuple[str, Box, RegionType, list[Line]], ...]:
    """A page's blocks with their region ids, from the reads of its parts and of the areas those left out (each
    with its part's number). Parsed once per page: layout and every region's recognizer ask for the same page."""
    read_parts = []
    for part_idx, (part_of_page, read) in enumerate(zip(parts, reads)):
        areas = [keep_confident_lines([ln for _, _, lines in _parse_read(area, f"{prefix}-u{i}") for ln in lines])
                 for i, (part, area) in enumerate(area_reads) if part == part_idx]
        blocks = add_lines(_parse_read(read, f"{prefix}-c{part_idx}" if len(reads) > 1 else prefix), areas)
        read_parts.append((part_of_page, blocks))
    return tuple((f"{prefix}-r{order}", box, rtype, lines)
                 for order, (box, rtype, lines) in enumerate(move_footnotes_last(read_parts)))


def _write_part_image(path: Path, image: np.ndarray) -> None:
    """Writes part of a page on a margin of paper; a file that shows the same keeps its time, and so its cached read."""
    margin = CROP_MARGIN_PX
    image = cv2.copyMakeBorder(image, margin, margin, margin, margin, cv2.BORDER_CONSTANT,
                               value=float(np.percentile(image, 75)))
    old_image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
    if old_image is None or not np.array_equal(old_image, image):
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), image)


def _get_api(model: str, tessdata: str):
    """This thread's Tesseract handle for the model, loaded on first use; the least recently used model
    is unloaded past MAX_MODELS_PER_THREAD. A handle is never shared between threads."""
    loaded_apis = _thread_state.__dict__.setdefault("apis", OrderedDict())
    key = (model, tessdata)
    api = loaded_apis.pop(key, None)
    if api is None:
        data_options = {"path": str(Path(tessdata).resolve()) + "/"} if tessdata else {}
        api = tesserocr.PyTessBaseAPI(lang=model, **data_options)
        for name, value in HOCR_VARIABLES:
            if not api.SetVariable(name, value):
                raise RuntimeError(f"tesseract has no variable {name}")
        while len(loaded_apis) >= MAX_MODELS_PER_THREAD:
            loaded_apis.popitem(last=False)[1].End()
    loaded_apis[key] = api
    return api


def _build_hocr_head() -> str:
    # the document head the tesseract program writes around a page's hOCR (configs/hocr, hocr_font_info 0)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"\n'
            '    "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">\n'
            ' <head>\n  <title></title>\n'
            '  <meta http-equiv="Content-Type" content="text/html;charset=utf-8"/>\n'
            + _build_ocr_system_line() +
            "  <meta name='ocr-capabilities' content='ocr_page ocr_carea ocr_par ocr_line ocrx_word ocrp_wconf'/>\n"
            " </head>\n <body>\n")


def _build_ocr_system_line() -> str:
    """The line of a page's hOCR that names the Tesseract that read it."""
    return f"  <meta name='ocr-system' content='tesseract {get_tesseract_version()}' />\n"


def _escape_hocr(text: str) -> str:
    # Tesseract's HOcrEscape
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))


def _load_ink(bilevel: Path, changed: int) -> np.ndarray:
    """The page's ink (uint8, 1 for ink) without staves."""
    ink = (cv2.imread(str(bilevel), cv2.IMREAD_GRAYSCALE) < 128).view(np.uint8)
    return remove_staves(ink, _find_page_staves(bilevel, changed), 0)


def _load_gray(bilevel: Path, source: Path, changed: int) -> np.ndarray:
    """The page image that is read, without staves."""
    gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    return remove_staves(gray, _find_page_staves(bilevel, changed), float(np.percentile(gray[::4, ::4], 75)),
                         STAFF_MARGIN_PX)


@functools.lru_cache(maxsize=64)
def _find_page_staves(bilevel: Path, changed: int) -> tuple[Staff, ...]:
    """The page's staves of music, which no reader of text shall see."""
    return tuple(find_staves((cv2.imread(str(bilevel), cv2.IMREAD_GRAYSCALE) < 128).view(np.uint8)))


def _parse_read(read: ImageRead, prefix: str) -> list[tuple[Box, RegionType, list[Line]]]:
    hocr, area = read
    if area is None:
        return parse_hocr(hocr, prefix)
    return clip_blocks(parse_hocr(hocr, prefix, area.x - CROP_MARGIN_PX, area.y - CROP_MARGIN_PX), area)
