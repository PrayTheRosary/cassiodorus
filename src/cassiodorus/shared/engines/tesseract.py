"""Layout (stage 2) and text recognition (stage 3) with Tesseract, run in process through tesserocr.

Before layout, a book probe reads a few pages with the Latin and the Fraktur script models and asks
which read gives real words (language.identify): that settles the book's typeface (Latn or Latf) and
language(s), and so the Tesseract model used for the whole book (MODEL_MODES). Greek, Cyrillic and
Hebrew models are tried only when neither Latin read looks like any language.

One full-page Tesseract run per page then gives both the regions and their text; the layout analyzer
and the recognizer for the book's script share that run through a TesseractSession. A recognizer for
another script reads a region again from a crop. Output is hOCR with character boxes, so every word
comes back with glyph boxes and confidences.

Each worker thread keeps its Tesseract models loaded between pages (API_MODELS_PER_THREAD), so a page
read no longer pays for starting a program and loading a model. The hOCR written is byte for byte what
the tesseract program writes for the same image, model and settings, so cached reads stay valid.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2

from cassiodorus.shared.core.config import BackendKind
from cassiodorus.shared.core.paths import MODELS as REPO_MODELS
from cassiodorus.shared.core.workspace import Workspace, is_current
from cassiodorus.shared.model import Baseline, Book, Box, Decisions, Glyph, Line, Page, Provenance, Region, RegionType, TEXT_REGIONS, Word
from cassiodorus.shared.text.language import LanguageGuess, identify
from cassiodorus.shared.text.scripts import text_script
from .base import RegionRead

log = logging.getLogger(__name__)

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


# BCP 47 language -> Tesseract language model
LANGUAGE_MODELS = {"en": "eng", "fr": "fra", "de": "deu", "it": "ita", "es": "spa", "pt": "por", "ca": "cat",
                   "pl": "pol", "cs": "ces", "sv": "swe", "da": "dan", "nl": "nld", "hu": "hun", "la": "lat",
                   "ro": "ron", "vi": "vie", "el": "ell", "ru": "rus", "uk": "ukr", "he": "heb"}
# Script -> model. Only the Latin and Fraktur script models are installed; the others use a language model.
SCRIPT_MODELS = {"Latn": "Latin", "Latf": "Fraktur", "Grek": "ell", "Cyrl": "rus", "Hebr": "heb"}
NON_LATIN_PROBES = {"ell": "Grek", "rus": "Cyrl", "heb": "Hebr"}
# How the book's model is built from its script and languages:
#   script: the script model only;  lang: the language models;  lang+script: both (slower, wider charset)
MODEL_MODES = ("script", "lang", "lang+script")
PROBE_POSITIONS = (0.35, 0.5, 0.65)  # where in the book the probe pages are taken from
LATIN_LANGUAGE_PROBES = ("vie",)  # tried when the Latin model's read shows no language...
MIN_LANGUAGE_PROBE_CONFIDENCE = 0.5  # ...and taken only with at least this mean word confidence
FRAKTUR_LEAD = 0.05  # Fraktur when the Fraktur model's mean word confidence leads Latin's by more than this


def pick_model(spec: str, languages: tuple[str, ...]) -> str:
    """A script model from a spec: "Model", or per language "de:Latin_ce,*:Latin" (first listed language
    of the book that has an entry; * for the rest)."""
    if ":" not in spec:
        return spec
    table = dict(item.split(":", 1) for item in spec.split(","))
    return next((table[lang] for lang in languages if lang in table), table.get("*", ""))


def book_model(script: str, languages: tuple[str, ...], mode: str, fraktur: str = "Fraktur", latin: str = "Latin",
               frk: bool = True) -> str:
    """Tesseract -l value for a book. Fraktur books keep the Fraktur script model (plus frk for German):
    the language models for German, Danish etc. are trained on Antiqua. fraktur and latin name the script
    models to use (e.g. our fine-tuned ones), and mode one of MODEL_MODES, all as pick_model specs
    ("vi:script,*:lang+script": a language whose own script model is trained needs no language model)."""
    mode = pick_model(mode, languages) or "lang+script"
    if script == "Latf":
        # frk (German Fraktur) alongside the script model: 1.7% vs 3.0% adjusted CER on dev German Fraktur
        return pick_model(fraktur, languages) + ("+frk" if frk and "de" in languages else "")
    script_model = pick_model(latin, languages) if script == "Latn" else SCRIPT_MODELS.get(script, "Latin")
    langs = [LANGUAGE_MODELS[lang] for lang in languages if lang in LANGUAGE_MODELS]
    if mode == "script" or not langs:
        return script_model
    if mode == "lang":
        return "+".join(langs)
    return "+".join(langs + [script_model])


ALPHABETS = REPO_MODELS / "alphabets"
SYSTEM_TESSDATA = Path("/usr/share/tesseract-ocr/5/tessdata")
MISSING_LETTER_SHARE = 0.001  # a letter the book uses this often (of all letters read)...
MISSING_LETTER_COUNT = 3  # ...and at least this many times...
MISSING_LETTER_WORDS = 2  # ...in this many different words must be in every model the book is read with


def model_alphabet(name: str, tessdata: str = "") -> frozenset[str]:
    """The characters a Tesseract model can write (its LSTM unicharset); empty if the model is not found.
    Kept in models/alphabets/, keyed by the model file's size and time."""
    path = (Path(tessdata) if tessdata else SYSTEM_TESSDATA) / f"{name}.traineddata"
    if not path.exists():
        return frozenset()
    real = path.resolve()
    stat = real.stat()
    key = hashlib.sha256(f"{real}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    cached = ALPHABETS / f"{name}-{key}.txt"
    if not cached.exists():
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / f"{name}."
            subprocess.run(["combine_tessdata", "-u", str(real), str(prefix)], capture_output=True, check=True)
            lines = Path(f"{prefix}lstm-unicharset").read_text(encoding="utf-8").splitlines()[1:]
        ALPHABETS.mkdir(parents=True, exist_ok=True)
        cached.write_text("\n".join(ln.split(" ", 1)[0] for ln in lines if ln.strip()), encoding="utf-8")
    return frozenset(cached.read_text(encoding="utf-8").splitlines())


def missing_letters(text: str, alphabet: frozenset[str]) -> list[str]:
    """Letters `text` uses often (MISSING_LETTER_SHARE, MISSING_LETTER_COUNT) inside words, that
    `alphabet` lacks. Only letters in words of two letters or more, and in MISSING_LETTER_WORDS different
    words, count: a symbol or ornament read as a letter stands alone (Marinetti: "Ø" four times)."""
    words = [w for w in (t.strip(".,;:!?()[]«»\"'’-") for t in unicodedata.normalize("NFC", text).split())
             if sum(ch.isalpha() for ch in w) >= 2]
    letters = Counter(ch for w in words for ch in w if ch.isalpha())
    spread = Counter(ch for w in set(words) for ch in set(w) if ch.isalpha())
    total = sum(letters.values())
    return sorted(ch for ch, n in letters.items()
                  if n >= MISSING_LETTER_COUNT and n >= MISSING_LETTER_SHARE * total
                  and spread[ch] >= MISSING_LETTER_WORDS and ch not in alphabet)


def complete_models(model: str, script_text: str, tessdata: str = "") -> tuple[str, list[str]]:
    """Drop from a combined -l value each language model that lacks letters the script model reads often
    in the book (Tesseract's lat has no æ, œ or ú, which liturgical Latin is full of; read with it, æ
    comes out as "se"). Returns the -l value and a note per model dropped."""
    parts = model.split("+")
    if len(parts) < 2:
        return model, []
    keep, notes = [], []
    for part in parts:
        if part in LANGUAGE_MODELS.values():
            alphabet = model_alphabet(part, tessdata)
            missing = missing_letters(script_text, alphabet) if alphabet else []
            if missing:
                notes.append(f"language model {part} dropped: it cannot write {' '.join(missing)}, "
                             "which the book uses")
                continue
        keep.append(part)
    return "+".join(keep), notes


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


def book_models(decisions: Decisions | None) -> dict[str, str]:
    """Script -> Tesseract model for this book: the probe's choice for the book's script, defaults for the rest."""
    return {**SCRIPT_MODELS, **(decisions.models if decisions else {})}


def book_script(decisions: Decisions | None) -> str:
    return decisions.script if decisions else "Latn"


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


def _page_text(hocr: str) -> str:
    return "\n".join(ln.text for _, _, lines in parse_hocr(hocr, "probe") for ln in lines)


def _probe_text(config: TesseractConfig, pages: list[Page], model: str, workspace: Workspace) -> str:
    return "\n".join(_page_text(config.hocr(config.image_path(p, workspace), model, 3)) for p in pages)


def _probe_confidence(config: TesseractConfig, pages: list[Page], model: str, workspace: Workspace) -> float:
    hocr = [config.hocr(config.image_path(p, workspace), model, 3) for p in pages]
    lines = [ln for h in hocr for _, _, ls in parse_hocr(h, "probe") for ln in ls]
    return _mean_confidence(lines)


def probe_book(config: TesseractConfig, book: Book, workspace: Workspace,
               workers: int = 1) -> tuple[Decisions | None, list[str]]:
    """Book probe: decide the book's script, languages and Tesseract model from a few pages read with each
    candidate model. Returns the decisions and notes for the report. The reads every book needs (Latin
    and Fraktur, each probe page) are made `workers` at a time first, into the hOCR cache."""
    if not book.pages:
        return None, []
    picks = sorted({min(int(len(book.pages) * f), len(book.pages) - 1) for f in PROBE_POSITIONS})
    pages = [book.pages[i] for i in picks]
    reads = [(config.image_path(p, workspace), m) for m in ("Latin", "Fraktur") for p in pages]
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(reads)))) as pool:
        list(pool.map(lambda read: config.hocr(read[0], read[1], 3), reads))
    text = functools.partial(_probe_text, config, pages, workspace=workspace)
    confidence = functools.partial(_probe_confidence, config, pages, workspace=workspace)
    guesses: dict[str, LanguageGuess] = {m: identify(text(m)) for m in ("Latin", "Fraktur")}
    # Typeface from the models' mean word confidence: function words cannot tell, since each model
    # reads the other typeface well enough (dev: Fraktur books +0.10 to +0.18 for the Fraktur model,
    # Antiqua books -0.01 to -0.08).
    lead = confidence("Fraktur") - confidence("Latin")
    best = "Fraktur" if lead > FRAKTUR_LEAD and guesses["Fraktur"].languages else "Latin"
    if not guesses[best].languages:
        best = max(guesses, key=lambda m: guesses[m].rate)
    script = "Latn" if best == "Latin" else "Latf"
    if not guesses[best].languages and script == "Latn":
        # the Latin model drops the stacked marks some languages' function words need (Vietnamese)
        # (a read of Greek or Cyrillic print by the vie model is full of Vietnamese marks too, but
        # with little confidence: dev 0.22-0.30, against 0.69 for a Vietnamese book)
        floor = max(confidence(best), MIN_LANGUAGE_PROBE_CONFIDENCE)
        for model in LATIN_LANGUAGE_PROBES:
            guesses[model] = identify(text(model))
            if guesses[model].languages and guesses[model].rate > guesses[best].rate and confidence(model) > floor:
                best = model
    if not guesses[best].languages:  # no Latin-script read is language: try other scripts
        # a model writes its own script whatever the page shows, and a garbled read can hit a short
        # function word now and then; so another script must also be read with more confidence
        floor = confidence(best)
        for model, code in NON_LATIN_PROBES.items():
            read = text(model)
            guesses[model] = identify(read)
            if (guesses[model].rate > guesses[best].rate and text_script(read) == code
                    and (conf := confidence(model)) > floor):
                best, script, floor = model, code, conf
    langs = guesses[best].languages
    model = book_model(script, langs, config.mode, config.fraktur, config.latin, config.frk)
    model, dropped = complete_models(model, text(model.split("+")[-1]), config.tessdata)
    rates = {m: round(g.rate, 3) for m, g in guesses.items()}
    decisions = Decisions(script, list(langs), {script: model}, picks, rates)
    shown = ", ".join(f"{m} {g.rate:.2f}" for m, g in guesses.items())
    return decisions, dropped + [
        f"book probe on pages {', '.join(str(i) for i in picks)}: script {script}, "
        f"languages {', '.join(langs) or 'none recognized'}, model {model} (function-word rates: {shown}; "
        f"Fraktur confidence lead {lead:+.3f})"]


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
        return RegionRead(region.id, _mean_confidence(cached), self._provenance(), lines=cached)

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
