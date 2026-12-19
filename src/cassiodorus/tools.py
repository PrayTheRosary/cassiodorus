"""Interfaces for the non-recognizer tools each stage needs, and the Toolkit that carries a run's choices.

Every slot starts empty. A stage with an empty slot degrades instead of blocking (see each stage),
except ingest: without a page extractor there is nothing to work on.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from cassiodorus.shared.core.identity import describe, model_hashes, tool_modules
from cassiodorus.shared.core.paths import MODELS as REPO_MODELS
from cassiodorus.shared.core.settings import Settings, settings
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.base import Judge, LayoutAnalyzer, PageReader, Recognizer
from cassiodorus.stages.ingest.sources import ExtractedPage
from cassiodorus.shared.model import Book, Box, Page, Region
from cassiodorus.stages.typography.loop import TypographyParts


class PageExtractor(Protocol):
    """Stage 0: pull each page's scan out of the source at native resolution (no resampling).

    The source is a PDF, a DjVu file, or a folder of page images.
    """

    name: str

    def extract(self, source: Path, workspace: Workspace) -> list[ExtractedPage]: ...


class Preprocessor(Protocol):
    """Stage 1: split spreads, deskew, dewarp, crop; write gray and bilevel copies. May return 2 pages for 1."""

    name: str

    def process(self, page: Page, workspace: Workspace) -> list[Page]: ...


class ScriptTagger(Protocol):
    """Stage 3: first estimate of each word's script and typeface (Latn, Latf, Grek, Cyrl, Hebr) from pixels.

    Only a first estimate: the typography loop re-decides every word with the rebuilt fonts as evidence.
    """

    name: str

    def region_script(self, page: Page, region: Region, workspace: Workspace) -> str | None:
        """Before reading: the region's main script, so it reaches a recognizer for it."""

    def tag_words(self, page: Page, region: Region, workspace: Workspace) -> Region:
        """After reading: the region with each word's script (Word.script) estimated from its pixels."""


class TextLayer(Protocol):
    """Stage 3, after the regions are read: on a page whose source carries the text it is set in (a
    born-digital PDF), put that text in place of the read one. Returns the page and a
    recognize.textlayer.LayerUse, or the page as it was and None where there is no such text."""

    name: str

    def available(self) -> bool: ...

    def correct(self, page: Page, workspace: Workspace) -> tuple[Page, object | None]: ...


class StructureAnalyzer(Protocol):
    """Stage 5: headings, paragraphs, footnotes, line-end hyphens, running headers, cross-page joins."""

    name: str

    def analyze(self, book: Book, workspace: Workspace) -> Book: ...


class Cropper(Protocol):
    """Stage 6: cut a box out of a page image into a standalone image file."""

    name: str

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], dest: Path, workspace: Workspace,
             print_only: bool = False) -> Path: ...

    def clear(self, layer: Path, boxes: list[Box], dest: Path) -> Path | None:
        """The transparent layer without its ink in the boxes (its own pixels); None when nothing is left."""

    def color_layer(self, page: Page, layer: Path, box_xywh: tuple[int, int, int, int], dest: Path,
                    workspace: Workspace) -> Path | None:
        """`layer`, a gray image with transparency made from the box, in the page's colors; None if it has none."""


@dataclass
class Toolkit:
    page_extractor: PageExtractor | None = None
    preprocessor: Preprocessor | None = None
    layout: list[LayoutAnalyzer] = field(default_factory=list)
    script_tagger: ScriptTagger | None = None
    recognizers: list[Recognizer] = field(default_factory=list)
    second_reader: PageReader | None = None
    judge: Judge | None = None
    text_layer: TextLayer | None = None
    typography: Callable[..., TypographyParts] | None = None  # fresh font-loop parts for each run (workers=)
    structure: StructureAnalyzer | None = None
    cropper: Cropper | None = None
    settings: Settings = Settings()

    def describe(self, slots: tuple[str, ...]) -> str:
        """The tools in these slots, how they are set up and their models' contents: part of the cache key
        of the stages that use them."""
        tools = [getattr(self, slot) for slot in slots]
        return "|".join([*(f"{slot}={describe(t)}" for slot, t in zip(slots, tools)), f"models={model_hashes(tools)}"])

    def modules(self, slots: tuple[str, ...]) -> tuple[str, ...]:
        """The modules the tools in these slots are written in."""
        return tuple(sorted(tool_modules([getattr(self, slot) for slot in slots])))


@dataclass(frozen=True)
class Resources:
    """Long-lived helpers a run's tools share and that must be closed: Kraken's and fête's worker processes."""

    kraken: object | None = None  # engines.kraken_lines.KrakenPool
    fete: object | None = None  # engines.fete.FetePool


@contextlib.contextmanager
def open_resources() -> Iterator[Resources]:
    """A run's resources, closed when the run ends: `with open_resources() as r: default_toolkit(r, ...)`."""
    from cassiodorus.shared.engines.fete import FetePool
    from cassiodorus.shared.engines.kraken_lines import KrakenPool

    kraken, fete = KrakenPool(), FetePool()
    try:
        yield Resources(kraken, fete)
    finally:
        kraken.close()
        fete.close()


MODELS = REPO_MODELS / "tessdata_mixed"
# Our fine-tuned Tesseract models, used when present (built with `cassiodorus train-tess`; git-ignored).
# Latin_ce is trained on German Antiqua only: better for German and English on dev, slightly worse for
# French, Danish, Polish and Catalan, so it serves German books until other languages have training lines.
# Latin_vi, fine-tuned from Latin_ml on Vietnamese lines, reads Vietnamese best alone (dev 22.2% ->
# 17.8%); with Tesseract's vie model beside it, 21.7%.
FINE_TUNED = {"tesseract.fraktur": "Fraktur_ce4", "tesseract.latin": "vi:Latin_vi,de:Latin_ce,*:Latin"}
FINE_TUNED_MODES = "vi:script,*:lang+script"  # tesseract.models with the fine-tuned models


def _with_fine_tuned(chosen: Settings) -> Settings:
    """Settings with our fine-tuned models filled in where present and not set; they go into the cache
    keys of the stages that read with them, so the stage cache tells the variants apart."""
    out = chosen.as_dict()

    def present(spec: str) -> bool:  # every model a spec names
        return all((MODELS / f"{item.split(':')[-1]}.traineddata").exists() for item in spec.split(","))

    found = {key: spec for key, spec in FINE_TUNED.items() if present(spec)}
    if found and "tesseract.tessdata" not in out:
        out["tesseract.tessdata"] = str(MODELS)
        for key, spec in found.items():
            out.setdefault(key, spec)
        out.setdefault("tesseract.models", FINE_TUNED_MODES)
    return settings(out)


def default_toolkit(resources: Resources | None = None, **options: str) -> Toolkit:
    """The approved tools wired into their slots: Poppler/DjVuLibre, OpenCV, Tesseract (Latin, then Fraktur).

    Empty slots (script tagger, judge, and typography when its settings are off) degrade as each stage describes.
    Options (strings, for benchmark variants; core/settings.py names them by section, as in
    tesseract.image, and accepts these older flat names): tesseract_image = gray | bilevel;
    tesseract_models = script | lang | lang+script (see engines.models.book_model);
    tesseract_fraktur, tesseract_latin = the Tesseract script models for Fraktur and Antiqua books, one
      name or per language ("de:Latin_ce,*:Latin"); our fine-tuned models are the default when present
      (FINE_TUNED), unless tessdata is set;
    tesseract_frk = 1|0: add frk to the Fraktur model for German;
    preprocess.dpi = the scans' true resolution, when what they claim is wrong (default: what they claim, or an estimate
      when that cannot be true, stages/preprocess/resolution.py);
    target_letter = median letter height in pixels that small print is scaled up to (0 = off);
    min_rotation = degrees of skew below which a page is not rotated; flatten_spread = background
      brightness spread (gray levels) above which the paper is evened out (default: always);
    tessdata = folder of Tesseract models to use instead of the system ones;
    engine = tesseract | kraken (Kraken reads layout and text; the Tesseract probe still picks the typeface);
    second_reader = fete | kraken | none (default fete, when it is installed): fête reads every line again, and its
      text is taken where it reads the same line (engines/fete.py, recognize/second.py); fete.device = auto | cpu |
      cuda:0 (auto: a discrete graphics card, else the processor);
    second_reader = kraken: Kraken re-reads Tesseract's Latin-script lines; the more plausible reading
      (dictionary words, text/lexicon.py) is kept; kraken_device = cuda:0 | cpu; kraken_latn, kraken_latf =
      model files under models/kraken/ in place of the defaults (engines/kraken.py KRAKEN_MODELS);
    glyphs = 1|0 (default 1): stage 4 cuts and clusters glyphs by shape and corrects letters its nearest
      neighbours by shape agree are another letter, where that makes a dictionary word (typography/glyphs.py);
    typography.fonts = 1|0 (default 1): stage 4 rebuilds the book's typefaces from its glyphs (typography/fonts.py) and
      holds doubtful words against the scan in them (typography.check = 0: not), and stage 7 sets the text in them;
      0: the text is set in FreeSerif, and stage 4 takes a fraction of the time;
    typography.initials = 1|0 (default 1): stage 4 builds fonts from the book's drop caps and stage 7 sets them as text
      (typography/initials.py); 0: they stay in the page's decoration, as an image;
    decoration = 1|0 (default 1): stage 3 takes rules, frames, ornaments and drop caps out of the text
      into an image layer per page, and puts each drop cap's letter back (recognize/decorate.py);
    text_layer = 1|0 (default 1): stage 3 takes a born-digital PDF page's words from the PDF's own text, where that
      agrees with the read (recognize/textlayer.py); without effect on scans;
    recognize.leftovers = 1|0 (default 1): stage 3 looks for print that neither a word nor an image holds and reads
      it, or keeps it as an image (recognize/leftovers.py);
    resources: from open_resources(); without them there is no second reader.
    """
    from cassiodorus.stages.recognize.textlayer import PdfTextLayer
    from cassiodorus.stages.preprocess.opencv import FLATTEN_SPREAD, MIN_ROTATION, OpenCvPreprocessor
    from cassiodorus.stages.ingest.sources import SourceExtractor
    from cassiodorus.shared.engines.tesseract import TesseractConfig, TesseractLayout, TesseractRecognizer
    from cassiodorus.stages.structure.furniture import FurnitureRules
    from cassiodorus.stages.assets.opencv import OpenCvCropper

    chosen = _with_fine_tuned(settings(options))
    get = chosen.get
    config = TesseractConfig(image=get("tesseract.image", "gray"), mode=get("tesseract.models", "lang+script"),
                             fraktur=get("tesseract.fraktur", "Fraktur"), latin=get("tesseract.latin", "Latin"),
                             frk=get("tesseract.frk", "1") == "1", tessdata=get("tesseract.tessdata", ""))
    scripts = ("Latn", "Latf", "Grek", "Cyrl", "Hebr")
    if get("recognize.engine") == "kraken":
        from cassiodorus.shared.engines.kraken import KrakenLayout, KrakenRecognizer

        kraken = KrakenLayout(config, get("kraken.device", "cuda:0"))
        layout, recognizers = [kraken], [KrakenRecognizer(kraken, s) for s in scripts]
    else:
        layout, recognizers = [TesseractLayout(config)], [TesseractRecognizer(config, s) for s in scripts]
        if get("recognize.second_reader") == "kraken":
            from cassiodorus.shared.engines.kraken import SecondReader

            device = get("kraken.device", "cuda:0")
            models = {k: get(o) for k, o in (("Latn", "kraken.latn"), ("Latf", "kraken.latf")) if get(o)}
            pool = resources.kraken if resources else None
            recognizers = [SecondReader(r, device, models, pool=pool) if r.script in ("Latn", "Latf") else r
                           for r in recognizers]
    second = None
    if get("recognize.second_reader", "fete") == "fete" and resources is not None:
        from cassiodorus.shared.engines.fete import FeteReader

        second = FeteReader(get("fete.device", "auto"), resources.fete)
    typography = None
    correct, fonts = get("typography.glyphs", "1") == "1", get("typography.fonts", "1") == "1"
    check = get("typography.check", "1") == "1"  # the word check reads the fonts: without them it does nothing
    if correct or fonts:
        from cassiodorus.stages.typography.glyphs import glyph_parts

        typography = functools.partial(glyph_parts, correct=correct, fonts=fonts, check=check,
                                       initials=get("typography.initials", "1") == "1")
    return Toolkit(
        page_extractor=SourceExtractor(),
        preprocessor=OpenCvPreprocessor(float(get("preprocess.target_letter", 0)),
                                        float(get("preprocess.min_rotation", MIN_ROTATION)),
                                        float(get("preprocess.flatten_spread", FLATTEN_SPREAD))),
        layout=layout,
        recognizers=recognizers,
        second_reader=second,
        text_layer=PdfTextLayer() if get("recognize.text_layer", "1") == "1" else None,
        structure=FurnitureRules(),
        typography=typography,
        cropper=OpenCvCropper(),
        settings=chosen,
    )
