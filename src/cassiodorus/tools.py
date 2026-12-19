"""Interfaces for the non-recognizer tools each stage needs, and the Toolkit that carries a run's choices.

Every slot starts empty. A stage with an empty slot degrades instead of blocking (see each stage),
except ingest: without a page extractor there is nothing to work on.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .core.paths import MODELS as REPO_MODELS
from .engines.base import Judge, LayoutAnalyzer, Recognizer
from .model import Book, Page, Region
from .typography.loop import TypographyParts
from .core.workspace import Workspace


@dataclass
class ExtractedPage:
    image: Path  # written inside the workspace
    width: int
    height: int
    dpi: float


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


class StructureAnalyzer(Protocol):
    """Stage 5: headings, paragraphs, footnotes, line-end hyphens, running headers, cross-page joins."""

    name: str

    def analyze(self, book: Book, workspace: Workspace) -> Book: ...


class Cropper(Protocol):
    """Stage 6: cut a box out of a page image into a standalone image file."""

    name: str

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], dest: Path, workspace: Workspace) -> Path: ...


@dataclass
class Toolkit:
    page_extractor: PageExtractor | None = None
    preprocessor: Preprocessor | None = None
    layout: list[LayoutAnalyzer] = field(default_factory=list)
    script_tagger: ScriptTagger | None = None
    recognizers: list[Recognizer] = field(default_factory=list)
    judge: Judge | None = None
    typography: Callable[[], TypographyParts] | None = None  # fresh font-loop parts for each run
    structure: StructureAnalyzer | None = None
    cropper: Cropper | None = None
    options: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        """Tool names per slot and the options: part of the cache key of every stage."""
        def names(x) -> str:
            if x is None:
                return "-"
            if isinstance(x, list):
                return ",".join(names(i) for i in x)
            return getattr(x, "name", None) or getattr(x, "__name__", None) or type(x).__name__
        slots = (self.page_extractor, self.preprocessor, self.layout, self.script_tagger, self.recognizers,
                 self.judge, self.typography, self.structure, self.cropper)
        return "|".join(names(x) for x in slots) + "|" + ",".join(f"{k}={v}" for k, v in sorted(self.options.items()))


@dataclass(frozen=True)
class Resources:
    """Long-lived helpers a run's tools share and that must be closed: Kraken's worker processes."""

    kraken: object | None = None  # engines.kraken_lines.KrakenPool


@contextlib.contextmanager
def open_resources() -> Iterator[Resources]:
    """A run's resources, closed when the run ends: `with open_resources() as r: default_toolkit(r, ...)`."""
    from .engines.kraken_lines import KrakenPool

    pool = KrakenPool()
    try:
        yield Resources(kraken=pool)
    finally:
        pool.close()


MODELS = REPO_MODELS / "tessdata_mixed"
# Our fine-tuned Tesseract models, used when present (built with `cassiodorus train-tess`; git-ignored).
# Latin_ce is trained on German Antiqua only: better for German and English on dev, slightly worse for
# French, Danish, Polish and Catalan, so it serves German books until other languages have training lines.
# Latin_vi, fine-tuned from Latin_ml on Vietnamese lines, reads Vietnamese best alone (dev 22.2% ->
# 17.8%); with Tesseract's vie model beside it, 21.7%.
FINE_TUNED = {"tesseract_fraktur": "Fraktur_ce4", "tesseract_latin": "vi:Latin_vi,de:Latin_ce,*:Latin"}
FINE_TUNED_MODES = "vi:script,*:lang+script"  # tesseract_models with the fine-tuned models


def _with_fine_tuned(options: dict[str, str]) -> dict[str, str]:
    """Options with our fine-tuned models filled in where present and not set; the result goes into the
    toolkit description, so the stage cache tells the variants apart."""
    out = dict(options)
    def present(spec: str) -> bool:  # every model a spec names
        return all((MODELS / f"{item.split(':')[-1]}.traineddata").exists() for item in spec.split(","))

    found = {key: spec for key, spec in FINE_TUNED.items() if present(spec)}
    if found and "tessdata" not in out:
        out["tessdata"] = str(MODELS)
        for key, spec in found.items():
            out.setdefault(key, spec)
        out.setdefault("tesseract_models", FINE_TUNED_MODES)
    return out


def default_toolkit(resources: Resources | None = None, **options: str) -> Toolkit:
    """The approved tools wired into their slots: Poppler/DjVuLibre, OpenCV, Tesseract (Latin, then Fraktur).

    Empty slots (script tagger, judge, typography, cropper) degrade as each stage describes.
    Options (strings, for benchmark variants): tesseract_image = gray | bilevel;
    tesseract_models = script | lang | lang+script (see engines.tesseract.book_model);
    tesseract_fraktur, tesseract_latin = the Tesseract script models for Fraktur and Antiqua books, one
      name or per language ("de:Latin_ce,*:Latin"); our fine-tuned models are the default when present
      (FINE_TUNED), unless tessdata is set;
    tesseract_frk = 1|0: add frk to the Fraktur model for German;
    target_letter = median letter height in pixels that small print is scaled up to (0 = off);
    min_rotation = degrees of skew below which a page is not rotated; flatten_spread = background
      brightness spread (gray levels) above which uneven lighting is evened out;
    tessdata = folder of Tesseract models to use instead of the system ones;
    engine = tesseract | kraken (Kraken reads layout and text; the Tesseract probe still picks the typeface);
    second_reader = kraken: Kraken re-reads Tesseract's Latin-script lines; the more plausible reading
      (dictionary words, text/lexicon.py) is kept; kraken_device = cuda:0 | cpu; kraken_latn, kraken_latf =
      model files under models/kraken/ in place of the defaults (engines/kraken.py KRAKEN_MODELS);
    glyphs = 1: stage 4 cuts and clusters glyphs by shape and corrects letters its nearest neighbours by
      shape agree are another letter, where that makes a dictionary word (typography/glyphs.py).
    resources: from open_resources(); needed for second_reader = kraken.
    """
    from .preprocess.opencv import FLATTEN_SPREAD, MIN_ROTATION, OpenCvPreprocessor
    from .ingest.sources import SourceExtractor
    from .engines.tesseract import TesseractConfig, TesseractLayout, TesseractRecognizer
    from .structure.furniture import FurnitureRules

    options = _with_fine_tuned(options)
    config = TesseractConfig(image=options.get("tesseract_image", "gray"),
                             mode=options.get("tesseract_models", "lang+script"),
                             fraktur=options.get("tesseract_fraktur", "Fraktur"),
                             latin=options.get("tesseract_latin", "Latin"),
                             frk=options.get("tesseract_frk", "1") == "1",
                             tessdata=options.get("tessdata", ""))
    scripts = ("Latn", "Latf", "Grek", "Cyrl", "Hebr")
    if options.get("engine") == "kraken":
        from .engines.kraken import KrakenLayout, KrakenRecognizer

        kraken = KrakenLayout(config, options.get("kraken_device", "cuda:0"))
        layout, recognizers = [kraken], [KrakenRecognizer(kraken, s) for s in scripts]
    else:
        layout, recognizers = [TesseractLayout(config)], [TesseractRecognizer(config, s) for s in scripts]
        if options.get("second_reader") == "kraken":
            from .engines.kraken import SecondReader

            device = options.get("kraken_device", "cuda:0")
            models = {k: options[o] for k, o in (("Latn", "kraken_latn"), ("Latf", "kraken_latf")) if options.get(o)}
            pool = resources.kraken if resources else None
            recognizers = [SecondReader(r, device, models, pool=pool) if r.script in ("Latn", "Latf") else r
                           for r in recognizers]
    typography = None
    if options.get("glyphs") == "1":
        from .typography.glyphs import glyph_parts

        typography = glyph_parts
    return Toolkit(
        page_extractor=SourceExtractor(),
        preprocessor=OpenCvPreprocessor(float(options.get("target_letter", 0)),
                                        float(options.get("min_rotation", MIN_ROTATION)),
                                        float(options.get("flatten_spread", FLATTEN_SPREAD))),
        layout=layout,
        recognizers=recognizers,
        structure=FurnitureRules(),
        typography=typography,
        options=dict(options),
    )
