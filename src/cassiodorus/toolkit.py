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

from cassiodorus.shared.core.tool_identity import describe, find_tool_modules, hash_model_files, list_program_versions
from cassiodorus.shared.core.repository_paths import MODELS_FOLDER as REPO_MODELS
from cassiodorus.shared.core.run_settings import Settings, parse_settings
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import Judge, LayoutAnalyzer, PageReader, Recognizer
from cassiodorus.stages.ingest.page_sources import ExtractedPage
from cassiodorus.shared.model import Book, Box, Page, Region
from cassiodorus.stages.font_loop.loop_control import FontLoopParts


MIXED_TESSDATA_FOLDER = REPO_MODELS / "tessdata_mixed"
# Our fine-tuned Tesseract models, used when present (built with `cassiodorus train-tess`; git-ignored).
# Latin_ce is trained on German Antiqua only: better for German and English on dev, slightly worse for
# French, Danish, Polish and Catalan, so it serves German books until other languages have training lines.
# Latin_vi, fine-tuned from Latin_ml on Vietnamese lines, reads Vietnamese best alone (dev 22.2% ->
# 17.8%); with Tesseract's vie model beside it, 21.7%.
FINE_TUNED_MODELS_BY_SETTING = {"tesseract.fraktur": "Fraktur_ce4",
                                "tesseract.latin": "vi:Latin_vi,de:Latin_ce,*:Latin"}
FINE_TUNED_MODES = "vi:script,*:lang+script"  # tesseract.models with the fine-tuned models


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

    Only a first estimate: the font loop re-decides every word with the rebuilt fonts as evidence.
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

    def crop(self, page: Page, box_xywh: tuple[int, int, int, int], destination: Path, workspace: Workspace,
             print_only: bool = False) -> Path: ...

    def clear(self, layer: Path, boxes: list[Box], destination: Path) -> Path | None:
        """The transparent layer without its ink in the boxes (its own pixels); None when nothing is left."""

    def color_layer(self, page: Page, layer: Path, box_xywh: tuple[int, int, int, int], destination: Path,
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
    font_loop: Callable[..., FontLoopParts] | None = None  # fresh font-loop parts for each run (workers=)
    structure: StructureAnalyzer | None = None
    cropper: Cropper | None = None
    settings: Settings = Settings()

    def describe(self, slots: tuple[str, ...]) -> str:
        """The tools in these slots, how they are set up, their models' contents and the versions of the programs
        they run: part of the cache key of the stages that use them."""
        tools = [getattr(self, slot) for slot in slots]
        return "|".join([*(f"{slot}={describe(t)}" for slot, t in zip(slots, tools)),
                         f"models={hash_model_files(tools)}", f"programs={list_program_versions(tools)}"])

    def list_modules(self, slots: tuple[str, ...]) -> tuple[str, ...]:
        """The modules the tools in these slots are written in."""
        return tuple(sorted(find_tool_modules([getattr(self, slot) for slot in slots])))


@dataclass(frozen=True)
class Resources:
    """Long-lived helpers a run's tools share and that must be closed: Kraken's and fête's worker processes."""

    kraken: object | None = None  # engines.kraken_lines.KrakenPool
    fete: object | None = None  # engines.fete.FetePool


def build_default_toolkit(resources: Resources | None = None, **options: str) -> Toolkit:
    """The approved tools wired into their slots: Poppler/DjVuLibre, OpenCV, Tesseract (Latin, then Fraktur).

    Empty slots (script tagger, judge, and font_loop when its settings are off) degrade as each stage describes.
    Options (strings, for benchmark variants; core/run_settings.py names them by section, as in
    tesseract.image, and accepts these older flat names): tesseract_image = gray | bilevel;
    tesseract_models = script | lang | lang+script (see engines.models.book_model);
    tesseract_fraktur, tesseract_latin = the Tesseract script models for Fraktur and Antiqua books, one
      name or per language ("de:Latin_ce,*:Latin"); our fine-tuned models are the default when present
      (FINE_TUNED_MODELS_BY_SETTING), unless tessdata is set;
    tesseract_frk = 1|0: add frk to the Fraktur model for German;
    preprocess.dpi = the scans' true resolution, when what they claim is wrong (default: what they claim, or an estimate
      when that cannot be true, stages/preprocess/scan_resolution.py);
    target_letter = median letter height in pixels that small print is scaled up to (0 = off);
    min_rotation = degrees of skew below which a page is not rotated; flatten_spread = background
      brightness spread (gray levels) above which the paper is evened out (default: always);
    tessdata = folder of Tesseract models to use instead of the system ones;
    engine = tesseract | kraken (Kraken reads layout and text; the Tesseract probe still picks the typeface);
    second_reader = fete | kraken | none (default fete, when it is installed): fête reads every line again, and its
      text is taken where it reads the same line (engines/fete_reader.py, first_read/second_reading.py); fete.device =
      auto | cpu |
      cuda:0 | mps (auto: a discrete graphics card or an Apple chip's graphics, else the processor);
    second_reader = kraken: Kraken re-reads Tesseract's Latin-script lines; the more plausible reading
      (dictionary words, text/lexicon.py) is kept; kraken_device = cuda:0 | cpu; kraken_latn, kraken_latf =
      model files under models/kraken/ in place of the defaults (engines/kraken_reader.py KRAKEN_MODELS);
    glyphs = 1|0 (default 1): stage 4 cuts and clusters glyphs by shape and corrects letters its nearest
      neighbours by shape agree are another letter, where that makes a dictionary word (font_loop/glyph_clusters.py);
    font_loop.fonts = 1|0 (default 1): stage 4 rebuilds the book's typefaces from its glyphs (font_loop/font_builder.py)
    and holds doubtful words against the scan in them (font_loop.check = 0: not), and stage 7 sets the text in them;
      0: the text is set in FreeSerif, and stage 4 takes a fraction of the time;
    font_loop.initials = 1|0 (default 1): stage 4 builds fonts from the book's drop caps and stage 7 sets them as text
      (font_loop/initial_fonts.py); 0: they stay in the page's decoration, as an image;
    decoration = 1|0 (default 1): stage 3 takes rules, frames, ornaments and drop caps out of the text
      into an image layer per page, and puts each drop cap's letter back (first_read/page_decoration.py);
    first_read.tables = 1|0 (default 1): stage 3 reads tables entry by entry and the book gets them as tables
      (first_read/table_reading.py); it needs first_read.decoration;
    first_read.leftovers = 1|0 (default 1): stage 3 looks for print that neither a word nor an image holds and reads
      it, or keeps it as an image (first_read/unclaimed_print.py);
    resources: from open_resources(); without them there is no second reader.
    """
    from cassiodorus.stages.preprocess.clean_pages import (
        MIN_FLATTEN_SPREAD_GRAY_LEVELS,
        MIN_ROTATION_DEG,
        PageCleaner,
    )
    from cassiodorus.stages.ingest.page_sources import SourceExtractor
    from cassiodorus.shared.engines.tesseract_reader import TesseractConfig, TesseractLayout, TesseractRecognizer
    from cassiodorus.stages.structure.page_furniture import FurnitureRules
    from cassiodorus.stages.assets.crop_assets import AssetCropper

    chosen = _fill_in_fine_tuned_models(parse_settings(options))
    get = chosen.get
    config = TesseractConfig(image=get("tesseract.image", "gray"), mode=get("tesseract.models", "lang+script"),
                             fraktur=get("tesseract.fraktur", "Fraktur"), latin=get("tesseract.latin", "Latin"),
                             frk=get("tesseract.frk", "1") == "1", tessdata=get("tesseract.tessdata", ""))
    scripts = ("Latn", "Latf", "Grek", "Cyrl", "Hebr")
    if get("first_read.engine") == "kraken":
        from cassiodorus.shared.engines.kraken_reader import KrakenLayout, KrakenRecognizer

        kraken = KrakenLayout(config, get("kraken.device", "cuda:0"))
        layout, recognizers = [kraken], [KrakenRecognizer(kraken, s) for s in scripts]
    else:
        layout, recognizers = [TesseractLayout(config)], [TesseractRecognizer(config, s) for s in scripts]
        if get("first_read.second_reader") == "kraken":
            from cassiodorus.shared.engines.kraken_reader import SecondReader

            device = get("kraken.device", "cuda:0")
            models = {k: get(o) for k, o in (("Latn", "kraken.latn"), ("Latf", "kraken.latf")) if get(o)}
            pool = resources.kraken if resources else None
            recognizers = [SecondReader(r, device, models, pool=pool) if r.script in ("Latn", "Latf") else r
                           for r in recognizers]
    second_reader = None
    if get("first_read.second_reader", "fete") == "fete" and resources is not None:
        from cassiodorus.shared.engines.fete_reader import FeteReader

        second_reader = FeteReader(get("fete.device", "auto"), resources.fete)
    font_loop = None
    has_correction, has_fonts = get("font_loop.glyphs", "1") == "1", get("font_loop.fonts", "1") == "1"
    has_word_check = get("font_loop.check",
                         "1") == "1"  # the word check reads the has_fonts: without them it does nothing
    if has_correction or has_fonts:
        from cassiodorus.stages.font_loop.glyph_clusters import build_font_loop_parts

        font_loop = functools.partial(build_font_loop_parts, has_corrector=has_correction, has_fonts=has_fonts,
                                      has_word_check=has_word_check,
                                       has_initials=get("font_loop.initials", "1") == "1")
    return Toolkit(
        page_extractor=SourceExtractor(),
        preprocessor=PageCleaner(float(get("preprocess.target_letter", 0)),
                                        float(get("preprocess.min_rotation", MIN_ROTATION_DEG)),
                                        float(get("preprocess.flatten_spread", MIN_FLATTEN_SPREAD_GRAY_LEVELS))),
        layout=layout,
        recognizers=recognizers,
        second_reader=second_reader,
        structure=FurnitureRules(),
        font_loop=font_loop,
        cropper=AssetCropper(),
        settings=chosen,
    )


@contextlib.contextmanager
def open_resources() -> Iterator[Resources]:
    """A run's resources, closed when the run ends: `with open_resources() as r: build_default_toolkit(r, ...)`."""
    from cassiodorus.shared.engines.fete_reader import FetePool
    from cassiodorus.shared.engines.kraken_lines import KrakenPool

    kraken, fete = KrakenPool(), FetePool()
    try:
        yield Resources(kraken, fete)
    finally:
        kraken.close()
        fete.close()


def _fill_in_fine_tuned_models(chosen: Settings) -> Settings:
    """Settings with our fine-tuned models filled in where present and not set; they go into the cache
    keys of the stages that read with them, so the stage cache tells the variants apart."""
    options = chosen.to_dict()

    def has_models(spec: str) -> bool:  # every model a spec names
        return all((MIXED_TESSDATA_FOLDER / f"{item.split(':')[-1]}.traineddata").exists() for item in spec.split(","))

    present_models = {key: spec for key, spec in FINE_TUNED_MODELS_BY_SETTING.items() if has_models(spec)}
    if present_models and "tesseract.tessdata" not in options:
        options["tesseract.tessdata"] = str(MIXED_TESSDATA_FOLDER)
        for key, spec in present_models.items():
            options.setdefault(key, spec)
        options.setdefault("tesseract.models", FINE_TUNED_MODES)
    return parse_settings(options)
