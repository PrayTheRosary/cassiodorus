"""The Toolkit: the engines a run reads with, its font loop's parts and its settings.

A slot is for a tool that a run chooses among several (Tesseract or Kraken) or that holds something open for the
whole run (a second reader's worker process); the font loop's parts are made anew for each run, as its settings say.
A tool there is only one of is imported by the stage that uses it, which reads that tool's settings itself.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from cassiodorus.shared.core.tool_identity import describe, find_tool_modules, hash_model_files, list_program_versions
from cassiodorus.shared.core.repository_paths import MODELS_FOLDER as REPO_MODELS
from cassiodorus.shared.core.run_settings import Settings, parse_settings
from cassiodorus.stages.first_read.reader_routing import Recognizer
from cassiodorus.stages.complete_read.second_reading import PageReader
from cassiodorus.stages.font_loop.loop_control import FontLoopParts
from cassiodorus.stages.layout.layout_stage import LayoutAnalyzer


MIXED_TESSDATA_FOLDER = REPO_MODELS / "tessdata_mixed"
# Our fine-tuned Tesseract models, used when present (built with `cassiodorus train-tess`; git-ignored).
# Latin_ce is trained on German Antiqua only: better for German and English on dev, slightly worse for
# French, Danish, Polish and Catalan, so it serves German books until other languages have training lines.
# Latin_vi, fine-tuned from Latin_ml on Vietnamese lines, reads Vietnamese best alone (dev 22.2% ->
# 17.8%); with Tesseract's vie model beside it, 21.7%.
FINE_TUNED_MODELS_BY_SETTING = {"tesseract.fraktur": "Fraktur_ce4",
                                "tesseract.latin": "vi:Latin_vi,de:Latin_ce,*:Latin"}
FINE_TUNED_MODES = "vi:script,*:lang+script"  # tesseract.models with the fine-tuned models


@dataclass
class Toolkit:
    layout: list[LayoutAnalyzer] = field(default_factory=list)
    recognizers: list[Recognizer] = field(default_factory=list)
    second_reader: PageReader | None = None
    font_loop: Callable[..., FontLoopParts] | None = None  # fresh font-loop parts for each run (workers=)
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
    """The approved engines in their slots: Tesseract (Latin, then Fraktur) and fête, or Kraken; and the font loop,
    whose slot is empty when its settings are off (stage 6 is then skipped).

    Options (strings, for benchmark variants; core/run_settings.py names them by section, as in
    tesseract.image, and accepts these older flat names): tesseract_image = gray | bilevel;
    tesseract_models = script | lang | lang+script (see engines.models.book_model);
    tesseract_fraktur, tesseract_latin = the Tesseract script models for Fraktur and Antiqua books, one
      name or per language ("de:Latin_ce,*:Latin"); our fine-tuned models are the default when present
      (FINE_TUNED_MODELS_BY_SETTING), unless tessdata is set;
    tesseract_frk = 1|0: add frk to the Fraktur model for German;
    preprocess.dpi = the scans' true resolution, when what they claim is wrong (default: what they claim, or an estimate
      when that cannot be true, stages/preprocess/scan_resolution.py);
    preprocess.enabled = 1|0 (default 1): 0 leaves the pages as they were scanned, for scans that are clean already;
    target_letter = median letter height in pixels that small print is scaled up to (0 = off);
    min_rotation = degrees of skew below which a page is not rotated; flatten_spread = background
      brightness spread (gray levels) above which the paper is evened out (default: always);
    tessdata = folder of Tesseract models to use instead of the system ones;
    engine = tesseract | kraken (Kraken reads layout and text; the Tesseract probe still picks the typeface);
    second_reader = fete | kraken | none (default fete, when it is installed): fête reads every line again, and its
      text is taken where it reads the same line (engines/fete_reader.py, complete_read/second_reading.py); fete.device =
      auto | cpu |
      cuda:0 | mps (auto: a discrete graphics card or an Apple chip's graphics, else the processor);
    second_reader = kraken: Kraken re-reads Tesseract's Latin-script lines; the more plausible reading
      (dictionary words, text/lexicon.py) is kept; kraken_device = cuda:0 | cpu; kraken_latn, kraken_latf =
      model files under models/kraken/ in place of the defaults (engines/kraken_reader.py KRAKEN_MODELS);
    glyphs = 1|0 (default 1): stage 6 cuts and clusters glyphs by shape and corrects letters its nearest
      neighbours by shape agree are another letter, where that makes a dictionary word (font_loop/glyph_clusters.py);
    font_loop.fonts = 1|0 (default 1): stage 6 rebuilds the book's typefaces from its glyphs (font_loop/font_builder.py)
    and holds doubtful words against the scan in them (font_loop.check = 0: not), and stage 9 sets the text in them;
      0: the text is set in FreeSerif, and stage 6 takes a fraction of the time;
    font_loop.initials = 1|0 (default 1): stage 6 builds fonts from the book's drop caps and stage 9 sets them as text
      (font_loop/initial_fonts.py); 0: they stay in the page's decoration, as an image;
    decoration = 1|0 (default 1): stage 4 takes rules, frames, ornaments and drop caps out of the text
      into an image layer per page (special_blocks/page_decoration.py), and stage 5 puts each drop cap's letter back;
    special_blocks.tables = 1|0 (default 1): stage 4 reads tables entry by entry and the book gets them as tables
      (special_blocks/table_reading.py); it needs special_blocks.decoration;
    complete_read.leftovers = 1|0 (default 1): stage 5 looks for print that neither a word nor an image holds and reads
      it, or keeps it as an image (complete_read/unclaimed_print.py);
    structure.enabled = 1|0 (default 1): stage 7 finds running headers, page numbers and side notes and orders columns
      (structure/page_furniture.py); 0: the text stays in the order and the regions it was read in;
    resources: from open_resources(); without them there is no second reader.
    """
    from cassiodorus.shared.engines.tesseract_reader import TesseractConfig, TesseractLayout, TesseractRecognizer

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
        if get("complete_read.second_reader") == "kraken":
            from cassiodorus.shared.engines.kraken_reader import SecondReader

            device = get("kraken.device", "cuda:0")
            models = {k: get(o) for k, o in (("Latn", "kraken.latn"), ("Latf", "kraken.latf")) if get(o)}
            pool = resources.kraken if resources else None
            recognizers = [SecondReader(r, device, models, pool=pool) if r.script in ("Latn", "Latf") else r
                           for r in recognizers]
    second_reader = None
    if get("complete_read.second_reader", "fete") == "fete" and resources is not None:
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
        layout=layout,
        recognizers=recognizers,
        second_reader=second_reader,
        font_loop=font_loop,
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
