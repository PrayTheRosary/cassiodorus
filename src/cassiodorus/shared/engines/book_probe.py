"""The book probe: a few pages read with candidate models settle the book's typeface, languages and models.

The Latin and the Fraktur script models read the same pages, and language.identify asks which read gives
real words. Greek, Cyrillic and Hebrew models are tried only when neither read looks like any language.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Decisions, Page
from cassiodorus.shared.text.language_identification import LanguageGuess, identify
from cassiodorus.shared.text.writing_systems import text_script
from .hocr_parser import mean_confidence, parse_hocr
from .tesseract_models import book_model, complete_models

if TYPE_CHECKING:
    from .tesseract_reader import TesseractConfig


NON_LATIN_PROBES = {"ell": "Grek", "rus": "Cyrl", "heb": "Hebr"}
PROBE_POSITIONS = (0.35, 0.5, 0.65)  # where in the book the probe pages are taken from
LATIN_LANGUAGE_PROBES = ("vie",)  # tried when the Latin model's read shows no language...
MIN_LANGUAGE_PROBE_CONFIDENCE = 0.5  # ...and taken only with at least this mean word confidence
FRAKTUR_LEAD = 0.05  # Fraktur when the Fraktur model's mean word confidence leads Latin's by more than this


def _page_text(hocr: str) -> str:
    return "\n".join(ln.text for _, _, lines in parse_hocr(hocr, "probe") for ln in lines)


def _probe_text(config: TesseractConfig, pages: list[Page], model: str, workspace: Workspace) -> str:
    return "\n".join(_page_text(config.hocr(config.image_path(p, workspace), model, 3)) for p in pages)


def _probe_confidence(config: TesseractConfig, pages: list[Page], model: str, workspace: Workspace) -> float:
    hocr = [config.hocr(config.image_path(p, workspace), model, 3) for p in pages]
    lines = [ln for h in hocr for _, _, ls in parse_hocr(h, "probe") for ln in ls]
    return mean_confidence(lines)


def _typeface(lead: float, guesses: dict[str, LanguageGuess]) -> str:
    """The script model, "Latin" or "Fraktur", that fits the book: by how far the Fraktur model's mean word confidence
    leads the Latin one's, unless only the other model's read shows a language. When neither does, the shares of
    function words are chance hits and say nothing: by them a Vietnamese book was read as Fraktur throughout."""
    best, other = ("Fraktur", "Latin") if lead > FRAKTUR_LEAD else ("Latin", "Fraktur")
    return other if guesses[other].languages and not guesses[best].languages else best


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
    best = _typeface(lead, guesses)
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
