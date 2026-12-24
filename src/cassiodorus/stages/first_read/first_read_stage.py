"""Stage 3, first read: Tesseract's text of every region, and the first estimate of each word's script.

Words labelled with a script their recognizer does not read are read again by one that does. The font loop revisits
every one of these decisions. Blocks read with little confidence stay text only when their words are known
(doubtful_blocks.py); what was read of the others is kept beside the book (DOUBTFUL_BLOCKS), since it shows where a
table is and helps the second reader. Last, specks that were read as letters go (read_dirt.py).
"""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import bind_to_book
from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Page, Region, RegionType
from cassiodorus.shared.text.writing_systems import SupportLevel, get_script_info
from .script_boundaries import label_from_text, find_misread_words, reread_words, replace_words
from .doubtful_blocks import (LOW_CONFIDENCE_REASON, MIN_DOUBTFUL_CONFIDENCE, settle_doubtful_blocks,
                              write_doubtful_blocks)
from .reader_routing import Router
from .read_dirt import drop_read_dirt

IMAGE_FALLBACK_FLAG = "image fallback"  # how the flag of a region that was not read begins


@stage(3, "first_read", "10", slots=("recognizers",), reads=("tesseract", "first_read", "kraken"))
def read_text(book: Book, environment: RunEnvironment) -> Book:
    router = build_router(book, environment)
    page_results = map_pages(environment.workers, "first_read", book.pages,
                             lambda page: _read_page(router, page, environment.workspace))
    flags = [f for _, page_flags, _ in page_results
             for f in page_flags]  # in page order, whatever order pages finished in
    book = replace(book, pages=[page for page, _, _ in page_results])
    doubtful = {i: region for _, _, unsure in page_results for i, region in unsure.items()}
    book, doubtful, flags = _settle_doubtful_blocks(book, doubtful, flags)
    write_doubtful_blocks(environment.workspace, doubtful)
    return add_flags(drop_read_dirt(book, environment.workspace), *flags)


def build_router(book: Book, environment: RunEnvironment) -> Router:
    """The run's recognizers bound to the book probe's decisions, behind the router."""
    return Router([bind_to_book(r, book.decisions) for r in environment.tools.recognizers], environment.profile)


def _read_page(router: Router, page: Page, workspace: Workspace) -> tuple[Page, list[Flag], dict[str, Region]]:
    """The page as read, its flags, and the text of the blocks kept as images because it is doubtful, by region id."""
    regions, flags, doubtful = [], [], {}
    for region in page.regions:
        region_read, region_flags = _read_region(router, page, region, workspace)
        if (region_read.lines and not region_read.fallback_reason
            and (region_read.confidence or 0) < router.profile.fallback_below):
            doubtful[region.id] = region_read
            region_read, region_flags = _fall_back_to_image(page, region, LOW_CONFIDENCE_REASON)
        regions.append(region_read)
        flags += region_flags
    return replace(page, regions=regions), flags, doubtful


def _read_region(router: Router, page: Page, region: Region, workspace: Workspace) -> tuple[Region, list[Flag]]:
    """The region as it was read, also with too little confidence (see _read_page), or kept as an image."""
    if region.type == RegionType.FIGURE:
        return region, []
    if region.type in TEXT_REGIONS and region.script:
        support = get_script_info(region.script).support
        if support != SupportLevel.FULL:
            return _fall_back_to_image(page, region, f"script {region.script} is {support.value}")
    routed = router.read(page, region, workspace, min(MIN_DOUBTFUL_CONFIDENCE, router.profile.fallback_below))
    if routed is None:
        return _fall_back_to_image(page, region, LOW_CONFIDENCE_REASON)
    region_read = routed.read
    region = replace(region, lines=region_read.lines, notation=region_read.notation, confidence=region_read.confidence,
                     provenance=[*region.provenance, region_read.provenance])
    if region.type not in TEXT_REGIONS:
        return region, []
    region, notes = label_from_text(region)
    targets = find_misread_words(router, region_read.provenance.backend, region)
    if targets:
        new_words, _, more_notes = reread_words(router, page, region, targets, workspace)
        region, notes = replace_words(region, new_words), notes + more_notes
    return region, [Flag(page.index, note, region.id) for note in notes]


def _settle_doubtful_blocks(book: Book, doubtful: dict[str, Region],
                            flags: list[Flag]) -> tuple[Book, dict[str, Region], list[Flag]]:
    """Doubtful blocks whose words are known, as text, and those that are left; the flags say so."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import load_lexicon

    if not doubtful:
        return book, {}, flags
    lexicons = [load_lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    book, kept_ids = settle_doubtful_blocks(book, doubtful, lexicons)
    flags = [replace(f, reason=f"read with little confidence ({doubtful[f.region_id].confidence:.2f}), but its words "
                               "are known: kept as text") if f.region_id in kept_ids else f for f in flags]
    return book, {i: region for i, region in doubtful.items() if i not in kept_ids}, flags


def _fall_back_to_image(page: Page, region: Region, reason: str) -> tuple[Region, list[Flag]]:
    # fallback_image "" = crop pending; stage 8 fills the path
    region = replace(region, fallback_reason=reason, fallback_image=region.fallback_image or "")
    return region, [Flag(page.index, f"{IMAGE_FALLBACK_FLAG}: {reason}", region.id)]
