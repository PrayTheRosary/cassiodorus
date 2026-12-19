"""Stage 3, recognize: first reading of every region, and the first estimate of each word's script.

Words labelled with a script their recognizer does not read are read again by one that does. The
typography loop revisits every one of these decisions.
"""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.pages import map_pages
from cassiodorus.shared.core.run import RunEnv, stage, with_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.base import for_book
from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Page, Region, RegionType
from cassiodorus.shared.text.scripts import Support, script_info
from .boundaries import label_from_text, misread_scripts, reread_words, with_words
from .router import Router

log = logging.getLogger(__name__)


def readers(book: Book, env: RunEnv) -> Router:
    """The run's recognizers bound to the book probe's decisions, behind the router."""
    return Router([for_book(r, book.decisions) for r in env.tools.recognizers], env.profile, env.tools.judge)


def _fall_back(page: Page, region: Region, reason: str) -> tuple[Region, list[Flag]]:
    # fallback_image "" = crop pending; stage 6 fills the path
    region = replace(region, fallback_reason=reason, fallback_image=region.fallback_image or "")
    return region, [Flag(page.index, f"image fallback: {reason}", region.id)]


def _read_region(router: Router, tagger, page: Page, region: Region, workspace: Workspace) -> tuple[Region, list[Flag]]:
    if region.type in (RegionType.FIGURE, RegionType.TABLE):
        return region, []  # figures are assets; tables wait for their own recognizer
    if tagger is not None and region.type in TEXT_REGIONS and region.script is None:
        region = replace(region, script=tagger.region_script(page, region, workspace))
    if region.type in TEXT_REGIONS and region.script:
        support = script_info(region.script).support
        if support != Support.FULL:
            return _fall_back(page, region, f"script {region.script} is {support.value}")
    routed = router.read(page, region, workspace)
    if routed is None:
        return _fall_back(page, region, "no backend read it with enough confidence")
    read = routed.read
    region = replace(region, lines=read.lines, notation=read.notation, confidence=read.confidence,
                     provenance=[*region.provenance, read.provenance])
    if region.type not in TEXT_REGIONS:
        return region, []
    if tagger is not None:
        region = tagger.tag_words(page, region, workspace)
    region, notes = label_from_text(region)
    targets = misread_scripts(router, read.provenance.backend, region)
    if targets:
        new_words, _, more = reread_words(router, page, region, targets, workspace)
        region, notes = with_words(region, new_words), notes + more
    return region, [Flag(page.index, note, region.id) for note in notes]


def _read_page(router: Router, tagger, page: Page, workspace: Workspace) -> tuple[Page, list[Flag]]:
    regions, flags = [], []
    for region in page.regions:
        region, region_flags = _read_region(router, tagger, page, region, workspace)
        regions.append(region)
        flags += region_flags
    return replace(page, regions=regions), flags


@stage(3, "recognize", "2", slots=("recognizers", "script_tagger", "judge"),
       reads=("tesseract", "recognize", "kraken"))
def read_text(book: Book, env: RunEnv) -> Book:
    router = readers(book, env)
    tagger = env.tools.script_tagger
    read = map_pages(env.workers, "recognize", book.pages, lambda page: _read_page(router, tagger, page, env.workspace))
    flags = [f for _, page_flags in read for f in page_flags]  # in page order, whatever order pages finished in
    if tagger is None:
        flags.append(Flag(-1, "no script tagger chosen: first script estimate from recognized text only"))
    return with_flags(replace(book, pages=[page for page, _ in read]), *flags)
