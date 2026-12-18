"""Stage 3, recognize: first reading of every region, and the first estimate of each word's script.

Words labelled with a script their recognizer does not read are read again by one that does. The
typography loop revisits every one of these decisions.
"""

from __future__ import annotations

import logging

from ..core.pages import map_pages
from ..core.run import RunEnv, add_flag, stage
from ..core.workspace import Workspace
from ..model import TEXT_REGIONS, Book, Flag, Page, Region, RegionType
from ..text.scripts import Support, script_info
from .boundaries import label_from_text, misread_scripts, reread_words
from .router import Router

log = logging.getLogger(__name__)


def adopt_decisions(book: Book, env: RunEnv) -> None:
    """Hand the book's probe decisions to every tool session that reads with them."""
    tools = [*env.tools.layout, *env.tools.recognizers]
    sessions = {id(s): s for t in tools for s in (getattr(t, "session", None),) if s is not None}
    for session in sessions.values():
        session.adopt(book.decisions)


def _fall_back(flags: list[Flag], page: Page, region: Region, reason: str) -> None:
    region.fallback_reason = reason
    region.fallback_image = region.fallback_image or ""  # "" = crop pending; stage 6 fills the path
    flags.append(Flag(page.index, f"image fallback: {reason}", region.id))


def _read_page(router: Router, tagger, page: Page, workspace: Workspace) -> list[Flag]:
    flags: list[Flag] = []
    for region in page.regions:
        if region.type in (RegionType.FIGURE, RegionType.TABLE):
            continue  # figures are assets; tables wait for their own recognizer
        if tagger is not None and region.type in TEXT_REGIONS and region.script is None:
            region.script = tagger.region_script(page, region, workspace)
        if region.type in TEXT_REGIONS and region.script:
            support = script_info(region.script).support
            if support != Support.FULL:
                _fall_back(flags, page, region, f"script {region.script} is {support.value}")
                continue
        routed = router.read(page, region, workspace)
        if routed is None:
            _fall_back(flags, page, region, "no backend read it with enough confidence")
            continue
        read = routed.read
        region.lines, region.notation, region.confidence = read.lines, read.notation, read.confidence
        region.provenance.append(read.provenance)
        if region.type not in TEXT_REGIONS:
            continue
        if tagger is not None:
            tagger.tag_words(page, region, workspace)
        notes = label_from_text(region)
        targets = misread_scripts(router, read.provenance.backend, region)
        if targets:
            notes += reread_words(router, page, region, targets, workspace)[1]
        flags.extend(Flag(page.index, note, region.id) for note in notes)
    return flags


@stage(3, "recognize", "2")
def read_text(book: Book, env: RunEnv) -> Book:
    adopt_decisions(book, env)
    router = Router(env.tools.recognizers, env.profile, env.tools.judge)
    tagger = env.tools.script_tagger
    flags = map_pages(env.workers, "recognize", book.pages,
                      lambda page: _read_page(router, tagger, page, env.workspace))
    for page_flags in flags:  # in page order, so the output does not depend on thread timing
        for f in page_flags:
            log.debug("flag p%s %s: %s", f.page, f.region_id, f.reason)
        book.flags.extend(page_flags)
    if tagger is None:
        add_flag(book, -1, "no script tagger chosen: first script estimate from recognized text only")
    return book
