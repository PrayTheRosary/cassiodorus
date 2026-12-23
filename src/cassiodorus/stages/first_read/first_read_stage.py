"""Stage 3, first read: the text of every region, and the first estimate of each word's script.

Words labelled with a script their recognizer does not read are read again by one that does. The
font loop revisits every one of these decisions. Blocks read with little confidence stay text only when
their words are known (doubtful_blocks.py). Then printed decoration (rules, frames,
ornaments, drop caps) is taken out of the text into an image layer per page (page_decoration.py; off with
`--set decoration=0`). Tables are read entry by entry (table_reading.py; off with `--set first_read.tables=0`). Then a second
reader reads the lines again (second_reading.py). Print that neither a word nor an image holds is read, or kept as an
image (unclaimed_print.py; off with `--set first_read.leftovers=0`). Last, crosses are told from plus signs (daggers.py).
"""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnv, stage, with_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import for_book
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Page, Region, RegionType
from cassiodorus.shared.model.line_measures import book_line_height
from cassiodorus.shared.text.writing_systems import Support, script_info
from .isolated_unread import is_unread
from .script_boundaries import label_from_text, misread_scripts, reread_words, with_words
from .daggers import read_daggers
from .page_decoration import decorate_page, decoration_flags
from .doubtful_blocks import LEAST, settle
from .find_initials import Cap, letter_caps
from .unclaimed_print import claim_leftovers, leftover_flags
from .reader_routing import Router
from .second_reading import read_again
from .table_reading import read_tables, table_flags

log = logging.getLogger(__name__)
UNSURE = "no backend read it with enough confidence"


def readers(book: Book, env: RunEnv) -> Router:
    """The run's recognizers bound to the book probe's decisions, behind the router."""
    return Router([for_book(r, book.decisions) for r in env.tools.recognizers], env.profile, env.tools.judge)


def _fall_back(page: Page, region: Region, reason: str) -> tuple[Region, list[Flag]]:
    # fallback_image "" = crop pending; stage 6 fills the path
    region = replace(region, fallback_reason=reason, fallback_image=region.fallback_image or "")
    return region, [Flag(page.index, f"image fallback: {reason}", region.id)]


def _read_region(router: Router, tagger, page: Page, region: Region, workspace: Workspace) -> tuple[Region, list[Flag]]:
    """The region as it was read, also with too little confidence (see _read_page), or kept as an image."""
    if region.type == RegionType.FIGURE:
        return region, []
    if tagger is not None and region.type in TEXT_REGIONS and region.script is None:
        region = replace(region, script=tagger.region_script(page, region, workspace))
    if region.type in TEXT_REGIONS and region.script:
        support = script_info(region.script).support
        if support != Support.FULL:
            return _fall_back(page, region, f"script {region.script} is {support.value}")
    routed = router.read(page, region, workspace, min(LEAST, router.profile.fallback_below))
    if routed is None:
        return _fall_back(page, region, UNSURE)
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


def _read_page(router: Router, tagger, page: Page, workspace: Workspace) -> tuple[Page, list[Flag], dict[str, Region]]:
    """The page as read, its flags, and the text of the blocks kept as images because it is doubtful, by region id."""
    regions, flags, doubtful = [], [], {}
    for region in page.regions:
        read, region_flags = _read_region(router, tagger, page, region, workspace)
        if read.lines and not read.fallback_reason and (read.confidence or 0) < router.profile.fallback_below:
            doubtful[region.id] = read
            read, region_flags = _fall_back(page, region, UNSURE)
        regions.append(read)
        flags += region_flags
    return replace(page, regions=regions), flags, doubtful


def _settle(book: Book, doubtful: dict[str, Region], flags: list[Flag]) -> tuple[Book, list[Flag]]:
    """Doubtful blocks whose words are known, as text; the flags say so."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import lexicon

    if not doubtful:
        return book, flags
    lexicons = [lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    book, kept = settle(book, doubtful, lexicons)
    return book, [replace(f, reason=f"read with little confidence ({doubtful[f.region_id].confidence:.2f}), but its words "
                                    "are known: kept as text") if f.region_id in kept else f for f in flags]


def _decorate(book: Book, router: Router, env: RunEnv) -> tuple[Book, list[Cap], int]:
    """Rules, ornaments and drop caps out of the text, into a layer per page; the drop caps, and how many misread words
    went."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS, SCRIPT_MODELS, book_script

    height = book_line_height(book)
    # drop caps are read alone by the script model and the language models
    models = tuple(dict.fromkeys([SCRIPT_MODELS.get(book_script(book.decisions), "Latin"),
                                  *(LANGUAGE_MODELS[lang] for lang in book.languages if lang in LANGUAGE_MODELS)]))
    done = map_pages(env.workers, "decoration", book.pages,
                     lambda page: decorate_page(page, height, router, env.workspace, models))
    return (replace(book, pages=[page for page, _, _ in done]), [c for _, page_caps, _ in done for c in page_caps],
            sum(n for _, _, n in done))


def _letter(book: Book, caps: list[Cap], dropped: int) -> tuple[Book, list[Flag]]:
    """The drop caps lettered."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import lexicon

    lexicons = [lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    book, lettered = letter_caps(book, caps, lexicons)
    found = sum(1 for page in book.pages for r in page.regions if r.id.endswith("-decoration"))
    return book, decoration_flags(caps, lettered, dropped, found)


def _tables(book: Book, router: Router, env: RunEnv, doubtful: dict[str, Region]) -> tuple[Book, list[Flag]]:
    """The tables read entry by entry. doubtful: what was read of the blocks kept as images, which show where one is."""
    height = book_line_height(book)

    def read(page: Page) -> tuple[Page, int]:
        script = next((r.script for r in page.regions if r.type in TEXT_REGIONS and r.lines), None)
        reader = next((r for r in router.candidates(Region("", RegionType.TEXT, Box(0, 0, 0, 0), script=script))
                       if hasattr(r, "read_entry")), None)
        unsure = [ln for r in page.regions if r.fallback_image == "" and r.id in doubtful
                  for ln in doubtful[r.id].lines]
        return (page, 0) if reader is None else read_tables(page, height, reader, env.workspace.root, unsure)

    done = map_pages(env.workers, "tables", book.pages, read)
    return replace(book, pages=[page for page, _ in done]), table_flags([n for _, n in done])


def _second_reading(book: Book, env: RunEnv, doubtful: dict[str, Region],
                    flags: list[Flag]) -> tuple[Book, list[Flag]]:
    """The book read again, blocks kept as images too; the flags say which of those are text now."""
    reader = env.tools.second_reader
    if reader is None or not reader.reads(book.languages):
        return book, flags
    if not reader.available():
        return book, [*flags, Flag(-1, f"no second reading: {reader.name} is not installed; the text is Tesseract's "
                                       "alone")]
    images = {r.id for page in book.pages for r in page.regions if is_unread(r)}
    book, more = read_again(book, reader, env.workspace, env.workers, doubtful)
    kept = {r.id: r.confidence for page in book.pages for r in page.regions if r.id in images and not is_unread(r)}
    return book, [replace(f, reason=f"read by the second reader alone ({kept[f.region_id]:.2f}): kept as text")
                  if f.region_id in kept else f for f in flags] + more


def _claim(book: Book, router: Router, env: RunEnv) -> tuple[Book, list[Flag]]:
    """Print that nothing holds into words or images."""
    height = book_line_height(book)
    done = map_pages(env.workers, "leftovers", book.pages,
                     lambda page: claim_leftovers(page, height, router, env.workspace))
    pages = [page for page, _ in done]
    return replace(book, pages=pages), leftover_flags(pages, [d for _, d in done])


@stage(3, "first_read", "7", slots=("recognizers", "second_reader", "script_tagger", "judge"),
       reads=("tesseract", "first_read", "kraken", "fete"))
def read_text(book: Book, env: RunEnv) -> Book:
    router = readers(book, env)
    tagger = env.tools.script_tagger
    read = map_pages(env.workers, "first_read", book.pages, lambda page: _read_page(router, tagger, page, env.workspace))
    flags = [f for _, page_flags, _ in read for f in page_flags]  # in page order, whatever order pages finished in
    if tagger is None:
        flags.append(Flag(-1, "no script tagger chosen: first script estimate from recognized text only"))
    book = replace(book, pages=[page for page, _, _ in read])
    doubtful = {i: region for _, _, unsure in read for i, region in unsure.items()}
    book, flags = _settle(book, doubtful, flags)
    decorated, caps, dropped = env.tools.settings.get("first_read.decoration", "1") == "1", [], 0
    if decorated:
        book, caps, dropped = _decorate(book, router, env)
        if env.tools.settings.get("first_read.tables", "1") == "1":  # they need the page's rules
            book, more = _tables(book, router, env, doubtful)
            flags += more
    book, flags = _second_reading(book, env, doubtful, flags)
    if env.tools.settings.get("first_read.leftovers", "1") == "1":
        book, more = _claim(book, router, env)
        flags += more
    book = read_daggers(book, env.workspace, env.workers)
    if decorated:  # once every word beside a drop cap is read
        book, more = _letter(book, caps, dropped)
        flags += more
    return with_flags(book, *flags)
