"""Stage 3, first read: the text of every region, and the first estimate of each word's script.

Words labelled with a script their recognizer does not read are read again by one that does. The
font loop revisits every one of these decisions. Blocks read with little confidence stay text only when
their words are known (doubtful_blocks.py). Then printed decoration (rules, frames,
ornaments, drop caps) is taken out of the text into an image layer per page (page_decoration.py; off with
`--set decoration=0`). Tables are read entry by entry (table_reading.py; off with `--set first_read.tables=0`). Then a
second reader reads the lines again (second_reading.py). A page that is mostly unread even so, such as a handwritten
leaf, is one image (unread_pages.py). Print that neither a word nor an image holds is read, or kept as an image
(unclaimed_print.py; off with `--set first_read.leftovers=0`). Last, crosses are told from plus signs (daggers.py).
"""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.engine_interfaces import bind_to_book
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Page, Region, RegionType
from cassiodorus.shared.model.line_measures import measure_book_line_height
from cassiodorus.shared.text.writing_systems import SupportLevel, get_script_info
from .isolated_unread import is_unread
from .script_boundaries import label_from_text, find_misread_words, reread_words, replace_words
from .daggers import read_daggers
from .page_decoration import decorate_page, flag_decoration
from .doubtful_blocks import MIN_DOUBTFUL_CONFIDENCE, settle_doubtful_blocks
from .double_reads import drop_double_reads
from .find_initials import Cap, assign_cap_letters
from .unclaimed_print import claim_leftovers, flag_leftovers
from .unread_pages import LOW_CONFIDENCE_REASON, keep_unread_pages_whole
from .reader_routing import Router
from .second_reading import read_again
from .table_reading import read_tables, build_table_flags

log = logging.getLogger(__name__)


@stage(3, "first_read", "7", slots=("recognizers", "second_reader", "script_tagger", "judge"),
       reads=("tesseract", "first_read", "kraken", "fete"))
def read_text(book: Book, environment: RunEnvironment) -> Book:
    router = build_router(book, environment)
    tagger = environment.tools.script_tagger
    page_results = map_pages(environment.workers, "first_read", book.pages,
                             lambda page: _read_page(router, tagger, page, environment.workspace))
    flags = [f for _, page_flags, _ in page_results
             for f in page_flags]  # in page order, whatever order pages finished in
    if tagger is None:
        flags.append(Flag(-1, "no script tagger chosen: first script estimate from recognized text only"))
    book = replace(book, pages=[page for page, _, _ in page_results])
    doubtful = {i: region for _, _, unsure in page_results for i, region in unsure.items()}
    book, flags = _settle_doubtful_blocks(book, doubtful, flags)
    is_decorated, caps, dropped_count = environment.tools.settings.get("first_read.decoration", "1") == "1", [], 0
    if is_decorated:
        book, caps, dropped_count = _decorate_pages(book, router, environment)
        if environment.tools.settings.get("first_read.tables", "1") == "1":  # they need the page's rules
            book, more_flags = _read_book_tables(book, router, environment, doubtful)
            flags += more_flags
    book, flags = _read_book_again(book, environment, doubtful, flags)
    book, line_heirs, more_flags = drop_double_reads(book)
    caps = [_move_to_heirs(cap, line_heirs) for cap in caps]
    book, unread_page_flags = keep_unread_pages_whole(book)
    flags += more_flags + unread_page_flags
    if environment.tools.settings.get("first_read.leftovers", "1") == "1":
        book, more_flags = _claim_book_leftovers(book, router, environment)
        flags += more_flags
    book = read_daggers(book, environment.workspace, environment.workers)
    if is_decorated:  # once every word beside a drop cap is read
        image_page_idxs = {flag.page for flag in unread_page_flags}
        caps = [cap for cap in caps if cap.page not in image_page_idxs]
        book, more_flags = _letter_drop_caps(book, caps, dropped_count)
        flags += more_flags
    return add_flags(book, *flags)


def build_router(book: Book, environment: RunEnvironment) -> Router:
    """The run's recognizers bound to the book probe's decisions, behind the router."""
    return Router([bind_to_book(r, book.decisions) for r in environment.tools.recognizers], environment.profile,
                  environment.tools.judge)


def _read_page(router: Router, tagger, page: Page, workspace: Workspace) -> tuple[Page, list[Flag], dict[str, Region]]:
    """The page as read, its flags, and the text of the blocks kept as images because it is doubtful, by region id."""
    regions, flags, doubtful = [], [], {}
    for region in page.regions:
        region_read, region_flags = _read_region(router, tagger, page, region, workspace)
        if (region_read.lines and not region_read.fallback_reason
            and (region_read.confidence or 0) < router.profile.fallback_below):
            doubtful[region.id] = region_read
            region_read, region_flags = _fall_back_to_image(page, region, LOW_CONFIDENCE_REASON)
        regions.append(region_read)
        flags += region_flags
    return replace(page, regions=regions), flags, doubtful


def _read_region(router: Router, tagger, page: Page, region: Region, workspace: Workspace) -> tuple[Region, list[Flag]]:
    """The region as it was read, also with too little confidence (see _read_page), or kept as an image."""
    if region.type == RegionType.FIGURE:
        return region, []
    if tagger is not None and region.type in TEXT_REGIONS and region.script is None:
        region = replace(region, script=tagger.region_script(page, region, workspace))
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
    if tagger is not None:
        region = tagger.tag_words(page, region, workspace)
    region, notes = label_from_text(region)
    targets = find_misread_words(router, region_read.provenance.backend, region)
    if targets:
        new_words, _, more_notes = reread_words(router, page, region, targets, workspace)
        region, notes = replace_words(region, new_words), notes + more_notes
    return region, [Flag(page.index, note, region.id) for note in notes]


def _settle_doubtful_blocks(book: Book, doubtful: dict[str, Region], flags: list[Flag]) -> tuple[Book, list[Flag]]:
    """Doubtful blocks whose words are known, as text; the flags say so."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import load_lexicon

    if not doubtful:
        return book, flags
    lexicons = [load_lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    book, kept_ids = settle_doubtful_blocks(book, doubtful, lexicons)
    return book, [replace(f,
                          reason=f"read with little confidence ({doubtful[f.region_id].confidence:.2f}), but its words "
                                    "are known: kept as text") if f.region_id in kept_ids else f for f in flags]


def _decorate_pages(book: Book, router: Router, environment: RunEnvironment) -> tuple[Book, list[Cap], int]:
    """Rules, ornaments and drop caps out of the text, into a layer per page; the drop caps, and how many misread words
    went."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS, SCRIPT_MODELS, get_book_script

    line_height = measure_book_line_height(book)
    # drop caps are read alone by the script model and the language models
    models = tuple(dict.fromkeys([SCRIPT_MODELS.get(get_book_script(book.decisions), "Latin"),
                                  *(LANGUAGE_MODELS[lang] for lang in book.languages if lang in LANGUAGE_MODELS)]))
    page_results = map_pages(environment.workers, "decoration", book.pages,
                             lambda page: decorate_page(page, line_height, router, environment.workspace, models))
    return (replace(book, pages=[page for page, _, _ in page_results]), [c for _, page_caps, _ in page_results
                                                                         for c in page_caps],
            sum(n for _, _, n in page_results))


def _read_book_tables(book: Book, router: Router, environment: RunEnvironment,
                      doubtful: dict[str, Region]) -> tuple[Book, list[Flag]]:
    """The tables read entry by entry. doubtful: what was read of the blocks kept as images, which show where one is."""
    line_height = measure_book_line_height(book)

    def read_page_tables(page: Page) -> tuple[Page, int]:
        script = next((r.script for r in page.regions if r.type in TEXT_REGIONS and r.lines), None)
        reader = next((r for r in router.list_candidates(Region("", RegionType.TEXT, Box(0, 0, 0, 0), script=script))
                       if hasattr(r, "read_entry")), None)
        unsure_lines = [ln for r in page.regions if r.fallback_image == "" and r.id in doubtful
                        for ln in doubtful[r.id].lines]
        return ((page, 0) if reader is None else read_tables(page, line_height, reader, environment.workspace.root,
                                                             unsure_lines))

    page_results = map_pages(environment.workers, "tables", book.pages, read_page_tables)
    return replace(book, pages=[page for page, _ in page_results]), build_table_flags([n for _, n in page_results])


def _read_book_again(book: Book, environment: RunEnvironment, doubtful: dict[str, Region],
                     flags: list[Flag]) -> tuple[Book, list[Flag]]:
    """The book read again, blocks kept as images too; the flags say which of those are text now."""
    reader = environment.tools.second_reader
    if reader is None or not reader.reads(book.languages):
        return book, flags
    if not reader.is_available():
        return book, [*flags, Flag(-1, f"no second reading: {reader.name} is not installed; the text is Tesseract's "
                                       "alone")]
    unread_ids = {r.id for page in book.pages for r in page.regions if is_unread(r)}
    book, more_flags = read_again(book, reader, environment.workspace, environment.workers, doubtful)
    confidence_by_id = {r.id: r.confidence for page in book.pages for r in page.regions if r.id in unread_ids
                        and not is_unread(r)}
    return book, [replace(f,
                          reason=f"read by the second reader alone ({confidence_by_id[f.region_id]:.2f}): kept as text")
                  if f.region_id in confidence_by_id else f for f in flags] + more_flags


def _claim_book_leftovers(book: Book, router: Router, environment: RunEnvironment) -> tuple[Book, list[Flag]]:
    """Print that nothing holds into words or images."""
    line_height = measure_book_line_height(book)
    page_results = map_pages(environment.workers, "leftovers", book.pages,
                             lambda page: claim_leftovers(page, line_height, router, environment.workspace))
    pages = [page for page, _ in page_results]
    return replace(book, pages=pages), flag_leftovers(pages, [d for _, d in page_results])


def _move_to_heirs(cap: Cap, line_heirs: dict[tuple[int, str], str]) -> Cap:
    """The drop cap, beside the lines that have the words of the ones it stood beside."""
    line_id, line_id_above = (line_heirs.get((cap.page, i), i) for i in (cap.line_id, cap.line_id_above))
    return replace(cap, line_id=line_id, line_id_above=line_id_above)


def _letter_drop_caps(book: Book, caps: list[Cap], dropped_count: int) -> tuple[Book, list[Flag]]:
    """The drop caps lettered."""
    from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import load_lexicon

    lexicons = [load_lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    book, lettered_count = assign_cap_letters(book, caps, lexicons)
    decorated_page_count = sum(1 for page in book.pages for r in page.regions if r.id.endswith("-decoration"))
    return book, flag_decoration(caps, lettered_count, dropped_count, decorated_page_count)


def _fall_back_to_image(page: Page, region: Region, reason: str) -> tuple[Region, list[Flag]]:
    # fallback_image "" = crop pending; stage 6 fills the path
    region = replace(region, fallback_reason=reason, fallback_image=region.fallback_image or "")
    return region, [Flag(page.index, f"image fallback: {reason}", region.id)]
