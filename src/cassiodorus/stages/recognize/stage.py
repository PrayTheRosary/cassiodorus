"""Stage 3, recognize: first reading of every region, and the first estimate of each word's script.

Words labelled with a script their recognizer does not read are read again by one that does. The
typography loop revisits every one of these decisions. Blocks read with little confidence stay text only when
their words are known (doubtful.py). Then printed decoration (rules, frames,
ornaments, drop caps) is taken out of the text into an image layer per page (decorate.py; off with
`--set decoration=0`). Then a second reader reads the lines again (second.py). On a
born-digital PDF page the words then come from the PDF's own text, where it agrees with the read (textlayer.py). Last, print that neither a word nor
an image holds is read, or kept as an image (leftovers.py; off with `--set recognize.leftovers=0`).
"""

from __future__ import annotations

import logging
from dataclasses import replace

from cassiodorus.shared.core.pages import map_pages
from cassiodorus.shared.core.run import RunEnv, stage, with_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.base import for_book
from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Page, Region, RegionType
from cassiodorus.shared.model.measure import book_line_height
from cassiodorus.shared.text.scripts import Support, script_info
from .boundaries import label_from_text, misread_scripts, reread_words, with_words
from .decorate import decorate_page, decoration_flags
from .doubtful import LEAST, settle
from .initials import Cap, letter_caps
from .leftovers import claim_leftovers, leftover_flags
from .router import Router
from .second import read_again
from .textlayer import MIN_AGREEMENT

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
    if region.type in (RegionType.FIGURE, RegionType.TABLE):
        return region, []  # figures are assets; tables wait for their own recognizer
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
    from cassiodorus.shared.engines.models import LANGUAGE_MODELS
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
    from cassiodorus.shared.engines.models import LANGUAGE_MODELS, SCRIPT_MODELS, book_script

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
    from cassiodorus.shared.engines.models import LANGUAGE_MODELS
    from cassiodorus.shared.text.lexicon import lexicon

    lexicons = [lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    book, lettered = letter_caps(book, caps, lexicons)
    found = sum(1 for page in book.pages for r in page.regions if r.id.endswith("-decoration"))
    return book, decoration_flags(caps, lettered, dropped, found)


def _second_reading(book: Book, env: RunEnv) -> tuple[Book, list[Flag]]:
    reader = env.tools.second_reader
    if reader is None or not reader.reads(book.languages):
        return book, []
    if not reader.available():
        return book, [Flag(-1, f"no second reading: {reader.name} is not installed; the text is Tesseract's alone")]
    return read_again(book, reader, env.workspace, env.workers)


def _own_text(book: Book, env: RunEnv) -> tuple[Book, list[Flag]]:
    """The words of born-digital PDF pages from the PDF's own text, where it agrees with the read."""
    layer = env.tools.text_layer
    if layer is None or not layer.available():
        return book, []
    done = map_pages(env.workers, "PDF text", book.pages, lambda page: layer.correct(page, env.workspace))
    flags = [Flag(page.index, f"PDF text not used: it shares {use.agreement:.0%} of its letters with the read, under "
                              f"{MIN_AGREEMENT:.0%}") for page, use in done if use is not None and not use.used]
    used = [use for _, use in done if use is not None and use.used]
    if used:
        flags.append(Flag(-1, f"PDF text: the words of {len(used)} of {len(done)} pages come from the PDF's own text "
                              f"({sum(u.words for u in used)} words; it changed {sum(u.changed for u in used)} read "
                              f"lines; {sum(u.unplaced for u in used)} of its words lie in no read line)"))
    return replace(book, pages=[page for page, _ in done]), flags


def _claim(book: Book, router: Router, env: RunEnv) -> tuple[Book, list[Flag]]:
    """Print that nothing holds into words or images."""
    height = book_line_height(book)
    done = map_pages(env.workers, "leftovers", book.pages,
                     lambda page: claim_leftovers(page, height, router, env.workspace))
    pages = [page for page, _ in done]
    return replace(book, pages=pages), leftover_flags(pages, [d for _, d in done])


@stage(3, "recognize", "7", slots=("recognizers", "second_reader", "script_tagger", "judge", "text_layer"),
       reads=("tesseract", "recognize", "kraken", "fete"))
def read_text(book: Book, env: RunEnv) -> Book:
    router = readers(book, env)
    tagger = env.tools.script_tagger
    read = map_pages(env.workers, "recognize", book.pages, lambda page: _read_page(router, tagger, page, env.workspace))
    flags = [f for _, page_flags, _ in read for f in page_flags]  # in page order, whatever order pages finished in
    if tagger is None:
        flags.append(Flag(-1, "no script tagger chosen: first script estimate from recognized text only"))
    book = replace(book, pages=[page for page, _, _ in read])
    book, flags = _settle(book, {i: region for _, _, doubtful in read for i, region in doubtful.items()}, flags)
    decorated, caps, dropped = env.tools.settings.get("recognize.decoration", "1") == "1", [], 0
    if decorated:
        book, caps, dropped = _decorate(book, router, env)
    book, more = _second_reading(book, env)
    flags += more
    book, more = _own_text(book, env)
    flags += more
    if env.tools.settings.get("recognize.leftovers", "1") == "1":
        book, more = _claim(book, router, env)
        flags += more
    if decorated:  # once every word beside a drop cap is read
        book, more = _letter(book, caps, dropped)
        flags += more
    return with_flags(book, *flags)
