"""Stage 5, complete read: what the first read left open, until all of the page's print is text or an image.

A second reader reads the lines again (second_reading.py). A page that is mostly unread even so, such as a handwritten
leaf, is one image (unread_pages.py). Print that neither a word nor an image holds is read, or kept as an image
(unclaimed_print.py; off with `--set complete_read.leftovers=0`). Crosses are told from plus signs (daggers.py) and a
lone "g" from an "8" (letter_columns.py). Last, once every word beside a drop cap is read, the drop caps of stage 4 get
their letters (initial_letters.py).
"""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import Book, Flag
from cassiodorus.shared.model.line_measures import measure_book_line_height
from cassiodorus.stages.first_read.doubtful_blocks import DOUBTFUL_BLOCKS, read_doubtful_blocks
from cassiodorus.stages.first_read.first_read_stage import IMAGE_FALLBACK_FLAG, build_router
from cassiodorus.stages.first_read.reader_routing import Router
from cassiodorus.stages.special_blocks.find_initials import DROP_CAPS, Cap, read_drop_caps
from cassiodorus.stages.special_blocks.page_decoration import flag_decoration
from .daggers import read_daggers
from .double_reads import drop_double_reads
from .initial_letters import assign_cap_letters
from .isolated_unread import is_unread
from .letter_columns import read_letter_columns
from .second_reading import read_again
from .unclaimed_print import claim_leftovers, flag_leftovers
from .unread_pages import keep_unread_pages_whole


@stage(5, "complete_read", "1", slots=("recognizers", "second_reader"),
       reads=("tesseract", "first_read", "complete_read", "kraken", "fete"), sidecars=(DOUBTFUL_BLOCKS, DROP_CAPS))
def complete_text(book: Book, environment: RunEnvironment) -> Book:
    book = _read_book_again(book, environment)
    book, line_heirs, double_read_flags = drop_double_reads(book, environment.workspace.root)
    book, unread_page_flags = keep_unread_pages_whole(book)
    book = add_flags(book, *double_read_flags, *unread_page_flags)
    if environment.tools.settings.get("complete_read.leftovers", "1") == "1":
        book, leftover_flags = _claim_book_leftovers(book, build_router(book, environment), environment)
        book = add_flags(book, *leftover_flags)
    book = read_letter_columns(read_daggers(book, environment.workspace, environment.workers))
    found_caps, dropped_word_count = read_drop_caps(environment.workspace)
    if found_caps is None:  # decoration was not looked for
        return book
    image_page_idxs = {flag.page for flag in unread_page_flags}
    caps = [_move_to_heirs(cap, line_heirs) for cap in found_caps if cap.page not in image_page_idxs]
    book, cap_flags = _letter_drop_caps(book, caps, dropped_word_count)
    return add_flags(book, *cap_flags)


def _read_book_again(book: Book, environment: RunEnvironment) -> Book:
    """The book read again, blocks kept as images too; its flags say which of those are text now."""
    reader = environment.tools.second_reader
    if reader is None or not reader.reads(book.languages):
        return book
    if not reader.is_available():
        return add_flags(book, Flag(-1, f"no second reading: {reader.name} is not installed; the text is Tesseract's "
                                        "alone"))
    unread_ids = {r.id for page in book.pages for r in page.regions if is_unread(r)}
    book, flags = read_again(book, reader, environment.workspace, environment.workers,
                             read_doubtful_blocks(environment.workspace))
    confidence_by_id = {r.id: r.confidence for page in book.pages for r in page.regions if r.id in unread_ids
                        and not is_unread(r)}
    kept_flags = [replace(f, reason=f"read by the second reader alone ({confidence_by_id[f.region_id]:.2f}): "
                                    "kept as text")
                  if f.region_id in confidence_by_id and f.reason.startswith(IMAGE_FALLBACK_FLAG) else f
                  for f in book.flags]
    return add_flags(replace(book, flags=kept_flags), *flags)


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
