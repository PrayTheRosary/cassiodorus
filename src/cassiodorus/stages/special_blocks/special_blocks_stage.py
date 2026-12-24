"""Stage 4, special blocks: what is no running text gets out of its way: decoration, drop caps, pictures, tables.

Printed rules, frames, ornaments and drop caps are taken out of the text into an image layer per page
(page_decoration.py; off with `--set special_blocks.decoration=0`). The drop caps found are kept beside the book
(DROP_CAPS), for the next stage to find their letters. Tables are read entry by entry (table_reading.py; off with
`--set special_blocks.tables=0`); they need the page's rules.
"""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Page, Region, RegionType
from cassiodorus.shared.model.line_measures import measure_book_line_height
from cassiodorus.stages.first_read.doubtful_blocks import DOUBTFUL_BLOCKS, read_doubtful_blocks
from cassiodorus.stages.first_read.first_read_stage import build_router
from cassiodorus.stages.first_read.reader_routing import Router
from .find_initials import Cap, write_drop_caps
from .page_decoration import decorate_page
from .table_reading import build_table_flags, read_tables


@stage(4, "special_blocks", "1", slots=("recognizers",),
       reads=("tesseract", "first_read", "special_blocks", "kraken"), sidecars=(DOUBTFUL_BLOCKS,))
def set_special_blocks_apart(book: Book, environment: RunEnvironment) -> Book:
    settings = environment.tools.settings
    if settings.get("special_blocks.decoration", "1") != "1":
        write_drop_caps(environment.workspace, None, 0)
        return book
    router = build_router(book, environment)
    book, caps, dropped_word_count = _decorate_pages(book, router, environment)
    write_drop_caps(environment.workspace, caps, dropped_word_count)
    if settings.get("special_blocks.tables", "1") != "1":
        return book
    book, flags = _read_book_tables(book, router, environment, read_doubtful_blocks(environment.workspace))
    return add_flags(book, *flags)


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
