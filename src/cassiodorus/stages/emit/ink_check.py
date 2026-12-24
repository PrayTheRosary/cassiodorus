"""The last check of a run: is all of the scan's ink in the finished book?

Every piece of ink on the cleaned pages must be held by a word that is set as text, shown by an image that exists or
drawn as a rule. Stage 5 arranges that (complete_read/unclaimed_print.py); here it is counted again on the book as it is
written, so that nothing a later stage drops, no image that was never made and no region that is only an empty frame
goes unnoticed. What stage 5 took for a shadow or a stain, and specks too small to tell from dust, are counted apart.
The report (report.json, "ink") lists each piece that is missing, and the run ends with an error when there are any.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Page
from cassiodorus.shared.model.ink_claims import find_crowded_words, find_page_pieces, list_text_words
from cassiodorus.shared.model.line_measures import measure_book_line_height, measure_page_line_height

log = logging.getLogger(__name__)
MAX_REPORTED_PIECES = 20  # missing pieces of a page the report lists; it counts all


@dataclass
class PageInk:
    """Where a page's ink went, in pixels."""

    page: int
    ink: int = 0
    text: int = 0
    images: int = 0
    rules: int = 0  # drawn as lines
    dirt: int = 0  # shadows and stains
    specks: int = 0
    missing: int = 0
    pieces: int = 0  # how many are missing...
    boxes: list[list[int]] = field(default_factory=list)  # ...and where the largest are: x, y, width, height
    crowded: list[str] = field(default_factory=list)  # words that stand over far more print than they say


def check_ink(book: Book, workspace: Workspace, workers: int = 1) -> dict:
    """Checks the finished book against its pages' ink; the report's "ink" section."""
    line_height = measure_book_line_height(book)
    page_inks = map_pages(workers, "ink check", book.pages, lambda page: _check_page(page, line_height, workspace))
    summary = summarize_ink([p for p in page_inks if p is not None])
    if summary["complete"]:
        log.info("ink check: all ink of %d pages is in the text or an image", summary["pages"])
    else:
        log.warning("ink check: ink is missing on %d of %d pages: %s (pages of the PDF)", len(summary["missing"]),
                    summary["pages"], ", ".join(str(m["page"] + 1) for m in summary["missing"][:MAX_REPORTED_PIECES]))
    return summary


def summarize_ink(pages: list[PageInk]) -> dict:
    """The report's section: the shares of the book's ink, and the pages where some is missing."""
    total_ink = max(sum(p.ink for p in pages), 1)
    return {
        "complete": not any(p.pieces for p in pages),
        "pages": len(pages),
        "shares": {name: round(sum(getattr(p, name) for p in pages) / total_ink, 5)
                   for name in ("text", "images", "rules", "dirt", "specks", "missing")},
        "missing": [{"page": p.page, "pieces": p.pieces, "share": round(p.missing / max(p.ink, 1), 5),
                     "largest": p.boxes} for p in pages if p.pieces],
        "crowded_words": [{"page": p.page, "words": p.crowded} for p in pages if p.crowded],
    }


def _check_page(page: Page, book_line_height: float, workspace: Workspace) -> PageInk | None:
    """None when the page has no black-and-white image to go by."""
    line_height = measure_page_line_height(page, book_line_height)
    pieces = find_page_pieces(page, workspace.root, line_height, is_finished=True)
    if pieces is None:
        return None
    piece_ink = pieces.stats[:, 4].astype(np.int64)
    piece_ink[0] = 0
    unheld = pieces.free(line_height)
    rules = pieces.rule & ~pieces.text
    images, dirt = pieces.image & ~pieces.text & ~rules, pieces.dirt & ~pieces.text & ~pieces.image
    lost_pieces = sorted(np.flatnonzero(unheld), key=lambda i: -piece_ink[i])
    specks = ~(pieces.text | pieces.image | pieces.dirt | unheld)
    text, images, rules, dirt, specks, missing = (int(piece_ink[k].sum())
                                                  for k in (pieces.text, images, rules, dirt, specks,
                                                                                    unheld))
    return PageInk(page.index, int(piece_ink.sum()), text, images, rules, dirt, specks, missing, len(lost_pieces),
                   [[int(v) for v in pieces.stats[i, :4]] for i in lost_pieces[:MAX_REPORTED_PIECES]],
                   [w.text for w in find_crowded_words(pieces, list_text_words(page), line_height)]
                   if line_height > 0 else [])
