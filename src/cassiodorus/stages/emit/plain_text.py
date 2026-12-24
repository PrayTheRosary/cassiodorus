"""Plain text: the book's words in reading order, without their places on the page.

One printed line per line, a blank line between regions, a form feed between pages. Page furniture
(running headers, page numbers, catchwords, signature marks, line numbers) and regions kept as
images are left out. A printed line is joined to the next only where its end is known to split a
word (LineEnd.WORD_BREAK); line ends are not analyzed yet, so today every printed line break stays.
"""

from __future__ import annotations

from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Book, LineEnd, Page, Region

PAGE_BREAK = "\f"


def _region_text(region: Region) -> str:
    out: list[str] = []
    join = False  # the line before ended inside a word
    for line in region.lines:
        text = line.text
        if not text:
            continue
        if join:
            out[-1] = out[-1][:-1] + text  # drop the printed hyphen
        else:
            out.append(text)
        join = line.line_end == LineEnd.WORD_BREAK and out[-1].endswith(("-", "\u2010", "\u00ad", "\u2e17", "="))
    return "\n".join(out)


def page_to_text(page: Page) -> str:
    """The page's running text: its text regions in reading order, a blank line between them."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    blocks = [_region_text(r) for r in ordered
              if r.type in TEXT_REGIONS and r.type not in FURNITURE and r.fallback_image is None]
    return "\n\n".join(b for b in blocks if b)


def book_to_text(book: Book) -> str:
    """Every page's text, a form feed between pages (so page N is the Nth piece, empty pages included)."""
    return PAGE_BREAK.join(page_to_text(page) + "\n" for page in book.pages)
