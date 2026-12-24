"""Plain text: the book's words in reading order, without their places on the page.

One printed line per line, a blank line between regions, a form feed between pages. Page furniture
(running headers, page numbers, catchwords, signature marks, line numbers) and regions kept as
images are left out. A printed line is joined to the next only where its end is known to split a
word (LineEnd.WORD_BREAK); line ends are not analyzed yet, so today every printed line break stays.
"""

from __future__ import annotations

from cassiodorus.shared.model import FURNITURE_REGIONS, TEXT_REGIONS, Book, LineEnd, Page, Region

PAGE_BREAK = "\f"
HYPHENS = ("-", "\u2010", "\u00ad", "\u2e17", "=")  # as printed at a line's end, Fraktur's included


def convert_book_to_text(book: Book) -> str:
    """Every page's text, a form feed between pages (so page N is the Nth piece, empty pages included)."""
    return PAGE_BREAK.join(convert_page_to_text(page) + "\n" for page in book.pages)


def convert_page_to_text(page: Page) -> str:
    """The page's running text: its text regions in reading order, a blank line between them."""
    ordered_regions = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    blocks = [_convert_region_to_text(r) for r in ordered_regions
              if r.type in TEXT_REGIONS and r.type not in FURNITURE_REGIONS and r.fallback_image is None]
    return "\n\n".join(b for b in blocks if b)


def _convert_region_to_text(region: Region) -> str:
    text_lines: list[str] = []
    is_word_split = False  # the line before ended inside a word
    for line in region.lines:
        if not line.text:
            continue
        if is_word_split:
            text_lines[-1] = text_lines[-1][:-1] + line.text  # drop the printed hyphen
        else:
            text_lines.append(line.text)
        is_word_split = line.line_end == LineEnd.WORD_BREAK and text_lines[-1].endswith(HYPHENS)
    return "\n".join(text_lines)
