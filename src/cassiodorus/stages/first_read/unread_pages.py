"""Pages kept whole as images, because most of their print could not be read.

A leaf written by hand, or a stamp on an endpaper, is no print: the readers keep most of its blocks as images and guess
at the rest. Set as text, a few guessed words stood among crops of handwriting. Such a page is one image. On 1,429
benchmark pages the readers left at most 0.3 of the text's area unread; on thirteen of the fifteen handwritten leaves in
a missal of 1852, 0.77 or more.

Blocks in a script that no reader knows do not count: a page with Greek in one column and Latin in the other keeps its
Latin."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Page, Provenance, Region, RegionType

LOW_CONFIDENCE_REASON = "no backend read it with enough confidence"  # why a block that was not read is an image
MIN_UNREAD_AREA_SHARE = 0.5  # share of the area of a page's text that was not read, for the page to be an image


def keep_unread_pages_whole(book: Book) -> tuple[Book, list[Flag]]:
    """The book with every page that is mostly unread as one image, and flags that say so."""
    pages, flags = [], []
    for page in book.pages:
        unread_share = measure_unread_share(page)
        if unread_share >= MIN_UNREAD_AREA_SHARE:
            page = _build_image_page(page)
            flags.append(Flag(page.index, f"kept whole as an image: {unread_share:.0%} of its text could not be read "
                                          "(handwriting, a stamp or a bad scan)"))
        pages.append(page)
    return replace(book, pages=pages), flags


def measure_unread_share(page: Page) -> float:
    """Share of the area of a page's text that is in blocks no reader could read."""
    unread_area = read_area = 0
    for region in page.regions:
        if region.type not in TEXT_REGIONS:
            continue
        if region.fallback_image is None:
            read_area += sum(line.box.w * line.box.h for line in region.lines)
        elif region.fallback_reason == LOW_CONFIDENCE_REASON:
            unread_area += region.box.w * region.box.h
    return unread_area / (unread_area + read_area) if unread_area else 0.0


def _build_image_page(page: Page) -> Page:
    """The page with one figure, cut from the scan by stage 6, in place of all that was found on it."""
    figure = Region(f"p{page.index:04d}-whole", RegionType.FIGURE, Box(0, 0, page.width, page.height),
                    fallback_image="", fallback_reason="most of the page could not be read",
                    provenance=[Provenance("first_read", "unread-pages")])
    return replace(page, regions=[figure], rules=[], initials=[])
