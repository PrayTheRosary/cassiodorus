"""Pages kept whole as images, because most of their print could not be read.

A leaf written by hand, or a stamp on an endpaper, is no print: the readers keep most of its blocks as images and guess
at the rest. Set as text, a few guessed words stood among crops of handwriting. Such a page is one image. On 1,429
benchmark pages the readers left at most 0.3 of the text's area unread; on fourteen of the fifteen handwritten leaves in
a missal of 1852, 0.77 or more. Such leaves are bound in together, so beside one less is enough: the fifteenth, an index
in short lines that pass for words, has 0.22.

Blocks in a script that no reader knows do not count: a page with Greek in one column and Latin in the other keeps its
Latin."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Page, Provenance, Region, RegionType

LOW_CONFIDENCE_REASON = "no backend read it with enough confidence"  # why a block that was not read is an image
UNREAD_PAGE_REASON = "most of the page could not be read"  # why a whole page is an image
MIN_UNREAD_AREA_SHARE = 0.5  # share of the area of a page's text that was not read, for the page to be an image...
MIN_UNREAD_AREA_SHARE_BESIDE_IMAGE = 0.15  # ...and for one that follows or precedes such a page


def keep_unread_pages_whole(book: Book) -> tuple[Book, list[Flag]]:
    """The book with every page that is mostly unread as one image, and flags that say so."""
    unread_shares = [measure_unread_share(page) for page in book.pages]
    image_page_idxs = _find_image_pages(unread_shares)
    pages, flags = [], []
    for page_idx, (page, unread_share) in enumerate(zip(book.pages, unread_shares)):
        if page_idx in image_page_idxs:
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


def _find_image_pages(unread_shares: list[float]) -> set[int]:
    """Which pages, by place, are mostly unread, or unread in part and in one run with a page that is."""
    image_page_idxs = {i for i, share in enumerate(unread_shares) if share >= MIN_UNREAD_AREA_SHARE}
    for page_idx in sorted(image_page_idxs):
        for step in (-1, 1):
            neighbor_idx = page_idx + step
            while (0 <= neighbor_idx < len(unread_shares) and neighbor_idx not in image_page_idxs
                   and unread_shares[neighbor_idx] >= MIN_UNREAD_AREA_SHARE_BESIDE_IMAGE):
                image_page_idxs.add(neighbor_idx)
                neighbor_idx += step
    return image_page_idxs


def _build_image_page(page: Page) -> Page:
    """The page with one figure, cut from the scan by stage 6, in place of all that was found on it."""
    figure = Region(f"p{page.index:04d}-whole", RegionType.FIGURE, Box(0, 0, page.width, page.height),
                    fallback_image="", fallback_reason=UNREAD_PAGE_REASON,
                    provenance=[Provenance("first_read", "unread-pages")])
    return replace(page, regions=[figure], rules=[], initials=[])
