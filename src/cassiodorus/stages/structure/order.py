"""The reading order of a page's text blocks, where layout got it plainly wrong."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Box, Page

SAME_COLUMN = 0.5  # two blocks are in one column when they share this much of the wider one's width: a block across
# two columns of a newspaper is in neither...
LEVEL = 0.3  # ...and one is above the other when they share at most this much of the lower one's height


def _above(a: Box, b: Box) -> bool:
    """Block a stands above block b in the same column."""
    if a.y + a.h / 2 >= b.y + b.h / 2 or a.bottom - b.y > LEVEL * min(a.h, b.h):
        return False
    return min(a.right, b.right) - max(a.x, b.x) >= SAME_COLUMN * max(a.w, b.w)


def order_columns(page: Page) -> tuple[Page, int]:
    """The page with no text block read before one that stands above it in the same column, and how many blocks
    moved. Blocks side by side keep the order layout gave them."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    places = [i for i, r in enumerate(ordered) if r.type in TEXT_REGIONS and r.lines and r.fallback_image is None]
    left, sorted_blocks = [ordered[i] for i in places], []
    while left:
        # the first block with none above it still to come; the topmost one always qualifies
        first = next(r for r in left if not any(_above(o.box, r.box) for o in left if o is not r))
        sorted_blocks.append(first)
        left.remove(first)
    moved = sum(ordered[i] is not r for i, r in zip(places, sorted_blocks))
    if not moved:
        return page, 0
    for i, r in zip(places, sorted_blocks):
        ordered[i] = r
    return replace(page, regions=[replace(r, reading_order=i) for i, r in enumerate(ordered)]), moved
