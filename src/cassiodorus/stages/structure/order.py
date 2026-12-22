"""The reading order of a page's text blocks, where layout got it plainly wrong."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Box, Page, Region, enclosing

SAME_COLUMN = 0.5  # two blocks are in one column when they share this much of the wider one's width: a block across
# two columns of a newspaper is in neither...
LEVEL = 0.3  # ...and one is above the other when they share at most this much of the lower one's height


def _same_column(a: Box, b: Box) -> bool:
    return min(a.right, b.right) - max(a.x, b.x) >= SAME_COLUMN * max(a.w, b.w)


def _above(a: Box, b: Box) -> bool:
    """Block a stands above block b in the same column."""
    if a.y + a.h / 2 >= b.y + b.h / 2 or a.bottom - b.y > LEVEL * min(a.h, b.h):
        return False
    return _same_column(a, b)


def _is_text(region: Region) -> bool:
    return region.type in TEXT_REGIONS and bool(region.lines) and region.fallback_image is None


def cut_apart(page: Page) -> Page:
    """The page with a text block cut in two wherever another block of its column stands between its lines: layout
    sometimes makes one block of a page's first lines and a mark at its foot."""
    blocks = [r for r in page.regions if _is_text(r)]
    regions: list[Region] = []
    for region in page.regions:
        pieces = [[region.lines[0]]] if _is_text(region) else []
        between = [o.box for o in blocks if o is not region and _same_column(o.box, region.box)] if pieces else []
        for a, b in zip(region.lines, region.lines[1:]) if between else ():
            if any(a.box.bottom <= o.y + o.h / 2 <= b.box.y for o in between):
                pieces.append([])
            pieces[-1].append(b)
        if len(pieces) < 2:
            regions.append(region)
            continue
        regions += [replace(region, id=f"{region.id}-c{i}" if i else region.id, lines=lines,
                            box=enclosing([ln.box for ln in lines])) for i, lines in enumerate(pieces)]
    if len(regions) == len(page.regions):
        return page
    regions.sort(key=lambda r: (r.reading_order is None, r.reading_order or 0))
    return replace(page, regions=[replace(r, reading_order=i) for i, r in enumerate(regions)])


def order_columns(page: Page) -> tuple[Page, int]:
    """The page with no text block read before one that stands above it in the same column, and how many blocks
    moved. Blocks side by side keep the order layout gave them."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    places = [i for i, r in enumerate(ordered) if _is_text(r)]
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
