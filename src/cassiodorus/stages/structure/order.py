"""The reading order of a page's text blocks, where layout got it plainly wrong."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Box, Line, Page, Region, Rule, enclosing

SAME_COLUMN = 0.5  # two blocks are in one column when they share this much of the wider one's width: a block across
# two columns of a newspaper is in neither...
LEVEL = 0.3  # ...and one is above the other when they share at most this much of the lower one's height
SPLIT_LEVEL = 0.5  # a piece of a line shares at least this much of its height with the rest of the line...
SPLIT_HEIGHT = 1.5  # ...is no more than this many times taller or lower...
SPLIT_GAP = (-0.3, 2.0)  # ...and stands this many line heights beside it (a table's columns stand farther apart)


def _same_column(a: Box, b: Box) -> bool:
    return min(a.right, b.right) - max(a.x, b.x) >= SAME_COLUMN * max(a.w, b.w)


def _above(a: Box, b: Box) -> bool:
    """Block a stands above block b in the same column."""
    if a.y + a.h / 2 >= b.y + b.h / 2 or a.bottom - b.y > LEVEL * min(a.h, b.h):
        return False
    return _same_column(a, b)


def _is_text(region: Region) -> bool:
    return region.type in TEXT_REGIONS and bool(region.lines) and region.fallback_image is None


def _is_running(region: Region) -> bool:
    """Text whose lines follow each other; a table is laid out already."""
    return _is_text(region) and region.table is None


def _divided(a: Box, b: Box, rules: list[Rule]) -> bool:
    """Whether a printed upright rule stands between two boxes beside each other."""
    left, right = sorted((a, b), key=lambda box: box.x)
    y = b.y + b.h / 2
    return any(r.upright and min(r.y0, r.y1) <= y <= max(r.y0, r.y1)
               and left.x + left.w / 2 < (r.x0 + r.x1) / 2 < right.x + right.w / 2 for r in rules)


def _rest_of_line(piece: Line, block: Region) -> Line | None:
    """The line of the block that the piece was torn off, if it stands in the block and beside one line only."""
    b, around = piece.box, block.box
    if b.x < around.x - b.h or b.right > around.right + b.h or not around.y <= b.y + b.h / 2 <= around.bottom:
        return None
    level = [ln for ln in block.lines if min(b.bottom, ln.box.bottom) - max(b.y, ln.box.y)
             >= SPLIT_LEVEL * min(b.h, ln.box.h)]
    if len(level) != 1:
        return None
    a = level[0].box
    gap = (max(a.x, b.x) - min(a.right, b.right)) / max(a.h, b.h)
    alike = max(a.h, b.h) <= SPLIT_HEIGHT * min(a.h, b.h)
    return level[0] if alike and SPLIT_GAP[0] <= gap <= SPLIT_GAP[1] else None


def join_split_lines(page: Page) -> tuple[Page, int]:
    """The page with each line that layout tore in two made whole, where one part is a block of its own and would be
    read before or after the whole column; and how many were joined."""
    regions, joined = list(page.regions), 0
    for piece in [r for r in page.regions if _is_running(r) and len(r.lines) == 1]:
        for i, block in enumerate(regions):
            if block is piece or not _is_running(block) or len(block.lines) < 2:
                continue
            rest = _rest_of_line(piece.lines[0], block)
            if rest is None or _divided(rest.box, piece.lines[0].box, page.rules):
                continue
            torn = piece.lines[0]
            words = [*torn.words, *rest.words] if torn.box.x < rest.box.x else [*rest.words, *torn.words]
            whole = replace(rest, words=words, box=rest.box.union(torn.box),
                            baseline=max(rest, torn, key=lambda ln: ln.box.w).baseline)
            lines = [whole if ln is rest else ln for ln in block.lines]
            regions[i] = replace(block, lines=lines, box=block.box.union(torn.box))
            regions.remove(piece)
            joined += 1
            break
    return (replace(page, regions=regions), joined) if joined else (page, 0)


def cut_apart(page: Page) -> Page:
    """The page with a text block cut in two wherever another block of its column stands between its lines: layout
    sometimes makes one block of a page's first lines and a mark at its foot."""
    blocks = [r for r in page.regions if _is_text(r)]
    regions: list[Region] = []
    for region in page.regions:
        pieces = [[region.lines[0]]] if _is_running(region) else []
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
