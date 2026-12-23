"""The reading order of a page's text blocks, where layout got it plainly wrong."""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Box, Line, Page, Region, Rule, find_enclosing_box

# two blocks are in one column when they share this much of the wider one's width: a block across
MIN_SAME_COLUMN_SHARE = 0.5
# two columns of a newspaper is in neither...
# ...and one is above the other when they share at most this much of the lower one's height
MAX_STACKED_OVERLAP_SHARE = 0.3
MIN_SPLIT_OVERLAP_SHARE = 0.5  # a piece of a line shares at least this much of its height with the rest of the line...
MAX_SPLIT_HEIGHT_RATIO = 1.5  # ...is no more than this many times taller or lower...
MIN_MAX_SPLIT_GAP_LINE_HEIGHTS = (-0.3,
                                  # ...and stands this many line heights beside it (a table's columns stand farther
                                  # apart)
                                  2.0)


def order_columns(page: Page) -> tuple[Page, int]:
    """The page with no text block read before one that stands above it in the same column, and how many blocks
    moved. Blocks side by side keep the order layout gave them."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    text_places = [i for i, r in enumerate(ordered) if _is_text(r)]
    remaining, sorted_blocks = [ordered[i] for i in text_places], []
    while remaining:
        # the first block with none above it still to come; the topmost one always qualifies
        first = next(r for r in remaining if not any(_is_above(o.box, r.box) for o in remaining if o is not r))
        sorted_blocks.append(first)
        remaining.remove(first)
    moved_count = sum(ordered[i] is not r for i, r in zip(text_places, sorted_blocks))
    if not moved_count:
        return page, 0
    for i, r in zip(text_places, sorted_blocks):
        ordered[i] = r
    return replace(page, regions=[replace(r, reading_order=i) for i, r in enumerate(ordered)]), moved_count


def join_split_lines(page: Page) -> tuple[Page, int]:
    """The page with each line that layout tore in two made whole, where one part is a block of its own and would be
    read before or after the whole column; and how many were joined."""
    regions, joined_count = list(page.regions), 0
    for piece in [r for r in page.regions if _is_running(r) and len(r.lines) == 1]:
        for block_idx, block in enumerate(regions):
            if block is piece or not _is_running(block) or len(block.lines) < 2:
                continue
            rest_line = _find_rest_of_line(piece.lines[0], block)
            if rest_line is None or _is_divided(rest_line.box, piece.lines[0].box, page.rules):
                continue
            torn_line = piece.lines[0]
            words = ([*torn_line.words, *rest_line.words] if torn_line.box.x < rest_line.box.x else [*rest_line.words,
                                                                                                     *torn_line.words])
            whole_line = replace(rest_line, words=words, box=rest_line.box.union(torn_line.box),
                                 baseline=max(rest_line, torn_line, key=lambda ln: ln.box.w).baseline)
            lines = [whole_line if ln is rest_line else ln for ln in block.lines]
            regions[block_idx] = replace(block, lines=lines, box=block.box.union(torn_line.box))
            regions.remove(piece)
            joined_count += 1
            break
    return (replace(page, regions=regions), joined_count) if joined_count else (page, 0)


def cut_apart(page: Page) -> Page:
    """The page with a text block cut in two wherever another block of its column stands between its lines: layout
    sometimes makes one block of a page's first lines and a mark at its foot."""
    blocks = [r for r in page.regions if _is_text(r)]
    regions: list[Region] = []
    for region in page.regions:
        pieces = [[region.lines[0]]] if _is_running(region) else []
        boxes_between = ([o.box for o in blocks if o is not region and _is_same_column(o.box, region.box)]
                         if pieces else [])
        for line, next_line in zip(region.lines, region.lines[1:]) if boxes_between else ():
            if any(line.box.bottom <= o.y + o.h / 2 <= next_line.box.y for o in boxes_between):
                pieces.append([])
            pieces[-1].append(next_line)
        if len(pieces) < 2:
            regions.append(region)
            continue
        regions += [replace(region, id=f"{region.id}-c{i}" if i else region.id, lines=lines,
                            box=find_enclosing_box([ln.box for ln in lines])) for i, lines in enumerate(pieces)]
    if len(regions) == len(page.regions):
        return page
    regions.sort(key=lambda r: (r.reading_order is None, r.reading_order or 0))
    return replace(page, regions=[replace(r, reading_order=i) for i, r in enumerate(regions)])


def _find_rest_of_line(piece: Line, block: Region) -> Line | None:
    """The line of the block that the piece was torn off, if it stands in the block and beside one line only."""
    piece_box, block_box = piece.box, block.box
    if (piece_box.x < block_box.x - piece_box.h or piece_box.right > block_box.right + piece_box.h
        or not block_box.y <= piece_box.y + piece_box.h / 2 <= block_box.bottom):
        return None
    level_lines = [ln for ln in block.lines if min(piece_box.bottom, ln.box.bottom) - max(piece_box.y, ln.box.y)
                   >= MIN_SPLIT_OVERLAP_SHARE * min(piece_box.h, ln.box.h)]
    if len(level_lines) != 1:
        return None
    line_box = level_lines[0].box
    gap = (max(line_box.x, piece_box.x) - min(line_box.right, piece_box.right)) / max(line_box.h, piece_box.h)
    is_similar_height = max(line_box.h, piece_box.h) <= MAX_SPLIT_HEIGHT_RATIO * min(line_box.h, piece_box.h)
    return (level_lines[0] if is_similar_height
            and MIN_MAX_SPLIT_GAP_LINE_HEIGHTS[0] <= gap <= MIN_MAX_SPLIT_GAP_LINE_HEIGHTS[1] else None)


def _is_above(a: Box, b: Box) -> bool:
    """Block a stands above block b in the same column."""
    if a.y + a.h / 2 >= b.y + b.h / 2 or a.bottom - b.y > MAX_STACKED_OVERLAP_SHARE * min(a.h, b.h):
        return False
    return _is_same_column(a, b)


def _is_divided(a: Box, b: Box, rules: list[Rule]) -> bool:
    """Whether a printed upright rule stands between two boxes beside each other."""
    left, right = sorted((a, b), key=lambda box: box.x)
    y = b.y + b.h / 2
    return any(r.upright and min(r.y0, r.y1) <= y <= max(r.y0, r.y1)
               and left.x + left.w / 2 < (r.x0 + r.x1) / 2 < right.x + right.w / 2 for r in rules)


def _is_running(region: Region) -> bool:
    """Text whose lines follow each other; a table is laid out already."""
    return _is_text(region) and region.table is None


def _is_text(region: Region) -> bool:
    return region.type in TEXT_REGIONS and bool(region.lines) and region.fallback_image is None


def _is_same_column(a: Box, b: Box) -> bool:
    return min(a.right, b.right) - max(a.x, b.x) >= MIN_SAME_COLUMN_SHARE * max(a.w, b.w)
