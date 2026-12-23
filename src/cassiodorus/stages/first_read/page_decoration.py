"""Stage 3's last step: printed decoration out of the text and into lines and one image layer per page.

After the pages are read, find_decoration (ornaments.py) finds each page's rules, frames, ornaments and
drop caps. Then, per page:

- words that are misreads of the decoration are dropped: those inside a drop cap, and those whose ink
  is mostly decoration (a frame's edge read as "|", "I" or "`"); lines and regions left empty go too;
- regions that fell back to an image but hold mostly decoration are dropped: the layer replaces them. Letters in
  them beside the decoration (a running title under a head band) are read alone, or stay an image of their own;
- the line beside a drop cap is read again from the cap's edge when Tesseract swallowed its first
  word into the cap (the "F" of "Fratres" read as "P" over "Ratres:");
- pictures become figure regions of their own, shown whole but for the words printed in them, which stay text;
- straight rules are measured (rule_measurement.py), to be drawn as lines;
- staves of music (shared/engines/music_staves.py), which were taken off the page before it was read, become regions of
  their own (chant, or music), each a transparent image of its ink;
- all the other decoration becomes one figure region, a transparent image of its ink.

Then, over the book, the drop caps' letters are found (find_initials.py).
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.music_staves import Staff, find_staves, without_staves
from cassiodorus.shared.engines.unread_print import confident, unread_areas
from cassiodorus.shared.model import (TEXT_REGIONS, Box, Flag, Line, Page, Provenance, Region, RegionType, Rule, Word,
                                      enclosing)
from cassiodorus.shared.model.ink_claims import SPECK_INK, draw_rules, rule_edge
from cassiodorus.shared.model.line_measures import page_line_height
from .script_boundaries import label_from_text
from .find_initials import Cap, cap_picture
from .ornaments import CAP_MAX, Decoration, find_decoration
from .rule_measurement import printed_rules

CHANT_LINES = 4  # lines of a staff of chant; other music has five
MIN_LINES = 5  # pages with fewer lines read (plates, handwriting, blanks) are left alone
DECORATION_INK = 0.6  # a word with this share of its ink in rules or ornaments is a misread of them
IN_CAP = 0.5  # a word with this share of its box inside a drop cap is a misread of the cap...
TALL = 1.8  # an initial that a word's box took in is this many line heights tall at least...
TAKEN = 0.4  # ...with this share of its width in the box...
SMALL = 0.7  # ...and the word's own letters at most this share of that
LETTER = 0.3  # line heights: pieces of ink lower than this are dots, accents and specks
STARTS_IN_CAP = 0.2  # ...and so is one that starts inside it with this share (the cap and the word beside it)
CAP_HEIGHT = 64  # a cap is read alone at this height in pixels, which Tesseract reads best
BESIDE = "-beside"  # in the id of a region made of the letters beside decoration
PAPER = 90  # percentile of a page's brightness that is its paper
LIGHT = 0.7  # share of the paper's brightness that what is around a printed word has at least...
NEARBY = 6  # ...the paper being the brightest spot within this many line heights...
CERTAIN = 0.9  # ...unless it was read with this confidence: white letters on black


def _overlap(a: Box, b: Box) -> int:
    w = min(a.right, b.right) - max(a.x, b.x)
    h = min(a.bottom, b.bottom) - max(a.y, b.y)
    return w * h if w > 0 and h > 0 else 0


def _share(mask: np.ndarray, ink: np.ndarray, b: Box) -> float:
    """The share of the ink in box b that lies in mask."""
    on = ink[b.y:b.bottom, b.x:b.right]
    n = np.count_nonzero(on)
    return np.count_nonzero(mask[b.y:b.bottom, b.x:b.right][on]) / n if n else 0.0


def _misread_cap(w, cap: Box) -> bool:
    """Whether a word is Tesseract's reading of a drop cap (often with the word beside it swallowed)."""
    if w.confidence >= 0.8 and sum(c.isalpha() for c in w.text) >= 3:
        return False  # a well-read word the cap's box reaches over (a heading above an ornate initial)
    area, inside = w.box.w * w.box.h, _overlap(w.box, cap)
    if inside >= IN_CAP * area:
        return True
    if not inside or w.box.x < cap.x - 0.1 * cap.w:
        return False
    # a poorly read word that starts with the cap swallowed it; one that starts at its far edge stands beside it
    return ((inside >= STARTS_IN_CAP * area and w.box.x <= cap.right - 0.25 * cap.w)
            or (w.confidence < 0.5 and w.box.x <= cap.x + 0.5 * cap.w))


def _apart(line: Line, stats: np.ndarray, line_height: float) -> dict[int, tuple[Word, Box]]:
    """The words of a line, by place, whose boxes took in an initial at their start, each with the box of its own
    letters, and the initial. (Else its ink counts as the word's: a word read well is no decoration.)"""
    x, y, w, h = stats[:, :4].T
    found = {}
    for n, word in enumerate(line.words):
        b, letters = word.box, sum(c.isalpha() for c in word.text)
        tall = np.flatnonzero((h >= TALL * line_height) & (h <= CAP_MAX * line_height) & (x <= b.x + 0.25 * b.w)
                              & (x + w - b.x >= TAKEN * w) & (x + w < b.right)
                              & (np.minimum(y + h, b.bottom) - np.maximum(y, b.y) >= 0.5 * min(b.h, line_height)))
        if letters < 2 or not len(tall):
            continue
        cap = tall[np.argmax(x[tall] + w[tall])]
        rows = [o.box for o in line.words if o is not word and o.box.h <= 1.5 * line_height]
        top, bottom = (min(o.y for o in rows), max(o.bottom for o in rows)) if rows else (b.y, b.bottom)
        middle = y + h / 2
        own = np.flatnonzero((x >= x[cap] + w[cap] / 2) & (x + w > x[cap] + w[cap]) & (x + w <= b.right + 2)
                             & (middle >= top) & (middle <= bottom) & (h <= SMALL * h[cap]))
        if np.count_nonzero(h[own] >= LETTER * line_height) < letters - 1:
            continue  # it is one of the word's letters
        left, right = int(x[own].min()), int((x[own] + w[own]).max())
        top, bottom = int(y[own].min()), int((y[own] + h[own]).max())
        glyphs = []
        for g in word.glyphs:
            start = min(max(g.box.x, left), right - 1)
            glyphs.append(replace(g, box=Box(start, top, max(min(g.box.right, right) - start, 1), bottom - top)))
        found[n] = (replace(word, box=Box(left, top, right - left, bottom - top), glyphs=glyphs),
                    Box(*(int(v) for v in stats[cap, :4])))
    return found


def _off_caps(page: Page, ink: np.ndarray, line_height: float, find) -> tuple[Page, Decoration]:
    """The page with the words beside its initials in boxes that leave those out, and its decoration, which `find`
    finds on a page."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.view(np.uint8), connectivity=8)
    stats = stats[1:][stats[1:, 3] <= CAP_MAX * line_height]
    apart = {id(ln): _apart(ln, stats, line_height) for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines}

    def moved(caps: list[Box] | None) -> Page:
        regions = []
        for region in page.regions:
            lines = []
            for line in region.lines:
                new = {n: word for n, (word, cap) in apart.get(id(line), {}).items()
                       if caps is None or any(_overlap(cap, c) >= 0.5 * cap.w * cap.h for c in caps)}
                if new:
                    words = [new.get(n, word) for n, word in enumerate(line.words)]
                    line = replace(line, words=words, box=enclosing([w.box for w in words]))
                lines.append(line)
            regions.append(replace(region, lines=lines))
        return replace(page, regions=regions)

    if not any(apart.values()):
        return page, find(page)
    deco = find(moved(None))
    kept = moved(deco.caps)
    return kept, find(kept)


def _clean(line: Line, caps: list[Box], other: np.ndarray, ink: np.ndarray, hints: dict[Box, tuple[int, str]]) -> Line:
    """The line without the words that are misreads of decoration; records Tesseract's reads of caps."""
    kept = []
    for w in line.words:
        cap = next((c for c in caps if _misread_cap(w, c)), None)
        if cap is not None:
            if len(w.text) == 1 and w.text.isupper() and w.box.w * w.box.h > hints.get(cap, (0, ""))[0]:
                hints[cap] = (w.box.w * w.box.h, w.text)
            continue
        if _share(other, ink, w.box) >= DECORATION_INK:
            continue
        kept.append(w)
    if len(kept) == len(line.words):
        return line
    return replace(line, words=kept, box=enclosing([w.box for w in kept]) if kept else line.box)


def _first_row(regions: list[Region], cap: Box, line_height: float) -> tuple[int, int] | None:
    """(region, line) indexes of the line level with the top of a drop cap, just right of it."""
    best = None
    for ri, region in enumerate(regions):
        if region.type not in TEXT_REGIONS:
            continue
        for li, line in enumerate(region.lines):
            if not line.words:
                continue
            centre = line.box.y + line.box.h / 2
            if not (cap.y <= centre <= cap.y + max(1.2 * line_height, 0.35 * cap.h)):  # an ornate cap stands taller
                continue
            first = line.words[0].box  # lost words between the cap and it are read again
            if not (cap.right - 0.5 * line_height <= first.x <= cap.right + 8 * line_height):
                continue
            if best is None or centre < best[0]:
                best = (centre, ri, li)
    return None if best is None else (best[1], best[2])


def _unread_ink(cap: Box, line: Line, ink: np.ndarray, line_height: float) -> bool:
    """Ink between a drop cap and the first word read beside it: a word Tesseract lost."""
    x0, x1 = cap.right + round(0.15 * line_height), line.words[0].box.x - round(0.2 * line_height)
    if x1 - x0 < 0.5 * line_height:
        return False
    band = ink[line.box.y:line.box.bottom, x0:x1]
    return np.count_nonzero(band) >= 0.3 * line_height * line_height


def _reread(router, page: Page, region: Region, line: Line, cap: Box, workspace: Workspace) -> Line | None:
    """The line with the words Tesseract lost between the drop cap and its first word read again (the
    rest of the line keeps its first reading, which saw the whole page); None if none were found."""
    first = line.words[0].box
    lh = line.box.h
    # clear of the cap's edge, and tall enough for the capitals and accents the line's box may cut
    x0, y0 = cap.right + max(2, round(0.08 * lh)), max(line.box.y - round(0.3 * lh), 0)
    box = Box(x0, y0, max(first.right - x0, 1), min(line.box.bottom + round(0.15 * lh), page.height) - y0)
    band = Region(f"{line.id}-cap", RegionType.TEXT, box, script=region.script)
    readers = router.candidates(band)
    if not readers:  # (not router.read: a few words read alone fall below its region confidence floor)
        return None
    read = readers[0].recognize(page, band, workspace)
    found = [w for ln in read.lines for w in ln.words
             if w.box.x + w.box.w / 2 < first.x and line.box.y <= w.box.y + w.box.h / 2 <= line.box.bottom
             and w.confidence >= 0.3 and sum(c.isalpha() for c in w.text) >= 2]
    if not found:
        return None
    words = sorted(found, key=lambda w: w.box.x) + line.words
    return replace(line, words=words, box=enclosing([w.box for w in words]))


def _letters(ink: np.ndarray, b: Box, line_height: float) -> list[Box]:
    """The areas of letters in box b of the page's ink."""
    areas, _ = unread_areas(ink[b.y:b.bottom, b.x:b.right].astype(np.uint8), [], line_height)
    return [Box(a.x + b.x, a.y + b.y, a.w, a.h) for a in areas]


def _beside(router, page: Page, region: Region, free_ink: np.ndarray, line_height: float,
            workspace: Workspace) -> list[Region]:
    """What an image region holds besides decoration, when the layer takes its place: its areas of letters, each as
    text when read alone with confidence, and as an image otherwise. Without this they would be lost."""
    out = []
    for n, box in enumerate(_letters(free_ink, region.box, line_height)):
        part = replace(region, id=f"{region.id}{BESIDE}{n}", box=box)
        routed = router.read(page, replace(part, fallback_image=None, fallback_reason=""), workspace, 0)
        lines = confident(routed.read.lines) if routed else []
        if lines:
            read = routed.read
            part = replace(part, box=enclosing([ln.box for ln in lines]), lines=lines, confidence=read.confidence,
                           fallback_image=None, fallback_reason="", provenance=[*region.provenance, read.provenance])
            part, _ = label_from_text(part)
        out.append(part)
    return out


def _filled(mask: np.ndarray, gray: np.ndarray, words: list[Box], line_height: float) -> np.ndarray:
    """The decoration's ink with the inside of its broad strokes, which the black-and-white image leaves white: its
    threshold follows the brightness around each pixel. Added are pixels between two strokes of the mask, about as
    dark as those strokes and not in a word."""
    k = max(3, round(line_height)) | 1
    inside = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
    for b in words:
        inside[max(b.y, 0):b.bottom, max(b.x, 0):b.right] = False
    on = (mask > 0).astype(np.float32)
    amount = cv2.boxFilter(on, -1, (2 * k + 1, 2 * k + 1))
    tone = cv2.boxFilter(gray * on, -1, (2 * k + 1, 2 * k + 1)) / np.maximum(amount, 1e-6)
    paper = float(np.percentile(gray[::4, ::4], 90))
    return np.where(inside & (amount > 1e-6) & (gray < (tone + paper) / 2), 255, mask).astype(np.uint8)


def _shading(words: list[tuple[Box, str, float]], gray: np.ndarray, line_height: float) -> list[bool]:
    """Which words are shading in a picture, read as letters: a printed word has paper around it, these have not. The
    paper is the brightest there is near the word, so that a page under a shadow keeps its text."""
    step = max(1, round(line_height / 8))
    small = cv2.resize(gray, None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
    k = round(2 * NEARBY * line_height / step) | 1
    paper = cv2.dilate(cv2.blur(small, (3, 3)), np.ones((k, k), np.uint8))
    m = max(1, round(0.25 * line_height / step))
    out = []
    for box, _, confidence in words:
        x0, y0, x1, y1 = (round(v / step) for v in (box.x, box.y, box.right, box.bottom))
        y, x = max(y0 - m, 0), max(x0 - m, 0)
        around = small[y:y1 + m, x:x1 + m]
        ring = np.ones(around.shape, bool)
        ring[y0 - y:y1 - y, x0 - x:x1 - x] = False
        level = paper[min(max((y0 + y1) // 2, 0), small.shape[0] - 1), min(max((x0 + x1) // 2, 0), small.shape[1] - 1)]
        out.append(confidence < CERTAIN and bool(ring.any()) and float(np.median(around[ring])) < LIGHT * float(level))
    return out


def _picture_regions(page: Page, deco: Decoration, workspace: Workspace) -> list[Region]:
    """A figure region for each picture: its box of the cleaned grayscale image on white paper, transparent where a
    word of the text stands."""
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE) if deco.pictures else None
    if gray is None or gray.shape != deco.mask.shape:
        return []
    words = [w.box for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines for w in ln.words]
    paper = max(float(np.percentile(gray[::4, ::4], PAPER)), 1.0)
    regions = []
    for n, b in enumerate(deco.pictures):
        tone = np.rint(np.minimum(gray[b.y:b.bottom, b.x:b.right] * (255.0 / paper), 255.0)).astype(np.uint8)
        alpha = np.full(tone.shape, 255, np.uint8)
        for w in words:
            alpha[max(w.y - b.y, 0):max(w.bottom - b.y, 0), max(w.x - b.x, 0):max(w.right - b.x, 0)] = 0
        path = workspace.page_dir(page.index) / f"picture{n}.png"
        cv2.imwrite(str(path), cv2.merge([tone, tone, tone, alpha]))
        regions.append(Region(f"p{page.index:04d}-picture{n}", RegionType.FIGURE, b, fallback_image=workspace.rel(path),
                              fallback_reason="picture", provenance=[Provenance("first_read", "opencv-decoration")]))
    return regions


def ink_region(page: Page, mask: np.ndarray, workspace: Workspace, name: str, reason: str,
               line_height: float = 0) -> tuple[Region, np.ndarray] | None:
    """The ink in the mask (page-sized, uint8 0/255) as one figure region: from the cleaned grayscale image, transparent
    elsewhere, so that it can lie over or under the text without hiding any. Also what of the page it shows. With a line
    height, solid ink whose middle the black-and-white image left white is filled."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    box = Box(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != mask.shape:
        return None
    if line_height:
        words = [w.box for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines for w in ln.words]
        mask = _filled(mask, gray, words, line_height)
    alpha = cv2.dilate(mask, np.ones((3, 3), np.uint8))[box.y:box.bottom, box.x:box.right]
    tone = np.where(alpha > 0, gray[box.y:box.bottom, box.x:box.right], 255).astype(np.uint8)  # an even ground is small
    path = workspace.page_dir(page.index) / f"{name}.png"
    cv2.imwrite(str(path), cv2.merge([tone, tone, tone, alpha]))
    shown = np.zeros(mask.shape, bool)
    shown[box.y:box.bottom, box.x:box.right] = alpha > 0
    return Region(f"p{page.index:04d}-{name}", RegionType.FIGURE, box, fallback_image=workspace.rel(path),
                  fallback_reason=reason, provenance=[Provenance("first_read", f"opencv-{name}")]), shown


def _without(mask: np.ndarray, rules: list[Rule], line_height: float) -> tuple[np.ndarray, np.ndarray]:
    """The decoration's ink without that of the rules that are drawn, and where those are. What stands out from a rule,
    such as an ornament in its middle, stays whole."""
    edge = rule_edge(line_height)
    drawn = np.zeros(mask.shape, np.uint8)
    draw_rules(drawn, rules, edge)
    rest = cv2.bitwise_and(mask, cv2.bitwise_not(drawn))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    large = stats[:, 4] >= SPECK_INK * line_height ** 2
    large[0] = False
    k = 2 * round(edge + 1) + 1
    beside = cv2.dilate(large[labels].astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return np.where(beside, mask, np.where(large[labels], rest, 0)).astype(np.uint8), drawn > 0


def _layer(page: Page, mask: np.ndarray, deco: Decoration, workspace: Workspace,
           line_height: float) -> tuple[Region, np.ndarray] | None:
    """The page's decoration (its ink in `mask`) but its pictures as one figure region, and what of the page it
    shows."""
    own = mask.copy()
    for b in deco.pictures:
        own[b.y:b.bottom, b.x:b.right] = 0
    return ink_region(page, own, workspace, "decoration", "printed decoration: ornaments, drop caps, uneven rules",
                      line_height)


def _read_cap(bilevel: np.ndarray, cap: Box, models: list[str]) -> list[str]:
    """The letters Tesseract's models read in a drop cap, scaled to a text letter's height, alone."""
    from cassiodorus.shared.engines.tesseract_reader import read_capital

    crop = bilevel[cap.y:cap.bottom, cap.x:cap.right]
    scale = CAP_HEIGHT / max(cap.h, 1)
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pad = CAP_HEIGHT // 3
    crop = np.ascontiguousarray(cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255))
    reads = []
    for model in models:
        try:
            reads.append(read_capital(crop, model))
        except RuntimeError:  # the model is not installed
            continue
    return [r for r in reads if r]


def _staff_regions(page: Page, staves: list[Staff], workspace: Workspace) -> list[Region]:
    """An image of each staff of music, of its ink alone."""
    regions = []
    for n, staff in enumerate(staves):
        mask = np.zeros((page.height, page.width), np.uint8)
        b = staff.box
        mask[b.y:b.bottom, b.x:b.right] = staff.ink * 255
        found = ink_region(page, mask, workspace, f"staff{n}", "music")
        if found is not None:
            regions.append(replace(found[0], type=RegionType.CHANT if staff.lines <= CHANT_LINES else RegionType.MUSIC))
    return regions


def _without_decoration(page: Page, bilevel: np.ndarray, book_height: float, router, workspace: Workspace,
                        models: tuple[str, ...]) -> tuple[Page, list[Cap], int]:
    """A page with its decoration out of the text and in a layer; its drop caps; how many words went."""
    lines = [ln for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines]
    line_height = page_line_height(page, book_height)
    if len(lines) < MIN_LINES or line_height <= 0:
        return page, [], 0
    ink = bilevel < 128
    words = [(w.box, w.text, w.confidence) for ln in lines for w in ln.words]
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE) if page.images.gray else None
    shading = _shading(words, gray, line_height) if gray is not None else [False] * len(words)

    def printed(page: Page) -> list[tuple[Box, int]]:
        of_line = iter(shading)
        return [(ln.box, sum(not next(of_line) for _ in ln.words))
                for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines]

    def decoration(page: Page) -> Decoration:
        words = [(w.box, w.text, w.confidence) for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines
                 for w in ln.words]
        return find_decoration(bilevel, line_height, [w for w, no in zip(words, shading) if not no], printed(page))

    whole = page
    page, deco = _off_caps(page, ink, line_height, decoration)
    if not np.any(deco.mask):
        return whole, [], 0
    read = printed(page)
    other = deco.mask.copy()  # rules and ornaments: inside a cap, the cap rule decides
    for c in deco.caps:
        other[c.y:c.bottom, c.x:c.right] = 0
    hints: dict[Box, tuple[int, str]] = {}
    free_ink = ink & (deco.mask == 0)
    regions, dropped = [], 0
    for region in page.regions:
        if region.type in TEXT_REGIONS and region.lines:
            cleaned = [_clean(ln, deco.caps, other, ink, hints) for ln in region.lines]
            dropped += sum(len(a.words) - len(b.words) for a, b in zip(region.lines, cleaned))
            cleaned = [ln for ln in cleaned if ln.words]
            if not cleaned:
                continue
            region = replace(region, lines=cleaned)
        elif region.fallback_image == "" and not region.lines:
            if _share(deco.mask, ink, region.box) >= 0.5:
                regions += _beside(router, page, region, free_ink, line_height, workspace)
                continue  # the layer shows the rest
        regions.append(region)
    caps = []
    for cap in deco.caps:
        found = _first_row(regions, cap, line_height)
        line_id = None
        if found is not None:
            ri, li = found
            line = regions[ri].lines[li]
            if _unread_ink(cap, line, free_ink, line_height):
                new = _reread(router, page, regions[ri], line, cap, workspace)
                if new is not None:
                    region_lines = list(regions[ri].lines)
                    region_lines[li] = new
                    regions[ri] = replace(regions[ri], lines=region_lines)
            line_id = line.id
        page_read = hints.get(cap, (0, ""))[1]
        reads = tuple(r for r in [page_read, *_read_cap(bilevel, cap, list(models))] if r)
        caps.append(Cap(page.index, cap, line_id, reads, cap.h / line_height,
                        cap_picture(deco.mask[cap.y:cap.bottom, cap.x:cap.right] > 0)))
    pictures = _picture_regions(replace(page, regions=regions), deco, workspace)
    if len(pictures) < len(deco.pictures):
        deco.pictures.clear()  # no image to cut them from: their ink stays in the layer
    rules, _ = printed_rules(ink, deco.rules, deco.strokes, deco.ornaments + deco.pictures,
                             [b for b, n in read if n > 1], line_height)
    rest, drawn = _without(deco.mask, rules, line_height)
    layer = _layer(replace(page, regions=regions), rest, deco, workspace, line_height)
    if layer is not None or pictures or rules:
        shown = layer[1] if layer is not None else np.zeros(ink.shape, bool)
        for picture in deco.pictures:
            shown[picture.y:picture.bottom, picture.x:picture.right] = True
        shown = shown | drawn
        # the layer may hold more than the decoration found, such as words between staves: no image twice
        regions = [r for r in regions if BESIDE not in r.id or r.lines or _letters(ink & ~shown, r.box, line_height)]
        regions += [*pictures, *([layer[0]] if layer is not None else [])]
    return replace(page, regions=regions, rules=rules), caps, dropped


def decorate_page(page: Page, book_height: float, router, workspace: Workspace,
                  models: tuple[str, ...] = ()) -> tuple[Page, list[Cap], int]:
    """A page with its decoration out of the text and in a layer, and its staves of music in images; its drop caps; how
    many words went."""
    bilevel = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE) if page.images.bilevel else None
    if bilevel is None:
        return page, [], 0
    staves = find_staves((bilevel < 128).view(np.uint8))
    bilevel = without_staves(bilevel, staves, 255)
    page, caps, dropped = _without_decoration(page, bilevel, book_height, router, workspace, models)
    return replace(page, regions=[*page.regions, *_staff_regions(page, staves, workspace)]), caps, dropped


def decoration_flags(caps: list[Cap], lettered: int, dropped: int, pages: int) -> list[Flag]:
    if not pages:
        return []
    return [Flag(-1, f"decoration: found on {pages} pages; {len(caps)} drop caps, {lettered} of them lettered; "
                     f"{dropped} misread words of it dropped")]
