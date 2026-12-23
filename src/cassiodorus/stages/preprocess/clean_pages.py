"""Stage 1 with OpenCV and NumPy: grayscale, scale, deskew, make the paper evenly white,
black-and-white copy.

Scale: small print on low-resolution scans is enlarged so its letters reach about TARGET_LETTER pixels
(Tesseract reads best between roughly 20 and 40); large print is left alone.

After this stage every coordinate refers to the cleaned (deskewed) page, not the master: the master
is kept untouched for provenance, and gray and bilevel share one frame.
Two pages scanned as one image are not split, and a page is flattened only as far as its lean and the curl of its lines
go (see the README's open items).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page

MAX_SKEW_DEG = 4.0
BED_LEVEL = 0.55  # share of the paper's gray level under which an area is scanner bed, not paper
BED_BAND = 0.15  # share of the scan's height and width, at each side, that bed may cover
BED_INSIDE = 0.01  # share of a dark area that may lie further in than that: a corner of the bed, not a picture (dev,
                   # 476 pages: 0.0002 on the two pages whose bed does, no other page has such an area)
GLARE_LEVEL = 1.25  # share of the paper's gray level over which an area is a white background, not paper
EDGE_BAND = 0.08  # share of the scan's height and width, at each side, that the edges of the leaves below may cover
EDGE_SIZE = 620  # pixels of the page's longer side at which these edges are looked for, at least a quarter of the scan
EDGE_BUSY = 0.5  # share of a row or column along the scan's edge that is dark where there is no page any more
EDGE_CLEAN = 0.05  # ...and up to which it is clean paper
EDGE_LONG = 0.15  # share of the side from which a stroke along it counts: the edge of a leaf, not print beside it
EDGE_STROKES = 0.2  # share of the row such strokes must cover: faint print is as dark in all, but in short strokes
EDGE_INK = 0.75  # share of the paper's brightness under which a short stroke is print, not the gray beside a leaf
                 # (dev, 937 pages: 1 word covered; 5 at 0.65, 16 at 0.55; the edges equally clean)
EDGE_PRINT = 0.006  # share of a row with such strokes from which print begins
EDGE_PRINTED = 0.4  # share of a row's dark that they make up in a line of print outside the shadow (0.6 to 0.8), not in
                    # the grain of a table (dev: up to 0.26)
GUTTER_BAND = 0.2  # share of the width, at each side, in which the gutter of a photographed book may lie
GUTTER_DARK = 0.93  # share of the paper's brightness under which it is dark
GUTTER_WHOLE = 0.9  # share of the page's height over which it is dark: lines of print leave gaps
GUTTER_SIDE = 0.8  # ...and that share of it over which the columns beside its darkest one still belong to it
GUTTER_WIDE = 0.012, 0.1  # shares of the width: a printed rule is thinner, a picture wider
GUTTER_TURN = 5.0  # degrees it may lean
GUTTER_STEP = 0.22  # shares of the paper's brightness by which two neighbours, 4 pixels apart, differ in it: a shadow
                    # fades (dev, 11 pages: at most 0.20), a printed rule has paper beside it (drawn: 0.25 to 0.72)
FACING_CUT = 0.1, 0.01  # share of the rows that are dark in this outermost share of the width: the scan cuts the
                         # facing page off, while side notes and frames have a clean margin (dev: 0.21 and more)
FOLD_WIDE = 0.005  # share of the width cleared on the page's side of the fold; lines may begin 0.016 from it (dev)
LABEL_EVEN = 3  # gray levels a strip added to the scan (a library's label) varies by at most, its text aside
LABEL_STEP = 0.04  # share of the paper's brightness by which its tone is another
SKEW_SIZE = 1500  # longer side, in pixels, of the page skew is measured on
SKEW_BORDER = 0.08, 0.1  # share of the height and of the width left out at each side
SKEW_EDGES = 40_000  # stroke edges used, an even sample of more
SKEW_MIN_EDGES = 500  # with fewer there is too little print to tell
SKEW_APART = 0.6  # degrees from the best angle at which another counts as a different answer
SKEW_LEAD = 1.06  # the best angle must score this many times any different one (dev, 444 pages of the 16 books
# whose rotation changed: about 1,200 errors fewer than with 1.02, most on photographed, curved pages; 1.05 to 1.065 alike)
LEAN_BANDS, LEAN_SHARE = 7, 0.26  # overlapping parts of the page whose angles are taken, and the height of each
LEAN_HEIGHTS = 11  # heights from the top of the page to the bottom at which its lean is given
LEAN_MAX = 2.0  # degrees a part may differ from the page
LEAN_MIN_EDGES = 1500  # stroke edges a part needs
LEAN_LEAD = 1.05  # a part's best angle must score this many times any different one
MIN_LEAN = 0.3  # degrees by which the parts must lean apart for the page to be straightened...
LEAN_GAIN = 1.05  # ...and how many times better its strokes must then line up than after any one turn (dev, 57 pages
# leaning apart: the 3 made worse gain 1.04 at most; from 1.05 on, every page whose lines were read got better)
CURL_BORDER = 0.06, 0.01  # share of the page's height and width left out at each side when its curl is measured
CURL_EDGES = 200_000
CURL_STRIPS = 40  # upright strips the page is cut into: the print of each is fitted to that of the page's middle
CURL_MIDDLE = 0.3, 0.7  # ...which is this part of the printed width, or of the fullest column's
COLUMN_GAP = 0.005, 0.35  # share of the page's width from which a gap parts two columns, and of the usual number of
# stroke edges up to which it counts as empty, since headings cross it (found on 55 of 59 pages of the 1852 Missale)
CURL_MIN_EDGES = 150  # stroke edges a strip needs
CURL_LEAD = 1.1  # a strip's best place must fit this many times better than any more than half a letter away
CURL_STEP = 0.2  # letter heights two neighbouring strips may stand apart: a page bends, it does not break
CURL_REACH = 2.0  # letter heights a strip may stand off in all
CURL_GAP = 3  # strips without a clear place after which the print has ended (another page may follow)
MIN_CURL = 0.07  # letter heights by which some strip must stand off for the lines to be straightened...
MIN_CURL_PIXELS = 1.2  # ...and pixels: moving the letters of a small scan by about one blurs them more than it levels
                       # them (one book, Versluys at 100 dpi: 1,085 errors with it, 1,060 without; unproven on others)
CURL_GAIN = 1.02  # ...and how many times better the strokes must then line up
TARGET_LETTER = 0  # median letter height to scale up to, in pixels; 0 = never scale (see OpenCvPreprocessor)
MAX_SCALE = 3.0
MIN_ROTATION = 0.15  # degrees of skew below which the page is not rotated: smaller skew drifts a few pixels
# across a column, which Tesseract absorbs, while rotating resamples every pixel (Missale sample: 0.05° rotations
# cost 1 to 4 points of CER; dev, 850 pages: 0.15 a little better than 0.2, 4.421% -> 4.419%)
PAPER_SLOPE = 3.0  # shares of its brightness the paper may lose over the page's length: the steepest shadow or stain
PAPER_EDGE = 0.12  # share of the paper's brightness by which an area is darker than that: a picture
PAPER_BARE = 0.88  # share of the paper's brightness from which a spot has no print on it
PAPER_HIDDEN = 0.6  # share of the page under pictures from which its paper is not known
SHADOW_SPREAD = 40  # gray levels of background variation above which the page lies in shadow (dev:
# one photographed Vietnamese book at 68; all other books 34 or less)
GHOST_FAINT = 0.96  # share of the white paper's brightness under which something shows on it
GHOST_INK = 0.68  # ...and under which it is ink of this side: print from the back of the leaf stays lighter
GHOST_SHARE = 0.015  # share of a picture up to which one faint mark is print from the back (dev, 20 pictures: 0.009 at
# most); a larger one is a cloud or a pale wash
ROWS = 256  # rows of a page worked on at a time where a step needs several numbers per pixel: large pages have
# 30 million pixels, and several are cleaned at once
FLATTEN_SPREAD = -1  # the variation above which the paper is evened out; -1 = always


def letter_height(gray: np.ndarray) -> float:
    """Median height of letter-sized ink blobs: between x-height and cap height for running text."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h = stats[1:, cv2.CC_STAT_HEIGHT]
    w = stats[1:, cv2.CC_STAT_WIDTH]
    keep = (h >= 4) & (h <= gray.shape[0] / 20) & (w <= 3 * h) & (w >= 2)
    return float(np.median(h[keep])) if keep.sum() >= 50 else 0.0


def scanner_bed(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Where the scan shows the bed around the page, and the paper's gray level. A dark bed: dark areas, wider
    than print, that touch the scan's edge and lie in its outer BED_BAND, but for BED_INSIDE. One that reaches
    further in may be a picture printed to the edge: it is left alone. A white bed: areas much lighter than the
    paper, which nothing printed is (but in a sharpened scan the paper beside each letter is: narrow areas are left
    alone)."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    paper = float(np.percentile(small[h // 5: h * 4 // 5, w // 5: w * 4 // 5], 85))
    k = max(h, w) // 150 | 1  # closes the strokes of letters, not a strip of bed
    dark = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) < BED_LEVEL * paper
    n, labels = cv2.connectedComponents(dark.astype(np.uint8))
    dy, dx = int(h * BED_BAND), int(w * BED_BAND)
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    bed = np.zeros(n, bool)
    bed[edge] = True
    inside = np.bincount(labels[dy:h - dy, dx:w - dx].ravel(), minlength=n)
    bed &= inside <= BED_INSIDE * np.bincount(labels.ravel(), minlength=n)
    bed[0] = False  # the background: what is not dark
    light = cv2.morphologyEx((small > GLARE_LEVEL * paper).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    grown = cv2.dilate(bed[labels].astype(np.uint8) | light, np.ones((k, k), np.uint8))  # with the page edge's shadow
    return cv2.resize(grown, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool), paper


def clear_bed(gray: np.ndarray) -> np.ndarray:
    """The page with its scanner bed painted as paper. Once a page is rotated its bed is no longer upright,
    and Tesseract's layout then takes the whole page for one picture and loses words. A white bed beside
    toned paper is worse: Tesseract's threshold parts the white from the paper, the page is all ink to it and
    nothing is read."""
    bed, paper = scanner_bed(gray)
    if bed.any():
        gray = gray.copy()
        gray[bed] = round(paper)
    return gray


def clear_label(gray: np.ndarray) -> np.ndarray:
    """The page with the strips at its edges painted as paper that were added to the scan, with a library's label
    on them or none: scanned paper is never one even tone from side to side."""
    paper = float(np.percentile(gray[::8, ::8], 60))
    out = gray
    for side in range(4):
        view = np.rot90(out, side)  # each side in turn on top
        low, tone, high = np.percentile(view[:int(len(view) * BED_BAND), ::4], (25, 50, 90), axis=1)
        added = (high - low <= LABEL_EVEN) & (np.abs(tone - paper) > LABEL_STEP * paper)
        deep = len(added) if added.all() else int(added.argmin())
        if deep:
            if out is gray:
                out = gray.copy()
                view = np.rot90(out, side)
            view[:deep + 2] = round(float(np.median(view[deep + 2:deep + 22])))  # the paper beside it, light or dark
    return out


def clear_edges(gray: np.ndarray) -> np.ndarray:
    """An evenly white page with the edges of the leaves below it, or of the scanner, painted as paper: narrow
    strips along the scan's edge that are dark over most of its length, as far as clean paper, or as print."""
    scale = min(max(0.25, EDGE_SIZE / max(gray.shape)), 1.0)  # on a small scan a quarter runs the letters together
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    paper = float(np.percentile(small, 60))
    dark, ink = (small < 0.93 * paper).astype(np.float32), small < EDGE_INK * paper
    out = gray
    for side in range(4):
        turned = np.ascontiguousarray(np.rot90(dark, side))
        gap = max(len(turned) // 100, 3)
        turned = turned[:int(len(turned) * EDGE_BAND) + gap]
        along = np.ones((1, max(int(EDGE_LONG * turned.shape[1]), 3)), np.uint8)
        strokes = cv2.morphologyEx(turned, cv2.MORPH_OPEN, along)
        print_share = (np.rot90(ink, side)[:len(turned)] & (strokes == 0)).mean(1)
        share = turned.mean(1)
        clean = np.convolve(share <= EDGE_CLEAN, np.ones(gap), "valid") >= gap
        deep = int(clean.argmax()) if clean.any() else len(share)
        lines = np.flatnonzero((print_share[:deep] > EDGE_PRINT) & (print_share[:deep] > EDGE_PRINTED * share[:deep]))
        if len(lines):  # what stands further in than a line of print is printed too: a staff, a rule
            deep = int(lines[0])
        busy = np.flatnonzero((share[:deep] - print_share[:deep] >= EDGE_BUSY)
                              & (strokes[:deep].mean(1) >= EDGE_STROKES))
        if not len(busy):
            continue
        printed = np.flatnonzero(print_share[busy[-1] + 1:deep] > EDGE_PRINT)
        if len(printed):  # lines that begin or end in the shadow
            rows = int((busy[-1] + 1 + printed[0]) / scale)
        elif len(lines):
            rows = int(deep / scale)
        elif clean.any():
            rows = int((deep + 1) / scale)
        else:
            continue
        if out is gray:
            out = gray.copy()
        np.rot90(out, side)[:rows] = round(paper)
    return out


def _gutter(dark: np.ndarray, places: np.ndarray) -> tuple[float, int, int, float]:
    """The most unbroken upright or leaning band of the dark parts of a small page that crosses its middle row in one
    of the given columns: the share of the height over which it is dark, its first and last column, and its slope."""
    h, w = dark.shape
    best, found = (0.0, 0), (0.0, 0, 0, 0.0)
    for turn in np.arange(-GUTTER_TURN, GUTTER_TURN + 0.1, 0.25):
        slope = float(np.tan(np.radians(turn)))
        upright = np.float32([[1, -slope, slope * h / 2], [0, 1, 0]])
        whole = cv2.warpAffine(dark, upright, (w, h), flags=cv2.INTER_NEAREST, borderValue=1).mean(0)
        at = int(np.where(places, whole, 0).argmax())
        lighter = np.flatnonzero(whole < GUTTER_SIDE * whole[at])
        first, end = int(lighter[lighter < at].max(initial=-1)) + 1, int(lighter[lighter > at].min(initial=w))
        score = round(float(whole[at]), 2), int((whole[first:end] > whole[at] - 0.02).sum())  # upright, it is widest
        if score > best:
            best, found = score, (float(whole[at]), first, end - 1, slope)
    return found


def clear_facing_page(gray: np.ndarray) -> np.ndarray:
    """An evenly white photographed page with what shows of the facing page painted as paper: all that lies beyond
    the fold in the gutter, a dark band that runs unbroken from the top of the page to the bottom. The band's own
    shadow stays on the page's side: lines may begin in it. Side notes behind a rule, the outer column of a table
    and a printed frame are no facing page: a rule does not fade like a shadow, and the scan does not cut them off."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    paper = float(np.percentile(small, 60))
    dark = (small < GUTTER_DARK * paper).astype(np.float32)
    border = int(0.06 * h)
    dark = dark[border:h - border]
    bent = cv2.dilate(dark, np.ones((1, round(0.008 * w) | 1), np.uint8))  # the gutter is not quite straight
    across = np.arange(w) / w
    out = gray
    for left in (True, False):
        out_from = across if left else 1 - across
        share, first, last, slope = _gutter(bent, (out_from > 0.02) & (out_from < GUTTER_BAND))
        if share < GUTTER_WHOLE or not GUTTER_WIDE[0] <= (last - first + 1) / w <= GUTTER_WIDE[1]:
            continue
        if first == 0 or last == w - 1:  # nothing lighter beyond it: the table the book lies on
            continue
        if out is gray:
            out = gray.copy()
        outermost = max(round(FACING_CUT[1] * w), 2)
        if float((dark[:, :outermost] if left else dark[:, w - outermost:]).max(axis=1).mean()) < FACING_CUT[0]:
            continue
        upright = np.float32([[1, -slope, slope * h / 2], [0, 1, 0]])
        band = cv2.warpAffine(small, upright, (w, h), borderValue=255)[border:h - border].astype(np.float32)
        steps = np.abs(np.diff(cv2.blur(band, (1, 9))[:, max(first - 3, 0):last + 4], axis=1)).max(axis=1)
        if float(np.median(steps)) > GUTTER_STEP * paper:
            continue
        fold = first + int(band[:, first:last + 1].mean(0).argmin())
        fold += FOLD_WIDE * w * (1 if left else -1)
        edge = 4 * (fold + slope * (np.arange(len(gray)) / 4 - h / 2))
        cols = np.arange(gray.shape[1])
        for top in range(0, len(gray), ROWS):
            to = edge[top:top + ROWS, None]
            out[top:top + ROWS][cols < to if left else cols > to] = 255
    return out


def _stroke_edges(gray: np.ndarray, border: tuple[float, float] = SKEW_BORDER,
                  most: int = SKEW_EDGES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tops and bottoms of the strokes in the middle of the page (the borders hold scanner bed, page edge
    and gutter): each one's row, to a fraction of a pixel (where the gray level crosses from paper to ink),
    its column counted from the centre, and whether it is a top."""
    scale = SKEW_SIZE / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    h, w = small.shape
    dy, dx = int(h * border[0]), int(w * border[1])
    small = small[dy:h - dy, dx:w - dx]
    level, _ = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    level += 0.5  # between two gray levels: no pixel sits on it
    above, below = small[:-1].astype(np.float32), small[1:].astype(np.float32)
    y, x = np.nonzero((above < level) != (below < level))
    if len(y) > most:
        some = np.linspace(0, len(y) - 1, most).astype(np.int64)
        y, x = y[some], x[some]
    a, b = above[y, x], below[y, x]
    return y + (a - level) / (a - b), x - small.shape[1] / 2, b < a


def _lined_up(rows: np.ndarray, cols: np.ndarray, tops: np.ndarray, angle: float | np.ndarray, most: float) -> float:
    """How well the stroke edges line up in rows once turned by `angle`, or each by its own (none over `most` degrees):
    see measure_skew."""
    pad = int(np.abs(cols).max() * np.tan(np.radians(most + 0.2))) + 3
    n = int(rows.max()) + 2 * pad + 2
    at = rows + (pad + tops * n) - cols * np.tan(np.radians(angle))  # tops are counted in rows of their own
    row = at.astype(np.int64)
    part = at - row
    count = np.bincount(row, 1 - part, 2 * n + 1) + np.bincount(row + 1, part, 2 * n + 1)
    return float(count @ count + 2 * (count[1:] @ count[:-1]))


def _best_angle(rows: np.ndarray, cols: np.ndarray, tops: np.ndarray, most: float) -> tuple[float, float, float]:
    """The angle, up to `most` degrees either way, that lines the stroke edges up best, its lead over any different
    one, and its score."""
    coarse = np.linspace(-most, most, round(20 * most) + 1)
    scores = np.array([_lined_up(rows, cols, tops, a, most) for a in coarse])
    fine = np.clip(coarse[scores.argmax()] + np.arange(-10, 11) / 100, -most, most)
    found = [_lined_up(rows, cols, tops, a, most) for a in fine]
    best = float(fine[int(np.argmax(found))])
    return best, max(found) / float(scores[np.abs(coarse - best) > SKEW_APART].max()), max(found)


def measure_skew(gray: np.ndarray) -> tuple[float, float]:
    """Angle in degrees that makes text lines horizontal, and how clearly it wins: its score over the best
    score of any angle more than SKEW_APART away (1 = no better; 0 = too little print to tell).

    At the right angle the tops of a line's strokes fall on the same few rows, and so do the bottoms:
    the score is the sum of squares of the counts per row, tops and bottoms apart. Each edge is shared
    between the two rows it lies between and rows count with their neighbours; with whole rows, 0
    degrees wins on pages tilted a little. The idea is papero-engine's; the code is ours."""
    rows, cols, tops = _stroke_edges(gray)
    if len(rows) < SKEW_MIN_EDGES:
        return 0.0, 0.0
    return _best_angle(rows, cols, tops, MAX_SKEW_DEG)[:2]


def estimate_skew(gray: np.ndarray) -> float:
    """Angle in degrees that makes text lines horizontal; 0 when no angle clearly wins (engravings,
    title pages, warped pages)."""
    angle, lead = measure_skew(gray)
    return angle if lead >= SKEW_LEAD else 0.0


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def estimate_lean(gray: np.ndarray) -> tuple[float, ...]:
    """The angles that make the page's lines horizontal, at LEAN_HEIGHTS heights from its top to its bottom, when they
    lean apart: the page curled into the gutter, had a crease or lay at a slant to the camera, and no single turn
    makes it straight. () when they do not, or when the strokes would not line up clearly better."""
    rows, cols, tops = _stroke_edges(gray)
    if len(rows) < SKEW_MIN_EDGES:
        return ()
    height, found = float(rows.max()), []
    for centre in np.linspace(LEAN_SHARE / 2, 1 - LEAN_SHARE / 2, LEAN_BANDS):
        part = np.abs(rows / height - centre) <= LEAN_SHARE / 2
        if part.sum() < LEAN_MIN_EDGES:
            continue
        angle, lead, _ = _best_angle(rows[part] - rows[part].min(), cols[part], tops[part], LEAN_MAX)
        if lead > LEAN_LEAD:
            found.append((SKEW_BORDER[0] + centre * (1 - 2 * SKEW_BORDER[0]), angle))
    if len(found) < LEAN_BANDS - 2:
        return ()
    at, angles = np.array(found).T
    if np.ptp(angles) < MIN_LEAN:
        return ()
    ends = (angles[0] - at[0] * (angles[1] - angles[0]) / (at[1] - at[0]),  # beyond the outer parts it goes on changing
            angles[-1] + (1 - at[-1]) * (angles[-1] - angles[-2]) / (at[-1] - at[-2]))
    heights = np.linspace(0, 1, LEAN_HEIGHTS)
    lean = np.clip(np.interp(heights, [0, *at, 1], [ends[0], *angles, ends[1]]), -LEAN_MAX, LEAN_MAX)
    own = np.interp(SKEW_BORDER[0] + rows / height * (1 - 2 * SKEW_BORDER[0]), heights, lean)
    if _lined_up(rows, cols, tops, own, LEAN_MAX) < LEAN_GAIN * _best_angle(rows, cols, tops, LEAN_MAX)[2]:
        return ()
    return tuple(round(float(a), 3) for a in lean)


def _in_rows(rows: np.ndarray, tops: np.ndarray, height: int) -> np.ndarray:
    """How many tops and how many bottoms of strokes lie in each half row, a little blurred."""
    counts = [np.bincount((rows[tops == top] * 2).astype(np.int64), minlength=height).astype(np.float32)
              for top in (False, True)]
    return cv2.GaussianBlur(np.stack(counts), (0, 0), sigmaX=1.5, sigmaY=1e-3)


def _columns(cols: np.ndarray, width: float) -> np.ndarray:
    """The number of the column of print each stroke edge lies in, by its place counted from the page's centre."""
    fine = 800
    place = np.clip((cols / width + 0.5) * fine, 0, fine - 1).astype(np.int64)
    count = np.bincount(place, minlength=fine)
    left, right = np.percentile(place, (2, 98)).astype(np.int64)
    empty = np.zeros(fine, bool)
    empty[left:right] = count[left:right] < COLUMN_GAP[1] * np.median(count[left:right])
    wide = np.ones((1, round(COLUMN_GAP[0] * fine)), np.uint8)
    empty = cv2.morphologyEx(empty.astype(np.uint8)[None], cv2.MORPH_OPEN, wide)[0]
    return np.cumsum(np.diff(empty.astype(np.int64), prepend=0) == 1)[place]


def estimate_curl(gray: np.ndarray) -> tuple[float, ...]:
    """How many pixels too low the print stands at CURL_STRIPS places evenly spread over the page's width (the middles
    of as many strips), because the page curls into the gutter there and the ends of its lines with it; () when the
    lines are straight or there is too little print to tell.

    A strip's stroke edges fall on the same rows as those of the page's middle, only higher or lower. From the
    middle outwards each strip is placed where they fit best, near its neighbour's place; none is read for this.
    A page bends, but a column may also be set a little higher or lower than its neighbour, and stays so: each is
    measured against its own middle."""
    letter = letter_height(gray)
    rows, cols, tops = _stroke_edges(gray, CURL_BORDER, CURL_EDGES)
    if len(rows) < SKEW_MIN_EDGES or not letter:
        return ()
    scale = min(SKEW_SIZE / max(gray.shape), 1)
    unit = 2 * letter * scale  # a letter's height in half rows
    reach = int(CURL_REACH * unit) + 1
    height = 2 * (int(rows.max()) + 2)
    width = gray.shape[1] * scale
    column = _columns(cols, width)
    main = int(np.bincount(column).argmax())
    left, right = np.percentile(cols[column == main], (2, 98))
    share = (cols - left) / (right - left)
    inner = (column == main) & (share > CURL_MIDDLE[0]) & (share < CURL_MIDDLE[1])
    middle = _in_rows(rows[inner], tops[inner], height)[:, reach:height - reach]
    strip = ((cols / width + 0.5) * CURL_STRIPS).astype(np.int64)
    start = int(((left + right) / 2 / width + 0.5) * CURL_STRIPS)
    offsets = np.arange(-reach, reach + 1) / unit
    curl, among = np.zeros(CURL_STRIPS), np.full(CURL_STRIPS, -1)  # each strip's place, and the column it was seen in
    for way in (range(start, CURL_STRIPS), range(start - 1, -1, -1)):
        place, missed, last = 0.0, 0, main
        for at in way:
            own = strip == at
            clear = False
            if missed < CURL_GAP and own.sum() >= CURL_MIN_EDGES:
                here = int(np.bincount(column[own]).argmax())
                own &= column == here
                part = _in_rows(rows[own], tops[own], height)
                fit = np.array([(middle * part[:, s:s + middle.shape[1]]).sum() for s in range(2 * reach + 1)])
                near = np.abs(offsets - place) <= (CURL_STEP * (missed + 1) if here == last else 1)
                best = int(np.where(near, fit, -1).argmax())
                clear = fit[best] > CURL_LEAD * fit[(np.abs(offsets - offsets[best]) > 0.5)
                                                    & (np.abs(offsets - place) < 1)].max()
            missed = 0 if clear else missed + 1
            if clear:
                place, last = float(offsets[best]), here
                among[at] = here
            curl[at] = place
    seen = np.flatnonzero(among >= 0)
    if not len(seen):
        return ()
    for here in np.unique(among[seen]):
        curl[among == here] -= np.median(curl[among == here])
    curl = np.interp(np.arange(CURL_STRIPS), seen, curl[seen])
    smooth = np.convolve(np.pad(curl, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")
    if np.abs(smooth).max() < max(MIN_CURL, MIN_CURL_PIXELS / letter):
        return ()
    level = rows - np.interp((cols / (gray.shape[1] * scale) + 0.5) * CURL_STRIPS, np.arange(CURL_STRIPS) + 0.5,
                             smooth * letter * scale)
    if _lined_up(level - min(level.min(), 0), cols, tops, 0.0, 0.0) < CURL_GAIN * _lined_up(rows, cols, tops, 0.0, 0.0):
        return ()
    return tuple(round(float(c), 2) for c in smooth * letter)


def straighten(image: np.ndarray, angle: float, lean: tuple[float, ...] = (),
               curl: tuple[float, ...] = ()) -> np.ndarray:
    """The image turned by `angle`, and its lines then made horizontal by the angles `lean`, which are given at even
    distances from the top of the page to the bottom, and by `curl` (see estimate_curl); resampled once, since each
    time softens the print."""
    if not any(lean) and not any(curl):
        return rotate(image, angle) if angle else image
    h, w = image.shape[:2]
    lean = lean or (0.0, 0.0)
    slopes = np.tan(np.radians(np.interp(np.linspace(0, 1, h), np.linspace(0, 1, len(lean)), lean))).astype(np.float32)
    drop = np.interp((np.arange(w) + 0.5) / w * len(curl), np.arange(len(curl)) + 0.5, curl).astype(
        np.float32) if curl else np.zeros(w, np.float32)
    back = cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)).astype(np.float32)
    x = np.arange(w, dtype=np.float32)[None, :]
    out = np.empty_like(image)
    for top in range(0, h, ROWS):
        rows = np.arange(top, min(top + ROWS, h), dtype=np.float32)[:, None]
        y = rows + (x - w / 2) * slopes[top:top + ROWS, None] + drop
        out[top:top + ROWS] = cv2.remap(image, back[0, 0] * x + back[0, 1] * y + back[0, 2],
                                        back[1, 0] * x + back[1, 1] * y + back[1, 2],
                                        cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out


def _background(gray: np.ndarray) -> np.ndarray:
    """The paper without its ink, at a quarter of the size: a closing wider than a letter removes the
    dark text and keeps the slow changes of lighting."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(small.shape[:2]) // 25 | 1
    return cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))


def uneven(gray: np.ndarray, spread: float = SHADOW_SPREAD) -> bool:
    """Whether the paper's brightness varies by more than `spread` gray levels across the central
    80% of the page (5th to 95th percentile): a photographed page under uneven light."""
    bg = _background(gray)
    h, w = bg.shape
    middle = bg[h // 10: h * 9 // 10, w // 10: w * 9 // 10]
    return float(np.percentile(middle, 95) - np.percentile(middle, 5)) > spread


def _hidden(level: np.ndarray) -> np.ndarray:
    """Where a picture hides the paper, on a small copy of the page without its print. Light, shadow and stains
    change the paper's tone gradually; a picture starts at an edge. So an area is a picture when it is darker than the
    paper around it could have become over that distance, or is enclosed by such an area."""
    paper = float(np.percentile(level, 85))
    step = PAPER_SLOPE * paper / max(level.shape)
    could = level.astype(np.float32)  # the darkest the paper can be at each place, by the paper around it
    for _ in range(int(paper / step) + 1):
        could = np.maximum(could, cv2.dilate(could, np.ones((3, 3), np.uint8)) - step)
    dark = cv2.dilate((level < could - PAPER_EDGE * paper).astype(np.uint8), np.ones((3, 3), np.uint8))
    outlines, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(dark, outlines, -1, 1, cv2.FILLED).astype(bool)


def _across(level: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """level with its hidden parts filled from what surrounds them, smoothly: each scale of blur fills what the
    finer ones left."""
    seen = (~hidden).astype(np.float32)
    seen_in = seen[..., None] if level.ndim == 3 else seen
    out, left, sigma = level.astype(np.float32).copy(), hidden.copy(), 2.0
    while left.any() and sigma < 2 * max(level.shape):
        amount = cv2.GaussianBlur(seen, (0, 0), sigma)
        tone = cv2.GaussianBlur(level.astype(np.float32) * seen_in, (0, 0), sigma)
        now = left & (amount > 0.05)
        weight = np.maximum(amount, 1e-6)
        out[now] = (tone / (weight[..., None] if level.ndim == 3 else weight))[now]
        left &= ~now
        sigma *= 2
    soft = cv2.GaussianBlur(out, (0, 0), 2)
    out[hidden] = soft[hidden]
    return out


def paper_light(image: np.ndarray) -> np.ndarray | None:
    """The paper's tone all over the page (gray, or each color channel), as if nothing were printed on it, at a
    quarter of the page's size; None when pictures hide most of the page, so that its paper cannot be known."""
    tone = _background(image)
    level = tone if tone.ndim == 2 else cv2.cvtColor(tone, cv2.COLOR_BGR2GRAY)
    size = max(tone.shape[1] // 4, 8), max(tone.shape[0] // 4, 8)
    hidden = _hidden(cv2.resize(level, size, interpolation=cv2.INTER_AREA))
    if hidden.mean() > PAPER_HIDDEN:
        return None
    light = _across(cv2.resize(tone, size, interpolation=cv2.INTER_AREA), hidden)
    light = cv2.resize(light, (tone.shape[1], tone.shape[0]), interpolation=cv2.INTER_LINEAR)
    # beside a picture the paper's own fine changes are known; under it only the smooth ones are
    cover = cv2.resize(hidden.astype(np.float32), (tone.shape[1], tone.shape[0]), interpolation=cv2.INTER_LINEAR)
    cover = cover if tone.ndim == 2 else cover[..., None]
    light = cv2.GaussianBlur(tone.astype(np.float32) * (1 - cover) + light * cover, (0, 0), 3)
    # the closing follows the brightest grain of the paper: white is its usual tone
    small = cv2.resize(image, (tone.shape[1], tone.shape[0]), interpolation=cv2.INTER_AREA) / np.maximum(light, 1)
    bare = small[(small if small.ndim == 2 else small.min(2)) > PAPER_BARE]
    if len(bare):
        light *= np.minimum(np.median(bare, axis=0), 1).astype(np.float32)
    return light


def flatten(image: np.ndarray) -> np.ndarray:
    """The page over its paper's tone: the paper is evenly white, ink keeps its contrast and pictures their tones."""
    light = paper_light(image)
    if light is None:
        return image
    light = np.maximum(light, 1)
    h, w = image.shape[:2]
    down, across = light.shape[0] / h, light.shape[1] / w
    x = (np.arange(w, dtype=np.float32) + 0.5) * across - 0.5  # as cv2.resize lays a small image over a large one
    out = np.empty_like(image)
    for top in range(0, h, ROWS):
        part = image[top:top + ROWS]
        y = (np.arange(top, top + len(part), dtype=np.float32) + 0.5) * down - 0.5
        tone = cv2.remap(light, np.tile(x, (len(part), 1)), np.tile(y[:, None], (1, w)), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        out[top:top + ROWS] = np.clip(part / tone * 255, 0, 255)
    return out


def show_through(tone: np.ndarray) -> np.ndarray:
    """Where the back of the leaf shows through beside a picture (gray, its paper white): faint marks that are nowhere
    joined to real ink. What touches ink is left as it is, since soft shading does too, and so is a large pale area."""
    ink = tone < GHOST_INK * 255
    marks = ink | (cv2.GaussianBlur(tone, (0, 0), 0.8) < GHOST_FAINT * 255)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    real = stats[:, cv2.CC_STAT_AREA] > GHOST_SHARE * tone.size
    real[np.unique(labels[ink])] = True
    real[0] = False  # the paper
    return cv2.dilate(real[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) == 0


def sauvola(gray: np.ndarray, dpi: float, k: float = 0.2) -> np.ndarray:
    """Sauvola thresholding: a pixel is paper when brighter than mean * (1 + k * (std / 127.5 - 1)) over
    a window around it. The local mean and spread come from OpenCV box filters in float64: the same
    pixels as scikit-image's threshold_sauvola, which on 8 threads ran 4 times slower than on one
    (its scratch arrays, 45 MB each per page, fought over memory); this is 5 times faster there."""
    window = max(int(round(dpi / 12)) | 1, 15)  # about 2 mm: a few stroke widths, smaller than a line
    size, border = (window, window), cv2.BORDER_REFLECT_101
    mean = cv2.boxFilter(gray, cv2.CV_64F, size, borderType=border)
    t = cv2.sqrBoxFilter(gray, cv2.CV_64F, size, borderType=border)  # mean square, then the threshold
    t -= mean * mean  # in place from here: a large page's float64 arrays are hundreds of MB each
    np.clip(t, 0, None, out=t)
    np.sqrt(t, out=t)
    t /= 127.5
    t -= 1
    t *= k
    t += 1
    t *= mean
    return (gray > t).astype(np.uint8) * np.uint8(255)


def _write_if_changed(path: Path, image: np.ndarray) -> None:
    """Write a PNG only when its bytes differ: an unchanged file keeps its time, so the Tesseract reads
    cached beside it (valid while newer than the image) are reused when a stage reruns."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"OpenCV could not encode {path.name}")
    data = encoded.tobytes()
    if path.exists() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.write_bytes(data)


@dataclass(frozen=True)
class OpenCvPreprocessor:
    target_letter: float = TARGET_LETTER
    min_rotation: float = MIN_ROTATION
    flatten_spread: float = FLATTEN_SPREAD
    name = "opencv-scale-deskew-sauvola"

    def process(self, page: Page, workspace: Workspace) -> list[Page]:
        """The page with cleaned images: written beside its master, under names fixed by the page."""
        master = workspace.to_absolute(page.images.master)
        gray = cv2.imread(str(master), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"OpenCV could not read {master}")
        dpi = page.dpi
        if self.target_letter:
            letters = letter_height(gray)
            if letters and letters < self.target_letter:
                factor = min(self.target_letter / letters, MAX_SCALE)
                gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
                dpi *= factor
        gray = clear_label(gray)
        shadowed = uneven(gray)
        if not shadowed:  # in shadow, paper is as dark as a scanner bed: there it is cleared once the paper is even
            gray = clear_bed(gray)
        if uneven(gray, self.flatten_spread):  # Tesseract's own threshold loses text at the dark side of such pages
            gray = flatten(gray)
            if shadowed:
                gray = clear_bed(clear_facing_page(gray))  # the table may join the gutter's shadow
            gray = clear_edges(gray)
        angle = estimate_skew(gray)
        if abs(angle) < self.min_rotation:
            angle = 0.0
        level = straighten(gray, angle)
        lean = estimate_lean(level)
        if lean:
            level = straighten(gray, angle, lean)
        curl = estimate_curl(level)
        gray = straighten(gray, angle, lean, curl) if curl else level
        out = master.parent
        _write_if_changed(out / "gray.png", gray)
        _write_if_changed(out / "bilevel.png", sauvola(gray, dpi))
        images = replace(page.images, gray=workspace.rel(out / "gray.png"), bilevel=workspace.rel(out / "bilevel.png"))
        height, width = gray.shape
        return [replace(page, images=images, width=width, height=height, dpi=dpi, rotation=angle, lean=lean,
                        curl=curl)]
