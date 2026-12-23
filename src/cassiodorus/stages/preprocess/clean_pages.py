"""Stage 1 with OpenCV and NumPy: grayscale, scale, deskew, make the paper evenly white,
black-and-white copy.

Scale: small print on low-resolution scans is enlarged so its letters reach about TARGET_LETTER_HEIGHT_PX pixels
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
MAX_BED_BRIGHTNESS_SHARE = 0.55  # share of the paper's gray level under which an area is scanner bed, not paper
MAX_BED_BAND_SHARE = 0.15  # share of the scan's height and width, at each side, that bed may cover
# share of a dark area that may lie further in than that: a corner of the bed, not a picture (dev, 476 pages: 0.0002 on
# the two pages whose bed does, no other page has such an area)
MAX_BED_INSIDE_SHARE = 0.01
MIN_GLARE_BRIGHTNESS_RATIO = 1.25  # share of the paper's gray level over which an area is a white background, not paper
# share of the scan's height and width, at each side, that the edges of the leaves below may cover
MAX_LEAF_EDGE_BAND_SHARE = 0.08
# pixels of the page's longer side at which these edges are looked for, at least a quarter of the scan
LEAF_EDGE_PAGE_LONG_SIDE_PX = 620
# share of a row or column along the scan's edge that is dark where there is no page any more
MIN_LEAF_EDGE_DARK_SHARE = 0.5
MAX_CLEAN_PAPER_DARK_SHARE = 0.05  # ...and up to which it is clean paper
# share of the side from which a stroke along it counts: the edge of a leaf, not print beside it
MIN_LEAF_STROKE_LENGTH_SHARE = 0.15
# share of the row such strokes must cover: faint print is as dark in all, but in short strokes
MIN_LEAF_STROKE_COVER_SHARE = 0.2
# share of the paper's brightness under which a short stroke is print, not the gray beside a leaf (dev, 937 pages: 1
# word covered; 5 at 0.65, 16 at 0.55; the edges equally clean)
MAX_PRINT_BRIGHTNESS_SHARE = 0.75
MIN_PRINT_ROW_SHARE = 0.006  # share of a row with such strokes from which print begins
# share of a row's dark that they make up in a line of print outside the shadow (0.6 to 0.8), not in the grain of a
# table (dev: up to 0.26)
MIN_PRINT_SHARE_OF_DARK = 0.4
MAX_GUTTER_BAND_SHARE = 0.2  # share of the width, at each side, in which the gutter of a photographed book may lie
MAX_GUTTER_BRIGHTNESS_SHARE = 0.93  # share of the paper's brightness under which it is dark
MIN_GUTTER_HEIGHT_SHARE = 0.9  # share of the page's height over which it is dark: lines of print leave gaps
MIN_GUTTER_SIDE_SHARE = 0.8  # ...and that share of it over which the columns beside its darkest one still belong to it
MIN_MAX_GUTTER_WIDTH_SHARE = 0.012, 0.1  # shares of the width: a printed rule is thinner, a picture wider
MAX_GUTTER_LEAN_DEG = 5.0  # degrees it may lean
# shares of the paper's brightness by which two neighbours, 4 pixels apart, differ in it: a shadow fades (dev, 11 pages:
# at most 0.20), a printed rule has paper beside it (drawn: 0.25 to 0.72)
MAX_GUTTER_STEP_SHARE = 0.22
# share of the rows that are dark in this outermost share of the width: the scan cuts the facing page off, while side
# notes and frames have a clean margin (dev: 0.21 and more)
FACING_PAGE_ROW_AND_WIDTH_SHARES = 0.1, 0.01
# share of the width cleared on the page's side of the fold; lines may begin 0.016 from it (dev)
FOLD_CLEARANCE_WIDTH_SHARE = 0.005
# gray levels a strip added to the scan (a library's label) varies by at most, its text aside
MAX_LABEL_SPREAD_GRAY_LEVELS = 3
MIN_LABEL_TONE_STEP_SHARE = 0.04  # share of the paper's brightness by which its tone is another
SKEW_PAGE_LONG_SIDE_PX = 1500  # longer side, in pixels, of the page skew is measured on
SKEW_BORDER_SHARES = 0.08, 0.1  # share of the height and of the width left out at each side
MAX_SKEW_STROKE_EDGES = 40_000  # stroke edges used, an even sample of more
MIN_SKEW_STROKE_EDGES = 500  # with fewer there is too little print to tell
MIN_DIFFERENT_ANGLE_DISTANCE_DEG = 0.6  # degrees from the best angle at which another counts as a different answer
# the best angle must score this many times any different one (dev, 444 pages of the 16 books whose rotation changed:
# about 1,200 errors fewer than with 1.02, most on photographed, curved pages; 1.05 to 1.065 alike)
MIN_SKEW_LEAD_RATIO = 1.06
# overlapping parts of the page whose angles are taken, and the height of each
LEAN_BAND_COUNT, LEAN_BAND_HEIGHT_SHARE = 7, 0.26
LEAN_SAMPLE_COUNT = 11  # heights from the top of the page to the bottom at which its lean is given
MAX_LEAN_DEG = 2.0  # degrees a part may differ from the page
MIN_LEAN_BAND_STROKE_EDGES = 1500  # stroke edges a part needs
MIN_LEAN_LEAD_RATIO = 1.05  # a part's best angle must score this many times any different one
MIN_LEAN_SPREAD_DEG = 0.3  # degrees by which the parts must lean apart for the page to be straightened...
# ...and how many times better its strokes must then line up than after any one turn (dev, 57 pages leaning apart: the 3
# made worse gain 1.04 at most; from 1.05 on, every page whose lines were read got better)
MIN_LEAN_GAIN_RATIO = 1.05
CURL_BORDER_SHARES = 0.06, 0.01  # share of the page's height and width left out at each side when its curl is measured
MAX_CURL_STROKE_EDGES = 200_000
CURL_STRIP_COUNT = 40  # upright strips the page is cut into: the print of each is fitted to that of the page's middle
CURL_MIDDLE_SHARES = 0.3, 0.7  # ...which is this part of the printed width, or of the fullest column's
# share of the page's width from which a gap parts two columns, and of the usual number of
COLUMN_GAP_WIDTH_AND_EDGE_SHARES = 0.005, 0.35
# stroke edges up to which it counts as empty, since headings cross it (found on 55 of 59 pages of the 1852 Missale)
MIN_CURL_STRIP_STROKE_EDGES = 150  # stroke edges a strip needs
MIN_CURL_LEAD_RATIO = 1.1  # a strip's best place must fit this many times better than any more than half a letter away
# letter heights two neighbouring strips may stand apart: a page bends, it does not break
MAX_CURL_STEP_LETTER_HEIGHTS = 0.2
MAX_CURL_LETTER_HEIGHTS = 2.0  # letter heights a strip may stand off in all
MAX_UNCLEAR_CURL_STRIPS = 3  # strips without a clear place after which the print has ended (another page may follow)
MIN_CURL_LETTER_HEIGHTS = 0.07  # letter heights by which some strip must stand off for the lines to be straightened...
MIN_CURL_PX = 1.2  # ...and pixels: moving the letters of a small scan by about one blurs them more than it levels
                       # them (one book, Versluys at 100 dpi: 1,085 errors with it, 1,060 without; unproven on others)
MIN_CURL_GAIN_RATIO = 1.02  # ...and how many times better the strokes must then line up
TARGET_LETTER_HEIGHT_PX = 0  # median letter height to scale up to, in pixels; 0 = never scale (see PageCleaner)
MAX_SCALE_RATIO = 3.0
MIN_ROTATION_DEG = 0.15  # degrees of skew below which the page is not rotated: smaller skew drifts a few pixels
# across a column, which Tesseract absorbs, while rotating resamples every pixel (Missale sample: 0.05° rotations
# cost 1 to 4 points of CER; dev, 850 pages: 0.15 a little better than 0.2, 4.421% -> 4.419%)
# shares of its brightness the paper may lose over the page's length: the steepest shadow or stain
MAX_PAPER_FADE_PER_PAGE_LENGTH = 3.0
MIN_PICTURE_DARKNESS_SHARE = 0.12  # share of the paper's brightness by which an area is darker than that: a picture
MIN_BARE_PAPER_BRIGHTNESS_SHARE = 0.88  # share of the paper's brightness from which a spot has no print on it
MAX_HIDDEN_PAPER_SHARE = 0.6  # share of the page under pictures from which its paper is not known
MIN_SHADOW_SPREAD_GRAY_LEVELS = 40  # gray levels of background variation above which the page lies in shadow (dev:
# one photographed Vietnamese book at 68; all other books 34 or less)
MAX_GHOST_BRIGHTNESS_SHARE = 0.96  # share of the white paper's brightness under which something shows on it
# ...and under which it is ink of this side: print from the back of the leaf stays lighter
MAX_INK_BRIGHTNESS_SHARE = 0.68
# share of a picture up to which one faint mark is print from the back (dev, 20 pictures: 0.009 at most); a larger one
# is a cloud or a pale wash
MAX_GHOST_MARK_SHARE = 0.015
# rows of a page worked on at a time where a step needs several numbers per pixel: large pages have
ROWS_PER_BATCH = 256
# 30 million pixels, and several are cleaned at once
MIN_FLATTEN_SPREAD_GRAY_LEVELS = -1  # the variation above which the paper is evened out; -1 = always


@dataclass(frozen=True)
class PageCleaner:
    target_letter: float = TARGET_LETTER_HEIGHT_PX
    min_rotation: float = MIN_ROTATION_DEG
    flatten_spread: float = MIN_FLATTEN_SPREAD_GRAY_LEVELS
    name = "opencv-scale-deskew-sauvola"

    def process(self, page: Page, workspace: Workspace) -> list[Page]:
        """The page with cleaned images: written beside its master, under names fixed by the page."""
        master = workspace.to_absolute(page.images.master)
        gray = cv2.imread(str(master), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"OpenCV could not read {master}")
        dpi = page.dpi
        if self.target_letter:
            letter_height = measure_letter_height(gray)
            if letter_height and letter_height < self.target_letter:
                scale = min(self.target_letter / letter_height, MAX_SCALE_RATIO)
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                dpi *= scale
        gray = clear_label(gray)
        is_shadowed = is_uneven(gray)
        if not is_shadowed:  # in shadow, paper is as dark as a scanner bed: there it is cleared once the paper is even
            gray = clear_bed(gray)
        if is_uneven(gray, self.flatten_spread):  # Tesseract's own threshold loses text at the dark side of such pages
            gray = flatten(gray)
            if is_shadowed:
                gray = clear_bed(clear_facing_page(gray))  # the table may join the gutter's shadow
            gray = clear_edges(gray)
        angle = estimate_skew(gray)
        if abs(angle) < self.min_rotation:
            angle = 0.0
        leveled = straighten(gray, angle)
        lean = estimate_lean(leveled)
        if lean:
            leveled = straighten(gray, angle, lean)
        curl = estimate_curl(leveled)
        gray = straighten(gray, angle, lean, curl) if curl else leveled
        page_folder = master.parent
        _write_if_changed(page_folder / "gray.png", gray)
        _write_if_changed(page_folder / "bilevel.png", binarize_sauvola(gray, dpi))
        images = replace(page.images, gray=workspace.to_relative(page_folder / "gray.png"),
                         bilevel=workspace.to_relative(page_folder / "bilevel.png"))
        height, width = gray.shape
        return [replace(page, images=images, width=width, height=height, dpi=dpi, rotation=angle, lean=lean,
                        curl=curl)]


def binarize_sauvola(gray: np.ndarray, dpi: float, k: float = 0.2) -> np.ndarray:
    """Sauvola thresholding: a pixel is paper when brighter than mean * (1 + k * (std / 127.5 - 1)) over
    a window around it. The local mean and spread come from OpenCV box filters in float64: the same
    pixels as scikit-image's threshold_sauvola, which on 8 threads ran 4 times slower than on one
    (its scratch arrays, 45 MB each per page, fought over memory); this is 5 times faster there."""
    window = max(int(round(dpi / 12)) | 1, 15)  # about 2 mm: a few stroke widths, smaller than a line
    window_size, border_type = (window, window), cv2.BORDER_REFLECT_101
    mean = cv2.boxFilter(gray, cv2.CV_64F, window_size, borderType=border_type)
    threshold = cv2.sqrBoxFilter(gray, cv2.CV_64F, window_size,
                                 borderType=border_type)  # mean square, then the threshold
    threshold -= mean * mean  # in place from here: a large page's float64 arrays are hundreds of MB each
    np.clip(threshold, 0, None, out=threshold)
    np.sqrt(threshold, out=threshold)
    threshold /= 127.5
    threshold -= 1
    threshold *= k
    threshold += 1
    threshold *= mean
    return (gray > threshold).astype(np.uint8) * np.uint8(255)


def clear_bed(gray: np.ndarray) -> np.ndarray:
    """The page with its scanner bed painted as paper. Once a page is rotated its bed is no longer upright,
    and Tesseract's layout then takes the whole page for one picture and loses words. A white bed beside
    toned paper is worse: Tesseract's threshold parts the white from the paper, the page is all ink to it and
    nothing is read."""
    bed, paper_level = find_scanner_bed(gray)
    if bed.any():
        gray = gray.copy()
        gray[bed] = round(paper_level)
    return gray


def find_scanner_bed(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Where the scan shows the bed around the page, and the paper's gray level. A dark is_bed: dark areas, wider
    than print, that touch the scan's edge and lie in its outer MAX_BED_BAND_SHARE, but for MAX_BED_INSIDE_SHARE. One
    that reaches further in may be a picture printed to the edge_labels: it is left alone. A white is_bed: areas much
    lighter than the paper, which nothing printed is (but in a sharpened scan the paper beside each letter is: narrow
    areas are left alone)."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    paper_level = float(np.percentile(small[h // 5: h * 4 // 5, w // 5: w * 4 // 5], 85))
    kernel_size = max(h, w) // 150 | 1  # closes the strokes of letters, not a strip of bed
    dark = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size),
                                                            np.uint8)) < MAX_BED_BRIGHTNESS_SHARE * paper_level
    area_count, labels = cv2.connectedComponents(dark.astype(np.uint8))
    dy, dx = int(h * MAX_BED_BAND_SHARE), int(w * MAX_BED_BAND_SHARE)
    edge_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    is_bed = np.zeros(area_count, bool)
    is_bed[edge_labels] = True
    inside_pixels = np.bincount(labels[dy:h - dy, dx:w - dx].ravel(), minlength=area_count)
    is_bed &= inside_pixels <= MAX_BED_INSIDE_SHARE * np.bincount(labels.ravel(), minlength=area_count)
    is_bed[0] = False  # the background: what is not dark
    white_bed = cv2.morphologyEx((small > MIN_GLARE_BRIGHTNESS_RATIO * paper_level).astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((kernel_size, kernel_size), np.uint8))
    grown_bed = cv2.dilate(is_bed[labels].astype(np.uint8) | white_bed,
                           np.ones((kernel_size, kernel_size), np.uint8))  # with the page edge's shadow
    return cv2.resize(grown_bed, (gray.shape[1], gray.shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool), paper_level


def clear_label(gray: np.ndarray) -> np.ndarray:
    """The page with the strips at its edges painted as paper that were added to the scan, with a library's label
    on them or none: scanned paper is never one even tone from side to side."""
    paper_level = float(np.percentile(gray[::8, ::8], 60))
    cleaned = gray
    for side in range(4):
        view = np.rot90(cleaned, side)  # each side in turn on top
        low, tone, high = np.percentile(view[:int(len(view) * MAX_BED_BAND_SHARE), ::4], (25, 50, 90), axis=1)
        is_added = (high - low <= MAX_LABEL_SPREAD_GRAY_LEVELS) & (np.abs(tone - paper_level)
                                                                   > MIN_LABEL_TONE_STEP_SHARE * paper_level)
        depth = len(is_added) if is_added.all() else int(is_added.argmin())
        if depth:
            if cleaned is gray:
                cleaned = gray.copy()
                view = np.rot90(cleaned, side)
            view[:depth + 2] = round(float(np.median(view[depth + 2:depth + 22])))  # the paper beside it, light or dark
    return cleaned


def clear_edges(gray: np.ndarray) -> np.ndarray:
    """An evenly white page with the edges of the leaves below it, or of the scanner, painted as paper_level: narrow
    strips along the scan's edge that are dark over most of its length, as far as clean paper, or as print."""
    scale = min(max(0.25, LEAF_EDGE_PAGE_LONG_SIDE_PX / max(gray.shape)),
                1.0)  # on a small scan a quarter runs the letters together
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    paper_level = float(np.percentile(small, 60))
    dark, ink = (small < 0.93 * paper_level).astype(np.float32), small < MAX_PRINT_BRIGHTNESS_SHARE * paper_level
    cleaned = gray
    for side in range(4):
        turned = np.ascontiguousarray(np.rot90(dark, side))
        min_clean_rows = max(len(turned) // 100, 3)
        turned = turned[:int(len(turned) * MAX_LEAF_EDGE_BAND_SHARE) + min_clean_rows]
        stroke_kernel = np.ones((1, max(int(MIN_LEAF_STROKE_LENGTH_SHARE * turned.shape[1]), 3)), np.uint8)
        strokes = cv2.morphologyEx(turned, cv2.MORPH_OPEN, stroke_kernel)
        print_share = (np.rot90(ink, side)[:len(turned)] & (strokes == 0)).mean(1)
        dark_share = turned.mean(1)
        is_clean = np.convolve(dark_share <= MAX_CLEAN_PAPER_DARK_SHARE, np.ones(min_clean_rows),
                               "valid") >= min_clean_rows
        depth = int(is_clean.argmax()) if is_clean.any() else len(dark_share)
        line_rows = np.flatnonzero((print_share[:depth] > MIN_PRINT_ROW_SHARE)
                                   & (print_share[:depth] > MIN_PRINT_SHARE_OF_DARK * dark_share[:depth]))
        if len(line_rows):  # what stands further in than a line of print is printed too: a staff, a rule
            depth = int(line_rows[0])
        busy_rows = np.flatnonzero((dark_share[:depth] - print_share[:depth] >= MIN_LEAF_EDGE_DARK_SHARE)
                                   & (strokes[:depth].mean(1) >= MIN_LEAF_STROKE_COVER_SHARE))
        if not len(busy_rows):
            continue
        printed_rows = np.flatnonzero(print_share[busy_rows[-1] + 1:depth] > MIN_PRINT_ROW_SHARE)
        if len(printed_rows):  # lines that begin or end in the shadow
            cleared_rows = int((busy_rows[-1] + 1 + printed_rows[0]) / scale)
        elif len(line_rows):
            cleared_rows = int(depth / scale)
        elif is_clean.any():
            cleared_rows = int((depth + 1) / scale)
        else:
            continue
        if cleaned is gray:
            cleaned = gray.copy()
        np.rot90(cleaned, side)[:cleared_rows] = round(paper_level)
    return cleaned


def clear_facing_page(gray: np.ndarray) -> np.ndarray:
    """An evenly white photographed page with what shows of the facing page painted as paper_level: all that lies beyond
    the fold in the gutter, a dark band that runs unbroken from the top of the page to the bottom. The band's own
    shadow stays on the page's side: lines may begin in it. Side notes behind a rule, the outer column of a table
    and a printed frame are no facing page: a rule does not fade like a shadow, and the scan does not cut them off."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    paper_level = float(np.percentile(small, 60))
    dark = (small < MAX_GUTTER_BRIGHTNESS_SHARE * paper_level).astype(np.float32)
    border = int(0.06 * h)
    dark = dark[border:h - border]
    widened_dark = cv2.dilate(dark, np.ones((1, round(0.008 * w) | 1), np.uint8))  # the gutter is not quite straight
    column_shares = np.arange(w) / w
    cleaned = gray
    for is_left in (True, False):
        side_distance = column_shares if is_left else 1 - column_shares
        dark_share, first_column, last_column, slope = _find_gutter(widened_dark,
                                                                    (side_distance > 0.02)
                                                                    & (side_distance < MAX_GUTTER_BAND_SHARE))
        if (dark_share < MIN_GUTTER_HEIGHT_SHARE
            or not MIN_MAX_GUTTER_WIDTH_SHARE[0] <= (last_column - first_column + 1) / w
            <= MIN_MAX_GUTTER_WIDTH_SHARE[1]):
            continue
        if first_column == 0 or last_column == w - 1:  # nothing lighter beyond it: the table the book lies on
            continue
        if cleaned is gray:
            cleaned = gray.copy()
        outermost_columns = max(round(FACING_PAGE_ROW_AND_WIDTH_SHARES[1] * w), 2)
        if (
            float((dark[:, :outermost_columns] if is_left else dark[:, w - outermost_columns :]).max(axis=1).mean())
            < FACING_PAGE_ROW_AND_WIDTH_SHARES[0]
        ):
            continue
        upright_transform = np.float32([[1, -slope, slope * h / 2], [0, 1, 0]])
        upright_page = cv2.warpAffine(small, upright_transform, (w, h),
                                      borderValue=255)[border:h - border].astype(np.float32)
        tone_steps = np.abs(np.diff(cv2.blur(upright_page, (1, 9))[:, max(first_column - 3, 0):last_column + 4],
                                    axis=1)).max(axis=1)
        if float(np.median(tone_steps)) > MAX_GUTTER_STEP_SHARE * paper_level:
            continue
        fold_column = first_column + int(upright_page[:, first_column:last_column + 1].mean(0).argmin())
        fold_column += FOLD_CLEARANCE_WIDTH_SHARE * w * (1 if is_left else -1)
        fold_by_row = 4 * (fold_column + slope * (np.arange(len(gray)) / 4 - h / 2))
        columns = np.arange(gray.shape[1])
        for top in range(0, len(gray), ROWS_PER_BATCH):
            batch_fold = fold_by_row[top:top + ROWS_PER_BATCH, None]
            cleaned[top:top + ROWS_PER_BATCH][columns < batch_fold if is_left else columns > batch_fold] = 255
    return cleaned


def estimate_skew(gray: np.ndarray) -> float:
    """Angle in degrees that makes text lines horizontal; 0 when no angle clearly wins (engravings,
    title pages, warped pages)."""
    angle, lead = measure_skew(gray)
    return angle if lead >= MIN_SKEW_LEAD_RATIO else 0.0


def measure_skew(gray: np.ndarray) -> tuple[float, float]:
    """Angle in degrees that makes text lines horizontal, and how clearly it wins: its score over the best
    score of any angle more than MIN_DIFFERENT_ANGLE_DISTANCE_DEG away (1 = no better; 0 = too little print to tell).

    At the right angle the tops of a line's strokes fall on the same few rows, and so do the bottoms:
    the score is the sum of squares of the counts per row, tops and bottoms apart. Each edge is shared
    between the two rows it lies between and rows count with their neighbours; with whole rows, 0
    degrees wins on pages tilted a little. The idea is papero-engine's; the code is ours."""
    rows, edge_xs, tops = _find_stroke_edges(gray)
    if len(rows) < MIN_SKEW_STROKE_EDGES:
        return 0.0, 0.0
    return _find_best_angle(rows, edge_xs, tops, MAX_SKEW_DEG)[:2]


def estimate_lean(gray: np.ndarray) -> tuple[float, ...]:
    """The angles that make the page's lines horizontal, at LEAN_SAMPLE_COUNT heights from its top to its bottom, when
    they lean apart: the page curled into the gutter, had a crease or lay at a slant to the camera, and no single turn
    makes it straight. () when they do not, or when the strokes would not line up clearly better."""
    rows, edge_xs, tops = _find_stroke_edges(gray)
    if len(rows) < MIN_SKEW_STROKE_EDGES:
        return ()
    height, band_angles = float(rows.max()), []
    for band_center in np.linspace(LEAN_BAND_HEIGHT_SHARE / 2, 1 - LEAN_BAND_HEIGHT_SHARE / 2, LEAN_BAND_COUNT):
        in_band = np.abs(rows / height - band_center) <= LEAN_BAND_HEIGHT_SHARE / 2
        if in_band.sum() < MIN_LEAN_BAND_STROKE_EDGES:
            continue
        angle, lead, _ = _find_best_angle(rows[in_band] - rows[in_band].min(), edge_xs[in_band], tops[in_band],
                                          MAX_LEAN_DEG)
        if lead > MIN_LEAN_LEAD_RATIO:
            band_angles.append((SKEW_BORDER_SHARES[0] + band_center * (1 - 2 * SKEW_BORDER_SHARES[0]), angle))
    if len(band_angles) < LEAN_BAND_COUNT - 2:
        return ()
    band_heights, angles = np.array(band_angles).T
    if np.ptp(angles) < MIN_LEAN_SPREAD_DEG:
        return ()
    end_angles = (angles[0] - band_heights[0] * (angles[1] - angles[0]) / (band_heights[1] - band_heights[0]),
                  # beyond the outer parts it goes on changing
                  angles[-1] + (1 - band_heights[-1]) * (angles[-1] - angles[-2])
                  / (band_heights[-1] - band_heights[-2]))
    sample_heights = np.linspace(0, 1, LEAN_SAMPLE_COUNT)
    lean = np.clip(np.interp(sample_heights, [0, *band_heights, 1], [end_angles[0], *angles, end_angles[1]]),
                   -MAX_LEAN_DEG, MAX_LEAN_DEG)
    edge_angles = np.interp(SKEW_BORDER_SHARES[0] + rows / height * (1 - 2 * SKEW_BORDER_SHARES[0]), sample_heights,
                            lean)
    if _score_alignment(rows, edge_xs, tops, edge_angles,
                        MAX_LEAN_DEG) < MIN_LEAN_GAIN_RATIO * _find_best_angle(rows, edge_xs, tops, MAX_LEAN_DEG)[2]:
        return ()
    return tuple(round(float(a), 3) for a in lean)


def estimate_curl(gray: np.ndarray) -> tuple[float, ...]:
    """How many pixels too low the print stands at CURL_STRIP_COUNT places evenly spread over the page's width (the
    middles of as many strips), because the page curls into the gutter there and the ends of its lines with it; () when
    the lines are straight or there is too little print to tell.

    A strip's stroke edges fall on the same rows as those of the page's middle, only higher or lower. From the
    middle outwards each strip is placed where they fit best, near its neighbour's place; none is read for this.
    A page bends, but a column may also be set a little higher or lower than its neighbour, and stays so: each is
    measured against its own middle."""
    letter_height = measure_letter_height(gray)
    rows, edge_xs, tops = _find_stroke_edges(gray, CURL_BORDER_SHARES, MAX_CURL_STROKE_EDGES)
    if len(rows) < MIN_SKEW_STROKE_EDGES or not letter_height:
        return ()
    scale = min(SKEW_PAGE_LONG_SIDE_PX / max(gray.shape), 1)
    letter_half_rows = 2 * letter_height * scale  # a letter's height in half rows
    max_offset = int(MAX_CURL_LETTER_HEIGHTS * letter_half_rows) + 1
    half_row_count = 2 * (int(rows.max()) + 2)
    width = gray.shape[1] * scale
    print_columns = _find_print_columns(edge_xs, width)
    main_column = int(np.bincount(print_columns).argmax())
    left, right = np.percentile(edge_xs[print_columns == main_column], (2, 98))
    column_shares = (edge_xs - left) / (right - left)
    in_middle = (print_columns == main_column) & (column_shares > CURL_MIDDLE_SHARES[0]) & (column_shares
                                                                                            < CURL_MIDDLE_SHARES[1])
    middle_counts = _count_edges_in_rows(rows[in_middle], tops[in_middle],
                                         half_row_count)[:, max_offset:half_row_count - max_offset]
    edge_strips = ((edge_xs / width + 0.5) * CURL_STRIP_COUNT).astype(np.int64)
    start_strip = int(((left + right) / 2 / width + 0.5) * CURL_STRIP_COUNT)
    offsets = np.arange(-max_offset, max_offset + 1) / letter_half_rows
    curl, strip_columns = np.zeros(CURL_STRIP_COUNT), np.full(CURL_STRIP_COUNT,
                                                              -1)  # each strip's place, and the column it was seen in
    for strip_order in (range(start_strip, CURL_STRIP_COUNT), range(start_strip - 1, -1, -1)):
        place, missed, last_column = 0.0, 0, main_column
        for strip_idx in strip_order:
            in_strip = edge_strips == strip_idx
            is_clear = False
            if missed < MAX_UNCLEAR_CURL_STRIPS and in_strip.sum() >= MIN_CURL_STRIP_STROKE_EDGES:
                strip_column = int(np.bincount(print_columns[in_strip]).argmax())
                in_strip &= print_columns == strip_column
                strip_counts = _count_edges_in_rows(rows[in_strip], tops[in_strip], half_row_count)
                fit_scores = np.array([(middle_counts * strip_counts[:, s:s + middle_counts.shape[1]]).sum()
                                       for s in range(2 * max_offset + 1)])
                is_near = np.abs(offsets - place) <= (MAX_CURL_STEP_LETTER_HEIGHTS * (missed + 1)
                                                      if strip_column == last_column else 1)
                best_idx = int(np.where(is_near, fit_scores, -1).argmax())
                is_clear = fit_scores[best_idx] > MIN_CURL_LEAD_RATIO * fit_scores[(np.abs(offsets - offsets[best_idx])
                                                                                    > 0.5)
                                                                                   & (np.abs(offsets - place)
                                                                                      < 1)].max()
            missed = 0 if is_clear else missed + 1
            if is_clear:
                place, last_column = float(offsets[best_idx]), strip_column
                strip_columns[strip_idx] = strip_column
            curl[strip_idx] = place
    clear_strips = np.flatnonzero(strip_columns >= 0)
    if not len(clear_strips):
        return ()
    for strip_column in np.unique(strip_columns[clear_strips]):
        curl[strip_columns == strip_column] -= np.median(curl[strip_columns == strip_column])
    curl = np.interp(np.arange(CURL_STRIP_COUNT), clear_strips, curl[clear_strips])
    smooth_curl = np.convolve(np.pad(curl, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")
    if np.abs(smooth_curl).max() < max(MIN_CURL_LETTER_HEIGHTS, MIN_CURL_PX / letter_height):
        return ()
    leveled_rows = rows - np.interp((edge_xs / (gray.shape[1] * scale) + 0.5) * CURL_STRIP_COUNT,
                                    np.arange(CURL_STRIP_COUNT) + 0.5,
                                    smooth_curl * letter_height * scale)
    if _score_alignment(leveled_rows - min(leveled_rows.min(), 0), edge_xs, tops, 0.0,
                        0.0) < MIN_CURL_GAIN_RATIO * _score_alignment(rows, edge_xs, tops, 0.0, 0.0):
        return ()
    return tuple(round(float(c), 2) for c in smooth_curl * letter_height)


def measure_letter_height(gray: np.ndarray) -> float:
    """Median height of letter-sized ink blobs: between x-height and cap height for running text."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h = stats[1:, cv2.CC_STAT_HEIGHT]
    w = stats[1:, cv2.CC_STAT_WIDTH]
    is_letter = (h >= 4) & (h <= gray.shape[0] / 20) & (w <= 3 * h) & (w >= 2)
    return float(np.median(h[is_letter])) if is_letter.sum() >= 50 else 0.0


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
    inverse_rotation = cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)).astype(np.float32)
    x = np.arange(w, dtype=np.float32)[None, :]
    straightened = np.empty_like(image)
    for top in range(0, h, ROWS_PER_BATCH):
        rows = np.arange(top, min(top + ROWS_PER_BATCH, h), dtype=np.float32)[:, None]
        y = rows + (x - w / 2) * slopes[top:top + ROWS_PER_BATCH, None] + drop
        straightened[top:top + ROWS_PER_BATCH] = cv2.remap(image,
                                                           inverse_rotation[0, 0] * x + inverse_rotation[0, 1] * y
                                                           + inverse_rotation[0, 2],
                                                           inverse_rotation[1, 0] * x + inverse_rotation[1, 1] * y
                                                           + inverse_rotation[1, 2],
                                                           cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return straightened


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape[:2]
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, rotation, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def is_uneven(gray: np.ndarray, max_spread: float = MIN_SHADOW_SPREAD_GRAY_LEVELS) -> bool:
    """Whether the paper's brightness varies by more than `max_spread` gray levels across the central
    80% of the page (5th to 95th percentile): a photographed page under uneven light."""
    background = _extract_background(gray)
    h, w = background.shape
    middle = background[h // 10: h * 9 // 10, w // 10: w * 9 // 10]
    return float(np.percentile(middle, 95) - np.percentile(middle, 5)) > max_spread


def flatten(image: np.ndarray) -> np.ndarray:
    """The page over its paper's batch_tone: the paper is evenly white, ink keeps its contrast and pictures their
    tones."""
    paper_tone = estimate_paper_tone(image)
    if paper_tone is None:
        return image
    paper_tone = np.maximum(paper_tone, 1)
    h, w = image.shape[:2]
    row_scale, column_scale = paper_tone.shape[0] / h, paper_tone.shape[1] / w
    x = (np.arange(w, dtype=np.float32) + 0.5) * column_scale - 0.5  # as cv2.resize lays a small image over a large one
    flattened = np.empty_like(image)
    for top in range(0, h, ROWS_PER_BATCH):
        batch = image[top:top + ROWS_PER_BATCH]
        y = (np.arange(top, top + len(batch), dtype=np.float32) + 0.5) * row_scale - 0.5
        batch_tone = cv2.remap(paper_tone, np.tile(x, (len(batch), 1)), np.tile(y[:, None], (1, w)), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        flattened[top:top + ROWS_PER_BATCH] = np.clip(batch / batch_tone * 255, 0, 255)
    return flattened


def estimate_paper_tone(image: np.ndarray) -> np.ndarray | None:
    """The paper's tone all over the page (gray, or each color channel), as if nothing were printed on it, at a
    quarter of the page's size; None when pictures hide most of the page, so that its paper cannot be known."""
    background = _extract_background(image)
    gray_background = background if background.ndim == 2 else cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    small_size = max(background.shape[1] // 4, 8), max(background.shape[0] // 4, 8)
    hidden = _find_hidden_paper(cv2.resize(gray_background, small_size, interpolation=cv2.INTER_AREA))
    if hidden.mean() > MAX_HIDDEN_PAPER_SHARE:
        return None
    paper_tone = _fill_hidden_paper(cv2.resize(background, small_size, interpolation=cv2.INTER_AREA), hidden)
    paper_tone = cv2.resize(paper_tone, (background.shape[1], background.shape[0]), interpolation=cv2.INTER_LINEAR)
    # beside a picture the paper's own fine changes are known; under it only the smooth ones are
    hidden_share = cv2.resize(hidden.astype(np.float32), (background.shape[1], background.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
    hidden_share = hidden_share if background.ndim == 2 else hidden_share[..., None]
    paper_tone = cv2.GaussianBlur(background.astype(np.float32) * (1 - hidden_share) + paper_tone * hidden_share,
                                  (0, 0), 3)
    # the closing follows the brightest grain of the paper: white is its usual tone
    relative_tone = cv2.resize(image, (background.shape[1], background.shape[0]),
                               interpolation=cv2.INTER_AREA) / np.maximum(paper_tone, 1)
    bare_paper = relative_tone[(relative_tone
                                if relative_tone.ndim == 2 else relative_tone.min(2)) > MIN_BARE_PAPER_BRIGHTNESS_SHARE]
    if len(bare_paper):
        paper_tone *= np.minimum(np.median(bare_paper, axis=0), 1).astype(np.float32)
    return paper_tone


def find_show_through(tone: np.ndarray) -> np.ndarray:
    """Where the back of the leaf shows through beside a picture (gray, its paper white): faint marks that are nowhere
    joined to real ink. What touches ink is left as it is, since soft shading does too, and so is a large pale area."""
    ink = tone < MAX_INK_BRIGHTNESS_SHARE * 255
    marks = ink | (cv2.GaussianBlur(tone, (0, 0), 0.8) < MAX_GHOST_BRIGHTNESS_SHARE * 255)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    is_print = stats[:, cv2.CC_STAT_AREA] > MAX_GHOST_MARK_SHARE * tone.size
    is_print[np.unique(labels[ink])] = True
    is_print[0] = False  # the paper
    return cv2.dilate(is_print[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) == 0


def _find_hidden_paper(page_tone: np.ndarray) -> np.ndarray:
    """Where a picture hides the paper, on a small copy of the page without its print. Light, shadow and stains
    change the paper's tone gradually; a picture starts at an edge. So an area is a picture when it is darker than the
    paper around it could have become over that distance, or is enclosed by such an area."""
    paper_level = float(np.percentile(page_tone, 85))
    max_step = MAX_PAPER_FADE_PER_PAGE_LENGTH * paper_level / max(page_tone.shape)
    darkest_paper = page_tone.astype(np.float32)  # the darkest the paper can be at each place, by the paper around it
    for _ in range(int(paper_level / max_step) + 1):
        darkest_paper = np.maximum(darkest_paper, cv2.dilate(darkest_paper, np.ones((3, 3), np.uint8)) - max_step)
    pictures = cv2.dilate((page_tone < darkest_paper - MIN_PICTURE_DARKNESS_SHARE * paper_level).astype(np.uint8),
                          np.ones((3, 3), np.uint8))
    outlines, _ = cv2.findContours(pictures, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(pictures, outlines, -1, 1, cv2.FILLED).astype(bool)


def _fill_hidden_paper(page_tone: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """level with its hidden parts filled from what surrounds them, smoothly: each scale of blur fills what the
    finer ones left."""
    visible = (~hidden).astype(np.float32)
    visible_channels = visible[..., None] if page_tone.ndim == 3 else visible
    filled, unfilled, sigma = page_tone.astype(np.float32).copy(), hidden.copy(), 2.0
    while unfilled.any() and sigma < 2 * max(page_tone.shape):
        visible_weight = cv2.GaussianBlur(visible, (0, 0), sigma)
        blurred_tone = cv2.GaussianBlur(page_tone.astype(np.float32) * visible_channels, (0, 0), sigma)
        fillable = unfilled & (visible_weight > 0.05)
        safe_weight = np.maximum(visible_weight, 1e-6)
        filled[fillable] = (blurred_tone / (safe_weight[..., None] if page_tone.ndim == 3 else safe_weight))[fillable]
        unfilled &= ~fillable
        sigma *= 2
    smoothed = cv2.GaussianBlur(filled, (0, 0), 2)
    filled[hidden] = smoothed[hidden]
    return filled


def _find_gutter(dark: np.ndarray, allowed_columns: np.ndarray) -> tuple[float, int, int, float]:
    """The most unbroken upright or leaning band of the dark parts of a small page that crosses its middle row in one
    of the given columns: the share of the height over which it is dark, its first and last column, and its slope."""
    h, w = dark.shape
    best_score, best_gutter = (0.0, 0), (0.0, 0, 0, 0.0)
    for turn in np.arange(-MAX_GUTTER_LEAN_DEG, MAX_GUTTER_LEAN_DEG + 0.1, 0.25):
        slope = float(np.tan(np.radians(turn)))
        upright_transform = np.float32([[1, -slope, slope * h / 2], [0, 1, 0]])
        dark_share = cv2.warpAffine(dark, upright_transform, (w, h), flags=cv2.INTER_NEAREST, borderValue=1).mean(0)
        darkest_column = int(np.where(allowed_columns, dark_share, 0).argmax())
        lighter_columns = np.flatnonzero(dark_share < MIN_GUTTER_SIDE_SHARE * dark_share[darkest_column])
        first_column, end_column = int(lighter_columns[lighter_columns < darkest_column].max(initial=-1)) + 1, int(
            lighter_columns[lighter_columns > darkest_column].min(initial=w)
        )
        score = round(float(dark_share[darkest_column]),
                      2), int((dark_share[first_column:end_column] > dark_share[darkest_column]
                               - 0.02).sum())  # upright, it is widest
        if score > best_score:
            best_score, best_gutter = score, (float(dark_share[darkest_column]), first_column, end_column - 1, slope)
    return best_gutter


def _find_best_angle(rows: np.ndarray, edge_xs: np.ndarray, tops: np.ndarray,
                     max_angle: float) -> tuple[float, float, float]:
    """The angle, up to `max_angle` degrees either way, that lines the stroke edges up best, its lead over any different
    one, and its score."""
    coarse_angles = np.linspace(-max_angle, max_angle, round(20 * max_angle) + 1)
    coarse_scores = np.array([_score_alignment(rows, edge_xs, tops, a, max_angle) for a in coarse_angles])
    fine_angles = np.clip(coarse_angles[coarse_scores.argmax()] + np.arange(-10, 11) / 100, -max_angle, max_angle)
    fine_scores = [_score_alignment(rows, edge_xs, tops, a, max_angle) for a in fine_angles]
    best_angle = float(fine_angles[int(np.argmax(fine_scores))])
    return (
        best_angle,
        max(fine_scores)
        / float(coarse_scores[np.abs(coarse_angles - best_angle) > MIN_DIFFERENT_ANGLE_DISTANCE_DEG].max()),
        max(fine_scores),
    )


def _find_stroke_edges(gray: np.ndarray, border: tuple[float, float] = SKEW_BORDER_SHARES,
                       max_edges: int = MAX_SKEW_STROKE_EDGES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tops and bottoms of the strokes in the middle of the page (the borders hold scanner bed, page edge
    and gutter): each one's row, to a fraction of a pixel (where the gray level crosses from paper to ink),
    its column counted from the centre, and whether it is a top."""
    scale = SKEW_PAGE_LONG_SIDE_PX / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    h, w = small.shape
    dy, dx = int(h * border[0]), int(w * border[1])
    small = small[dy:h - dy, dx:w - dx]
    ink_threshold, _ = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_threshold += 0.5  # between two gray levels: no pixel sits on it
    above, below = small[:-1].astype(np.float32), small[1:].astype(np.float32)
    y, x = np.nonzero((above < ink_threshold) != (below < ink_threshold))
    if len(y) > max_edges:
        sample = np.linspace(0, len(y) - 1, max_edges).astype(np.int64)
        y, x = y[sample], x[sample]
    gray_above, gray_below = above[y, x], below[y, x]
    return y + (gray_above - ink_threshold) / (gray_above - gray_below), x - small.shape[1] / 2, gray_below < gray_above


def _find_print_columns(edge_xs: np.ndarray, width: float) -> np.ndarray:
    """The number of the column of print each stroke edge lies in, by its place counted from the page's centre."""
    bin_count = 800
    edge_bins = np.clip((edge_xs / width + 0.5) * bin_count, 0, bin_count - 1).astype(np.int64)
    edges_per_bin = np.bincount(edge_bins, minlength=bin_count)
    left, right = np.percentile(edge_bins, (2, 98)).astype(np.int64)
    is_empty = np.zeros(bin_count, bool)
    is_empty[left:right] = edges_per_bin[left:right] < COLUMN_GAP_WIDTH_AND_EDGE_SHARES[1] * np.median(
        edges_per_bin[left:right]
    )
    gap_kernel = np.ones((1, round(COLUMN_GAP_WIDTH_AND_EDGE_SHARES[0] * bin_count)), np.uint8)
    is_empty = cv2.morphologyEx(is_empty.astype(np.uint8)[None], cv2.MORPH_OPEN, gap_kernel)[0]
    return np.cumsum(np.diff(is_empty.astype(np.int64), prepend=0) == 1)[edge_bins]


def _score_alignment(rows: np.ndarray, edge_xs: np.ndarray, tops: np.ndarray, angle: float | np.ndarray,
                     max_angle: float) -> float:
    """How well the stroke edges line up in rows once turned by `angle`, or each by its own (none over `max_angle`
    degrees): see measure_skew."""
    padding = int(np.abs(edge_xs).max() * np.tan(np.radians(max_angle + 0.2))) + 3
    row_count = int(rows.max()) + 2 * padding + 2
    positions = rows + (padding + tops
                        * row_count) - edge_xs * np.tan(np.radians(angle))  # tops are counted in rows of their own
    whole_rows = positions.astype(np.int64)
    fractions = positions - whole_rows
    row_weights = np.bincount(whole_rows, 1 - fractions, 2 * row_count + 1) + np.bincount(whole_rows + 1, fractions,
                                                                                          2 * row_count + 1)
    return float(row_weights @ row_weights + 2 * (row_weights[1:] @ row_weights[:-1]))


def _write_if_changed(path: Path, image: np.ndarray) -> None:
    """Write a PNG only when its bytes differ: an unchanged file keeps its time, so the Tesseract reads
    cached beside it (valid while newer than the image) are reused when a stage reruns."""
    is_encoded, encoded = cv2.imencode(".png", image)
    if not is_encoded:
        raise RuntimeError(f"OpenCV could not encode {path.name}")
    data = encoded.tobytes()
    if path.exists() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    path.write_bytes(data)


def _extract_background(gray: np.ndarray) -> np.ndarray:
    """The paper without its ink, at a quarter of the size: a closing wider than a letter removes the
    dark text and keeps the slow changes of lighting."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    kernel_size = max(small.shape[:2]) // 25 | 1
    return cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,
                                                                              (kernel_size, kernel_size)))


def _count_edges_in_rows(rows: np.ndarray, tops: np.ndarray, half_row_count: int) -> np.ndarray:
    """How many tops and how many bottoms of strokes lie in each half row, a little blurred."""
    counts = [np.bincount((rows[tops == top] * 2).astype(np.int64), minlength=half_row_count).astype(np.float32)
              for top in (False, True)]
    return cv2.GaussianBlur(np.stack(counts), (0, 0), sigmaX=1.5, sigmaY=1e-3)
