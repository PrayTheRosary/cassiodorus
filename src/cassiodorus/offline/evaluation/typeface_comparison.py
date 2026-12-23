"""A rebuilt font held against a reference font: the typeface a book was set in, or the nearest revival of it.

    python -m cassiodorus.offline.evaluation.typeface_comparison REBUILT REFERENCE [--work WORK --style s0] [--picture
    OUT.png]

Both fonts are drawn at the same x-height (DRAWN_PX_PER_X_HEIGHT pixels), so every figure is a share of the x-height:

- proportions: capitals, ascenders and descenders;
- strokes: stems (the horizontal runs of ink half way up i, l, n, m, h and u), hairlines (the thinnest tenth of
  the letters' strokes, measured straight across) and their ratio;
- letter by letter, the outlines laid over each other where they agree best: the ink shared (IoU), how far our
  outline lies outside the reference's all round (weight: ink spread shows here), what is left of the distance
  between them once that is taken away (shape), and how far the reference's corners stick out of our ink beyond
  its weight (corner: rounded serifs show here);
- ink widths and side bearings, and the characters that are missing or look like another letter.

A gap between letters is one letter's right bearing plus the next one's left, so a scan gives only their sum: a
font whose left bearings are all larger and right ones smaller by the same amount sets the same lines. `gap` is
that sum; `lsb` and `rsb` alone mean little.

A revival is a redrawing, and a scan has ink spread, so neither is the truth. With --work, the prints of each letter
on the book's pages are held against both fonts too: where our font lies nearer to them than the reference does,
the difference between the fonts is not an error of ours."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from cassiodorus.shared.model import Book, Box, Page, load_book
from cassiodorus.stages.font_loop.average_shapes import (
    XHEIGHT_EM,
    XHEIGHT_LETTERS,
    _measure_paper_and_ink,
    _measure_line_xheights,
)

DRAWN_PX_PER_X_HEIGHT = 150  # pixels per x-height
# the canvas around a glyph's origin, in x-heights
CANVAS_LEFT_X_HEIGHTS, CANVAS_RIGHT_X_HEIGHTS, CANVAS_ABOVE_X_HEIGHTS, CANVAS_BELOW_X_HEIGHTS = 1.0, 3.2, 2.6, 1.3
ASCENDER_LETTERS, DESCENDER_LETTERS, CAPITAL_LETTERS = "bdhkl", "gpqy", "ABDEFHIKLMNPRTUVWZ"
STEM_LETTERS = "ilnmhu"
STEM_BAND_X_HEIGHTS = (0.35, 0.65)  # of the x-height: where stems are measured
MAX_SHIFT_X_HEIGHTS = 0.2  # x-heights either way two outlines are moved to agree
MIN_PARALLEL_COSINE = 0.8  # cosine between a stroke's two sides for its width to count
MIN_CORNER_TURN_DEG = 50.0  # degrees an outline turns within CORNER_STEP_PX pixels of a corner
CORNER_STEP_PX = 5
HAIRLINE_WIDTH_PERCENTILE = 10  # percentile of the stroke widths taken for the hairlines
MAX_PRINTS_PER_LETTER = 12  # prints of a letter measured in the scan, at most
MIN_PRINTS_PER_LETTER = 3
CUT_MARGIN_X_HEIGHTS = 0.05  # x-heights beside a print's cut still taken for its ink
MIN_PIECE_AREA_SHARE = 0.03  # pieces of a print smaller than this share of its largest are dirt
MIN_LETTER_IOU = 0.55  # a letter sharing less ink than this with the reference's...
MIN_RIVAL_IOU_LEAD = 0.1  # ... or this much more with another letter's


@dataclass
class LetterComparison:
    """One letter of ours against the reference's; lengths in x-heights, ours less the reference's."""

    label: str
    iou: float
    weight: float
    shape: float
    corner: float
    rise: float  # how far ours must drop to agree
    width: float  # ink width, as a ratio
    lsb: float
    rsb: float
    gap: float


@dataclass
class PrintedLetterComparison:
    """A letter's prints in the scan against our font and the reference: medians over the prints."""

    label: str
    prints: int
    ours: tuple[float, float, float]  # IoU, weight and shape, the font against the prints
    reference: tuple[float, float, float]


@dataclass
class FontReport:
    proportions: dict[str, tuple[float, ...]]  # name -> ours, the reference's, and for strokes the scan's
    letters: list[LetterComparison]
    missing: dict[str, int]  # characters the reference has and we lack -> how often the book's text has them
    doubtful: list[tuple[str, str]]  # letters that agree badly, and what they look more like ("" for nothing)
    printed: list[PrintedLetterComparison]


class Face:
    """A font file's glyphs, drawn at DRAWN_PX_PER_X_HEIGHT pixels per x-height."""

    def __init__(self, path: Path):
        font = TTFont(path, fontNumber=0)
        self.cmap = font.getBestCmap()
        self.glyphs = font.getGlyphSet()
        self.metrics = font["hmtx"].metrics
        self.upm = font["head"].unitsPerEm
        tops = [b[3] for ch in XHEIGHT_LETTERS if (b := self.bounds(ch))]
        if not tops:
            raise ValueError(f"{path}: no x-height letters")
        self.xheight = float(np.median(tops))  # in font units
        self.image_font = ImageFont.truetype(str(path), DRAWN_PX_PER_X_HEIGHT * self.upm / self.xheight,
                                             layout_engine=ImageFont.Layout.BASIC)
        self.masks: dict[str, np.ndarray] = {}

    def bounds(self, char: str) -> tuple[float, float, float, float] | None:
        """The glyph's ink box in font units, if it has ink."""
        glyph_name = self.cmap.get(ord(char))
        if glyph_name is None:
            return None
        pen = BoundsPen(self.glyphs)
        self.glyphs[glyph_name].draw(pen)
        return pen.bounds

    def measure_bearings(self, char: str) -> tuple[float, float, float]:
        """Left bearing, ink width and right bearing, in x-heights."""
        x0, _, x1, _ = self.bounds(char)
        advance = self.metrics[self.cmap[ord(char)]][0]
        return x0 / self.xheight, (x1 - x0) / self.xheight, (advance - x1) / self.xheight

    def mask(self, char: str) -> np.ndarray:
        """The glyph's ink on the canvas, its origin CANVAS_LEFT_X_HEIGHTS x-heights in and CANVAS_ABOVE_X_HEIGHTS
        x-heights down."""
        if char not in self.masks:
            image = Image.new("L", _compute_canvas_size(), 0)
            ImageDraw.Draw(image).text((CANVAS_LEFT_X_HEIGHTS * DRAWN_PX_PER_X_HEIGHT,
                                        CANVAS_ABOVE_X_HEIGHTS * DRAWN_PX_PER_X_HEIGHT), char, fill=255,
                                       font=self.image_font, anchor="ls")
            self.masks[char] = np.asarray(image) >= 128
        return self.masks[char]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--work", type=Path, help="the book's work folder: also hold both fonts against its scan")
    parser.add_argument("--style", default="s0", help="the rebuilt font's style in that book")
    parser.add_argument("--picture", type=Path, help="write a picture of the letters side by side")
    parser.add_argument("--letters", default="aegnoRstQ&", help="the letters in the picture")
    args = parser.parse_args(argv)
    print_report(compare_fonts(args.rebuilt, args.reference, args.work, args.style))
    if args.picture:
        draw_comparison(args.rebuilt, args.reference, args.letters, args.picture, args.work, args.style)


def print_report(report: FontReport) -> None:
    print("proportion         ours   reference" + ("   scan" if report.printed else ""))
    for name, values in report.proportions.items():
        print(f"{name:14s}" + "".join(f"{v:9.3f}" for v in values))
    print("\nletter    IoU  weight   shape  corner    rise  width     lsb     rsb     gap")
    for letter in report.letters:
        print(
            f"{letter.label:6s} {letter.iou:6.3f} {letter.weight:+7.3f} {letter.shape:7.3f} {letter.corner:+7.3f} {letter.rise:+7.3f} "
            f"{letter.width:6.3f} {letter.lsb:+7.3f} {letter.rsb:+7.3f} {letter.gap:+7.3f}"
        )
    if report.printed:
        print("\nin the scan   ours: IoU  weight  shape   reference: IoU  weight  shape")
        for printed_letter in report.printed:
            print(f"{printed_letter.label:4s} {printed_letter.prints:4d}      " + "       ".join(
                f"{iou:8.3f} {weight:+7.3f} {shape:6.3f}" for iou, weight, shape in (printed_letter.ours,
                                                                                     printed_letter.reference)))
    missing = [ch + (f" ({n} in the text)" if n else "") for ch, n in report.missing.items()]
    print("\nmissing:", " ".join(missing) or "none")
    print("doubtful:", " ".join(ch + (f" (like {other})" if other else "") for ch, other in report.doubtful) or "none")
    print("medians over the letters:", json.dumps({k: round(v, 3) for k, v in summarize_report(report).items()}))


def summarize_report(report: FontReport) -> dict[str, float]:
    """Medians over the letters (not the figures and points)."""
    letters = [x for x in report.letters if x.label.isalpha()]
    medians = {name: _compute_median(getattr(x, name) for x in letters)
               for name in ("iou", "weight", "shape", "corner", "rise", "width", "gap")}
    if report.printed:
        printed = [p for p in report.printed if p.label.isalpha()]
        for font_name in ("ours", "reference"):
            for i, name in enumerate(("iou", "weight", "shape")):
                medians[f"scan-{font_name}-{name}"] = _compute_median(getattr(p, font_name)[i] for p in printed)
    return medians


def compare_fonts(ours: Path, reference: Path, work: Path | None = None, style: str = "s0") -> FontReport:
    """Our rebuilt font against the reference; with the book's work folder, both against the scan's letters."""
    our_face, reference_face = Face(ours), Face(reference)
    wanted_chars = [chr(c) for c in sorted(reference_face.cmap) if c < 0x250 or c == 0x17F]
    wanted_chars = [ch for ch in wanted_chars if unicodedata.category(ch)[0] in "LNP" and reference_face.bounds(ch)]
    shared = "".join(ch for ch in wanted_chars if our_face.bounds(ch))
    missing = {ch: 0 for ch in wanted_chars if ch not in shared}
    letters = [_compare_letter(our_face, reference_face, ch) for ch in shared]
    our_proportions, their_proportions = _measure_proportions(our_face, shared), _measure_proportions(reference_face,
                                                                                                      shared)
    printed: list[PrintedLetterComparison] = []
    proportions = {name: (our_proportions[name], their_proportions[name]) for name in our_proportions}
    if work:
        book = _load_font_loop_book(work)
        counts = _count_characters(book, style)
        missing = {ch: counts[ch] for ch in missing if counts[ch]}
        prints = _sample_prints(work, book, style, our_face)
        printed = _compare_prints(prints, our_face, reference_face, shared)
        for name in ("stem", "hairline", "stem/hairline"):
            scan_strokes = [_measure_strokes({ch: masks[k % len(masks)] for ch, masks in prints.items()
                                              if ch in shared})
                            for k in range(5)]
            proportions[name] += (_compute_median(s[name] for s in scan_strokes),)
    return FontReport(proportions, letters, missing, _find_doubtful_letters(our_face, reference_face, letters), printed)


def draw_comparison(ours: Path, reference: Path, letters: str, picture: Path, work: Path | None = None,
                    style: str = "s0") -> None:
    """A picture of the letters, large: a print from the scan (with a work folder), ours, the reference's, and ours
    laid over it (red: only ours; blue: only the reference's)."""
    our_face, reference_face = Face(ours), Face(reference)
    prints = _sample_prints(work, _load_font_loop_book(work), style, our_face) if work else {}
    height, columns = _compute_canvas_size()[1], []
    for char in letters:
        if our_face.bounds(char) is None or reference_face.bounds(char) is None:
            continue
        our_mask, their_mask = our_face.mask(char), reference_face.mask(char)
        ink_columns = [np.where(m.any(axis=0))[0] for m in (our_mask, their_mask)]
        start_shift = int(round((ink_columns[1][0] + ink_columns[1][-1] - ink_columns[0][0] - ink_columns[0][-1]) / 2))
        dx, dy, _ = _find_best_shift(_shift_mask(our_mask, start_shift, 0), their_mask)
        our_mask = _shift_mask(our_mask, start_shift + dx, dy)
        cells = [np.where(m[..., None], 0, 255).astype(np.uint8).repeat(3, axis=2) for m in (our_mask, their_mask)]
        overlay = np.full((*our_mask.shape, 3), 255, np.uint8)
        overlay[our_mask & their_mask], overlay[our_mask & ~their_mask], overlay[their_mask & ~our_mask] = (
            150,
            (40, 40, 220),
            (220, 90, 30),
        )
        cells.append(overlay)
        if work:
            print_mask = prints[char][len(prints[char]) // 2] if prints.get(char) else np.zeros_like(our_mask)
            cells.insert(0, np.where(print_mask[..., None], 0, 255).astype(np.uint8).repeat(3, axis=2))
        cell_columns = [np.where((c < 255).any(axis=(0, 2)))[0] for c in cells]
        crop_left = max(min(i[0] for i in cell_columns if i.size) - 15, 0)
        crop_right = max(i[-1] for i in cell_columns if i.size) + 15
        columns.append(np.vstack([c[:, crop_left:crop_right] for c in cells]))
    sheet = np.hstack(columns)
    for row in range(height, sheet.shape[0], height):
        sheet[row - 1:row + 1] = 180
    cv2.imwrite(str(picture), sheet)


def _compare_letter(ours: Face, reference: Face, char: str) -> LetterComparison:
    (our_left, our_width, our_right), (their_left, their_width,
                                       their_right) = ours.measure_bearings(char), reference.measure_bearings(char)
    return LetterComparison(char, *_measure_agreement(ours.mask(char), reference.mask(char)),
                            our_width / max(their_width, 1e-6), our_left - their_left, our_right - their_right,
                            our_left + our_right - their_left - their_right)


def _measure_proportions(face: Face, shared: str) -> dict[str, float]:
    def measure_height(letters: str, side: int) -> float:
        return _compute_median(face.bounds(ch)[side] / face.xheight for ch in letters if ch in shared)

    return {"capitals": measure_height(CAPITAL_LETTERS, 3), "ascenders": measure_height(ASCENDER_LETTERS, 3),
            "descenders": measure_height(DESCENDER_LETTERS, 1),
            **_measure_strokes({ch: face.mask(ch) for ch in shared})}


def _measure_strokes(masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Stem, hairline and their ratio, medians over the letters."""
    stem = _compute_median(_measure_stem(masks[ch]) for ch in STEM_LETTERS if ch in masks)
    thin_widths = [np.percentile(w, HAIRLINE_WIDTH_PERCENTILE) for ch, m in masks.items() if ch.isalpha()
                   and (w := _measure_stroke_widths(m)).size]
    hairline = _compute_median(thin_widths)
    return {"stem": stem, "hairline": hairline, "stem/hairline": stem / hairline if hairline else float("nan")}


def _measure_stroke_widths(mask: np.ndarray) -> np.ndarray:
    """The ink's width straight across from points along its outline, where the far side runs alongside."""
    distance = cv2.GaussianBlur(_measure_signed_distance(mask).astype(np.float32), (0, 0), 2.0)
    gradient_x, gradient_y = cv2.Sobel(distance, cv2.CV_32F, 1, 0), cv2.Sobel(distance, cv2.CV_32F, 0, 1)
    contours = _trace_outlines(mask)
    if not contours:
        return np.empty(0)
    points = np.concatenate(contours)[::3]
    normals = np.stack([_sample_at(gradient_x, points), _sample_at(gradient_y, points)], 1)  # out of the ink
    lengths = np.linalg.norm(normals, axis=1)
    points, normals = points[lengths > 0], normals[lengths > 0] / lengths[lengths > 0, None]
    steps = np.arange(1, DRAWN_PX_PER_X_HEIGHT, dtype=np.float32)
    samples = points[:, None, :] - normals[:, None, :] * steps[None, :, None]
    is_inside = _sample_at(mask, samples.reshape(-1, 2)).reshape(len(points), -1)
    exit_steps = np.where(is_inside.all(axis=1), -1, np.argmin(is_inside, axis=1))
    is_kept = exit_steps > 0
    exit_points = samples[np.arange(len(points)), np.maximum(exit_steps, 0)]
    exit_normals = np.stack([_sample_at(gradient_x, exit_points), _sample_at(gradient_y, exit_points)], 1)
    exit_normals /= np.maximum(np.linalg.norm(exit_normals, axis=1, keepdims=True), 1e-6)
    is_kept &= (exit_normals * normals).sum(axis=1) < -MIN_PARALLEL_COSINE
    return (exit_steps[is_kept] + 1) / DRAWN_PX_PER_X_HEIGHT


def _compare_prints(prints: dict[str, list[np.ndarray]], ours: Face, reference: Face,
                    shared: str) -> list[PrintedLetterComparison]:
    def measure_against(face: Face, label: str) -> tuple[float, float, float]:
        rows = [_measure_agreement(face.mask(label), mask)[:3] for mask in prints[label]]
        return tuple(np.median(np.array(rows), axis=0).tolist())

    return [PrintedLetterComparison(ch, len(prints[ch]), measure_against(ours, ch), measure_against(reference, ch))
            for ch in shared if prints.get(ch)]


def _find_doubtful_letters(ours: Face, reference: Face, letters: list[LetterComparison]) -> list[tuple[str, str]]:
    """Letters of ours that agree badly with the reference's, with the letter they agree with better, if any."""
    doubtful = []
    alphabet = [letter.label for letter in letters if letter.label.isalnum()]
    for letter in letters:
        if letter.iou >= MIN_LETTER_IOU or not letter.label.isalnum():
            continue
        rivals = [(_measure_agreement(ours.mask(letter.label), reference.mask(ch))[0], ch) for ch in alphabet
                  if ch != letter.label]
        best_rival = max(rivals, default=(0.0, ""))
        doubtful.append((letter.label, best_rival[1] if best_rival[0] > letter.iou + MIN_RIVAL_IOU_LEAD else ""))
    return doubtful


def _measure_agreement(ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float, float, float, float]:
    """IoU, weight, shape, corner and rise of two inks (see Letter), laid over each other where they agree best.
    The ink's centres are brought together first."""
    if not ours.any() or not theirs.any():
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ink_columns = [np.where(m.any(axis=0))[0] for m in (ours, theirs)]
    start_shift = int(round((ink_columns[1][0] + ink_columns[1][-1] - ink_columns[0][0] - ink_columns[0][-1]) / 2))
    dx, dy, iou = _find_best_shift(_shift_mask(ours, start_shift, 0), theirs)
    ours = _shift_mask(ours, start_shift + dx, dy)
    from_theirs, from_ours = _measure_signed_distance(theirs), _measure_signed_distance(ours)
    outlines = _trace_outlines(ours), _trace_outlines(theirs)
    if not all(outlines):
        return iou, 0.0, 0.0, 0.0, dy / DRAWN_PX_PER_X_HEIGHT
    # an outline runs through the middles of the ink's outermost pixels, half a pixel inside its edge
    our_distances, their_distances = 0.5 + _sample_at(from_theirs, np.concatenate(outlines[0])), -0.5 - _sample_at(
        from_ours, np.concatenate(outlines[1])
    )
    weight = (our_distances.mean() + their_distances.mean()) / 2
    shape = np.sqrt((np.square(our_distances - weight).mean() + np.square(their_distances - weight).mean()) / 2)
    corners = _find_corners(theirs)
    corner = 0.5 + float(np.median(_sample_at(from_ours, corners))) + weight if len(corners) else 0.0
    return (
        iou,
        weight / DRAWN_PX_PER_X_HEIGHT,
        float(shape) / DRAWN_PX_PER_X_HEIGHT,
        corner / DRAWN_PX_PER_X_HEIGHT,
        dy / DRAWN_PX_PER_X_HEIGHT,
    )


def _find_corners(mask: np.ndarray) -> np.ndarray:
    """The outline's sharp corners that stick out of the ink, as (n, 2) x, y."""
    corners = []
    for contour in _trace_outlines(mask):
        before = contour - np.roll(contour, CORNER_STEP_PX, axis=0)
        after = np.roll(contour, -CORNER_STEP_PX, axis=0) - contour
        turns_deg = np.degrees(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                                          (before * after).sum(axis=1)))
        midpoints = (np.roll(contour, CORNER_STEP_PX, axis=0) + np.roll(contour, -CORNER_STEP_PX, axis=0)) / 2
        turns_deg = np.where(_sample_at(mask, midpoints), np.abs(turns_deg),
                             0.0)  # ink between the two sides: it sticks out
        for i in np.argsort(-turns_deg):
            if turns_deg[i] < MIN_CORNER_TURN_DEG:
                break
            if all(np.abs(contour[i] - p).max() > 2 * CORNER_STEP_PX for p in corners):
                corners.append(contour[i])
    return np.array(corners, np.float32).reshape(-1, 2)


def _sample_prints(work: Path, book: Book, style: str, ours: Face) -> dict[str, list[np.ndarray]]:
    """Up to MAX_PRINTS_PER_LETTER prints of each letter, spread evenly over the book, as masks like a font's: at the
    size stage 7 sets our font, whose own letters may be a little taller or shorter than the x-height it aims at."""
    scale = ours.xheight / (XHEIGHT_EM * ours.upm)
    placed_prints = _collect_placed_prints(book, style)
    by_page = defaultdict(list)
    for label, prints in placed_prints.items():
        if len(prints) >= MIN_PRINTS_PER_LETTER:
            for i in np.unique(np.linspace(0, len(prints) - 1, min(MAX_PRINTS_PER_LETTER, len(prints))).astype(int)):
                by_page[prints[i][0].images.gray].append((label, *prints[i][1:]))
    masks = defaultdict(list)
    for image_path, prints in by_page.items():
        gray = cv2.imread(str(work / image_path), cv2.IMREAD_GRAYSCALE)
        for label, line, box, origin, baseline, xheight in prints:
            masks[label].append(_extract_print_mask(gray, _measure_paper_and_ink(gray, line), box, origin, baseline,
                                                    xheight * scale))
    return masks


def _collect_placed_prints(book: Book, style: str) -> dict[str, list[tuple[Page, Box, Box, float, float, float]]]:
    """Every print of the style the font builder placed, by letter: its page, line, cut, origin, baseline, x-height."""
    xheights = _measure_line_xheights(book)
    prints = defaultdict(list)
    for page in book.pages:
        for region in page.regions:
            for line in region.lines:
                for word in line.words:
                    if word.style_id not in (None, style):
                        continue
                    for glyph_idx, glyph in enumerate(word.glyphs):
                        is_joined = glyph_idx + 1 < len(word.glyphs) and word.glyphs[glyph_idx + 1].origin is None
                        label = unicodedata.normalize("NFC", glyph.text)
                        if None in (glyph.origin, glyph.baseline) or glyph.variant or is_joined or len(label) != 1:
                            continue
                        prints[label].append((page, line.box, glyph.box, glyph.origin, glyph.baseline,
                                              xheights[id(line)]))
    return prints


def _extract_print_mask(gray: np.ndarray, levels: tuple[float, float], box: Box, origin: float, baseline: float,
                        xheight: float ) -> np.ndarray:
    """A print's ink on the canvas (half way between its line's paper and ink), its origin and baseline where a
    font's are, without what lies beyond its cut."""
    pixel_scale = xheight / DRAWN_PX_PER_X_HEIGHT  # page pixels per canvas pixel
    matrix = np.array([[pixel_scale, 0, origin - CANVAS_LEFT_X_HEIGHTS * xheight + 0.5 * pixel_scale - 0.5],
                       [0, pixel_scale, baseline - CANVAS_ABOVE_X_HEIGHTS * xheight + 0.5 * pixel_scale - 0.5]])
    drawn = cv2.warpAffine(gray, matrix, _compute_canvas_size(), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    ink = drawn < sum(levels) / 2
    ink_left = int((box.x - origin) / pixel_scale + (CANVAS_LEFT_X_HEIGHTS - CUT_MARGIN_X_HEIGHTS)
                   * DRAWN_PX_PER_X_HEIGHT)
    ink_right = int((box.right - origin) / pixel_scale + (CANVAS_LEFT_X_HEIGHTS + CUT_MARGIN_X_HEIGHTS)
                    * DRAWN_PX_PER_X_HEIGHT)
    ink[:, :max(ink_left, 0)] = False
    ink[:, max(ink_right, 0):] = False
    piece_count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    top, bottom = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]
    areas = stats[:, cv2.CC_STAT_AREA]
    is_kept = (top > 0) & (bottom < ink.shape[0]) & (areas >= MIN_PIECE_AREA_SHARE * areas[1:].max(initial=0))
    is_kept[0] = False
    return is_kept[labels]


def _find_best_shift(ours: np.ndarray, theirs: np.ndarray) -> tuple[int, int, float]:
    """Pixels right and down that lay ours over theirs with the most ink shared, and the IoU there."""
    max_shift = int(MAX_SHIFT_X_HEIGHTS * DRAWN_PX_PER_X_HEIGHT)
    padded = cv2.copyMakeBorder(theirs.astype(np.float32), max_shift, max_shift, max_shift, max_shift,
                                cv2.BORDER_CONSTANT, value=0)
    shared = cv2.matchTemplate(padded, ours.astype(np.float32), cv2.TM_CCORR)
    _, most_shared, _, (x, y) = cv2.minMaxLoc(shared)
    return x - max_shift, y - max_shift, float(most_shared / max(ours.sum() + theirs.sum() - most_shared, 1))


def _compute_median(values) -> float:
    kept = [v for v in values if v is not None]
    return float(np.median(kept)) if kept else float("nan")


def _measure_stem(mask: np.ndarray) -> float | None:
    """The median horizontal run of ink half way up the x-height."""
    band = mask[int((CANVAS_ABOVE_X_HEIGHTS - STEM_BAND_X_HEIGHTS[1])
                    * DRAWN_PX_PER_X_HEIGHT):int((CANVAS_ABOVE_X_HEIGHTS - STEM_BAND_X_HEIGHTS[0])
                                                 * DRAWN_PX_PER_X_HEIGHT)].astype(np.int8)
    edges = np.diff(np.pad(band, ((0, 0), (1, 1))), axis=1)
    runs = np.where(edges == -1)[1] - np.where(edges == 1)[1]
    return float(np.median(runs)) / DRAWN_PX_PER_X_HEIGHT if runs.size else None


def _count_characters(book: Book, style: str) -> Counter[str]:
    """How often the text read in this style has each character."""
    return Counter(ch for page in book.pages for region in page.regions for line in region.lines for word in line.words
                   if word.style_id in (None, style) for ch in unicodedata.normalize("NFC", word.text))


def _measure_signed_distance(mask: np.ndarray) -> np.ndarray:
    """Pixels from the ink's edge: positive on paper, negative in ink."""
    ink = mask.astype(np.uint8)
    outside = cv2.distanceTransform(1 - ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    inside = cv2.distanceTransform(ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.where(mask, 0.5 - inside, outside - 0.5)


def _trace_outlines(mask: np.ndarray) -> list[np.ndarray]:
    """The mask's contours as (n, 2) arrays of x, y, ink on the same side of every one."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float32) for c in contours if len(c) >= 4 * CORNER_STEP_PX]


def _sample_at(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(points[:, 0]).astype(int), 0, field.shape[1] - 1)
    y = np.clip(np.rint(points[:, 1]).astype(int), 0, field.shape[0] - 1)
    return field[y, x]


def _compute_canvas_size() -> tuple[int, int]:
    return int((CANVAS_LEFT_X_HEIGHTS + CANVAS_RIGHT_X_HEIGHTS)
               * DRAWN_PX_PER_X_HEIGHT), int((CANVAS_ABOVE_X_HEIGHTS + CANVAS_BELOW_X_HEIGHTS) * DRAWN_PX_PER_X_HEIGHT)


def _load_font_loop_book(work: Path) -> Book:
    return load_book(work / "stages/04-font_loop/book.json")


def _shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask.astype(np.uint8), matrix, mask.shape[::-1], flags=cv2.INTER_NEAREST) > 0


if __name__ == "__main__":
    main()
