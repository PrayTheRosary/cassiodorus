"""A rebuilt font held against a reference font: the typeface a book was set in, or the nearest revival of it.

    python -m cassiodorus.offline.evaluation.typeface_comparison REBUILT REFERENCE [--work WORK --style s0] [--picture OUT.png]

Both fonts are drawn at the same x-height (XH pixels), so every figure is a share of the x-height:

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
from cassiodorus.stages.font_loop.average_shapes import XHEIGHT_EM, XHEIGHT_LETTERS, _darkness, _line_xheights

XH = 150  # pixels per x-height
LEFT, RIGHT, ABOVE, BELOW = 1.0, 3.2, 2.6, 1.3  # the canvas around a glyph's origin, in x-heights
ASCENDERS, DESCENDERS, CAPITALS = "bdhkl", "gpqy", "ABDEFHIKLMNPRTUVWZ"
STEMS = "ilnmhu"
STEM_BAND = (0.35, 0.65)  # of the x-height: where stems are measured
REACH = 0.2  # x-heights either way two outlines are moved to agree
PARALLEL = 0.8  # cosine between a stroke's two sides for its width to count
CORNER = 50.0  # degrees an outline turns within CORNER_STEP pixels of a corner
CORNER_STEP = 5
THINNEST = 10  # percentile of the stroke widths taken for the hairlines
PRINTS = 12  # prints of a letter measured in the scan, at most
MIN_PRINTS = 3
CUT_MARGIN = 0.05  # x-heights beside a print's cut still taken for its ink
SPECK = 0.03  # pieces of a print smaller than this share of its largest are dirt
LOOKS_WRONG = 0.55  # a letter sharing less ink than this with the reference's...
CONFUSED_BY = 0.1  # ... or this much more with another letter's


@dataclass
class Letter:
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
class PrintedLetter:
    """A letter's prints in the scan against our font and the reference: medians over the prints."""

    label: str
    prints: int
    ours: tuple[float, float, float]  # IoU, weight and shape, the font against the prints
    reference: tuple[float, float, float]


@dataclass
class Report:
    proportions: dict[str, tuple[float, ...]]  # name -> ours, the reference's, and for strokes the scan's
    letters: list[Letter]
    missing: dict[str, int]  # characters the reference has and we lack -> how often the book's text has them
    doubtful: list[tuple[str, str]]  # letters that agree badly, and what they look more like ("" for nothing)
    printed: list[PrintedLetter]


class Face:
    """A font file's glyphs, drawn at XH pixels per x-height."""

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
        self.pil = ImageFont.truetype(str(path), XH * self.upm / self.xheight,
                                      layout_engine=ImageFont.Layout.BASIC)
        self.masks: dict[str, np.ndarray] = {}

    def bounds(self, ch: str) -> tuple[float, float, float, float] | None:
        """The glyph's ink box in font units, if it has ink."""
        name = self.cmap.get(ord(ch))
        if name is None:
            return None
        pen = BoundsPen(self.glyphs)
        self.glyphs[name].draw(pen)
        return pen.bounds

    def bearings(self, ch: str) -> tuple[float, float, float]:
        """Left bearing, ink width and right bearing, in x-heights."""
        x0, _, x1, _ = self.bounds(ch)
        advance = self.metrics[self.cmap[ord(ch)]][0]
        return x0 / self.xheight, (x1 - x0) / self.xheight, (advance - x1) / self.xheight

    def mask(self, ch: str) -> np.ndarray:
        """The glyph's ink on the canvas, its origin LEFT x-heights in and ABOVE x-heights down."""
        if ch not in self.masks:
            image = Image.new("L", _canvas_size(), 0)
            ImageDraw.Draw(image).text((LEFT * XH, ABOVE * XH), ch, fill=255, font=self.pil, anchor="ls")
            self.masks[ch] = np.asarray(image) >= 128
        return self.masks[ch]


def _canvas_size() -> tuple[int, int]:
    return int((LEFT + RIGHT) * XH), int((ABOVE + BELOW) * XH)


def _outline(mask: np.ndarray) -> list[np.ndarray]:
    """The mask's contours as (n, 2) arrays of x, y, ink on the same side of every one."""
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float32) for c in found if len(c) >= 4 * CORNER_STEP]


def _signed_distance(mask: np.ndarray) -> np.ndarray:
    """Pixels from the ink's edge: positive on paper, negative in ink."""
    ink = mask.astype(np.uint8)
    out = cv2.distanceTransform(1 - ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    inside = cv2.distanceTransform(ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.where(mask, 0.5 - inside, out - 0.5)


def _at(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(points[:, 0]).astype(int), 0, field.shape[1] - 1)
    y = np.clip(np.rint(points[:, 1]).astype(int), 0, field.shape[0] - 1)
    return field[y, x]


def _stroke_widths(mask: np.ndarray) -> np.ndarray:
    """The ink's width straight across from points along its outline, where the far side runs alongside."""
    distance = cv2.GaussianBlur(_signed_distance(mask).astype(np.float32), (0, 0), 2.0)
    gx, gy = cv2.Sobel(distance, cv2.CV_32F, 1, 0), cv2.Sobel(distance, cv2.CV_32F, 0, 1)
    contours = _outline(mask)
    if not contours:
        return np.empty(0)
    points = np.concatenate(contours)[::3]
    normal = np.stack([_at(gx, points), _at(gy, points)], 1)  # out of the ink
    length = np.linalg.norm(normal, axis=1)
    points, normal = points[length > 0], normal[length > 0] / length[length > 0, None]
    steps = np.arange(1, XH, dtype=np.float32)
    along = points[:, None, :] - normal[:, None, :] * steps[None, :, None]
    inside = _at(mask, along.reshape(-1, 2)).reshape(len(points), -1)
    leaves = np.where(inside.all(axis=1), -1, np.argmin(inside, axis=1))
    kept = leaves > 0
    ends = along[np.arange(len(points)), np.maximum(leaves, 0)]
    far = np.stack([_at(gx, ends), _at(gy, ends)], 1)
    far /= np.maximum(np.linalg.norm(far, axis=1, keepdims=True), 1e-6)
    kept &= (far * normal).sum(axis=1) < -PARALLEL
    return (leaves[kept] + 1) / XH


def _stem(mask: np.ndarray) -> float | None:
    """The median horizontal run of ink half way up the x-height."""
    band = mask[int((ABOVE - STEM_BAND[1]) * XH):int((ABOVE - STEM_BAND[0]) * XH)].astype(np.int8)
    edges = np.diff(np.pad(band, ((0, 0), (1, 1))), axis=1)
    runs = np.where(edges == -1)[1] - np.where(edges == 1)[1]
    return float(np.median(runs)) / XH if runs.size else None


def _corners(mask: np.ndarray) -> np.ndarray:
    """The outline's sharp corners that stick out of the ink, as (n, 2) x, y."""
    found = []
    for contour in _outline(mask):
        before = contour - np.roll(contour, CORNER_STEP, axis=0)
        after = np.roll(contour, -CORNER_STEP, axis=0) - contour
        turn = np.degrees(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                                     (before * after).sum(axis=1)))
        middle = (np.roll(contour, CORNER_STEP, axis=0) + np.roll(contour, -CORNER_STEP, axis=0)) / 2
        turn = np.where(_at(mask, middle), np.abs(turn), 0.0)  # ink between the two sides: it sticks out
        for i in np.argsort(-turn):
            if turn[i] < CORNER:
                break
            if all(np.abs(contour[i] - p).max() > 2 * CORNER_STEP for p in found):
                found.append(contour[i])
    return np.array(found, np.float32).reshape(-1, 2)


def _moved(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask.astype(np.uint8), m, mask.shape[::-1], flags=cv2.INTER_NEAREST) > 0


def _best_move(ours: np.ndarray, theirs: np.ndarray) -> tuple[int, int, float]:
    """Pixels right and down that lay ours over theirs with the most ink shared, and the IoU there."""
    reach = int(REACH * XH)
    padded = cv2.copyMakeBorder(theirs.astype(np.float32), reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0)
    shared = cv2.matchTemplate(padded, ours.astype(np.float32), cv2.TM_CCORR)
    _, most, _, (x, y) = cv2.minMaxLoc(shared)
    return x - reach, y - reach, float(most / max(ours.sum() + theirs.sum() - most, 1))


def _agreement(ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float, float, float, float]:
    """IoU, weight, shape, corner and rise of two inks (see Letter), laid over each other where they agree best.
    The ink's centres are brought together first."""
    if not ours.any() or not theirs.any():
        return 0.0, 0.0, 0.0, 0.0, 0.0
    middles = [np.where(m.any(axis=0))[0] for m in (ours, theirs)]
    start = int(round((middles[1][0] + middles[1][-1] - middles[0][0] - middles[0][-1]) / 2))
    dx, dy, iou = _best_move(_moved(ours, start, 0), theirs)
    ours = _moved(ours, start + dx, dy)
    from_theirs, from_ours = _signed_distance(theirs), _signed_distance(ours)
    lines = _outline(ours), _outline(theirs)
    if not all(lines):
        return iou, 0.0, 0.0, 0.0, dy / XH
    # an outline runs through the middles of the ink's outermost pixels, half a pixel inside its edge
    out, back = 0.5 + _at(from_theirs, np.concatenate(lines[0])), -0.5 - _at(from_ours, np.concatenate(lines[1]))
    weight = (out.mean() + back.mean()) / 2
    shape = np.sqrt((np.square(out - weight).mean() + np.square(back - weight).mean()) / 2)
    corners = _corners(theirs)
    corner = 0.5 + float(np.median(_at(from_ours, corners))) + weight if len(corners) else 0.0
    return iou, weight / XH, float(shape) / XH, corner / XH, dy / XH


def _median(values) -> float:
    kept = [v for v in values if v is not None]
    return float(np.median(kept)) if kept else float("nan")


def _strokes(masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Stem, hairline and their ratio, medians over the letters."""
    stem = _median(_stem(masks[ch]) for ch in STEMS if ch in masks)
    thin = [np.percentile(w, THINNEST) for ch, m in masks.items() if ch.isalpha() and (w := _stroke_widths(m)).size]
    hairline = _median(thin)
    return {"stem": stem, "hairline": hairline, "stem/hairline": stem / hairline if hairline else float("nan")}


def _proportions(face: Face, shared: str) -> dict[str, float]:
    def height(letters: str, side: int) -> float:
        return _median(face.bounds(ch)[side] / face.xheight for ch in letters if ch in shared)

    return {"capitals": height(CAPITALS, 3), "ascenders": height(ASCENDERS, 3), "descenders": height(DESCENDERS, 1),
            **_strokes({ch: face.mask(ch) for ch in shared})}


def _letter(ours: Face, reference: Face, ch: str) -> Letter:
    (l0, w0, r0), (l1, w1, r1) = ours.bearings(ch), reference.bearings(ch)
    return Letter(ch, *_agreement(ours.mask(ch), reference.mask(ch)), w0 / max(w1, 1e-6), l0 - l1, r0 - r1,
                  l0 + r0 - l1 - r1)


def _doubtful(ours: Face, reference: Face, letters: list[Letter]) -> list[tuple[str, str]]:
    """Letters of ours that agree badly with the reference's, with the letter they agree with better, if any."""
    out = []
    alphabet = [letter.label for letter in letters if letter.label.isalnum()]
    for letter in letters:
        if letter.iou >= LOOKS_WRONG or not letter.label.isalnum():
            continue
        rivals = [(_agreement(ours.mask(letter.label), reference.mask(ch))[0], ch) for ch in alphabet
                  if ch != letter.label]
        best = max(rivals, default=(0.0, ""))
        out.append((letter.label, best[1] if best[0] > letter.iou + CONFUSED_BY else ""))
    return out


def _print_mask(gray: np.ndarray, levels: tuple[float, float], box: Box, origin: float, baseline: float, xh: float
                ) -> np.ndarray:
    """A print's ink on the canvas (half way between its line's paper and ink), its origin and baseline where a
    font's are, without what lies beyond its cut."""
    s = xh / XH  # page pixels per canvas pixel
    m = np.array([[s, 0, origin - LEFT * xh + 0.5 * s - 0.5], [0, s, baseline - ABOVE * xh + 0.5 * s - 0.5]])
    drawn = cv2.warpAffine(gray, m, _canvas_size(), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    ink = drawn < sum(levels) / 2
    lo = int((box.x - origin) / s + (LEFT - CUT_MARGIN) * XH)
    hi = int((box.right - origin) / s + (LEFT + CUT_MARGIN) * XH)
    ink[:, :max(lo, 0)] = False
    ink[:, max(hi, 0):] = False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    top, bottom = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (top > 0) & (bottom < ink.shape[0]) & (area >= SPECK * area[1:].max(initial=0))
    keep[0] = False
    return keep[labels]


def _placed(book: Book, style: str) -> dict[str, list[tuple[Page, Box, Box, float, float, float]]]:
    """Every print of the style the font builder placed, by letter: its page, line, cut, origin, baseline, x-height."""
    heights = _line_xheights(book)
    out = defaultdict(list)
    for page in book.pages:
        for region in page.regions:
            for line in region.lines:
                for word in line.words:
                    if word.style_id not in (None, style):
                        continue
                    for i, g in enumerate(word.glyphs):
                        joined = i + 1 < len(word.glyphs) and word.glyphs[i + 1].origin is None
                        label = unicodedata.normalize("NFC", g.text)
                        if None in (g.origin, g.baseline) or g.variant or joined or len(label) != 1:
                            continue
                        out[label].append((page, line.box, g.box, g.origin, g.baseline, heights[id(line)]))
    return out


def _counts(book: Book, style: str) -> Counter[str]:
    """How often the text read in this style has each character."""
    return Counter(ch for page in book.pages for region in page.regions for line in region.lines for word in line.words
                   if word.style_id in (None, style) for ch in unicodedata.normalize("NFC", word.text))


def _sample(work: Path, book: Book, style: str, ours: Face) -> dict[str, list[np.ndarray]]:
    """Up to PRINTS prints of each letter, spread evenly over the book, as masks like a font's: at the size
    stage 7 sets our font, whose own letters may be a little taller or shorter than the x-height it aims at."""
    scale = ours.xheight / (XHEIGHT_EM * ours.upm)
    placed = _placed(book, style)
    by_page = defaultdict(list)
    for label, prints in placed.items():
        if len(prints) >= MIN_PRINTS:
            for i in np.unique(np.linspace(0, len(prints) - 1, min(PRINTS, len(prints))).astype(int)):
                by_page[prints[i][0].images.gray].append((label, *prints[i][1:]))
    out = defaultdict(list)
    for image, prints in by_page.items():
        gray = cv2.imread(str(work / image), cv2.IMREAD_GRAYSCALE)
        for label, line, box, origin, baseline, xh in prints:
            out[label].append(_print_mask(gray, _darkness(gray, line), box, origin, baseline, xh * scale))
    return out


def _load(work: Path) -> Book:
    return load_book(work / "stages/04-font_loop/book.json")


def _printed(prints: dict[str, list[np.ndarray]], ours: Face, reference: Face, shared: str) -> list[PrintedLetter]:
    def against(face: Face, label: str) -> tuple[float, float, float]:
        rows = [_agreement(face.mask(label), mask)[:3] for mask in prints[label]]
        return tuple(np.median(np.array(rows), axis=0).tolist())

    return [PrintedLetter(ch, len(prints[ch]), against(ours, ch), against(reference, ch))
            for ch in shared if prints.get(ch)]


def draw(ours: Path, reference: Path, letters: str, out: Path, work: Path | None = None, style: str = "s0") -> None:
    """A picture of the letters, large: a print from the scan (with a work folder), ours, the reference's, and ours
    laid over it (red: only ours; blue: only the reference's)."""
    a, b = Face(ours), Face(reference)
    prints = _sample(work, _load(work), style, a) if work else {}
    height, columns = _canvas_size()[1], []
    for ch in letters:
        if a.bounds(ch) is None or b.bounds(ch) is None:
            continue
        mine, theirs = a.mask(ch), b.mask(ch)
        middles = [np.where(m.any(axis=0))[0] for m in (mine, theirs)]
        start = int(round((middles[1][0] + middles[1][-1] - middles[0][0] - middles[0][-1]) / 2))
        dx, dy, _ = _best_move(_moved(mine, start, 0), theirs)
        mine = _moved(mine, start + dx, dy)
        cells = [np.where(m[..., None], 0, 255).astype(np.uint8).repeat(3, axis=2) for m in (mine, theirs)]
        overlay = np.full((*mine.shape, 3), 255, np.uint8)
        overlay[mine & theirs], overlay[mine & ~theirs], overlay[theirs & ~mine] = 150, (40, 40, 220), (220, 90, 30)
        cells.append(overlay)
        if work:
            mask = prints[ch][len(prints[ch]) // 2] if prints.get(ch) else np.zeros_like(mine)
            cells.insert(0, np.where(mask[..., None], 0, 255).astype(np.uint8).repeat(3, axis=2))
        inks = [np.where((c < 255).any(axis=(0, 2)))[0] for c in cells]
        lo = max(min(i[0] for i in inks if i.size) - 15, 0)
        hi = max(i[-1] for i in inks if i.size) + 15
        columns.append(np.vstack([c[:, lo:hi] for c in cells]))
    sheet = np.hstack(columns)
    for row in range(height, sheet.shape[0], height):
        sheet[row - 1:row + 1] = 180
    cv2.imwrite(str(out), sheet)


def compare_fonts(ours: Path, reference: Path, work: Path | None = None, style: str = "s0") -> Report:
    """Our rebuilt font against the reference; with the book's work folder, both against the scan's letters."""
    a, b = Face(ours), Face(reference)
    wanted = [chr(c) for c in sorted(b.cmap) if c < 0x250 or c == 0x17F]
    wanted = [ch for ch in wanted if unicodedata.category(ch)[0] in "LNP" and b.bounds(ch)]
    shared = "".join(ch for ch in wanted if a.bounds(ch))
    missing = {ch: 0 for ch in wanted if ch not in shared}
    letters = [_letter(a, b, ch) for ch in shared]
    mine, theirs = _proportions(a, shared), _proportions(b, shared)
    printed: list[PrintedLetter] = []
    proportions = {name: (mine[name], theirs[name]) for name in mine}
    if work:
        book = _load(work)
        counts = _counts(book, style)
        missing = {ch: counts[ch] for ch in missing if counts[ch]}
        prints = _sample(work, book, style, a)
        printed = _printed(prints, a, b, shared)
        for name in ("stem", "hairline", "stem/hairline"):
            scan = [_strokes({ch: masks[k % len(masks)] for ch, masks in prints.items() if ch in shared})
                    for k in range(5)]
            proportions[name] += (_median(s[name] for s in scan),)
    return Report(proportions, letters, missing, _doubtful(a, b, letters), printed)


def summary(report: Report) -> dict[str, float]:
    """Medians over the letters (not the figures and points)."""
    letters = [x for x in report.letters if x.label.isalpha()]
    out = {name: _median(getattr(x, name) for x in letters)
           for name in ("iou", "weight", "shape", "corner", "rise", "width", "gap")}
    if report.printed:
        printed = [p for p in report.printed if p.label.isalpha()]
        for who in ("ours", "reference"):
            for i, name in enumerate(("iou", "weight", "shape")):
                out[f"scan-{who}-{name}"] = _median(getattr(p, who)[i] for p in printed)
    return out


def print_report(report: Report) -> None:
    print("proportion         ours   reference" + ("   scan" if report.printed else ""))
    for name, values in report.proportions.items():
        print(f"{name:14s}" + "".join(f"{v:9.3f}" for v in values))
    print("\nletter    IoU  weight   shape  corner    rise  width     lsb     rsb     gap")
    for x in report.letters:
        print(f"{x.label:6s} {x.iou:6.3f} {x.weight:+7.3f} {x.shape:7.3f} {x.corner:+7.3f} {x.rise:+7.3f} "
              f"{x.width:6.3f} {x.lsb:+7.3f} {x.rsb:+7.3f} {x.gap:+7.3f}")
    if report.printed:
        print("\nin the scan   ours: IoU  weight  shape   reference: IoU  weight  shape")
        for p in report.printed:
            print(f"{p.label:4s} {p.prints:4d}      " + "       ".join(
                f"{iou:8.3f} {weight:+7.3f} {shape:6.3f}" for iou, weight, shape in (p.ours, p.reference)))
    missing = [ch + (f" ({n} in the text)" if n else "") for ch, n in report.missing.items()]
    print("\nmissing:", " ".join(missing) or "none")
    print("doubtful:", " ".join(ch + (f" (like {other})" if other else "") for ch, other in report.doubtful) or "none")
    print("medians over the letters:", json.dumps({k: round(v, 3) for k, v in summary(report).items()}))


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
        draw(args.rebuilt, args.reference, args.letters, args.picture, args.work, args.style)


if __name__ == "__main__":
    main()
