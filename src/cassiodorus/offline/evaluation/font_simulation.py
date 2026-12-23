"""Printed and scanned pages made from known fonts, and how near the fonts rebuilt from them come to the truth.

A real book has no known true shape for its letters. Here text is set in a font file, pressed, worn and scanned as badly
as a Grade says, and the book model is filled in as stage 3 would leave it, with as many mistakes as the grade asks for:
wrong labels, cuts in the wrong place, prints that are no letters, and several cuts of type under one label. The font
builder (stages/font_loop/font_builder.py) then works on it without any recognition, in seconds, and every letter it
builds is held against the type it was printed from.

    cuts = [Cut(Path("body.otf"), 0.8), Cut(Path("small.otf"), 0.2, size=0.7)]
    book = simulate(cuts, text, GRADES["worn"], 1, folder)
    scores = score_letters(book, rebuild_font(book, folder / "font.otf"))

or, for every grade and a table of the scores (with a second font: two cuts under one style, as in a book with small
print; text in the language and spelling the fonts are made for, a few pages of it):

    python -m cassiodorus.offline.evaluation.font_simulation FONT.otf [--second FONT.otf] --text TEXT.txt --out FOLDER

The truth of a letter is its font's outline, moved out by the grade's average ink spread: what the page shows apart from
wear, noise and blur. A letter's score is the mean over its true prints of what the rebuilt glyph chosen for that print
shares with the cut it was printed from, so that averaging two cuts into one costs as much as it does on the page."""

from __future__ import annotations

import argparse
import functools
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Baseline, Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, TextStyle,
                                      Word, to_alternate_character)
from cassiodorus.stages.font_loop.font_builder import build_font
from cassiodorus.stages.font_loop.average_shapes import XHEIGHT_EM, XHEIGHT_LETTERS, _measure_line_xheights
from .typeface_comparison import _trace_outlines, _measure_signed_distance

MIN_FINE_PX_PER_X_HEIGHT = 100  # pixels per x-height, at least, at which lines are set and pressed
PRESS_BLUR_X_HEIGHTS = 0.035  # x-heights: how far the paper rounds a corner of the type off
LEADING_X_HEIGHTS = 2.9  # x-heights from line to line
MARGIN_X_HEIGHTS = 2.0  # x-heights around the page
PAGE_X_HEIGHTS_AND_LINES = 58, 40  # a page's width in x-heights, and its lines
FAR_CUT_X_HEIGHTS = 0.35  # x-heights a cut in quite the wrong place lies off
RED_INK_DARKNESS_SHARE = 0.62  # how dark red ink looks in a gray scan, against black
DRAWN_PX_PER_X_HEIGHT = 120  # pixels per x-height at which letters are compared
MAX_SHIFT_X_HEIGHTS = 0.25  # x-heights either way two letters are moved to agree
STRAY_MARKS = "●■◆†✠§*"  # what a stray print is drawn as, where the font has it


@dataclass(frozen=True)
class Grade:
    """How a book was printed, scanned and read. Lengths are in x-heights unless said otherwise."""

    xheight: float = 30.0  # scan pixels
    letters: int = 4000
    spread: float = 0.0  # ink beyond the type's edge; below 0, short of it
    uneven: float = 0.0  # its standard deviation from place to place on the page
    wear: float = 0.0  # ...and along a letter's edge
    broken: float = 0.0  # share of the ink lost in small holes
    blur: float = 0.5  # scan pixels, a Gaussian's sigma
    noise: float = 2.0  # gray levels
    contrast: float = 160.0  # gray levels between paper and ink
    jpeg: int = 95
    bilevel: bool = False  # a black-and-white scan
    through: float = 0.0  # darkness of the other side of the leaf showing through
    tilt: float = 0.3  # degrees, at most
    wave: float = 0.0  # height of the lines' waves
    tight: float = 0.0  # letters set this much closer than the font has them
    red: float = 0.0  # share of the words printed in red
    wrong: float = 0.0  # share of the letters that carry another letter's label
    cuts: float = 0.02  # standard deviation of the cuts between letters
    far_cuts: float = 0.02  # share of the cuts that are off by FAR_CUT_X_HEIGHTS
    stray: float = 0.0  # share of the words that are no words: marks, labelled as letters


GRADES = {
    "clean": Grade(xheight=40, blur=0.45),
    "worn": Grade(xheight=30, spread=0.014, uneven=0.012, wear=0.02, broken=0.01, blur=0.8, noise=5, jpeg=80, tilt=0.6,
                  wrong=0.005),
    "soft": Grade(xheight=28, blur=1.5, noise=3, contrast=135, jpeg=85, wrong=0.005),
    "low": Grade(xheight=15, blur=0.7, noise=4, jpeg=70, uneven=0.01, wrong=0.01, cuts=0.04),
    "bilevel": Grade(xheight=26, blur=0.8, noise=6, bilevel=True, uneven=0.01, wear=0.01, wrong=0.005),
    "inky": Grade(xheight=34, spread=0.045, uneven=0.02, wear=0.02, blur=1.0, noise=4, jpeg=80, through=0.12,
                  tight=0.03, wrong=0.01),
    "starved": Grade(xheight=34, spread=-0.015, uneven=0.012, wear=0.025, broken=0.04, blur=0.9, noise=5, jpeg=80,
                     contrast=120, wrong=0.01),
    "few": Grade(xheight=30, letters=700, spread=0.01, uneven=0.012, wear=0.02, blur=0.9, noise=4, jpeg=80,
                 wrong=0.03, cuts=0.04, far_cuts=0.05),
    "misread": Grade(xheight=30, spread=0.01, uneven=0.012, wear=0.015, blur=0.9, noise=4, jpeg=80, wave=0.1,
                     tight=0.02, wrong=0.08, cuts=0.05, far_cuts=0.1, stray=0.03),
    "red": Grade(xheight=44, spread=0.01, uneven=0.012, wear=0.015, blur=2.0, noise=4, jpeg=85, red=0.35, wrong=0.02,
                 cuts=0.04, far_cuts=0.05, stray=0.02),
}


@dataclass(frozen=True)
class Cut:
    """A cut of type: a font, how much of the text is set in it, and its x-height against the body's."""

    font: Path
    share: float = 1.0
    size: float = 1.0
    capitals: bool = False  # sets headings: whole lines of capitals


@dataclass
class PrintedGlyph:
    """What was really printed where the book model has a glyph."""

    char: str  # "" for a mark that is no letter
    cut: int


@dataclass
class SimulatedBook:
    book: Book
    folder: Path
    cuts: list[Cut]
    grade: Grade
    records: list[SimpleNamespace] = field(default_factory=list)  # the glyphs as the clusterer would hand them over
    truth: list[PrintedGlyph] = field(default_factory=list)  # alongside


@dataclass
class LetterScore:
    label: str
    prints: int  # true prints of it in the book
    iou: float  # ink shared by what is set and what was printed: the mean over its prints
    rough: float  # x-heights between the two outlines once the even difference in weight is taken away
    weight: float  # x-heights our outline lies outside the true one
    whole: float  # share of its prints set with as many pieces of ink and of paper as the true letter


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("font", type=Path)
    parser.add_argument("--second", type=Path, help="a second font, for 28%% of the text, smaller")
    parser.add_argument("--text", type=Path, required=True, help="a text file to set, of a few thousand letters")
    parser.add_argument("--out", type=Path, required=True, help="folder for the pages and the rebuilt fonts")
    parser.add_argument("--grades", default=",".join(GRADES), help="which grades, with commas between them")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    fonts = [args.font] + ([args.second] if args.second else [])
    summaries = benchmark_grades(fonts, args.text.read_text(encoding="utf-8"), args.out, args.grades.split(","),
                                 args.seed)
    print(f"{'grade':10s}{'letters':>8s}{'IoU':>8s}{'worst':>8s}{'rough':>8s}{'weight':>9s}{'whole':>7s}")
    for grade, row in summaries.items():
        print(f"{grade:10s}{row['letters']:8d}{row['iou']:8.3f}{row['worst']:8.3f}{row['rough']:8.4f}"
              f"{row['weight']:+9.4f}{row['whole']:7.2f}")


def benchmark_grades(fonts: list[Path], text: str, folder: Path, grades: list[str], seed: int = 1) -> dict[str, dict]:
    """The scores of a book set in the font, or in the two fonts, by grade; pages and rebuilt fonts stay in `folder`."""
    cuts = [Cut(fonts[0])] if len(fonts) == 1 else [Cut(fonts[0], 0.72), Cut(fonts[1], 0.28, 0.78)]
    summaries = {}
    for grade in grades:
        simulated = simulate(cuts, text, GRADES[grade], seed, folder / grade)
        summaries[grade] = summarize_scores(score_letters(simulated,
                                                          rebuild_font(simulated, folder / grade / "font.otf")))
    return summaries


def simulate(cuts: list[Cut], text: str, grade: Grade, seed: int, folder: Path) -> SimulatedBook:
    """Print the text in the cuts, scan it, and read it with the grade's mistakes; the pages go to `folder`."""
    rng, folder = np.random.default_rng(seed), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    simulated = SimulatedBook(Book("simulated", "", "", styles=[TextStyle("s0")]), folder, cuts, grade)
    xheight, scale = grade.xheight, float(max(np.ceil(MIN_FINE_PX_PER_X_HEIGHT / grade.xheight), 2))
    lines = _compose_lines(text, cuts, grade.letters, rng)
    alphabet = sorted({ch for _, words in lines for w in words for ch in w})
    width = int((PAGE_X_HEIGHTS_AND_LINES[0] + 2 * MARGIN_X_HEIGHTS) * xheight)
    for page_number in range(0, (len(lines) + PAGE_X_HEIGHTS_AND_LINES[1] - 1) // PAGE_X_HEIGHTS_AND_LINES[1]):
        page_lines = lines[page_number * PAGE_X_HEIGHTS_AND_LINES[1]:(page_number + 1) * PAGE_X_HEIGHTS_AND_LINES[1]]
        darkness = np.zeros((int((len(page_lines) * LEADING_X_HEIGHTS + 2 * MARGIN_X_HEIGHTS + 1) * xheight), width),
                            np.float32)
        slope, phase = np.tan(np.radians(rng.uniform(-grade.tilt, grade.tilt))), rng.uniform(0, 6.28)

        def measure_bend(x):
            x = np.asarray(x, np.float32)
            return slope * (x - width / 2) + grade.wave * xheight * np.sin(x / width * 6.28 + phase)

        page = Page(page_number, width, darkness.shape[0], 300.0, PageImages(f"{page_number}.png", f"{page_number}.png",
                                                                             f"{page_number}.png"))
        regions: dict[int, Region] = {}
        for line_idx, (cut_idx, words) in enumerate(page_lines):
            ink, rows = _set_line(words, cuts[cut_idx], scale * xheight, grade, rng)
            left, baseline_y = MARGIN_X_HEIGHTS * xheight + rng.uniform(0, 1), (
                MARGIN_X_HEIGHTS + 1.5 + line_idx * LEADING_X_HEIGHTS
            ) * xheight + rng.uniform(0, 1)
            ink = cv2.blur(cv2.GaussianBlur(ink, (0, 0), grade.blur * scale), (int(scale), int(scale)))
            _place_line(darkness, ink, scale, left, baseline_y, measure_bend)
            line, truth = Line(f"{page_number}-{line_idx}", Box(0, 0, 0, 0)), []
            for row in rows:
                letter_spans = [(left + a / scale, left + b / scale) for _, a, _, b, _ in row]
                boundaries = _place_boundaries(letter_spans, xheight * cuts[cut_idx].size, grade, rng)
                labels = _pick_labels([r[0] for r in row], grade, alphabet, rng)
                word = Word("".join(labels), Box(0, 0, 0, 0))
                for letter_idx, ((char, _, top, _, bottom), label) in enumerate(zip(row, labels)):
                    cut_left, cut_right = int(round(boundaries[letter_idx])), max(
                        int(round(boundaries[letter_idx + 1])), int(round(boundaries[letter_idx])) + 1
                    )
                    letter_baseline_y = float(measure_bend((cut_left + cut_right) / 2)) + baseline_y
                    # the recognizer's box ends where the black-and-white page's ink does
                    glyph_top, glyph_bottom = int(np.floor(letter_baseline_y + top / scale
                                                           + 0.35)), int(np.ceil(letter_baseline_y + bottom / scale
                                                                                 - 0.35))
                    word.glyphs.append(Glyph(label, Box(cut_left, glyph_top, cut_right - cut_left,
                                                        max(glyph_bottom - glyph_top, 1))))
                    truth.append(PrintedGlyph(char, cut_idx))
                    simulated.records.append(SimpleNamespace(page=page_number, line=line, word=len(line.words),
                                                             index=letter_idx,
                                                             label=label, x0=cut_left, x1=cut_right))
                word.box = _enclose_boxes([g.box for g in word.glyphs])
                line.words.append(word)
            simulated.truth += truth
            line.box = _enclose_boxes([w.box for w in line.words])
            line.baseline = Baseline(tuple((float(at), float(baseline_y + measure_bend(at)))
                                           for at in (line.box.x, line.box.right)))
            # one region per cut: a paragraph of small print has its own x-height, a heading only the page's
            region = regions.setdefault(cut_idx, Region(f"r{cut_idx}", RegionType.TEXT, line.box))
            region.lines.append(line)
        for region in regions.values():
            region.box = _enclose_boxes([ln.box for ln in region.lines])
        page.regions = list(regions.values())
        cv2.imwrite(str(folder / f"{page_number}.png"), _scan_page(darkness, grade, rng),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        simulated.book.pages.append(page)
    return simulated


def summarize_scores(scores: list[LetterScore]) -> dict[str, float]:
    """The median letter's IoU, the worst tenth's, and medians or means of the rest."""
    ious = [s.iou for s in scores]
    return {"letters": len(scores), "iou": float(np.median(ious)), "worst": float(np.percentile(ious, 10)),
            "rough": float(np.median([s.rough for s in scores])),
            "weight": float(np.median([s.weight for s in scores])),
            "whole": float(np.mean([s.whole for s in scores]))}


def score_letters(simulated: SimulatedBook, font: Path, min_prints: int = 1) -> list[LetterScore]:
    """Every letter and figure with `min_prints` true prints, against what it was printed from."""
    cmap = TTFont(font).getBestCmap()
    our_font = ImageFont.truetype(str(font), DRAWN_PX_PER_X_HEIGHT / XHEIGHT_EM, layout_engine=ImageFont.Layout.BASIC)
    xheights = _measure_line_xheights(simulated.book)
    sizes_by_letter: dict[str, dict[tuple[int, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    for record, truth in zip(simulated.records, simulated.truth):
        if truth.char == record.label and truth.char.isalnum():
            glyph = record.line.words[record.word].glyphs[record.index]
            size = simulated.grade.xheight * simulated.cuts[truth.cut].size / xheights[id(record.line)]
            sizes_by_letter[truth.char][truth.cut, glyph.variant].append(size)
    scores = []
    for label, prints in sorted(sizes_by_letter.items()):
        count = sum(map(len, prints.values()))
        if count < min_prints:
            continue
        part_scores = []
        for (cut_idx, variant), sizes in prints.items():
            char = (variant and to_alternate_character(label)) or label
            size = round(float(np.median(sizes)) * DRAWN_PX_PER_X_HEIGHT, 1)
            true_mask = draw_true_letter(simulated.cuts[cut_idx].font, label, size, simulated.grade.spread)
            our_mask = _draw_letter(our_font, char) >= 0.5 if ord(char) in cmap else np.zeros((1, 1), bool)
            part_scores.append((len(sizes), *match_letters(our_mask, true_mask),
                                float(_count_pieces(our_mask) == _count_pieces(true_mask))))
        score_table = np.array(part_scores)
        iou, rough, weight, whole = np.average(score_table[:, 1:], axis=0, weights=score_table[:, 0])
        scores.append(LetterScore(label, count, float(iou), float(rough), float(weight), float(whole)))
    return scores


@functools.lru_cache(maxsize=4096)
def draw_true_letter(font: Path, char: str, size: float, spread: float) -> np.ndarray:
    """The letter as the type prints it without wear, noise or blur, at `size` pixels per x-height."""
    ink = np.pad(_draw_letter(_load_sized_font(font, size).image_font, char), int(0.2 * size))
    return cv2.GaussianBlur(ink, (0, 0), PRESS_BLUR_X_HEIGHTS * size) >= float(_compute_edge_level(spread))


def match_letters(ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float, float]:
    """IoU, roughness and weight of two letters (masks at DRAWN_PX_PER_X_HEIGHT pixels per x-height), laid where they
    agree best."""
    if not ours.any() or not theirs.any():
        return 0.0, 0.25, 0.0
    max_shift = int(MAX_SHIFT_X_HEIGHTS * DRAWN_PX_PER_X_HEIGHT)
    h, w = (max(a, b) + 2 * max_shift + 8 for a, b in zip(ours.shape, theirs.shape))
    canvas = np.zeros((h, w), np.uint8)
    y, x = (h - theirs.shape[0]) // 2, (w - theirs.shape[1]) // 2
    canvas[y:y + theirs.shape[0], x:x + theirs.shape[1]] = theirs
    shared = cv2.matchTemplate(canvas.astype(np.float32), ours.astype(np.float32), cv2.TM_CCORR)
    _, most_shared, _, (x, y) = cv2.minMaxLoc(shared)
    moved = np.zeros_like(canvas)
    moved[y:y + ours.shape[0], x:x + ours.shape[1]] = ours
    outlines = _trace_outlines(moved), _trace_outlines(canvas)
    iou = float(most_shared / max(ours.sum() + theirs.sum() - most_shared, 1))
    if not all(outlines):
        return iou, 0.25, 0.0
    our_distances = 0.5 + _sample_values(_measure_signed_distance(canvas > 0), outlines[0])
    their_distances = -0.5 - _sample_values(_measure_signed_distance(moved > 0), outlines[1])
    weight = (our_distances.mean() + their_distances.mean()) / 2
    roughness = np.sqrt((np.square(our_distances - weight).mean() + np.square(their_distances - weight).mean()) / 2)
    return iou, float(roughness) / DRAWN_PX_PER_X_HEIGHT, float(weight) / DRAWN_PX_PER_X_HEIGHT


def rebuild_font(simulated: SimulatedBook, path: Path) -> Path:
    """Stage 4's font of the simulated book."""
    build_font(simulated.book, SimpleNamespace(glyphs=simulated.records), simulated.book.styles[0], path,
               Workspace(simulated.folder))
    return path


def alter_grade(name: str, **changes) -> Grade:
    """One of GRADES with some of it changed."""
    return replace(GRADES[name], **changes)


@dataclass
class _SizedFont:
    """A cut's letters, drawn at a number of pixels per x-height."""

    image_font: ImageFont.FreeTypeFont
    known: frozenset[int]

    @functools.lru_cache(maxsize=None)
    def draw(self, char: str) -> tuple[np.ndarray, int, int]:
        """The letter's ink (0 to 1), and where its top left corner lies from its origin."""
        x0, y0, x1, y1 = self.image_font.getbbox(char, anchor="ls")
        image = Image.new("L", (max(x1 - x0, 1) + 2, max(y1 - y0, 1) + 2), 0)
        ImageDraw.Draw(image).text((1 - x0, 1 - y0), char, fill=255, font=self.image_font, anchor="ls")
        return np.asarray(image, np.float32) / 255, x0 - 1, y0 - 1

    __hash__ = object.__hash__


def _compose_lines(text: str, cuts: list[Cut], letters: int, rng: np.random.Generator) -> list[tuple[int, list[str]]]:
    """Lines of words, each in one cut, until there are enough letters; every cut gets its share of them."""
    words = [w for w in unicodedata.normalize("NFC", text).split() if len(w) < 25]
    word_idx, wanted_shares = int(rng.integers(len(words))), np.array([c.share for c in cuts]) / sum(c.share
                                                                                                     for c in cuts)
    letter_counts, lines = np.zeros(len(cuts)), []
    while letter_counts.sum() < letters:
        cut_idx = int(np.argmax(wanted_shares * (letter_counts.sum() + 1) - letter_counts))
        image_font, line, room = _load_sized_font(cuts[cut_idx].font,
                                                  MIN_FINE_PX_PER_X_HEIGHT
                                                  * cuts[cut_idx].size).image_font, [], (PAGE_X_HEIGHTS_AND_LINES[0]
                                                                                         - 1) * MIN_FINE_PX_PER_X_HEIGHT
        while True:
            word = words[word_idx % len(words)].upper() if cuts[cut_idx].capitals else words[word_idx % len(words)]
            room -= image_font.getlength(word + " ") + 0.12 * image_font.size
            if room < 0:
                break
            line.append(word)
            word_idx += 1
        lines.append((cut_idx, line))
        letter_counts[cut_idx] += sum(map(len, line))
    return lines


def _set_line(words: list[str], cut: Cut, fine_scale: float, grade: Grade, rng: np.random.Generator):
    """The line's ink at the fine scale (pixels per x-height of the body), and for each word its letters as
    (character, left, top, right, bottom of its type, from the line's start and baseline)."""
    sized_font = _load_sized_font(cut.font, fine_scale * cut.size)
    space, pen_x, placed_words = sized_font.image_font.getlength(" ") * 1.1, 0.3 * fine_scale, []
    marks = [m for m in STRAY_MARKS if ord(m) in sized_font.known]
    for word in words:
        is_stray = bool(marks) and rng.random() < grade.stray
        letters = []
        for char in word:
            if ord(char) not in sized_font.known:
                continue
            drawn_char = str(rng.choice(marks)) if is_stray else char
            letters.append((drawn_char, "" if is_stray else char, int(round(pen_x))))
            pen_x += sized_font.image_font.getlength(drawn_char) - grade.tight * fine_scale * cut.size
        if letters:
            placed_words.append((rng.random() < grade.red, letters))
            pen_x += space
    height = int(LEADING_X_HEIGHTS * 1.45 * fine_scale)
    baseline_y = int(0.62 * height)
    strip = np.zeros((height, int(pen_x + 0.5 * fine_scale)), np.float32)
    ink, word_rows, red_spans = strip, [], []
    for is_red, letters in placed_words:
        row = []
        for drawn_char, char, x in letters:
            image, dx, dy = sized_font.draw(drawn_char)
            top, left = max(baseline_y + dy, 0), max(x + dx, 0)
            part = image[:height - top, :strip.shape[1] - left]
            np.maximum(strip[top:top + part.shape[0], left:left + part.shape[1]], part,
                       out=strip[top:top + part.shape[0], left:left + part.shape[1]])
            row.append((char, x + dx + 1, dy + 1, x + dx + image.shape[1] - 1, dy + image.shape[0] - 1))
        word_rows.append(row)
        if is_red:
            red_spans.append((row[0][1], row[-1][3]))
    ink = _press_type(strip, fine_scale, grade, rng)
    for red_start, red_end in red_spans:
        ink[:, max(int(red_start - 0.1 * fine_scale), 0):int(red_end + 0.1 * fine_scale)] *= RED_INK_DARKNESS_SHARE
    return ink, word_rows


def _press_type(type_ink: np.ndarray, fine_scale: float, grade: Grade, rng: np.random.Generator) -> np.ndarray:
    """The ink a line of type leaves on the paper, at the fine scale."""
    blurred = cv2.GaussianBlur(type_ink, (0, 0), PRESS_BLUR_X_HEIGHTS * fine_scale)
    edge_shift = grade.spread + grade.uneven * (rng.normal() + _make_smooth_noise(blurred.shape, 4 * fine_scale,
                                                                                  rng)) / np.sqrt(2)
    if grade.wear:
        edge_shift = edge_shift + grade.wear * _make_smooth_noise(blurred.shape, 0.12 * fine_scale, rng)
    ink = np.clip((blurred - _compute_edge_level(edge_shift)) / 0.12 + 0.5, 0, 1) * (blurred > 0.03)
    if grade.broken:
        holes = _make_smooth_noise(blurred.shape, 0.07 * fine_scale, rng) + 0.6 * _make_smooth_noise(blurred.shape,
                                                                                                     0.5 * fine_scale,
                                                                                                     rng)
        ink *= holes < np.quantile(holes[::7, ::7], 1 - grade.broken)
    return ink.astype(np.float32)


def _place_line(image: np.ndarray, strip: np.ndarray, scale: float, x: float, y: float, measure_bend) -> None:
    """Scan a line's ink at the fine scale onto the page (darkness, 0 to 1): its baseline starts at x, y, and stands
    bend(x) pixels lower along the way."""
    height, width = strip.shape
    top, placed_height = int(y - height * 0.62 / scale) - 3, int(height / scale) + 6
    top, bottom = max(top, 0), min(top + placed_height, image.shape[0])
    xs = np.arange(image.shape[1], dtype=np.float32)
    ys = np.arange(top, bottom, dtype=np.float32)
    strip_x = np.repeat(((xs + 0.5 - x) * scale - 0.5)[None], len(ys), axis=0).astype(np.float32)
    strip_y = ((ys[:, None] + 0.5 - y - measure_bend(xs)[None]) * scale + 0.62 * height - 0.5).astype(np.float32)
    scanned = cv2.remap(strip, strip_x, strip_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    np.maximum(image[top:bottom], scanned, out=image[top:bottom])


def _place_boundaries(inks: list[tuple[float, float]], xheight: float, grade: Grade,
                      rng: np.random.Generator) -> np.ndarray:
    """Where a word's letters are cut apart: half way between their inks, give or take."""
    boundaries = [inks[0][0], *((a[1] + b[0]) / 2 for a, b in zip(inks, inks[1:])), inks[-1][1]]
    offsets = rng.normal(scale=grade.cuts, size=len(boundaries))
    is_far = rng.random(len(boundaries)) < grade.far_cuts
    offsets[is_far] += rng.choice((-FAR_CUT_X_HEIGHTS, FAR_CUT_X_HEIGHTS), size=int(is_far.sum()))
    shifted = np.array(boundaries) + offsets * xheight
    return np.maximum.accumulate(shifted + np.arange(len(shifted)) * 1e-3)


def _scan_page(darkness: np.ndarray, grade: Grade, rng: np.random.Generator) -> np.ndarray:
    """The gray page from the ink's darkness, with the paper, the other side of the leaf, noise and compression."""
    shape, xheight = darkness.shape, grade.xheight
    if grade.through:
        show_through = cv2.GaussianBlur(np.roll(darkness[:, ::-1], int(xheight), axis=0), (0, 0), 0.12 * xheight)
        darkness = np.maximum(darkness, 0) + grade.through * show_through * (1 - np.clip(darkness, 0, 1))
    paper = 218 + 4 * _make_smooth_noise(shape, 8 * xheight, rng) + 2 * _make_smooth_noise(shape, 0.25 * xheight, rng)
    gray = paper - grade.contrast * np.clip(darkness, 0, 1) + rng.normal(scale=grade.noise, size=shape)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    if grade.bilevel:
        return np.where(gray < 218 - grade.contrast / 2, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, grade.jpeg])[1], cv2.IMREAD_GRAYSCALE)


@functools.lru_cache(maxsize=64)
def _load_sized_font(font: Path, pixels: float) -> _SizedFont:
    em, known = _read_face(font)
    return _SizedFont(ImageFont.truetype(str(font), pixels * em, layout_engine=ImageFont.Layout.BASIC), known)


@functools.lru_cache(maxsize=64)
def _read_face(font: Path) -> tuple[float, frozenset[int]]:
    """The font's em in x-heights, and the characters it has."""
    face = TTFont(font, fontNumber=0)
    cmap, glyphs, tops = face.getBestCmap(), face.getGlyphSet(), []
    for char in XHEIGHT_LETTERS:
        if ord(char) in cmap:
            pen = BoundsPen(glyphs)
            glyphs[cmap[ord(char)]].draw(pen)
            tops.append(pen.bounds[3])
    return face["head"].unitsPerEm / float(np.median(tops)), frozenset(cmap)


def _count_pieces(mask: np.ndarray) -> tuple[int, int]:
    """How many pieces of ink, and of paper, the letter has; specks left out."""
    counts = []
    for piece_mask, border_value in ((mask, 0), (~mask, 1)):
        framed = np.pad(piece_mask.astype(np.uint8), 1, constant_values=border_value)
        _, _, stats, _ = cv2.connectedComponentsWithStats(framed, connectivity=4)
        counts.append(int((stats[1:, cv2.CC_STAT_AREA] > (0.03 * DRAWN_PX_PER_X_HEIGHT) ** 2).sum()))
    return counts[0], counts[1]


def _pick_labels(chars: list[str], grade: Grade, alphabet: list[str], rng: np.random.Generator) -> list[str]:
    """What the recognizer read: now and then any other letter, whether the book has many of it or few."""
    is_wrong = rng.random(len(chars)) < grade.wrong
    return [str(rng.choice(alphabet)) if w or not c else c for c, w in zip(chars, is_wrong)]


def _enclose_boxes(boxes: list[Box]) -> Box:
    x, y = min(b.x for b in boxes), min(b.y for b in boxes)
    return Box(x, y, max(b.right for b in boxes) - x, max(b.bottom for b in boxes) - y)


def _make_smooth_noise(shape: tuple[int, int], grain: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth noise of mean 0 and standard deviation 1, its spots about `grain` pixels wide."""
    small = rng.normal(size=(int(shape[0] / grain) + 3, int(shape[1] / grain) + 3)).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC) / 0.75


def _draw_letter(font: ImageFont.FreeTypeFont, char: str) -> np.ndarray:
    """The letter's ink, cropped, as darkness."""
    x0, y0, x1, y1 = font.getbbox(char, anchor="ls")
    image = Image.new("L", (max(x1 - x0, 1) + 2, max(y1 - y0, 1) + 2), 0)
    ImageDraw.Draw(image).text((1 - x0, 1 - y0), char, fill=255, font=font, anchor="ls")
    return np.asarray(image, np.float32) / 255


def _compute_edge_level(outward) -> np.ndarray:
    """The coverage, once the type is blurred by PRESS_BLUR_X_HEIGHTS, at which its edge lies `outward` x-heights
    further out."""
    return 0.5 * (1 - np.tanh(np.asarray(outward,
                                         np.float32) / PRESS_BLUR_X_HEIGHTS / 1.25))  # nearly the normal distribution's


def _sample_values(distances: np.ndarray, outlines: list[np.ndarray]) -> np.ndarray:
    points = np.concatenate(outlines).astype(int)
    return distances[points[:, 1], points[:, 0]]


if __name__ == "__main__":
    main()
