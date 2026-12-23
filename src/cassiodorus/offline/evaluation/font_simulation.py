"""Printed and scanned pages made from known fonts, and how near the fonts rebuilt from them come to the truth.

A real book has no known true shape for its letters. Here text is set in a font file, pressed, worn and scanned as badly
as a Grade says, and the book model is filled in as stage 3 would leave it, with as many mistakes as the grade asks for:
wrong labels, cuts in the wrong place, prints that are no letters, and several cuts of type under one label. The font
builder (stages/font_loop/font_builder.py) then works on it without any recognition, in seconds, and every letter it builds is
held against the type it was printed from.

    cuts = [Cut(Path("body.otf"), 0.8), Cut(Path("small.otf"), 0.2, size=0.7)]
    book = simulate(cuts, text, GRADES["worn"], 1, folder)
    scores = score(book, build(book, folder / "font.otf"))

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
                                      Word, alternate)
from cassiodorus.stages.font_loop.font_builder import build_font
from cassiodorus.stages.font_loop.average_shapes import XHEIGHT_EM, XHEIGHT_LETTERS, _line_xheights
from .typeface_comparison import _outline, _signed_distance

FINE = 100  # pixels per x-height, at least, at which lines are set and pressed
PRESS = 0.035  # x-heights: how far the paper rounds a corner of the type off
LEADING = 2.9  # x-heights from line to line
MARGIN = 2.0  # x-heights around the page
PAGE = 58, 40  # a page's width in x-heights, and its lines
WIDE_JUMP = 0.35  # x-heights a cut in quite the wrong place lies off
RED = 0.62  # how dark red ink looks in a gray scan, against black
DRAWN = 120  # pixels per x-height at which letters are compared
REACH = 0.25  # x-heights either way two letters are moved to agree
MARKS = "●■◆†✠§*"  # what a stray print is drawn as, where the font has it


@dataclass(frozen=True)
class Cut:
    """A cut of type: a font, how much of the text is set in it, and its x-height against the body's."""

    font: Path
    share: float = 1.0
    size: float = 1.0
    capitals: bool = False  # sets headings: whole lines of capitals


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
    far_cuts: float = 0.02  # share of the cuts that are off by WIDE_JUMP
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


@dataclass
class _Setting:
    """A cut's letters, drawn at a number of pixels per x-height."""

    pil: ImageFont.FreeTypeFont
    known: frozenset[int]

    @functools.lru_cache(maxsize=None)
    def draw(self, ch: str) -> tuple[np.ndarray, int, int]:
        """The letter's ink (0 to 1), and where its top left corner lies from its origin."""
        x0, y0, x1, y1 = self.pil.getbbox(ch, anchor="ls")
        image = Image.new("L", (max(x1 - x0, 1) + 2, max(y1 - y0, 1) + 2), 0)
        ImageDraw.Draw(image).text((1 - x0, 1 - y0), ch, fill=255, font=self.pil, anchor="ls")
        return np.asarray(image, np.float32) / 255, x0 - 1, y0 - 1

    __hash__ = object.__hash__


@dataclass
class Printed:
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
    truth: list[Printed] = field(default_factory=list)  # alongside


@functools.lru_cache(maxsize=64)
def _face(font: Path) -> tuple[float, frozenset[int]]:
    """The font's em in x-heights, and the characters it has."""
    face = TTFont(font, fontNumber=0)
    cmap, glyphs, tops = face.getBestCmap(), face.getGlyphSet(), []
    for ch in XHEIGHT_LETTERS:
        if ord(ch) in cmap:
            pen = BoundsPen(glyphs)
            glyphs[cmap[ord(ch)]].draw(pen)
            tops.append(pen.bounds[3])
    return face["head"].unitsPerEm / float(np.median(tops)), frozenset(cmap)


@functools.lru_cache(maxsize=64)
def _setting(font: Path, pixels: float) -> _Setting:
    em, known = _face(font)
    return _Setting(ImageFont.truetype(str(font), pixels * em, layout_engine=ImageFont.Layout.BASIC), known)


def _cloud(shape: tuple[int, int], grain: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth noise of mean 0 and standard deviation 1, its spots about `grain` pixels wide."""
    small = rng.normal(size=(int(shape[0] / grain) + 3, int(shape[1] / grain) + 3)).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC) / 0.75


def _edge_level(outward) -> np.ndarray:
    """The coverage, once the type is blurred by PRESS, at which its edge lies `outward` x-heights further out."""
    return 0.5 * (1 - np.tanh(np.asarray(outward, np.float32) / PRESS / 1.25))  # nearly the normal distribution's


def _press(type_: np.ndarray, fine: float, grade: Grade, rng: np.random.Generator) -> np.ndarray:
    """The ink a line of type leaves on the paper, at the fine scale."""
    soft = cv2.GaussianBlur(type_, (0, 0), PRESS * fine)
    out = grade.spread + grade.uneven * (rng.normal() + _cloud(soft.shape, 4 * fine, rng)) / np.sqrt(2)
    if grade.wear:
        out = out + grade.wear * _cloud(soft.shape, 0.12 * fine, rng)
    ink = np.clip((soft - _edge_level(out)) / 0.12 + 0.5, 0, 1) * (soft > 0.03)
    if grade.broken:
        holes = _cloud(soft.shape, 0.07 * fine, rng) + 0.6 * _cloud(soft.shape, 0.5 * fine, rng)
        ink *= holes < np.quantile(holes[::7, ::7], 1 - grade.broken)
    return ink.astype(np.float32)


def _paragraph(text: str, cuts: list[Cut], letters: int, rng: np.random.Generator) -> list[tuple[int, list[str]]]:
    """Lines of words, each in one cut, until there are enough letters; every cut gets its share of them."""
    words = [w for w in unicodedata.normalize("NFC", text).split() if len(w) < 25]
    at, wanted = int(rng.integers(len(words))), np.array([c.share for c in cuts]) / sum(c.share for c in cuts)
    done, lines = np.zeros(len(cuts)), []
    while done.sum() < letters:
        k = int(np.argmax(wanted * (done.sum() + 1) - done))
        pil, line, room = _setting(cuts[k].font, FINE * cuts[k].size).pil, [], (PAGE[0] - 1) * FINE
        while True:
            word = words[at % len(words)].upper() if cuts[k].capitals else words[at % len(words)]
            room -= pil.getlength(word + " ") + 0.12 * pil.size
            if room < 0:
                break
            line.append(word)
            at += 1
        lines.append((k, line))
        done[k] += sum(map(len, line))
    return lines


def _labels(chars: list[str], grade: Grade, alphabet: list[str], rng: np.random.Generator) -> list[str]:
    """What the recognizer read: now and then any other letter, whether the book has many of it or few."""
    wrong = rng.random(len(chars)) < grade.wrong
    return [str(rng.choice(alphabet)) if w or not c else c for c, w in zip(chars, wrong)]


def _boundaries(inks: list[tuple[float, float]], xheight: float, grade: Grade, rng: np.random.Generator) -> np.ndarray:
    """Where a word's letters are cut apart: half way between their inks, give or take."""
    ends = [inks[0][0], *((a[1] + b[0]) / 2 for a, b in zip(inks, inks[1:])), inks[-1][1]]
    off = rng.normal(scale=grade.cuts, size=len(ends))
    far = rng.random(len(ends)) < grade.far_cuts
    off[far] += rng.choice((-WIDE_JUMP, WIDE_JUMP), size=int(far.sum()))
    cuts = np.array(ends) + off * xheight
    return np.maximum.accumulate(cuts + np.arange(len(cuts)) * 1e-3)


def _place(image: np.ndarray, strip: np.ndarray, scale: float, x: float, y: float, bend) -> None:
    """Scan a line's ink at the fine scale onto the page (darkness, 0 to 1): its baseline starts at x, y, and stands
    bend(x) pixels lower along the way."""
    height, width = strip.shape
    top, tall = int(y - height * 0.62 / scale) - 3, int(height / scale) + 6
    top, bottom = max(top, 0), min(top + tall, image.shape[0])
    xs = np.arange(image.shape[1], dtype=np.float32)
    ys = np.arange(top, bottom, dtype=np.float32)
    across = np.repeat(((xs + 0.5 - x) * scale - 0.5)[None], len(ys), axis=0).astype(np.float32)
    down = ((ys[:, None] + 0.5 - y - bend(xs)[None]) * scale + 0.62 * height - 0.5).astype(np.float32)
    seen = cv2.remap(strip, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    np.maximum(image[top:bottom], seen, out=image[top:bottom])


def _scan(dark: np.ndarray, grade: Grade, rng: np.random.Generator) -> np.ndarray:
    """The gray page from the ink's darkness, with the paper, the other side of the leaf, noise and compression."""
    shape, x = dark.shape, grade.xheight
    if grade.through:
        behind = cv2.GaussianBlur(np.roll(dark[:, ::-1], int(x), axis=0), (0, 0), 0.12 * x)
        dark = np.maximum(dark, 0) + grade.through * behind * (1 - np.clip(dark, 0, 1))
    paper = 218 + 4 * _cloud(shape, 8 * x, rng) + 2 * _cloud(shape, 0.25 * x, rng)
    gray = paper - grade.contrast * np.clip(dark, 0, 1) + rng.normal(scale=grade.noise, size=shape)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    if grade.bilevel:
        return np.where(gray < 218 - grade.contrast / 2, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, grade.jpeg])[1], cv2.IMREAD_GRAYSCALE)


def _set_line(words: list[str], cut: Cut, fine: float, grade: Grade, rng: np.random.Generator):
    """The line's ink at the fine scale (pixels per x-height of the body), and for each word its letters as
    (character, left, top, right, bottom of its type, from the line's start and baseline)."""
    setting = _setting(cut.font, fine * cut.size)
    space, pen, placed = setting.pil.getlength(" ") * 1.1, 0.3 * fine, []
    marks = [m for m in MARKS if ord(m) in setting.known]
    for word in words:
        stray = bool(marks) and rng.random() < grade.stray
        letters = []
        for ch in word:
            if ord(ch) not in setting.known:
                continue
            drawn = str(rng.choice(marks)) if stray else ch
            letters.append((drawn, "" if stray else ch, int(round(pen))))
            pen += setting.pil.getlength(drawn) - grade.tight * fine * cut.size
        if letters:
            placed.append((rng.random() < grade.red, letters))
            pen += space
    height = int(LEADING * 1.45 * fine)
    foot = int(0.62 * height)
    strip = np.zeros((height, int(pen + 0.5 * fine)), np.float32)
    ink, rows, reds = strip, [], []
    for red, letters in placed:
        row = []
        for drawn, ch, x in letters:
            image, dx, dy = setting.draw(drawn)
            t, l = max(foot + dy, 0), max(x + dx, 0)
            part = image[:height - t, :strip.shape[1] - l]
            np.maximum(strip[t:t + part.shape[0], l:l + part.shape[1]], part,
                       out=strip[t:t + part.shape[0], l:l + part.shape[1]])
            row.append((ch, x + dx + 1, dy + 1, x + dx + image.shape[1] - 1, dy + image.shape[0] - 1))
        rows.append(row)
        if red:
            reds.append((row[0][1], row[-1][3]))
    ink = _press(strip, fine, grade, rng)
    for a, b in reds:
        ink[:, max(int(a - 0.1 * fine), 0):int(b + 0.1 * fine)] *= RED
    return ink, rows


def _around(boxes: list[Box]) -> Box:
    x, y = min(b.x for b in boxes), min(b.y for b in boxes)
    return Box(x, y, max(b.right for b in boxes) - x, max(b.bottom for b in boxes) - y)


def simulate(cuts: list[Cut], text: str, grade: Grade, seed: int, folder: Path) -> SimulatedBook:
    """Print the text in the cuts, scan it, and read it with the grade's mistakes; the pages go to `folder`."""
    rng, folder = np.random.default_rng(seed), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    book = SimulatedBook(Book("simulated", "", "", styles=[TextStyle("s0")]), folder, cuts, grade)
    x, scale = grade.xheight, float(max(np.ceil(FINE / grade.xheight), 2))
    lines = _paragraph(text, cuts, grade.letters, rng)
    alphabet = sorted({ch for _, words in lines for w in words for ch in w})
    width = int((PAGE[0] + 2 * MARGIN) * x)
    for number in range(0, (len(lines) + PAGE[1] - 1) // PAGE[1]):
        here = lines[number * PAGE[1]:(number + 1) * PAGE[1]]
        dark = np.zeros((int((len(here) * LEADING + 2 * MARGIN + 1) * x), width), np.float32)
        slope, phase = np.tan(np.radians(rng.uniform(-grade.tilt, grade.tilt))), rng.uniform(0, 6.28)

        def bend(at):
            at = np.asarray(at, np.float32)
            return slope * (at - width / 2) + grade.wave * x * np.sin(at / width * 6.28 + phase)

        page = Page(number, width, dark.shape[0], 300.0, PageImages(f"{number}.png", f"{number}.png", f"{number}.png"))
        regions: dict[int, Region] = {}
        for n, (k, words) in enumerate(here):
            ink, rows = _set_line(words, cuts[k], scale * x, grade, rng)
            left, foot = MARGIN * x + rng.uniform(0, 1), (MARGIN + 1.5 + n * LEADING) * x + rng.uniform(0, 1)
            ink = cv2.blur(cv2.GaussianBlur(ink, (0, 0), grade.blur * scale), (int(scale), int(scale)))
            _place(dark, ink, scale, left, foot, bend)
            line, truth = Line(f"{number}-{n}", Box(0, 0, 0, 0)), []
            for row in rows:
                inks = [(left + a / scale, left + b / scale) for _, a, _, b, _ in row]
                ends = _boundaries(inks, x * cuts[k].size, grade, rng)
                labels = _labels([r[0] for r in row], grade, alphabet, rng)
                word = Word("".join(labels), Box(0, 0, 0, 0))
                for i, ((ch, _, top, _, bottom), label) in enumerate(zip(row, labels)):
                    a, b = int(round(ends[i])), max(int(round(ends[i + 1])), int(round(ends[i])) + 1)
                    drop = float(bend((a + b) / 2)) + foot
                    # the recognizer's box ends where the black-and-white page's ink does
                    t, u = int(np.floor(drop + top / scale + 0.35)), int(np.ceil(drop + bottom / scale - 0.35))
                    word.glyphs.append(Glyph(label, Box(a, t, b - a, max(u - t, 1))))
                    truth.append(Printed(ch, k))
                    book.records.append(SimpleNamespace(page=number, line=line, word=len(line.words), index=i,
                                                        label=label, x0=a, x1=b))
                word.box = _around([g.box for g in word.glyphs])
                line.words.append(word)
            book.truth += truth
            line.box = _around([w.box for w in line.words])
            line.baseline = Baseline(tuple((float(at), float(foot + bend(at))) for at in (line.box.x, line.box.right)))
            # one region per cut: a paragraph of small print has its own x-height, a heading only the page's
            region = regions.setdefault(k, Region(f"r{k}", RegionType.TEXT, line.box))
            region.lines.append(line)
        for region in regions.values():
            region.box = _around([ln.box for ln in region.lines])
        page.regions = list(regions.values())
        cv2.imwrite(str(folder / f"{number}.png"), _scan(dark, grade, rng), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        book.book.pages.append(page)
    return book


def build(book: SimulatedBook, path: Path) -> Path:
    """Stage 4's font of the simulated book."""
    build_font(book.book, SimpleNamespace(glyphs=book.records), book.book.styles[0], path, Workspace(book.folder))
    return path


def _drawn(font: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
    """The letter's ink, cropped, as darkness."""
    x0, y0, x1, y1 = font.getbbox(ch, anchor="ls")
    image = Image.new("L", (max(x1 - x0, 1) + 2, max(y1 - y0, 1) + 2), 0)
    ImageDraw.Draw(image).text((1 - x0, 1 - y0), ch, fill=255, font=font, anchor="ls")
    return np.asarray(image, np.float32) / 255


@functools.lru_cache(maxsize=4096)
def true_letter(font: Path, ch: str, size: float, spread: float) -> np.ndarray:
    """The letter as the type prints it without wear, noise or blur, at `size` pixels per x-height."""
    ink = np.pad(_drawn(_setting(font, size).pil, ch), int(0.2 * size))
    return cv2.GaussianBlur(ink, (0, 0), PRESS * size) >= float(_edge_level(spread))


def _pieces(mask: np.ndarray) -> tuple[int, int]:
    """How many pieces of ink, and of paper, the letter has; specks left out."""
    counts = []
    for side, around in ((mask, 0), (~mask, 1)):
        framed = np.pad(side.astype(np.uint8), 1, constant_values=around)
        _, _, stats, _ = cv2.connectedComponentsWithStats(framed, connectivity=4)
        counts.append(int((stats[1:, cv2.CC_STAT_AREA] > (0.03 * DRAWN) ** 2).sum()))
    return counts[0], counts[1]


@dataclass
class LetterScore:
    label: str
    prints: int  # true prints of it in the book
    iou: float  # ink shared by what is set and what was printed: the mean over its prints
    rough: float  # x-heights between the two outlines once the even difference in weight is taken away
    weight: float  # x-heights our outline lies outside the true one
    whole: float  # share of its prints set with as many pieces of ink and of paper as the true letter


def _values(at: np.ndarray, lines: list[np.ndarray]) -> np.ndarray:
    points = np.concatenate(lines).astype(int)
    return at[points[:, 1], points[:, 0]]


def match(ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float, float]:
    """IoU, roughness and weight of two letters (masks at DRAWN pixels per x-height), laid where they agree best."""
    if not ours.any() or not theirs.any():
        return 0.0, 0.25, 0.0
    reach = int(REACH * DRAWN)
    h, w = (max(a, b) + 2 * reach + 8 for a, b in zip(ours.shape, theirs.shape))
    field_ = np.zeros((h, w), np.uint8)
    y, x = (h - theirs.shape[0]) // 2, (w - theirs.shape[1]) // 2
    field_[y:y + theirs.shape[0], x:x + theirs.shape[1]] = theirs
    shared = cv2.matchTemplate(field_.astype(np.float32), ours.astype(np.float32), cv2.TM_CCORR)
    _, most, _, (x, y) = cv2.minMaxLoc(shared)
    moved = np.zeros_like(field_)
    moved[y:y + ours.shape[0], x:x + ours.shape[1]] = ours
    lines = _outline(moved), _outline(field_)
    iou = float(most / max(ours.sum() + theirs.sum() - most, 1))
    if not all(lines):
        return iou, 0.25, 0.0
    out = 0.5 + _values(_signed_distance(field_ > 0), lines[0])
    back = -0.5 - _values(_signed_distance(moved > 0), lines[1])
    weight = (out.mean() + back.mean()) / 2
    rough = np.sqrt((np.square(out - weight).mean() + np.square(back - weight).mean()) / 2)
    return iou, float(rough) / DRAWN, float(weight) / DRAWN


def score(book: SimulatedBook, font: Path, fewest: int = 1) -> list[LetterScore]:
    """Every letter and figure with `fewest` true prints, against what it was printed from."""
    cmap = TTFont(font).getBestCmap()
    ours = ImageFont.truetype(str(font), DRAWN / XHEIGHT_EM, layout_engine=ImageFont.Layout.BASIC)
    heights = _line_xheights(book.book)
    kinds: dict[str, dict[tuple[int, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    for record, truth in zip(book.records, book.truth):
        if truth.char == record.label and truth.char.isalnum():
            glyph = record.line.words[record.word].glyphs[record.index]
            size = book.grade.xheight * book.cuts[truth.cut].size / heights[id(record.line)]
            kinds[truth.char][truth.cut, glyph.variant].append(size)
    out = []
    for label, found in sorted(kinds.items()):
        count = sum(map(len, found.values()))
        if count < fewest:
            continue
        parts = []
        for (cut, variant), sizes in found.items():
            ch = (variant and alternate(label)) or label
            size = round(float(np.median(sizes)) * DRAWN, 1)
            theirs = true_letter(book.cuts[cut].font, label, size, book.grade.spread)
            mine = _drawn(ours, ch) >= 0.5 if ord(ch) in cmap else np.zeros((1, 1), bool)
            parts.append((len(sizes), *match(mine, theirs), float(_pieces(mine) == _pieces(theirs))))
        rows = np.array(parts)
        iou, rough, weight, whole = np.average(rows[:, 1:], axis=0, weights=rows[:, 0])
        out.append(LetterScore(label, count, float(iou), float(rough), float(weight), float(whole)))
    return out


def summary(scores: list[LetterScore]) -> dict[str, float]:
    """The median letter's IoU, the worst tenth's, and medians or means of the rest."""
    ious = [s.iou for s in scores]
    return {"letters": len(scores), "iou": float(np.median(ious)), "worst": float(np.percentile(ious, 10)),
            "rough": float(np.median([s.rough for s in scores])),
            "weight": float(np.median([s.weight for s in scores])),
            "whole": float(np.mean([s.whole for s in scores]))}


def altered(name: str, **changes) -> Grade:
    """One of GRADES with some of it changed."""
    return replace(GRADES[name], **changes)


def benchmark(fonts: list[Path], text: str, folder: Path, grades: list[str], seed: int = 1) -> dict[str, dict]:
    """The scores of a book set in the font, or in the two fonts, by grade; pages and rebuilt fonts stay in `folder`."""
    cuts = [Cut(fonts[0])] if len(fonts) == 1 else [Cut(fonts[0], 0.72), Cut(fonts[1], 0.28, 0.78)]
    found = {}
    for grade in grades:
        book = simulate(cuts, text, GRADES[grade], seed, folder / grade)
        found[grade] = summary(score(book, build(book, folder / grade / "font.otf")))
    return found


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
    found = benchmark(fonts, args.text.read_text(encoding="utf-8"), args.out, args.grades.split(","), args.seed)
    print(f"{'grade':10s}{'letters':>8s}{'IoU':>8s}{'worst':>8s}{'rough':>8s}{'weight':>9s}{'whole':>7s}")
    for grade, row in found.items():
        print(f"{grade:10s}{row['letters']:8d}{row['iou']:8.3f}{row['worst']:8.3f}{row['rough']:8.4f}"
              f"{row['weight']:+9.4f}{row['whole']:7.2f}")


if __name__ == "__main__":
    main()
