"""Doubtful words set in the book's own rebuilt fonts and held against the scan: the font loop's word check.

For each word, the confusions recognizers make (letter_confusions.py) give other readings. One is worth asking about
only when the book makes it likely: it prints that word several times as often as the word that was read ("et"
against "ct"), or the languages' word lists know it and not the word read. This leaves 2% of the words. Each
reading is then drawn in the font of the word's style, warped a little sideways to allow for uneven spacing, and
compared with the scan. The word changes when another reading comes clearly nearer.

Neither half is enough alone (15 dev books, 45,060 words): by its shape, nearly one correct word in ten would lose
to some other word, and going by counts breaks more words than it mends. The more confident the recognizer was, the
clearer the font's answer has to be; near certainty is left alone, because a book prints rare words too.

Where the two readers of stage 3 disagree, the second one's word stands (Word.first keeps the other): it is right seven
times in eight. But it drops accents ("venc" for "venç"), takes a digit for a letter, and now and then makes a word that
is none ("eloaks" for "cloaks"). So the first reader's word is held against the scan too, and takes its place when it
tells one of these apart (prefers_first). On 28 training books that mended 48 of 1,090 such words and broke 6.

Drawing is done by Pillow (FreeType), a page at a time; pages are shared among processes in large books.
"""

from __future__ import annotations

import functools
import logging
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cassiodorus.shared.core.worker_processes import in_order, process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, Glyph, Line, Page, Reading, Word, enclosing
from cassiodorus.shared.text.lexicon import lexicon, words
from .letter_confusions import confusions
from .rendered_fonts import Faces, font_paths
from .average_shapes import XHEIGHT_EM, _line_xheights

log = logging.getLogger(__name__)
LIKELIER = 3.0  # times as often as the word read that the book prints another reading before it is asked about
SURE = 0.95  # confidence from which a word is left alone
LEADS = ((0.9, 0.05), (SURE, 0.1))  # (confidence below, share by which another reading must come nearer)
LEAD_LESS = 0.02  # ...less this for each e times as often, past LIKELIER, that the book prints it
LEAD_ACCENT = 0.2  # the share for a reading that only takes an accent away: old spellings have more of them
FIRST_SURE = 0.7  # confidence that the first reader's word needs to be asked about where the second's differs
FIRST_NEARER = 0.08  # share by which it must come nearer when only accents or digits differ
FIRST_FARTHER = 0.1  # share by which it may be farther when the word lists know it, and not the other
COUNT_WEIGHT = 1 / 6  # among several nearer readings: what e times as many prints are worth, as a share of the distance
XH = 20  # pixels per x-height at which words are compared
ABOVE, BELOW = 2.4, 1.1  # x-heights above and below the baseline that are compared
BESIDE = 0.6  # x-heights beside a word's box searched for ink its misreading left out, up to half the gap
SMOOTH = 1.0  # blur, in pixels at XH, that forgives small differences of outline
SHIFT = 0.25  # x-heights a letter may stand from its place in the font's spacing...
SHIFT_COST = 0.4  # ...and the cost of each column skipped or doubled for it
INKED = 0.4  # share of full ink from which a pixel belongs to a letter
MIN_CONTRAST = 40  # gray levels between a line's paper and its ink
MIN_XH = 8  # pixels: smaller print shows too little
LISTED_LETTERS = 3  # letters of a word that a word list can vouch for
STROKES = str.maketrans({c: base + "\u0335" for c, base in zip("ŁłØøĐđ", "LlOoDd")})  # accents that are no marks
HYPHENS = ("-", "¬")  # a word that ends in one goes on in the next line
POOL_PAGES = 60  # pages from which a book's pages are shared among processes


@dataclass(frozen=True)
class _Asked:
    """A word and its readings, as a process that draws them needs it."""

    style: str
    readings: tuple[str, ...]  # the word as read, then the others
    box: Box
    sides: tuple[int, int]  # page x its ink is looked for between
    line: tuple[int, int]  # page x of its line, whose paper and ink set the levels
    baseline: float
    xh: float


class _Faces(Faces):
    """The book's fonts, to draw words in."""

    def advance(self, style: str, text: str) -> float:
        """The width of the text in ems."""
        return self.font(style, 200).getlength(text) / 200

    def draw(self, style: str, text: str, rows: int, baseline: int) -> np.ndarray:
        """The text's ink (0 to 1) at XH pixels per x-height, on so many rows, trimmed at the sides."""
        font = self.font(style, round(XH / XHEIGHT_EM))
        image = Image.new("L", (int(font.getlength(text)) + 2 * XH, rows), 0)
        ImageDraw.Draw(image).text((XH, baseline), text, font=font, fill=255, anchor="ls")
        return _trimmed(np.asarray(image, np.float32) / 255)


def _trimmed(ink: np.ndarray) -> np.ndarray:
    """The columns from the first to the last that hold ink."""
    held = np.flatnonzero(ink.max(axis=0) > INKED)
    return ink[:, held[0]:held[-1] + 1] if len(held) else ink[:, :0]


def _distance(drawn: np.ndarray, scan: np.ndarray) -> float:
    """How far the drawn word is from the scanned one: the least sum of squared differences between columns, as
    each drawn column steps 0, 1 or 2 columns on in the scan, as a share of the scan's ink."""
    n, m = drawn.shape[1], scan.shape[1]
    apart = (drawn ** 2).sum(0)[:, None] + (scan ** 2).sum(0)[None, :] - 2 * drawn.T @ scan
    band = SHIFT * XH + abs(n - m)
    cost = np.full(m + 2, np.inf)  # best so far with the last drawn column on scan column j, at j + 2
    cost[2] = apart[0, 0]
    if m > 1:
        cost[3] = apart[0, 1] + SHIFT_COST
    for i in range(1, n):
        at = i * (m - 1) / (n - 1)
        lo, hi = max(int(at - band), 0), min(int(at + band) + 2, m)
        new = np.full(m + 2, np.inf)
        new[lo + 2:hi + 2] = apart[i, lo:hi] + np.minimum(
            cost[lo + 1:hi + 1], np.minimum(cost[lo + 2:hi + 2], cost[lo:hi]) + SHIFT_COST)
        cost = new
    end = min(cost[m + 1], cost[m] + SHIFT_COST) if m > 1 else cost[m + 1]
    return float(end) / max(float((scan ** 2).sum()), 1.0)


def _own_ink(ink: np.ndarray, columns: tuple[int, int], rows: tuple[int, int]) -> np.ndarray:
    """The ink without what belongs to the lines above and below, the words beside it and the rules of the page:
    pieces that run off the edge and never enter the word's own columns within the x-height rows. Left in, they make
    the word look wider than it is, and the wider reading wins ("Dómine" for "Dómini")."""
    count, pieces, boxes, _ = cv2.connectedComponentsWithStats((ink > INKED).astype(np.uint8), connectivity=8)
    inside = np.unique(pieces[max(rows[0], 0):rows[1], max(columns[0], 0):columns[1]])
    x, y, w, h = boxes[:, :4].T
    off = (x == 0) | (y == 0) | (x + w == ink.shape[1]) | (y + h == ink.shape[0])
    off[0] = False  # the paper
    off[inside] = False
    if not off.any():
        return ink
    foreign = off[pieces]
    around = cv2.dilate(foreign.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # with its soft edge
    return np.where(foreign | (around & (pieces == 0)), 0, ink)


def _scan(gray: np.ndarray, asked: _Asked) -> tuple[np.ndarray, int] | None:
    """The word's ink on the page (0 to 1, at XH pixels per x-height) and the row of its baseline; None when the
    page shows too little of it."""
    y0, y1 = round(asked.baseline - ABOVE * asked.xh), round(asked.baseline + BELOW * asked.xh)
    if y0 < 0 or y1 > gray.shape[0]:
        return None
    line = gray[y0:y1, max(asked.line[0], 0):asked.line[1]]
    if not line.size:
        return None
    dark, paper = np.percentile(line, (2, 90))
    if paper - dark < MIN_CONTRAST:
        return None
    left = max(asked.sides[0], 0)
    ink = np.clip((paper - gray[y0:y1, left:asked.sides[1]].astype(np.float32)) / (paper - dark), 0, 1)
    foot = round(asked.baseline) - y0
    ink = _trimmed(_own_ink(ink, (asked.box.x - left, asked.box.right - left), (foot - round(asked.xh), foot)))
    if ink.shape[1] < 3:
        return None
    scale = XH / asked.xh
    size = max(round(ink.shape[1] * scale), 2), round(ink.shape[0] * scale)
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.GaussianBlur(cv2.resize(ink, size, interpolation=how), (0, 0), SMOOTH), round(ABOVE * XH)


def _distances(gray: np.ndarray, asked: _Asked, faces: _Faces) -> list[float] | None:
    """How far each reading, set in the font, is from the scan. The word as read finds the height of the baseline."""
    found = _scan(gray, asked)
    if found is None:
        return None
    scan, baseline = found

    def far(text: str, row: int) -> float:
        drawn = faces.draw(asked.style, text, scan.shape[0], row)
        return _distance(cv2.GaussianBlur(drawn, (0, 0), SMOOTH), scan) if drawn.shape[1] > 1 else math.inf

    own, row = min((far(asked.readings[0], baseline + d), baseline + d) for d in (0, -1, 1))
    return [own, *(far(text, row) for text in asked.readings[1:])]


_faces: _Faces | None = None  # the fonts a drawing process was started with


def _share_faces(paths: dict[str, str]) -> None:
    global _faces
    _faces = _Faces(paths)


def _ask_page(path: str, asked: list[_Asked], faces: _Faces) -> list[list[float] | None]:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return [None if gray is None else _distances(gray, a, faces) for a in asked]


def _ask_job(job: tuple[str, list[_Asked]]) -> list[list[float] | None]:
    return _ask_page(*job, _faces)


def _spelled(text: str) -> list[str]:
    """The words of a text, in the form they are counted in: apostrophes are all one character."""
    return words(text.replace("’", "'"))


class Readings:
    """The readings of a word that the book makes likelier than the one read."""

    def __init__(self, counts: Counter, listed: Callable[[str], bool], pairs: Iterable[tuple[str, str]],
                 apostrophe: str = "'") -> None:
        self._counts, self._listed = counts, listed  # both of words as _spelled gives them
        self._pairs = [(read, printed.replace("'", apostrophe)) for read, printed in pairs]
        self._memo: dict[str, tuple[tuple[str, int, float], ...]] = {}

    def _prints(self, text: str) -> int | None:
        """How often the book prints the word, one more when a word list has it; None when it is no single word."""
        found = _spelled(text)
        return self._counts[found[0]] + self._listed(found[0]) if len(found) == 1 else None

    def of(self, text: str) -> tuple[tuple[str, int, float], ...]:
        """Each reading, how often the book has it, and how many times likelier than the word read that makes it."""
        if text not in self._memo:
            own = max((self._prints(text) or 0) - 1, 0)  # this print of it is no evidence
            out: dict[str, tuple[int, float]] = {}
            # a letter by itself is not in the counts ("a" would lose to every word of two letters)
            asked = any(c.isalpha() for c in text) and sum(c.isalnum() for c in text) > 1
            for read, printed in self._pairs if asked else ():
                at = text.find(read)
                while at >= 0:
                    other = text[:at] + printed + text[at + len(read):]
                    # digits go ("1l" for "Il") but never stay or come: "41S." is a number, not a poor "4iS."
                    prints = None if any(c.isdigit() for c in other) else self._prints(other)
                    likelier = ((prints or 0) + 0.5) / (own + 0.5)
                    if prints and likelier >= LIKELIER and _spelled(other) != _spelled(text):
                        out[other] = prints, likelier
                    at = text.find(read, at + 1)
            self._memo[text] = tuple((other, *found) for other, found in out.items())
        return self._memo[text]


def _accents(text: str) -> tuple[str, int]:
    """The text without its accents, and how many it has."""
    parts = unicodedata.normalize("NFD", text)
    plain = "".join(c for c in parts if not unicodedata.combining(c))
    return plain, len(parts) - len(plain)


def _lead(confidence: float, read: str, other: str, likelier: float) -> float:
    """The share by which another reading must come nearer than the word read, `likelier` times as often printed."""
    (plain, marks), (other_plain, other_marks) = _accents(read), _accents(other)
    if plain == other_plain and other_marks < marks:
        return LEAD_ACCENT
    lead = next((lead for below, lead in LEADS if confidence < below), math.inf)
    return max(lead - LEAD_LESS * math.log(likelier / LIKELIER), 0.0)


def choose(confidence: float, readings: tuple[str, ...], distances: list[float], prints: list[tuple[int, float]]
           ) -> int | None:
    """Which of the other readings (from 0) takes the place of the word read, if any. Readings and distances begin
    with the word read; prints says of each other reading how often the book has it, and how many times likelier
    that makes it."""
    own = distances[0]
    if confidence >= SURE or not math.isfinite(own) or own <= 0:
        return None
    best: tuple[float, int] | None = None
    for i, (other, distance, (n, likelier)) in enumerate(zip(readings[1:], distances[1:], prints)):
        nearer = (own - distance) / own
        if nearer > _lead(confidence, readings[0], other, likelier):
            best = max(best or (-math.inf, 0), (nearer + COUNT_WEIGHT * math.log(n), i))
    return best[1] if best else None


def _marks_apart(first: str, second: str) -> bool:
    """Whether two readings differ in accents alone, of which the first has as many or more."""
    (plain, marks), (other, other_marks) = (_accents(t.translate(STROKES)) for t in (first, second))
    return first != second and plain == other and marks >= other_marks


def _digits_apart(first: str, second: str) -> bool:
    """Whether two readings differ in their letters and figures, some of which are figures."""
    a, b = (re.sub(r"[\W_]", "", t).lower() for t in (first, second))
    return a != b and any(c.isdigit() for c in a + b)


def is_asked(first: Reading, word: Word) -> bool:
    """Whether the first reader's word could stand in the place of the second's: a whole one it was sure of."""
    a, b = (sum(map(str.isalnum, t)) for t in (first.text, word.text))
    return first.confidence >= FIRST_SURE and abs(a - b) <= 1 and " " not in first.text and _spells(word)


def prefers_first(first: str, second: str, distances: list[float], listed: Callable[[str], bool]) -> bool:
    """Whether the first reader's word is the one printed, by how far each is from the scan (the second's first) and by
    the word lists."""
    if not all(map(math.isfinite, distances)) or distances[0] <= 0:
        return False
    nearer = (distances[0] - distances[1]) / distances[0]
    if _marks_apart(first, second) or _digits_apart(first, second):
        if nearer > FIRST_NEARER:
            return True
    (a, *more), (b, *others) = _spelled(first) or [""], _spelled(second) or [""]
    return (not more and not others and len(a) >= LISTED_LETTERS and a != b and listed(a) and not listed(b)
            and nearer > -FIRST_FARTHER)


def _changed_span(before: str, after: str) -> tuple[int, int, int]:
    """Where two texts differ: (start, end in before, end in after)."""
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    end = 0
    while end < min(len(before), len(after)) - start and before[-1 - end] == after[-1 - end]:
        end += 1
    return start, len(before) - end, len(after) - end


def _spells(word: Word) -> bool:
    return "".join(g.text for g in word.glyphs) == word.text and all(len(g.text) == 1 for g in word.glyphs)


def set_word(word: Word, text: str, advance: Callable[[str], float], em: float) -> bool:
    """Gives the word another text. The letters that stay keep their glyphs; the new ones share the place of those
    they replace by their widths in the font (advance: a text's width in ems; em: pixels per em). False, and
    nothing changed, when the word's glyphs do not spell it."""
    if not _spells(word):
        return False
    start, end, new_end = _changed_span(word.text, text)
    letters, old = text[start:new_end], word.glyphs[start:end]
    beside = old or word.glyphs[max(start - 1, 0):start + 1]  # letters put in between two others
    place = enclosing([g.box for g in beside])
    if not old:  # the seam between the two
        seam = word.glyphs[start].box.x if start < len(word.glyphs) else place.right
        place = Box(seam, place.y, 1, place.h)
    widths = [max(advance(c), 0.01) for c in letters]
    edges = [place.x + place.w * sum(widths[:i]) / sum(widths) for i in range(len(widths) + 1)] if letters else []
    # new origins go by the font's advances from a glyph whose origin is known: the nearest before, else the first
    # one replaced, else the one after; each with its place in the new text
    anchors = [(word.glyphs[i], i) for i in reversed(range(start))]
    anchors += [(g, start) for g in old[:1]] + [(g, new_end) for g in word.glyphs[end:end + 1]]
    anchor = next(((g.origin, advance(text[:at])) for g, at in anchors if g.origin is not None), None)
    new = []
    for i, c in enumerate(letters):
        x0 = round(edges[i])
        origin = anchor[0] + (advance(text[:start + i]) - anchor[1]) * em if anchor else None
        new.append(replace(beside[0], text=c, box=Box(x0, place.y, max(round(edges[i + 1]) - x0, 1), place.h),
                           confidence=min(g.confidence for g in beside), cluster_id=None, variant=0,
                           origin=None if origin is None else round(origin, 2)))
    word.glyphs[start:end] = new
    word.text = text
    return True


def _listed(book: Book) -> Callable[[str], bool]:
    lists = [lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    return lambda word: any(word in known for known in lists)


def _baseline(glyphs: list[Glyph]) -> float | None:
    stands = [g.baseline for g in glyphs if g.baseline is not None]
    return float(np.median(stands)) if stands else None


def _sides(line: Line, at: int, xh: float) -> tuple[int, int]:
    """Page x between which the ink of the line's word is looked for: a little beyond its box, up to half the gap
    to the next word."""
    box, reach = line.words[at].box, BESIDE * xh
    left = (box.x - line.words[at - 1].box.right) / 2 if at else reach
    right = (line.words[at + 1].box.x - box.right) / 2 if at + 1 < len(line.words) else reach
    return round(box.x - min(max(left, 0), reach)), round(box.right + min(max(right, 0), reach)) + 1


def _text_words(book: Book) -> Iterator[tuple[Page, Line, int, bool]]:
    """Every word of the book's text: its page, line and place in it, and whether it is whole (not one of the two
    parts of a word split at a line's end)."""
    for page in book.pages:
        split = False
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                for at, word in enumerate(line.words):
                    follows, split = split and at == 0, word.text.endswith(HYPHENS)
                    yield page, line, at, not split and not follows


class FontWordCheck:
    """The word check over a book whose fonts are built."""

    def __init__(self, workers: int = 1) -> None:
        self.workers = workers
        self.changes: list[tuple[int, str, str]] = []  # page, word before, word after

    def _answers(self, jobs: Iterable[tuple[str, list[_Asked]]], paths: dict[str, str],
                 pages: int) -> Iterator[list[list[float] | None]]:
        if self.workers > 1 and pages >= POOL_PAGES:
            with process_pool(self.workers, _share_faces, paths) as pool:
                yield from in_order(pool, _ask_job, jobs, 2 * self.workers)
        else:
            faces = _Faces(paths)
            yield from (_ask_page(path, asked, faces) for path, asked in jobs)

    def check(self, book: Book, fonts: list[Font], workspace: Workspace) -> int:
        """Changes the words another reading fits better; returns how many."""
        began = time.monotonic()
        paths = font_paths(book, fonts, workspace)
        if not paths:
            return 0
        faces, usual = _Faces(paths), book.styles[0].id
        counts, marks = Counter(), Counter()
        for _, line, at, _ in _text_words(book):
            counts.update(_spelled(line.words[at].text))
            marks.update(c for c in line.words[at].text if c in "'’")
        readings: dict[str, Readings] = {}  # by script: the confusions differ
        xheights = _line_xheights(book)
        listed = _listed(book)
        # each with what the book says of its other readings; None: it has one, the first reader's
        doubts: dict[int, tuple[Page, list[tuple[Word, _Asked, list[tuple[int, float]] | None]]]] = {}
        for page, line, at, whole in _text_words(book):
            word, xh = line.words[at], xheights.get(id(line), 0)
            style, script = word.style_id or usual, word.script or line.script or "Latn"
            baseline = _baseline(word.glyphs)
            if xh < MIN_XH or baseline is None or not faces.has(style, word.text):
                continue

            def ask(*others: str) -> _Asked:
                return _Asked(style, (word.text, *others), word.box, _sides(line, at, xh), (line.box.x, line.box.right),
                              baseline, xh)

            if word.first and is_asked(word.first, word) and faces.has(style, word.first.text):
                doubts.setdefault(page.index, (page, []))[1].append((word, ask(word.first.text), None))
            if word.confidence >= SURE or not whole or not unicodedata.is_normalized("NFC", word.text):
                continue
            if script not in readings:
                readings[script] = Readings(counts, listed, confusions(script), "’" if marks["’"] > marks["'"] else "'")
            others = [o for o in readings[script].of(word.text) if faces.has(style, o[0])]
            if others:
                doubts.setdefault(page.index, (page, []))[1].append((word, ask(*(o[0] for o in others)),
                                                                     [o[1:] for o in others]))
        jobs = ((str(workspace.to_absolute(page.images.gray)), [asked for _, asked, _ in found])
                for page, found in doubts.values())
        before = len(self.changes)
        for (page, found), answers in zip(doubts.values(), self._answers(jobs, paths, len(doubts))):
            for (word, asked, prints), distances in zip(found, answers):
                if distances is None or word.text != asked.readings[0]:  # the first reader's word stands there now
                    continue
                if prints is None:
                    best = 0 if prefers_first(asked.readings[1], word.text, distances, listed) else None
                else:
                    best = choose(word.confidence, asked.readings, distances, prints)
                if best is None:
                    continue
                old, new = word.text, asked.readings[best + 1]
                if set_word(word, new, functools.partial(faces.advance, asked.style), asked.xh / XHEIGHT_EM):
                    self.changes.append((page.index, old, new))
                    log.debug("words: p%d %r -> %r", page.index, old, new)
        log.info("words: %d set in the book's fonts, %d changed (%.1f s)", sum(len(f) for _, f in doubts.values()),
                 len(self.changes) - before, time.monotonic() - began)
        return len(self.changes) - before
