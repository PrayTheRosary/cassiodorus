"""The inks a book is printed in, and which of them each word is in.

Each letter's color is measured against the paper of its own line (scans have color casts, paper yellows)
and compared, by hue and strength alone (Lab a and b), with the ink most of the book is printed in. On 9 pages
of a missal, 20,571 of 23,097 letters lie within 10 of it, 2,465 at 55 or more (the red ones) and 61 between; of
about 150,000 letters in 21 one-ink books scanned in color, none reached 30. Letters that stand apart are gathered
by hue into the book's few other inks, and every word gets exactly one of those, not a shade of its own.

Those letters show which inks the book has; the rest of an ink can be paler. In a breviary of 1888 on yellowed
paper the thin red letters lie 15 to 40 from the black ones, which stay within 10 of their page's own black. So a
letter is in an ink from halfway between its page's black and that ink.

A word may change ink once, where a letter does ("Deus" with a red D): more changes than that are noise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Glyph, Ink, Line, Page, Rule, Word
from .page_color import color_page, on_white

log = logging.getLogger(__name__)

APART = 30.0  # Lab a-b distance from the usual ink at which a letter shows that the book has another
SAME_HUE = 30.0  # degrees of hue within which letters are in the same ink
HALFWAY = 0.5  # share of the way to an ink from which a letter is in it, if that is less than APART
MIN_LETTERS = 20  # letters an ink needs in the whole book, and a page to have a black of its own
MIN_PAPER = 50  # pixels of paper a line needs to measure its paper by
RULE_PAPER = 4  # pixels of paper around a rule to measure it by
CORE = 4  # power of a pixel's weight by which it counts for the color
CHANGE_COST = 0.05  # share of a word's ink that a change of ink within it must explain


@dataclass(frozen=True)
class _Found:
    """An ink of the book besides the usual one."""

    hue: float  # degrees in Lab a-b, seen from the usual ink
    strength: float  # its letters' median distance from the usual ink
    rgb: tuple[int, int, int]


@dataclass
class _Letters:
    """A page's letters: which word each is in, and its ink. One row a letter."""

    words: list[Word]
    word: np.ndarray  # row in `words`
    index: np.ndarray  # its place among the word's glyphs
    weight: np.ndarray  # how much ink it shows
    ab: np.ndarray  # Lab a and b of its ink on white paper
    rgb: np.ndarray
    initials: int  # words from this one on are the page's drop caps, a word each...
    rules: list[Rule]  # ...and the last ones its rules


def _line_letters(line: Line, image: np.ndarray, ink: np.ndarray) -> list[tuple[int, int, float, np.ndarray]]:
    """(word, glyph, weight, [a, b, r, g, b]) for each letter of a line with ink in its box. A pixel counts by
    the cube of its darkness in its darkest channel: strokes' cores, not their pale edges. The color itself is that of
    the darkest pixels alone, as the letters are set in solid ink."""
    x0, y0 = max(line.box.x, 0), max(line.box.y, 0)
    crop, mask = image[y0:line.box.bottom, x0:line.box.right], ink[y0:line.box.bottom, x0:line.box.right]
    paper = crop[~mask]
    if len(paper) < MIN_PAPER or not mask.any():
        return []
    white = on_white(crop, np.median(paper, axis=0))
    weight = np.where(mask, ((255.0 - white.min(2)) / 255.0) ** 3, 0.0)
    core = weight ** CORE
    lab = cv2.cvtColor(white / 255.0, cv2.COLOR_BGR2Lab)
    values = np.dstack((weight, lab[..., 1:] * weight[..., None], core, white[..., ::-1] * core[..., None]))
    sums = np.concatenate((np.zeros((1, 7)), np.cumsum(values.sum(0), axis=0)))
    out = []
    for w, word in enumerate(line.words):
        for k, g in enumerate(word.glyphs):
            a, b = np.clip((g.box.x - x0, g.box.right - x0), 0, len(sums) - 1)
            total = sums[b] - sums[a]
            if total[0] > 1.0:
                out.append((w, k, float(total[0]), np.concatenate((total[1:3] / total[0], total[4:] / total[3]))))
    return out


def _page_letters(page: Page, workspace: Workspace) -> _Letters | None:
    """None when the page is not in color."""
    image = color_page(page, workspace)
    bilevel = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE) if page.images.bilevel else None
    if image is None or bilevel is None or bilevel.shape != image.shape[:2]:
        return None
    ink = bilevel < 128
    words: list[Word] = []
    rows = []
    for region in page.regions:
        if region.type not in TEXT_REGIONS or region.fallback_image is not None:
            continue
        for line in region.lines:
            rows += [(len(words) + w, k, weight, *values) for w, k, weight, values in _line_letters(line, image, ink)]
            words += line.words
    text = len(words)
    for initial in page.initials:
        g = initial.letter
        line = Line("", g.box, [Word(g.text, g.box, glyphs=[g])])
        rows += [(len(words), k, weight, *values) for _, k, weight, values in _line_letters(line, image, ink)]
        words += line.words
    for rule in page.rules:
        b = rule.box
        x, y = max(b.x - RULE_PAPER, 0), max(b.y - RULE_PAPER, 0)
        box = Box(x, y, b.right + RULE_PAPER - x, b.bottom + RULE_PAPER - y)
        line = Line("", box, [Word("", box, glyphs=[Glyph("", box)])])
        rows += [(len(words), k, weight, *values) for _, k, weight, values in _line_letters(line, image, ink)]
        words += line.words
    table = np.array(rows, np.float32).reshape(-1, 8)
    return _Letters(words, table[:, 0].astype(np.int64), table[:, 1].astype(np.int64), table[:, 2], table[:, 3:5],
                    table[:, 5:8], text, page.rules)


def _hue(ab: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(ab[:, 1], ab[:, 0]))


def _hue_apart(hues: np.ndarray, hue: float) -> np.ndarray:
    return np.abs((hues - hue + 180.0) % 360.0 - 180.0)


def _find_inks(ab: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, list[_Found]]:
    """The usual ink's a and b, and the other inks, commonest first."""
    usual = np.median(ab, axis=0)
    away = ab - usual
    apart = np.hypot(away[:, 0], away[:, 1])
    far = apart >= APART
    hues, apart, colors = _hue(away[far]), apart[far], rgb[far]
    inks = []
    while len(hues) >= MIN_LETTERS:
        near = [int((_hue_apart(hues, h) <= SAME_HUE / 2).sum()) for h in range(-180, 180, 5)]
        peak = float(range(-180, 180, 5)[int(np.argmax(near))])
        same = _hue_apart(hues, peak) <= SAME_HUE
        if same.sum() < MIN_LETTERS:
            break
        turn = (hues[same] - peak + 180.0) % 360.0 - 180.0
        color = np.rint(np.median(colors[same], axis=0)).astype(int)
        inks.append(_Found(peak + float(np.median(turn)), float(np.median(apart[same])),
                           (int(color[0]), int(color[1]), int(color[2]))))
        hues, apart, colors = hues[~same], apart[~same], colors[~same]
    return usual, inks


def _page_black(ab: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """The usual ink's a and b on one page, whose paper and light have a cast of their own."""
    near = ab[np.hypot(*(ab - usual).T) < APART * HALFWAY]
    return np.median(near, axis=0) if len(near) >= MIN_LETTERS else usual


def _letter_inks(ab: np.ndarray, usual: np.ndarray, inks: list[_Found]) -> np.ndarray:
    """0 for a letter in the usual ink, n for one in the n-th other ink."""
    away = ab - usual
    out = np.zeros(len(ab), np.int64)
    if len(ab) and inks:
        apart = np.stack([_hue_apart(_hue(away), ink.hue) for ink in inks], axis=1)
        nearest = apart.argmin(1)
        least = np.array([min(APART, ink.strength * HALFWAY) for ink in inks])[nearest]
        colored = (np.hypot(away[:, 0], away[:, 1]) >= least) & (apart.min(1) <= SAME_HUE)
        out[colored] = nearest[colored] + 1
    return out


def _word_inks(inks: np.ndarray, weight: np.ndarray, count: int) -> tuple[int, int, int]:
    """(ink of the first letters, letters in it, ink of the rest) for a word, which may change ink once: the
    choice that leaves the least of its ink unexplained. `inks` and `weight` have a row per letter."""
    by_ink = np.zeros((len(inks), count))
    by_ink[np.arange(len(inks)), inks] = weight
    before = np.concatenate((np.zeros((1, count)), np.cumsum(by_ink, axis=0)))
    total = before[-1]
    whole = int(total.argmax())
    best, kept = (whole, len(inks), whole), total[whole]
    for k in range(1, len(inks)):
        after = total - before[k]
        got = before[k].max() + after.max() - CHANGE_COST * total.sum()
        if got > kept:
            best, kept = (int(before[k].argmax()), k, int(after.argmax())), got
    return best


def _color_words(letters: _Letters, usual: np.ndarray, inks: list[_Found], ids: list[str]) -> int:
    """Set the ink of the page's words and letters; how many words are not wholly in the usual ink."""
    found = _letter_inks(letters.ab, _page_black(letters.ab, usual), inks)
    colored = 0
    for w in np.unique(letters.word[found > 0]):
        rows = np.flatnonzero(letters.word == w)
        first, k, rest = _word_inks(found[rows], letters.weight[rows], len(ids))
        if first == rest == 0:
            continue
        word = letters.words[w]
        main = first if k * 2 > len(rows) else rest
        word.ink = ids[main] if main else None
        change = int(letters.index[rows[k]]) if k < len(rows) else len(word.glyphs)
        for g, glyph in enumerate(word.glyphs):
            own = first if g < change else rest
            glyph.ink = ids[own] if own != main else None
        colored += 1
    return colored


def find_inks(book: Book, workspace: Workspace, workers: int = 1) -> Book:
    """`book`, its words marked with their inks (in place) and its inks listed; as it was if it has one ink."""
    pages = [p for p in map_pages(workers, "inks", book.pages, lambda page: _page_letters(page, workspace))
             if p is not None]
    if not pages or not sum(len(p.ab) for p in pages):
        return book
    usual, inks = _find_inks(np.concatenate([p.ab for p in pages]), np.concatenate([p.rgb for p in pages]))
    if not inks:
        log.info("inks: one ink")
        return book
    ids = [f"ink{n}" for n in range(len(inks) + 1)]
    colored = sum(_color_words(p, usual, inks, ids) for p in pages)
    for page in pages:
        for word in page.words[page.initials:]:
            word.glyphs[0].ink = word.ink
        for rule, word in zip(page.rules, page.words[len(page.words) - len(page.rules):]):
            rule.ink = word.ink
    book.inks = [Ink(ids[0], (0, 0, 0)), *(Ink(i, ink.rgb) for i, ink in zip(ids[1:], inks))]
    log.info("inks: %s; %d words not in the usual ink", ", ".join(f"{i.id} #%02x%02x%02x" % i.rgb for i in book.inks),
             colored)
    return book
