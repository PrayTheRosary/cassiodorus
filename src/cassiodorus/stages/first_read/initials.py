"""A book's drop caps: which are prints of one design, and what letter they are.

A printer had one set of initials, or a few, and used each letter over and over. So the prints of one design are found
by comparing the initials with each other, before anything is known of their letters, and settle their letter together:
beside one the word is misread, beside another no word of the book fits, but all of them are the same letter. It is the
letter that, put before the first words of the lines beside them, makes words the book prints elsewhere ("Uos" ->
"Quos"), and that Tesseract reads in the caps. No letter at all is an answer too: an ornament that stands where an
initial does has whole words beside it.

The letter is kept as the line's initial (Line.initial), so the line's text reads whole while its words stay as printed.
The page keeps the prints of each design of known letter (Page.initials), for stage 4 to build a font from.
Kept per initial is a small picture (HEIGHT x WIDTH bytes), so a missal's thousands of them stay small.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Glyph, Initial, Line, enclosing, with_initial

HEIGHT, WIDTH = 32, 64  # of an initial's picture, its height scaled to HEIGHT
SOFT = 0.4  # pixels its edges are blurred by, so that a ragged edge is a small difference
SHIFT = 2, 2  # prints are compared at up to this many pixels to the side, and up or down
ALIKE = 0.76  # prints are of one design when their pictures correlate by this much on average...
SPOT = 5  # ...and no spot of this many pixels a side...
APART = 0.45  # ...differs in its share of ink by more than this: E and F, C and G differ in one spot only
SAME_HEIGHT = 0.16  # initials of one design are equally tall to within this (logarithm of the ratio)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LEADING_LETTERS = re.compile(r"[^\W\d_]+")
LEXICON_SCORE = 3  # a word in the word list counts as printed this many times more
MIN_SCORE = 3  # a word beside a cap says something of its letter when the words it can make count this much
WORD_TRUST = 0.9  # chance that the word beside a design's print is its word, well read
WHOLE_WORD = 0.3  # a word beside a cap is this much less likely to be whole without its letter
READ_TRUST = 0.3  # chance that a design read as some letter is read as its own
SURE = 2.5  # a design's letter is this much more likely than the next (natural logarithm: 12 times)
PRINTS = 3  # a design has at least this many prints for a font: a single initial stays a picture
LEAD = 2.0  # a single cap's letter has this many times the next letter's score
HINT_WEIGHT = 2  # each read of a cap that names a letter adds this many times its book count


@dataclass(frozen=True)
class Cap:
    """A drop cap found on a page, and the line it stands beside."""

    page: int
    box: Box
    line_id: str | None  # the line of its first row; None when no line was read there
    hints: tuple[str, ...]  # Tesseract's reads of it as one capital letter: on the page, and alone
    height: float  # in lines of text
    picture: np.ndarray


@dataclass
class Design:
    """Initials of one shape: which ones, how tall in lines of text, and the sum of their pictures, each of length 1:
    a picture's product with the mean is then its average correlation with the design's prints."""

    members: list[int]
    height: float
    total: np.ndarray
    ink: np.ndarray  # the sum of the pictures as they are

    @property
    def mean(self) -> np.ndarray:
        return self.total / len(self.members)


def cap_picture(ink: np.ndarray) -> np.ndarray:
    """An initial's ink (true where there is some) as a small picture, 0 to 255, at the left of its canvas."""
    width = min(max(round(ink.shape[1] * HEIGHT / ink.shape[0]), 1), WIDTH)
    out = np.zeros((HEIGHT, WIDTH), np.uint8)
    out[:, :width] = cv2.resize(ink.astype(np.uint8) * 255, (width, HEIGHT), interpolation=cv2.INTER_AREA)
    return out


def _look(small: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(small.astype(np.float32) / 255, (0, 0), SOFT)


def _unit(img: np.ndarray) -> np.ndarray:
    return img / max(float(np.linalg.norm(img)), 1e-6)


def _views(img: np.ndarray) -> np.ndarray:
    """A picture at every shift it is compared at, one flat row each."""
    across, down = SHIFT
    padded = np.pad(img, ((down, down), (across, across)))
    return np.stack([padded[y:y + HEIGHT, x:x + WIDTH].ravel()
                     for y in range(2 * down + 1) for x in range(2 * across + 1)])


def _spots(img: np.ndarray) -> np.ndarray:
    """The share of ink in the spot around each pixel."""
    return cv2.blur(img.reshape(HEIGHT, WIDTH), (SPOT, SPOT), borderType=cv2.BORDER_CONSTANT)


def _collect(pictures: Sequence[np.ndarray], heights: Sequence[float]) -> list[Design]:
    """Each print with the design it is most like, or as the first of a new one."""
    found: list[Design] = []
    room = np.zeros((64, HEIGHT * WIDTH), np.float32)  # the designs' means, and room for more
    tall = np.log(np.asarray(heights, float))
    firsts: list[int] = []  # each design's first print
    for i, small in enumerate(pictures):
        img = _look(small)
        views = _views(img)
        length = max(float(np.linalg.norm(img)), 1e-6)
        alike = room[:len(found)] @ views.T / length  # designs x shifts
        alike[np.abs(tall[firsts] - tall[i]) >= SAME_HEIGHT] = -1
        for k in np.argsort(-alike.max(axis=1)) if found else ():
            view = int(np.argmax(alike[k]))
            if alike[k, view] < ALIKE:
                k = -1
                break
            if np.abs(_spots(views[view]) - _spots(found[k].ink / len(found[k].members))).max() <= APART:
                break
        else:
            k = -1
        if k < 0:
            view = len(views) // 2  # not shifted
            found.append(Design([], heights[i], *np.zeros((2, HEIGHT * WIDTH), np.float32)))
            firsts.append(i)
            if len(found) > len(room):
                room = np.concatenate([room, np.zeros_like(room)])
        found[k].members.append(i)
        found[k].total += views[view] / length
        found[k].ink += views[view]
        room[k] = found[k].mean
    return found


def _joined(found: list[Design]) -> list[Design]:
    """The designs, those that are one put together: the nearest two first, by how alike their prints are on average."""
    if len(found) < 2:
        return found
    means = np.stack([d.mean for d in found])
    across, down = SHIFT
    padded = np.pad(means.reshape(-1, HEIGHT, WIDTH), ((0, 0), (down, down), (across, across)))
    alike = np.full((len(found), len(found)), -1, np.float32)
    for y in range(2 * down + 1):
        for x in range(2 * across + 1):
            np.maximum(alike, means @ padded[:, y:y + HEIGHT, x:x + WIDTH].reshape(len(found), -1).T, out=alike)
    tall = np.log([d.height for d in found])
    alike[np.abs(tall[:, None] - tall) >= SAME_HEIGHT] = -1
    alike = np.minimum(alike, alike.T)
    np.fill_diagonal(alike, -1)
    sizes = np.array([len(d.members) for d in found], float)
    left = dict(enumerate(found))
    while len(left) > 1:
        i, j = divmod(int(np.argmax(alike)), len(found))
        if alike[i, j] < ALIKE:
            break
        if (sizes[i], j) < (sizes[j], i):
            i, j = j, i  # the design with fewer prints joins the other
        one, other = left[i], left[j]
        views, inks = _views(other.total.reshape(HEIGHT, WIDTH)), _views(other.ink.reshape(HEIGHT, WIDTH))
        view = int(np.argmax(views @ one.total))
        if np.abs(_spots(inks[view]) / sizes[j] - _spots(one.ink) / sizes[i]).max() > APART:
            alike[i, j] = alike[j, i] = -1
            continue
        alike[i] = alike[:, i] = (sizes[i] * alike[i] + sizes[j] * alike[j]) / (sizes[i] + sizes[j])
        alike[i, i] = alike[j] = alike[:, j] = -1
        sizes[i] += sizes[j]
        one.total += views[view]
        one.ink += inks[view]
        one.members += left.pop(j).members
    return list(left.values())


def designs(pictures: Sequence[np.ndarray], heights: Sequence[float]) -> list[Design]:
    """The designs among a book's initials, the most used first: from their pictures, and heights in lines of text."""
    return sorted(_joined(_collect(pictures, heights)), key=lambda d: -len(d.members))


def fold(word: str) -> str:
    """A word for counting: lower case, without accents (é, ë), long s as s."""
    decomposed = unicodedata.normalize("NFD", word.replace("ſ", "s").lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def _counts(book: Book, skip: set[tuple[int, str]]) -> Counter:
    """How often the book prints each word (folded), leaving out the first words of the lines in skip:
    those beside drop caps, where Tesseract makes the same misreading at every cap ("Nillo")."""
    counts: Counter = Counter()
    for page in book.pages:
        for region in page.regions:
            if region.type in TEXT_REGIONS:
                for line in region.lines:
                    for w in line.words[1 if (page.index, line.id) in skip else 0:]:
                        m = LEADING_LETTERS.match(w.text)
                        if m:
                            counts[fold(m.group())] += 1
    return counts


def _score(word: str, counts: Counter, lexicons: list[frozenset[str]]) -> int:
    """How much a word is one of the book's: it must print it elsewhere; the word list only adds weight."""
    known = fold(word)
    score = counts[known]
    if score and any(known in lex or known.replace("æ", "ae").replace("œ", "oe") in lex for lex in lexicons):
        score += LEXICON_SCORE
    return score


def cap_letter(word: str, hints: tuple[str, ...], counts: Counter, lexicons: list[frozenset[str]]) -> str:
    """The drop cap's letter that best completes the first word beside it, or "" when none is clear."""
    m = LEADING_LETTERS.match(word)
    if not m:
        return ""
    scores = {a: _score(with_initial(a, m.group()), counts, lexicons) * (1 + HINT_WEIGHT * hints.count(a))
              for a in LETTERS}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best, top), (_, second) = ranked[0], ranked[1]
    return best if top >= MIN_SCORE and top >= LEAD * second else ""


def design_letter(words: list[str], hints: Counter, prints: int, counts: Counter,
                  lexicons: list[frozenset[str]]) -> str | None:
    """The letter of a design from the first words beside its prints and Tesseract's reads of them; "" when it is no
    letter, None when that is not clear. The same word or read over and over is no new evidence each time: it counts
    by the logarithm of how often it came."""
    answers = ["", *LETTERS]
    likely = np.zeros(len(answers))
    whole = fits = 0
    for word, n in Counter(words).items():
        scores = np.array([_score(with_initial(a, word) if a else word, counts, lexicons) for a in answers], float)
        if scores.sum() < MIN_SCORE:
            continue  # misread, or printed only here
        scores[0] *= WHOLE_WORD
        fits += n
        whole += n * bool(scores.argmax() == 0)
        likely += (1 + math.log(n)) * np.log(WORD_TRUST * scores / scores.sum() + (1 - WORD_TRUST) / len(answers))
    for read, n in hints.items():
        chance = np.array([1 / len(LETTERS), *(READ_TRUST if a == read else (1 - READ_TRUST) / (len(LETTERS) - 1)
                                               for a in LETTERS)])
        likely += (1 + math.log(n)) * np.log(chance)
    most = max(hints.values(), default=0)
    if not fits and 3 * most < 2 * max(prints, hints.total()):
        return None  # a few reads alone, or many different ones: so is a shape read that Tesseract does not know
    second, best = np.argsort(likely)[-2:]
    if likely[best] - likely[second] < SURE or (best == 0 and 2 * whole <= fits):
        return None  # a mixed design fits no letter, but its words are not whole either
    return answers[best]


def _letters(caps: list[Cap], beside: list[str], counts: Counter,
             lexicons: list[frozenset[str]]) -> tuple[list[str], dict[int, str]]:
    """Each cap's letter: its design's, or where that is not clear, the one its own word and reads give. Also the names
    of the designs of known letter, by cap."""
    first = [m.group() if (m := LEADING_LETTERS.search(word)) else "" for word in beside]
    # most printers set the letter after an initial as a capital: a small one there is of another line, or misread
    capital = 2 * sum(w[0].isupper() for w in first if w) > sum(bool(w) for w in first)
    letters, named = [""] * len(caps), {}
    for n, design in enumerate(designs([c.picture for c in caps], [c.height for c in caps])):
        words = [first[i] for i in design.members if first[i] and (first[i][0].isupper() or not capital)]
        hints = Counter(h for i in design.members for h in caps[i].hints if h in LETTERS)
        letter = design_letter(words, hints, len(design.members), counts, lexicons)
        for i in design.members:
            letters[i] = cap_letter(beside[i], caps[i].hints, counts, lexicons) if letter is None else letter
            if letter and len(design.members) >= PRINTS:
                named[i] = f"initial{n}"
    return letters, named


def _without_doubled(line: Line, letter: str, counts: Counter, lexicons: list[frozenset[str]]) -> Line:
    """The line without its initial's letter at the head of its first word, where a reader saw the initial too and read
    it into the line ("PReces" beside a P)."""
    word = line.words[0]
    m = LEADING_LETTERS.match(word.text)
    if m is None or len(m.group()) < 2 or fold(m.group()[0]) != fold(letter) or len(word.glyphs) < 2 \
            or word.glyphs[0].text != word.text[0]:
        return line
    once, twice = (_score(w, counts, lexicons) for w in (m.group(), with_initial(letter, m.group())))
    # an initial is followed by one capital, seldom by two
    if once < twice or (once == twice and not m.group()[:2].isupper()):
        return line
    first, second, *rest = word.glyphs
    second = replace(second, box=enclosing([first.box, second.box]))  # the letter had no ink of its own
    return replace(line, words=[replace(word, text=word.text[1:], glyphs=[second, *rest]), *line.words[1:]])


def letter_caps(book: Book, caps: list[Cap], lexicons: list[frozenset[str]]) -> tuple[Book, int]:
    """The book with each drop cap's letter set on the line beside it, and the designs' prints on their pages; how many
    letters were set."""
    if not caps:
        return book, 0
    wanted = {(c.page, c.line_id): i for i, c in enumerate(caps) if c.line_id}
    beside = [""] * len(caps)
    for page in book.pages:
        for region in page.regions:
            for line in region.lines:
                i = wanted.get((page.index, line.id))
                if i is not None and line.words:
                    beside[i] = line.words[0].text
    counts = _counts(book, set(wanted))
    letters, named = _letters(caps, beside, counts, lexicons)
    touched = {c.page for c in caps}
    prints: dict[int, list[Initial]] = {}
    for i, design in sorted(named.items()):
        prints.setdefault(caps[i].page, []).append(
            Initial(Glyph(letters[i], caps[i].box, cluster_id=design), caps[i].line_id))
    pages, done = [], 0
    for page in book.pages:
        if page.index in touched:
            regions = []
            for region in page.regions:
                lines = []
                for line in region.lines:
                    i = wanted.get((page.index, line.id))
                    if i is not None and line.words and letters[i]:
                        line = replace(_without_doubled(line, letters[i], counts, lexicons), initial=letters[i])
                        done += 1
                    lines.append(line)
                regions.append(replace(region, lines=lines))
            page = replace(page, regions=regions, initials=prints.get(page.index, []))
        pages.append(page)
    return replace(book, pages=pages), done
