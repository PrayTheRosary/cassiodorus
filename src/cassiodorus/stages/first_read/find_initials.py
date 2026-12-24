"""A book's drop caps: which are prints of one design, and what letter they are.

A printer had one set of initials, or a few, and used each letter over and over. So the prints of one design are found
by comparing the initials with each other, before anything is known of their letters, and settle their letter together:
beside one the word is misread, beside another no word of the book fits, but all of them are the same letter. It is the
letter that, put before the first words of the lines beside them, makes words the book prints elsewhere ("Uos" ->
"Quos"), and that Tesseract reads in the caps. No letter at all is an answer too: an ornament that stands where an
initial does has whole words beside it.

The letter is kept as the line's initial (Line.initial), so the line's text reads whole while its words stay as printed.
The page keeps the prints of each design of known letter (Page.initials), for stage 4 to build a font from.
Kept per initial is a small picture (PICTURE_HEIGHT_PX x PICTURE_WIDTH_PX bytes), so a missal's thousands of them stay
small.
"""

from __future__ import annotations

import math
import re
import unicodedata
from array import array
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from cassiodorus.shared.model import (TEXT_REGIONS, Book, Box, Glyph, Initial, Line, Word, find_enclosing_box,
                                      prepend_initial)

PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX = 32, 64  # of an initial's picture, its height scaled to PICTURE_HEIGHT_PX
EDGE_BLUR_PX = 0.4  # pixels its edges are blurred by, so that a ragged edge is a small difference
MAX_SHIFT_PX = 2, 2  # prints are compared at up to this many pixels to the side, and up or down
MIN_DESIGN_CORRELATION = 0.76  # prints are of one design when their pictures correlate by this much on average...
SPOT_SIDE_PX = 5  # ...and no spot of this many pixels a side...
# ...differs in its share of ink by more than this: E and F, C and G differ in one spot only
MAX_SPOT_INK_DIFFERENCE_SHARE = 0.45
MAX_HEIGHT_LOG_RATIO = 0.16  # initials of one design are equally tall to within this (logarithm of the ratio)

CAPITAL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LEADING_LETTERS = re.compile(r"[^\W\d_]+")
LEXICON_WORD_BONUS = 3  # a word in the word list counts as printed this many times more
MIN_WORD_SCORE = 3  # a word beside a cap says something of its letter when the words it can make count this much
WELL_READ_WORD_PROBABILITY = 0.9  # chance that the word beside a design's print is its word, well read
WHOLE_WORD_WEIGHT = 0.3  # a word beside a cap is this much less likely to be whole without its letter
CORRECT_READ_PROBABILITY = 0.3  # chance that a design read as some letter is read as its own
MIN_LETTER_LOG_ODDS = 2.5  # a design's letter is this much more likely than the next (natural logarithm: 12 times)
# a design is mixed, different letters in frames alike, when of the words beside its prints that name a letter this share
# names another than the design's, and at least this many different words do: a pure one has up to 3 that are misread
MIN_MIXED_DESIGN_SHARE = 0.25
MIN_CONTRADICTING_WORDS = 4
MIN_PRINTS_FOR_FONT = 3  # a design has at least this many prints for a font: a single initial stays a picture
MIN_SCORE_LEAD_RATIO = 2.0  # a single cap's letter has this many times the next letter's score
MIN_LETTERS_TO_RESTORE = 3  # letters read of a word at least, for the capital it lost to be known by them
CAPITAL_WIDTH_RATIO = 0.8  # width of a capital that touches a cap, as a share of the height of the word it begins
MIN_AGREEING_HINTS = 2  # as many reads of a cap itself say more than the letter read into the word beside it
MAX_INKLESS_LETTER_WIDTH_RATIO = 0.1  # width of a letter without ink of its own, as a share of its word's height...
MIN_INKLESS_LETTER_OVERLAP_SHARE = 0.5  # ...or the share of its box that lies in the next letters' boxes...
MAX_SLIVER_WIDTH_SHARE = 0.6  # ...or its width for its height, as a share of what the book prints of that capital
MAX_SHARED_WIDTH_CAPITAL_SHARE = 0.5  # ...or its width with the next letter's: at most that letter's usual width and
# this share of its own usual one...
MIN_CAPITAL_IN_CAP_SHARE = 0.5  # ...or the share of its box that lies in the drop cap's
MIN_LETTERS_FOR_WIDTH = 5  # a letter's usual width is known from this many prints at least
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
    line_id_above: str | None = None  # the line a little higher, a heading's or its first after all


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


def assign_cap_letters(book: Book, caps: list[Cap], lexicons: list[frozenset[str]]) -> tuple[Book, int]:
    """The book with each drop cap's letter set on the line beside it, and the designs' prints on their pages; how many
    letters were set."""
    if not caps:
        return book, 0
    box_by_line = {(c.page, c.line_id): c.box for c in caps}
    lines_beside = set(box_by_line)
    letter_widths: dict[str, float] | None = _measure_letter_widths(book, lines_beside)
    if _has_capital_after_caps(book, box_by_line, letter_widths):
        letter_widths = None  # a capital beside a cap is then the line's own, also where it touches the cap
    first_words = {(page.index, line.id): _part_read_cap(line.words[0], letter_widths,
                                                         box_by_line.get((page.index, line.id)))
                   for page in book.pages for region in page.regions for line in region.lines if line.words}
    counts = _count_words(book, lines_beside)
    letters, design_names = _choose_letters(caps, [first_words.get((c.page, c.line_id), ("", "")) for c in caps],
                                            counts, lexicons)
    caps = [_move_to_line_above(cap, letter, first_words, counts, lexicons) for cap, letter in zip(caps, letters)]
    cap_by_line = {(c.page, c.line_id): i for i, c in enumerate(caps) if c.line_id}
    cap_pages = {c.page for c in caps}
    prints_by_page: dict[int, list[Initial]] = {}
    for cap_idx, design in sorted(design_names.items()):
        prints_by_page.setdefault(caps[cap_idx].page, []).append(
            Initial(Glyph(letters[cap_idx], caps[cap_idx].box, cluster_id=design), caps[cap_idx].line_id))
    pages, lettered_count = [], 0
    for page in book.pages:
        if page.index in cap_pages:
            regions = []
            for region in page.regions:
                lines = []
                for line in region.lines:
                    cap_idx = cap_by_line.get((page.index, line.id))
                    if cap_idx is not None and line.words and letters[cap_idx]:
                        line = _drop_doubled_letter(line, letters[cap_idx], counts, lexicons, letter_widths,
                                                    caps[cap_idx].box)
                        line = replace(_restore_capital(line, letters[cap_idx], counts, lexicons),
                                       initial=letters[cap_idx])
                        lettered_count += 1
                    lines.append(line)
                regions.append(replace(region, lines=lines))
            page = replace(page, regions=regions, initials=prints_by_page.get(page.index, []))
        pages.append(page)
    return replace(book, pages=pages), lettered_count


def make_cap_picture(ink: np.ndarray) -> np.ndarray:
    """An initial's ink (true where there is some) as a small picture, 0 to 255, at the left of its canvas."""
    width = min(max(round(ink.shape[1] * PICTURE_HEIGHT_PX / ink.shape[0]), 1), PICTURE_WIDTH_PX)
    picture = np.zeros((PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX), np.uint8)
    picture[:, :width] = cv2.resize(ink.astype(np.uint8) * 255, (width, PICTURE_HEIGHT_PX),
                                    interpolation=cv2.INTER_AREA)
    return picture


def find_designs(pictures: Sequence[np.ndarray], heights: Sequence[float]) -> list[Design]:
    """The designs among a book's initials, the most used first: from their pictures, and heights in lines of text."""
    return sorted(_join_designs(_group_by_design(pictures, heights)), key=lambda d: -len(d.members))


def fold_word(word: str) -> str:
    """A word for counting: lower case, without accents (é, ë), long s as s."""
    decomposed = unicodedata.normalize("NFD", word.replace("ſ", "s").lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def choose_cap_letter(word: str, hints: tuple[str, ...], counts: Counter, lexicons: list[frozenset[str]]) -> str:
    """The drop cap's letter that best completes the first word beside it, or "" when none is clear."""
    match = LEADING_LETTERS.match(word)
    if not match:
        return ""
    scores = {a: _score_word(prepend_initial(a, match.group()), counts, lexicons) * (1 + HINT_WEIGHT * hints.count(a))
              for a in CAPITAL_LETTERS}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best_letter, best_score), (_, second_score) = ranked[0], ranked[1]
    return best_letter if best_score >= MIN_WORD_SCORE and best_score >= MIN_SCORE_LEAD_RATIO * second_score else ""


def choose_design_letter(words: list[str], hints: Counter, print_count: int, counts: Counter,
                         lexicons: list[frozenset[str]]) -> str | None:
    """The letter of a design from the first words beside its prints and Tesseract's reads of them; "" when it is no
    letter, None when that is not clear. The same word or read over and over is no new evidence each time: it counts
    by the logarithm of how often it came."""
    answers = ["", *CAPITAL_LETTERS]
    log_likelihoods = np.zeros(len(answers))
    whole_count = fitting_count = 0
    for word, times in Counter(words).items():
        scores = np.array([_score_word(prepend_initial(a, word) if a else word, counts, lexicons) for a in answers],
                          float)
        if scores.sum() < MIN_WORD_SCORE:
            continue  # misread, or printed only here
        scores[0] *= WHOLE_WORD_WEIGHT
        fitting_count += times
        whole_count += times * bool(scores.argmax() == 0)
        log_likelihoods += (1 + math.log(times)) * np.log(WELL_READ_WORD_PROBABILITY * scores / scores.sum()
                                                          + (1 - WELL_READ_WORD_PROBABILITY) / len(answers))
    for read_letter, times in hints.items():
        chances = np.array([1 / len(CAPITAL_LETTERS),
                            *(CORRECT_READ_PROBABILITY
                              if a == read_letter else (1 - CORRECT_READ_PROBABILITY) / (len(CAPITAL_LETTERS) - 1)
                                                        for a in CAPITAL_LETTERS)])
        log_likelihoods += (1 + math.log(times)) * np.log(chances)
    most_reads = max(hints.values(), default=0)
    if not fitting_count and 3 * most_reads < 2 * max(print_count, hints.total()):
        return None  # a few reads alone, or many different ones: so is a shape read that Tesseract does not know
    second_idx, best_idx = np.argsort(log_likelihoods)[-2:]
    if (log_likelihoods[best_idx] - log_likelihoods[second_idx] < MIN_LETTER_LOG_ODDS
        or (best_idx == 0 and 2 * whole_count <= fitting_count)):
        return None  # a mixed design fits no letter, but its words are not whole either
    return answers[best_idx]


def _count_words(book: Book, skipped_lines: set[tuple[int, str]]) -> Counter:
    """How often the book prints each word (folded), leaving out the first words of the lines in skip:
    those beside drop caps, where Tesseract makes the same misreading at every cap ("Nillo")."""
    counts: Counter = Counter()
    for page in book.pages:
        for region in page.regions:
            if region.type in TEXT_REGIONS:
                for line in region.lines:
                    for word in line.words[1 if (page.index, line.id) in skipped_lines else 0:]:
                        match = LEADING_LETTERS.match(word.text)
                        if match:
                            counts[fold_word(match.group())] += 1
    return counts


def _measure_letter_widths(book: Book, skipped_lines: set[tuple[int, str]]) -> dict[str, float]:
    """How wide the book prints each letter, as a share of its height: capitals at the head of a word, small letters
    right after them; the median, without the first words of the lines skipped, beside drop caps."""
    widths_by_letter: dict[str, array] = {}
    for page in book.pages:
        for region in page.regions:
            if region.type in TEXT_REGIONS:
                for line in region.lines:
                    for word in line.words[1 if (page.index, line.id) in skipped_lines else 0:]:
                        if len(word.glyphs) > 1 and word.text[:1].isupper() and word.text[1:2].islower():
                            for letter, glyph in zip(word.text[:2], word.glyphs):
                                widths_by_letter.setdefault(letter, array("f")).append(glyph.box.w
                                                                                       / max(glyph.box.h, 1))
    return {letter: float(np.median(widths)) for letter, widths in widths_by_letter.items()
            if len(widths) >= MIN_LETTERS_FOR_WIDTH}


def _has_capital_after_caps(book: Book, cap_box_by_line: dict[tuple[int, str], Box],
                            letter_widths: dict[str, float]) -> bool:
    """Whether the printer set the letter after a drop cap as a capital ("DEus"): so do most of the words beside the
    caps begin, without those whose capital has too little ink to be printed there."""
    first_words = [(line.words[0], cap_box_by_line[page.index, line.id])
                   for page in book.pages for region in page.regions for line in region.lines
                   if line.words and (page.index, line.id) in cap_box_by_line and line.words[0].text[:1].isalpha()]
    own_words = [word for word, cap_box in first_words if not _has_inkless_capital(word, letter_widths, cap_box)]
    return 2 * sum(word.text[0].isupper() for word in own_words) > len(own_words)


def _choose_letters(caps: list[Cap], parted_words: list[tuple[str, str]], counts: Counter,
                    lexicons: list[frozenset[str]]) -> tuple[list[str], dict[int, str]]:
    """Each cap's letter: its design's, or where that is not clear, the one its own word and reads give, or else the one
    read into the word beside it. Also the names of the designs of known letter, by cap."""
    read_caps, words_beside = zip(*parted_words)
    hints_by_cap = [(*cap.hints, letter) if letter else cap.hints for cap, letter in zip(caps, read_caps)]
    first_words = [m.group() if (m := LEADING_LETTERS.search(word)) else "" for word in words_beside]
    # most printers set the letter after an initial as a has_capital_next: a small one there is of another line, or
    # misread
    has_capital_next = 2 * sum(w[0].isupper() for w in first_words if w) > sum(bool(w) for w in first_words)
    letters, design_names = [""] * len(caps), {}
    for design_idx, design in enumerate(find_designs([c.picture for c in caps], [c.height for c in caps])):
        words = [first_words[i] for i in design.members if first_words[i]
                 and (first_words[i][0].isupper() or not has_capital_next)]
        hints = Counter(h for i in design.members for h in hints_by_cap[i] if h in CAPITAL_LETTERS)
        letter = choose_design_letter(words, hints, len(design.members), counts, lexicons)
        own_letters = {i: choose_cap_letter(words_beside[i], hints_by_cap[i], counts, lexicons) for i in design.members}
        if letter:
            own_letters = _letter_design(letter, own_letters, words_beside, counts, lexicons)
        elif letter is not None:
            own_letters = dict.fromkeys(design.members, letter)
        print_counts = Counter(own_letters.values())
        for cap_idx, own_letter in own_letters.items():
            letters[cap_idx] = own_letter
            if letter and own_letter and print_counts[own_letter] >= MIN_PRINTS_FOR_FONT:
                design_names[cap_idx] = f"initial{design_idx}" + (own_letter if own_letter != letter else "")
    return [letter or _choose_read_letter(read_cap, cap.hints, word, lexicons) for letter, read_cap, cap, word
            in zip(letters, read_caps, caps, first_words)], design_names


def _choose_read_letter(read_cap: str, hints: tuple[str, ...], word: str, lexicons: list[frozenset[str]]) -> str:
    """The cap's letter that a reader read into the word beside it, or, where that makes no word, the one that the reads
    of the cap itself agree on: the second reader makes "Tructávit" of an ornate E and "ructávit"."""
    hint, times = Counter(hints).most_common(1)[0] if hints else ("", 0)
    if (not read_cap or times < MIN_AGREEING_HINTS or hint not in CAPITAL_LETTERS
        or _is_in_word_list(prepend_initial(read_cap, word), lexicons)):
        return read_cap
    return hint


def _letter_design(letter: str, own_letters: dict[int, str], words_beside: Sequence[str], counts: Counter,
                   lexicons: list[frozenset[str]]) -> dict[int, str]:
    """The letter of each print of a design of known letter: the design's, unless the design is mixed. Ornate initials in
    frames alike are taken for one design whatever letter stands in them; then a print has the design's letter only
    where that makes a word, or else the one its own word gives."""
    fitting = {i for i in own_letters if _score_beside(letter, words_beside[i], counts, lexicons)
               or words_beside[i][:1] == letter}  # the reader read the initial into the word
    # each word counts once: one misread alike at every print of the initial is no other letter
    fitting_words = {fold_word(words_beside[i]) for i in fitting}
    contradicting_words = {fold_word(words_beside[i]) for i, own_letter in own_letters.items()
                           if i not in fitting and own_letter and own_letter != letter}
    if len(contradicting_words) < max(MIN_CONTRADICTING_WORDS, MIN_MIXED_DESIGN_SHARE
                                      * (len(contradicting_words) + len(fitting_words))):
        return dict.fromkeys(own_letters, letter)
    return {i: letter if i in fitting else own_letter for i, own_letter in own_letters.items()}


def _part_read_cap(word: Word, letter_widths: dict[str, float] | None, cap_box: Box | None) -> tuple[str, str]:
    """The drop cap that a reader read into the word beside it, and the rest of the word: ("M", "Unera") for "MUnera",
    since the first letter after a drop cap is a capital and two capitals and a small letter are no word's own; and
    ("Q", "uod") for "Quod" whose Q has no ink in the line. letter_widths: how wide the book prints each letter; None
    where it sets a capital after each cap, so that one capital is the line's own ("Uscipe" beside an S)."""
    text = word.text
    has_two_capitals = text[:1] in CAPITAL_LETTERS and text[1:2].isupper() and text[2:3].islower()
    if has_two_capitals or letter_widths is not None and _has_inkless_capital(word, letter_widths, cap_box):
        return text[0], text[1:]
    return "", text


def _has_inkless_capital(word: Word, letter_widths: dict[str, float], cap_box: Box | None) -> bool:
    """Whether the word begins with a capital that the line does not print: its box is next to nothing, shared with the
    letters after it, a sliver of the next one, much narrower than the book prints that capital, or in the drop cap's
    box; or it and the next letter are together as wide as that letter alone."""
    if len(word.glyphs) < 2 or word.glyphs[0].text != word.text[0] or not word.text[0].isupper():
        return False
    if not word.text[1].isalpha():
        return False
    capital, others = word.glyphs[0].box, find_enclosing_box([glyph.box for glyph in word.glyphs[1:]])
    overlap = min(capital.right, others.right) - max(capital.x, others.x)
    if (capital.w <= MAX_INKLESS_LETTER_WIDTH_RATIO * word.box.h
        or overlap >= MIN_INKLESS_LETTER_OVERLAP_SHARE * capital.w
        or capital.w <= MAX_SLIVER_WIDTH_SHARE * letter_widths.get(word.text[0], 0) * capital.h
        or cap_box is not None and min(capital.right, cap_box.right) - max(capital.x, cap_box.x)
            >= MIN_CAPITAL_IN_CAP_SHARE * capital.w):
        return True
    usual_widths = [letter_widths.get(letter) for letter in word.text[:2]]
    if None in usual_widths:
        return False
    pair = find_enclosing_box([capital, word.glyphs[1].box])
    return pair.w <= (MAX_SHARED_WIDTH_CAPITAL_SHARE * usual_widths[0] + usual_widths[1]) * pair.h


def _join_designs(found_designs: list[Design]) -> list[Design]:
    """The designs, those that are one put together: the nearest two first, by how alike their prints are on average."""
    if len(found_designs) < 2:
        return found_designs
    means = np.stack([d.mean for d in found_designs])
    across, down = MAX_SHIFT_PX
    padded = np.pad(means.reshape(-1, PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX), ((0, 0), (down, down), (across, across)))
    correlations = np.full((len(found_designs), len(found_designs)), -1, np.float32)
    for y in range(2 * down + 1):
        for x in range(2 * across + 1):
            np.maximum(
                correlations,
                means
                @ padded[:, y : y + PICTURE_HEIGHT_PX, x : x + PICTURE_WIDTH_PX].reshape(len(found_designs), -1).T,
                out=correlations,
            )
    log_heights = np.log([d.height for d in found_designs])
    correlations[np.abs(log_heights[:, None] - log_heights) >= MAX_HEIGHT_LOG_RATIO] = -1
    correlations = np.minimum(correlations, correlations.T)
    np.fill_diagonal(correlations, -1)
    print_counts = np.array([len(d.members) for d in found_designs], float)
    remaining = dict(enumerate(found_designs))
    while len(remaining) > 1:
        i, j = divmod(int(np.argmax(correlations)), len(found_designs))
        if correlations[i, j] < MIN_DESIGN_CORRELATION:
            break
        if (print_counts[i], j) < (print_counts[j], i):
            i, j = j, i  # the design with fewer prints joins the other
        one, other = remaining[i], remaining[j]
        views = _shift_picture(other.total.reshape(PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX))
        ink_views = _shift_picture(other.ink.reshape(PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX))
        view_idx = int(np.argmax(views @ one.total))
        if np.abs(_measure_spot_ink(ink_views[view_idx]) / print_counts[j] - _measure_spot_ink(one.ink)
                  / print_counts[i]).max() > MAX_SPOT_INK_DIFFERENCE_SHARE:
            correlations[i, j] = correlations[j, i] = -1
            continue
        correlations[i] = correlations[:, i] = (print_counts[i] * correlations[i] + print_counts[j]
                                                * correlations[j]) / (print_counts[i] + print_counts[j])
        correlations[i, i] = correlations[j] = correlations[:, j] = -1
        print_counts[i] += print_counts[j]
        one.total += views[view_idx]
        one.ink += ink_views[view_idx]
        one.members += remaining.pop(j).members
    return list(remaining.values())


def _group_by_design(pictures: Sequence[np.ndarray], heights: Sequence[float]) -> list[Design]:
    """Each print with the design it is most like, or as the first of a new one."""
    found_designs: list[Design] = []
    design_means = np.zeros((64, PICTURE_HEIGHT_PX * PICTURE_WIDTH_PX),
                            np.float32)  # the designs' means, and room for more
    log_heights = np.log(np.asarray(heights, float))
    first_prints: list[int] = []  # each design's first print
    for print_idx, picture in enumerate(pictures):
        soft_picture = _blur_picture(picture)
        views = _shift_picture(soft_picture)
        picture_norm = max(float(np.linalg.norm(soft_picture)), 1e-6)
        correlations = design_means[:len(found_designs)] @ views.T / picture_norm  # designs x shifts
        correlations[np.abs(log_heights[first_prints] - log_heights[print_idx]) >= MAX_HEIGHT_LOG_RATIO] = -1
        for design_idx in np.argsort(-correlations.max(axis=1)) if found_designs else ():
            view_idx = int(np.argmax(correlations[design_idx]))
            if correlations[design_idx, view_idx] < MIN_DESIGN_CORRELATION:
                design_idx = -1
                break
            if (
                np.abs(
                    _measure_spot_ink(views[view_idx])
                    - _measure_spot_ink(found_designs[design_idx].ink / len(found_designs[design_idx].members))
                ).max()
                <= MAX_SPOT_INK_DIFFERENCE_SHARE
            ):
                break
        else:
            design_idx = -1
        if design_idx < 0:
            view_idx = len(views) // 2  # not shifted
            found_designs.append(Design([], heights[print_idx], *np.zeros((2, PICTURE_HEIGHT_PX * PICTURE_WIDTH_PX),
                                                                          np.float32)))
            first_prints.append(print_idx)
            if len(found_designs) > len(design_means):
                design_means = np.concatenate([design_means, np.zeros_like(design_means)])
        found_designs[design_idx].members.append(print_idx)
        found_designs[design_idx].total += views[view_idx] / picture_norm
        found_designs[design_idx].ink += views[view_idx]
        design_means[design_idx] = found_designs[design_idx].mean
    return found_designs


def _move_to_line_above(cap: Cap, letter: str, first_words: dict[tuple[int, str], tuple[str, str]], counts: Counter,
                        lexicons: list[frozenset[str]]) -> Cap:
    """The cap with the line above for its first, if that makes a word with its letter and its own line does not: an
    ornate cap can begin lower than the middle of its first line ("S" beside "Edérunt" and, under it, "advérsum")."""
    if not letter or cap.line_id_above is None:
        return cap
    own_score, score_above = (_score_beside(letter, first_words.get((cap.page, line_id), ("", ""))[1], counts,
                                               lexicons)
                              for line_id in (cap.line_id, cap.line_id_above))
    return replace(cap, line_id=cap.line_id_above) if own_score == 0 and score_above >= MIN_WORD_SCORE else cap


def _restore_capital(line: Line, letter: str, counts: Counter, lexicons: list[frozenset[str]]) -> Line:
    """The line with the capital after its drop cap, which touched the cap and went with it ("dica" beside a J is
    "Udica"), or was read as a small l ("lléctus" beside a D is "Iléctus"): when the word as it was read makes no word
    with the cap, and one capital alone does."""
    word = line.words[0]
    match = LEADING_LETTERS.match(word.text)
    if (match is None or len(match.group()) < MIN_LETTERS_TO_RESTORE or not match.group()[0].islower()
            or not word.glyphs or word.glyphs[0].text != word.text[0]):
        return line
    if _score_beside(letter, match.group(), counts, lexicons):
        return line
    first_glyph, *other_glyphs = word.glyphs
    capital_width = round(CAPITAL_WIDTH_RATIO * word.box.h)
    capital_box = Box(max(word.box.x - capital_width, 0), word.box.y, min(capital_width, word.box.x), word.box.h)
    options = {capital + match.group(): [replace(first_glyph, text=capital, box=capital_box), *word.glyphs]
               for capital in CAPITAL_LETTERS}
    if word.text[0] == "l":
        options["I" + match.group()[1:]] = [replace(first_glyph, text="I"), *other_glyphs]
    ranked = sorted(((_score_beside(letter, text, counts, lexicons), text) for text in options), reverse=True)
    (best_score, best_text), (second_score, _) = ranked[:2]
    if best_score < MIN_WORD_SCORE or best_score < MIN_SCORE_LEAD_RATIO * second_score:
        return line
    glyphs = options[best_text]
    word = replace(word, text=best_text + word.text[match.end():], glyphs=glyphs,
                   box=find_enclosing_box([word.box, glyphs[0].box]))
    return replace(line, words=[word, *line.words[1:]], box=find_enclosing_box([line.box, word.box]))


def _score_beside(letter: str, word: str, counts: Counter, lexicons: list[frozenset[str]]) -> int:
    """How much a drop cap's letter and the word beside it make a word of the book's."""
    match = LEADING_LETTERS.match(word)
    return _score_word(prepend_initial(letter, match.group()), counts, lexicons) if match else 0


def _drop_doubled_letter(line: Line, letter: str, counts: Counter, lexicons: list[frozenset[str]],
                         letter_widths: dict[str, float] | None, cap_box: Box) -> Line:
    """The line without its initial's letter at the head of its first word, where a reader saw the initial too and read
    it into the line ("PReces" beside a P), or read another there that the line does not print ("Cratia" beside a G)."""
    word = line.words[0]
    match = LEADING_LETTERS.match(word.text)
    has_read_cap = bool(_part_read_cap(word, letter_widths, cap_box)[0])
    if (
        match is None
        or len(match.group()) < 2
        or fold_word(match.group()[0]) != fold_word(letter) and not has_read_cap
        or len(word.glyphs) < 2
        or word.glyphs[0].text != word.text[0]
    ):
        return line
    # where the book prints neither elsewhere, the word list decides
    once_score, twice_score = ((_score_word(word_text, counts, lexicons), _is_in_word_list(word_text, lexicons))
                               for word_text in (prepend_initial(letter, match.group()[1:]),
                                                 prepend_initial(letter, match.group())))
    # an initial is followed by one capital, seldom by two
    if once_score < twice_score or (once_score == twice_score and not has_read_cap and not match.group()[:2].isupper()):
        return line
    first_glyph, second_glyph, *other_glyphs = word.glyphs
    second_glyph = replace(second_glyph,
                           box=find_enclosing_box([first_glyph.box,
                                                   second_glyph.box]))  # the letter had no ink of its own
    return replace(line, words=[replace(word, text=word.text[1:], glyphs=[second_glyph, *other_glyphs]),
                                *line.words[1:]])


def _score_word(word: str, counts: Counter, lexicons: list[frozenset[str]]) -> int:
    """How much a word is one of the book's: it must print it elsewhere; the word list only adds weight."""
    score = counts[fold_word(word)]
    if score and _is_in_word_list(word, lexicons):
        score += LEXICON_WORD_BONUS
    return score


def _is_in_word_list(word: str, lexicons: list[frozenset[str]]) -> bool:
    folded = fold_word(word)
    return any(folded in lex or folded.replace("æ", "ae").replace("œ", "oe") in lex for lex in lexicons)


def _blur_picture(picture: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(picture.astype(np.float32) / 255, (0, 0), EDGE_BLUR_PX)


def _shift_picture(picture: np.ndarray) -> np.ndarray:
    """A picture at every shift it is compared at, one flat row each."""
    across, down = MAX_SHIFT_PX
    padded = np.pad(picture, ((down, down), (across, across)))
    return np.stack([padded[y:y + PICTURE_HEIGHT_PX, x:x + PICTURE_WIDTH_PX].ravel()
                     for y in range(2 * down + 1) for x in range(2 * across + 1)])


def _measure_spot_ink(picture: np.ndarray) -> np.ndarray:
    """The share of ink in the spot around each pixel."""
    return cv2.blur(picture.reshape(PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX), (SPOT_SIDE_PX, SPOT_SIDE_PX),
                    borderType=cv2.BORDER_CONSTANT)
