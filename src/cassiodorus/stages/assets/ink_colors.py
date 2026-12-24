"""The inks a book is printed in, and which of them each word is in.

Each letter's color is measured against the paper of its own line (scans have color casts, paper yellows)
and compared, by hue and strength alone (Lab a and b), with the ink most of the book is printed in. On 9 pages
of a missal, 20,571 of 23,097 letters lie within 10 of it, 2,465 at 55 or more (the red ones) and 61 between; of
about 150,000 letters in 21 one-ink books scanned in color, none reached 30. Letters that stand apart are gathered
by hue into the book's few other inks, and every word gets exactly one of those, not a shade of its own. How far the
hues of one ink spread differs: 20 degrees in the missal, 90 in a breviary of 1888, whose red was cut into a rose and
an orange. So an ink reaches from its commonest hue to where its letters end or those of the next begin.

Those letters show which inks the book has; the rest of an ink can be paler. In a breviary of 1888 on yellowed
paper the thin red letters lie 15 to 40 from the black ones, which stay within 10 of their page's own black. So a
letter is in an ink from halfway between its page's black and that ink, as strong as the page shows it: on the
breviary's calendar the red is 20 from the black, on its best pages 33. One or two letters beside red print can take
on some of its color in a scan, so by themselves they need more than half; next to a word in that ink they do not.

A word may change ink once: after its first capitals, signs or figures ("Deus" with a red D), or where two words were
read as one ("Ps.Beátus"). Any other change is noise: thin letters and full stops show little of their ink. But a sign
in another ink that touches the word after it, as a missal's red C before what the chronicler sings, is a word of its
own: "CRespóndit" is "C Respóndit". The book tells it from a drop cap that was read as a letter ("PAramenta"):
"Respóndit" is a word that it prints elsewhere.

A thin rule at the edge of a scan can look gray. The sides of a frame are printed together, so one between two of
another ink is in theirs.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, replace

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Glyph, Ink, Line, Page, Rule, Word, find_enclosing_box
from .page_color import load_color_page, scale_to_white

log = logging.getLogger(__name__)

MIN_INK_DISTANCE_LAB = 30.0  # Lab a-b distance from the usual ink at which a letter shows that the book has another
HUE_STEP_DEG = 5  # degrees of hue between those tried as an ink's commonest
HUE_WINDOW_DEG = 15.0  # degrees of hue to either side within which the letters of one hue are counted
# degrees of hue from an ink's commonest one to its farthest: at least, and at most
MIN_MAX_INK_HUE_REACH_DEG = 30.0, 60.0
MIN_INK_HUE_COUNT_SHARE = 0.03  # share of the letters of an ink's commonest hue that a hue has if it is the ink's too
MIN_NEXT_INK_RISE = 1.5  # times that letters grow more numerous again where the next ink's hues begin
# share of the way to an ink from which a letter is in it, if that is less than MIN_INK_DISTANCE_LAB
MIN_INK_DISTANCE_SHARE = 0.5
MIN_LETTERS_PER_INK = 20  # letters an ink needs in the whole book, and on a page to be measured there by itself
MAX_SHORT_WORD_LETTERS = 2  # letters and figures of a word up to which it is short...
MIN_SHORT_WORD_INK_SHARE = 0.6  # ...and the share of the way to an ink from which it is in it without such a neighbor
PAGE_INK_ROUNDS = 4  # rounds in which a page's own strength of an ink settles: each finds more of its pale letters
# the limit on a page is at least so many times the usual distance of its black letters from their middle
MIN_INK_LIMIT_BLACK_SPREADS = 3.0
MIN_PAPER_PIXELS = 50  # pixels of paper a line needs to measure its paper by
RULE_PAPER_MARGIN_PX = 4  # pixels of paper around a rule to measure it by
MAX_CORNER_GAP_LENGTH_SHARE = 0.015  # distance between the ends of two sides of a frame, as a share of the longer one
CORE_WEIGHT_POWER = 4  # power of a pixel's weight by which it counts for the color
SIGNS = "†‡✠*§¶"  # besides capitals, that are printed before a word in another ink
MARKS_AROUND_WORDS = " .,;:!?()[]\"'«»„“”‘’—–-" + SIGNS
INK_CHANGE_COST_SHARE = 0.05  # share of a word's ink that a change of ink within it must explain


def find_inks(book: Book, workspace: Workspace, workers: int = 1) -> Book:
    """`book`, its words marked with their inks (in place) and its inks listed; as it was if it has one ink."""
    pages = [p for p in map_pages(workers, "inks", book.pages, lambda page: _measure_page_letters(page, workspace))
             if p is not None]
    if not pages or not sum(len(p.lab_ab) for p in pages):
        return book
    usual_ab, inks = _group_inks(np.concatenate([p.lab_ab for p in pages]), np.concatenate([p.rgb for p in pages]))
    if not inks:
        log.info("inks: one ink")
        return book
    ink_ids = [f"ink{n}" for n in range(len(inks) + 1)]
    colored_count = sum(_color_words(p, usual_ab, inks, ink_ids) for p in pages)
    for page in pages:
        for word in page.words[page.initials:]:
            word.glyphs[0].ink = word.ink
        for rule, word in zip(page.rules, page.words[len(page.words) - len(page.rules):]):
            rule.ink = word.ink
        _settle_frame_inks(page.rules)
    lines = [line for page in book.pages for region in page.regions if region.type in TEXT_REGIONS
             for line in region.lines]
    word_counts = Counter(word.text.strip(MARKS_AROUND_WORDS).lower() for line in lines
                          for word in line.words[bool(line.initial):])  # one beside a drop cap lacks its first letter
    parted_count = sum(_part_signs_from_words(line, word_counts) for line in lines)
    book.inks = [Ink(ink_ids[0], (0, 0, 0)), *(Ink(i, ink.rgb) for i, ink in zip(ink_ids[1:], inks))]
    log.info("inks: %s; %d words not in the usual ink, %d signs parted from the words after them",
             ", ".join(f"{i.id} #%02x%02x%02x" % i.rgb for i in book.inks), colored_count, parted_count)
    return book


@dataclass(frozen=True)
class _OtherInk:
    """An ink of the book besides the usual one."""

    hue: float  # degrees in Lab a-b, seen from the usual ink
    hue_reach: tuple[float, float]  # degrees that its letters' hues go below and above that
    strength: float  # its letters' median distance from the usual ink
    rgb: tuple[int, int, int]


@dataclass
class _PageLetters:
    """A page's letters: which word each is in, and its ink. One row a letter."""

    words: list[Word]
    lines: list[int]  # the number of the line each word is in
    word: np.ndarray  # row in `words`
    index: np.ndarray  # its place among the word's glyphs
    weight: np.ndarray  # how much ink it shows
    lab_ab: np.ndarray  # Lab a and b of its ink on white paper
    rgb: np.ndarray
    initials: int  # words from this one on are the page's drop caps, a word each...
    rules: list[Rule]  # ...and the last ones its rules


def _measure_page_letters(page: Page, workspace: Workspace) -> _PageLetters | None:
    """None when the page is not in color."""
    image = load_color_page(page, workspace)
    bilevel = (cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
               if page.images.bilevel else None)
    if image is None or bilevel is None or bilevel.shape != image.shape[:2]:
        return None
    ink_mask = bilevel < 128
    words: list[Word] = []
    lines: list[int] = []
    rows = []
    for region in page.regions:
        if region.type not in TEXT_REGIONS or region.fallback_image is not None:
            continue
        for line in region.lines:
            rows += [(len(words) + w, k, weight, *values)
                     for w, k, weight, values in _measure_line_letters(line, image, ink_mask)]
            words += line.words
            lines += [lines[-1] + 1 if lines else 0] * len(line.words)
    text_word_count = len(words)
    for initial in page.initials:
        glyph = initial.letter
        line = Line("", glyph.box, [Word(glyph.text, glyph.box, glyphs=[glyph])])
        rows += [(len(words), k, weight, *values)
                 for _, k, weight, values in _measure_line_letters(line, image, ink_mask)]
        words += line.words
    for rule in page.rules:
        rule_box = rule.box
        x, y = max(rule_box.x - RULE_PAPER_MARGIN_PX, 0), max(rule_box.y - RULE_PAPER_MARGIN_PX, 0)
        box = Box(x, y, rule_box.right + RULE_PAPER_MARGIN_PX - x, rule_box.bottom + RULE_PAPER_MARGIN_PX - y)
        line = Line("", box, [Word("", box, glyphs=[Glyph("", box)])])
        rows += [(len(words), k, weight, *values)
                 for _, k, weight, values in _measure_line_letters(line, image, ink_mask)]
        words += line.words
    letter_table = np.array(rows, np.float32).reshape(-1, 8)
    lines += range(len(lines), len(words))  # initials and rules stand alone
    return _PageLetters(words, lines, letter_table[:, 0].astype(np.int64), letter_table[:, 1].astype(np.int64),
                        letter_table[:, 2], letter_table[:, 3:5],
                        letter_table[:, 5:8], text_word_count, page.rules)


def _measure_line_letters(line: Line, image: np.ndarray,
                          ink_mask: np.ndarray) -> list[tuple[int, int, float, np.ndarray]]:
    """(word, glyph, weight, [a, b, r, g, b]) for each letter of a line with ink in its box. A pixel counts by
    the cube of its darkness in its darkest channel: strokes' cores, not their pale edges. The color itself is that of
    the darkest pixels alone, as the letters are set in solid ink."""
    x0, y0 = max(line.box.x, 0), max(line.box.y, 0)
    crop, mask = image[y0:line.box.bottom, x0:line.box.right], ink_mask[y0:line.box.bottom, x0:line.box.right]
    paper_pixels = crop[~mask]
    if len(paper_pixels) < MIN_PAPER_PIXELS or not mask.any():
        return []
    white_crop = scale_to_white(crop, np.median(paper_pixels, axis=0))
    weight = np.where(mask, ((255.0 - white_crop.min(2)) / 255.0) ** 3, 0.0)
    core_weight = weight ** CORE_WEIGHT_POWER
    lab = cv2.cvtColor(white_crop / 255.0, cv2.COLOR_BGR2Lab)
    values = np.dstack((weight, lab[..., 1:] * weight[..., None], core_weight,
                        white_crop[..., ::-1] * core_weight[..., None]))
    # in double precision: a pale letter's core weighs next to nothing
    sums = np.concatenate((np.zeros((1, 7)), np.cumsum(values.sum(0, dtype=np.float64), axis=0)))
    letters = []
    for word_idx, word in enumerate(line.words):
        for glyph_idx, glyph in enumerate(word.glyphs):
            start, end = np.clip((glyph.box.x - x0, glyph.box.right - x0), 0, len(sums) - 1)
            total = sums[end] - sums[start]
            if total[0] > 1.0:
                letters.append((word_idx, glyph_idx, float(total[0]),
                                np.concatenate((total[1:3] / total[0], total[4:] / total[3]))))
    return letters


def _group_inks(lab_ab: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, list[_OtherInk]]:
    """The usual ink's a and b, and the other inks, commonest first."""
    usual_ab = np.median(lab_ab, axis=0)
    offsets = lab_ab - usual_ab
    distances = np.hypot(offsets[:, 0], offsets[:, 1])
    is_far = distances >= MIN_INK_DISTANCE_LAB
    hues, distances, colors = _compute_hues(offsets[is_far]), distances[is_far], rgb[is_far]
    inks = []
    while len(hues) >= MIN_LETTERS_PER_INK:
        hue, hue_reach = _find_commonest_hue(hues)
        is_same_ink = _is_within_reach(hues, hue, hue_reach)
        if is_same_ink.sum() < MIN_LETTERS_PER_INK:
            break
        if not any(_is_within_reach(np.array([hue]), ink.hue, ink.hue_reach)[0] for ink in inks):  # else an ink's edge
            color = np.rint(np.median(colors[is_same_ink], axis=0)).astype(int)
            inks.append(_OtherInk(hue, hue_reach, float(np.median(distances[is_same_ink])),
                                  (int(color[0]), int(color[1]), int(color[2]))))
        hues, distances, colors = hues[~is_same_ink], distances[~is_same_ink], colors[~is_same_ink]
    return usual_ab, inks


def _find_commonest_hue(hues: np.ndarray) -> tuple[float, tuple[float, float]]:
    """The hue most letters are near to, and how far below and above it the letters of its ink go."""
    centers = np.arange(-180, 180, HUE_STEP_DEG)
    near_counts = np.array([(np.abs(_measure_hue_offsets(hues, hue)) <= HUE_WINDOW_DEG).sum() for hue in centers])
    peak_idx = int(np.argmax(near_counts))
    min_reach, max_reach = MIN_MAX_INK_HUE_REACH_DEG
    reaches = []
    for direction in (-1, 1):
        reach, valley_reach, least_count = 0.0, 0.0, int(near_counts[peak_idx])
        for step in range(1, int(max_reach / HUE_STEP_DEG) + 1):
            count = int(near_counts[(peak_idx + direction * step) % len(centers)])
            if count < MIN_INK_HUE_COUNT_SHARE * near_counts[peak_idx]:
                break
            if count > MIN_NEXT_INK_RISE * least_count and count - least_count >= MIN_LETTERS_PER_INK:
                reach = valley_reach  # the next ink's letters begin
                break
            reach = float(step * HUE_STEP_DEG)
            if count < least_count:
                valley_reach, least_count = reach, count
        reaches.append(max(reach, min_reach))
    return float(centers[peak_idx]), (reaches[0], reaches[1])


def _color_words(letters: _PageLetters, usual_ab: np.ndarray, inks: list[_OtherInk], ink_ids: list[str]) -> int:
    """Set the ink of the page's words and letters; how many words are not wholly in the usual ink."""
    page_black = _find_page_black(letters.lab_ab, usual_ab)
    book_inks, inks = inks, _fit_inks_to_page(letters.lab_ab, page_black, inks)
    letter_inks = _assign_letter_inks(letters.lab_ab, page_black, inks)
    colored_words, doubtful_words = set(), set()
    for word_idx in np.unique(letters.word[letter_inks > 0]):
        rows = np.flatnonzero(letters.word == word_idx)
        word = letters.words[word_idx]
        word_ab = np.average(letters.lab_ab[rows], axis=0, weights=letters.weight[rows])
        whole_ink = int(_assign_letter_inks(word_ab[None], page_black, inks)[0])
        first_ink, change_idx, rest_ink = _choose_word_inks(letter_inks[rows], letters.weight[rows], len(ink_ids),
                                                            whole_ink,
                                                            [word.glyphs[idx].text for idx in letters.index[rows]])
        if first_ink == rest_ink == 0:
            continue
        main_ink = first_ink if change_idx * 2 > len(rows) else rest_ink
        word.ink = ink_ids[main_ink] if main_ink else None
        change_glyph_idx = int(letters.index[rows[change_idx]]) if change_idx < len(rows) else len(word.glyphs)
        for glyph_idx, glyph in enumerate(word.glyphs):
            glyph_ink = first_ink if glyph_idx < change_glyph_idx else rest_ink
            glyph.ink = ink_ids[glyph_ink] if glyph_ink != main_ink else None
        colored_words.add(int(word_idx))
        if (first_ink == rest_ink and sum(c.isalnum() for c in word.text) <= MAX_SHORT_WORD_LETTERS
            and np.hypot(*(word_ab - page_black)) < MIN_SHORT_WORD_INK_SHARE * inks[main_ink - 1].strength
            and not _assign_letter_inks(word_ab[None], page_black, book_inks)[0]):
            doubtful_words.add(int(word_idx))
    sure_words = colored_words - doubtful_words
    for word_idx in doubtful_words:
        if not any(near in sure_words and letters.lines[near] == letters.lines[word_idx]
                   and letters.words[near].ink == letters.words[word_idx].ink for near in (word_idx - 1, word_idx + 1)):
            letters.words[word_idx].ink = None
            colored_words.remove(word_idx)
    return len(colored_words)


def _settle_frame_inks(rules: list[Rule]) -> None:
    """Gives a side of a frame the ink of the two sides that it meets at its corners, where these have one ink."""
    own_inks = [rule.ink for rule in rules]
    for rule in rules:
        inks_beside = [_find_ink_at_corner(rule, x, y, rules, own_inks)
                       for x, y in ((rule.x0, rule.y0), (rule.x1, rule.y1))]
        if None not in inks_beside and inks_beside[0] == inks_beside[1]:
            rule.ink, = inks_beside[0]


def _find_ink_at_corner(rule: Rule, x: float, y: float, rules: list[Rule],
                        own_inks: list[str | None]) -> tuple[str | None] | None:
    """The ink (in a tuple, as the usual one is None) of the rule that begins or ends nearest to the end (x, y) of one
    that runs the other way; None where no corner is."""
    corners = [(math.hypot(end_x - x, end_y - y), rule_idx) for rule_idx, other in enumerate(rules)
               if other.upright != rule.upright for end_x, end_y in ((other.x0, other.y0), (other.x1, other.y1))
               if math.hypot(end_x - x, end_y - y) <= MAX_CORNER_GAP_LENGTH_SHARE * max(rule.length, other.length)]
    return (own_inks[min(corners)[1]],) if corners else None


def _part_signs_from_words(line: Line, word_counts: Counter) -> int:
    """Parts signs in another ink from the words they were read into (in place); how many."""
    words = []
    for word in line.words:
        if not _begins_with_sign(word, word_counts):
            words.append(word)
            continue
        sign, *letters = word.glyphs
        for text, glyphs, ink in ((sign.text, [sign], sign.ink or word.ink),
                                  (word.text[len(sign.text):], letters, letters[0].ink or word.ink)):
            words.append(replace(word, text=text, box=find_enclosing_box([g.box for g in glyphs]), ink=ink, first=None,
                                 glyphs=[replace(g, ink=None) for g in glyphs]))
    parted_count = len(words) - len(line.words)
    line.words = words
    return parted_count


def _begins_with_sign(word: Word, word_counts: Counter) -> bool:
    """Whether a word is a sign and a word in another ink: a capital or a mark, then a capital and small letters that
    the book prints as a word, more often than the whole."""
    if (len(word.glyphs) < 3 or word.glyphs[0].ink == word.glyphs[1].ink
            or "".join(g.text for g in word.glyphs) != word.text):
        return False
    sign, capital, *letters = word.glyphs
    if not ((sign.text.isupper() or sign.text in SIGNS) and capital.text.isupper()
            and any(g.text.islower() for g in letters)):
        return False
    whole = word.text.strip(MARKS_AROUND_WORDS).lower()
    return word_counts[whole[len(sign.text):] if sign.text.isupper() else whole] >= max(word_counts[whole], 1)


def _assign_letter_inks(lab_ab: np.ndarray, usual_ab: np.ndarray, inks: list[_OtherInk]) -> np.ndarray:
    """0 for a letter in the usual ink, n for one in the n-th other ink."""
    offsets = lab_ab - usual_ab
    ink_numbers = np.zeros(len(lab_ab), np.int64)
    if len(lab_ab) and inks:
        distances = np.hypot(offsets[:, 0], offsets[:, 1])
        hues = _compute_hues(offsets)
        hue_distances = np.stack([np.where(_is_within_reach(hues, ink.hue, ink.hue_reach),
                                           np.abs(_measure_hue_offsets(hues, ink.hue)), np.inf)
                                  for ink in inks], axis=1)
        nearest = hue_distances.argmin(1)
        min_distances = np.array([min(MIN_INK_DISTANCE_LAB, ink.strength * MIN_INK_DISTANCE_SHARE)
                                  for ink in inks])[nearest]
        is_colored = (distances >= min_distances) & np.isfinite(hue_distances.min(1))
        ink_numbers[is_colored] = nearest[is_colored] + 1
    return ink_numbers


def _fit_inks_to_page(lab_ab: np.ndarray, page_black: np.ndarray, inks: list[_OtherInk]) -> list[_OtherInk]:
    """The inks as strong as this page shows them, where it shows them paler than the book does."""
    distances = np.hypot(*(lab_ab - page_black).T)
    for _ in range(PAGE_INK_ROUNDS):
        letter_inks = _assign_letter_inks(lab_ab, page_black, inks)
        black_distances = distances[letter_inks == 0]
        if len(black_distances) < MIN_LETTERS_PER_INK:
            break
        min_strength = MIN_INK_LIMIT_BLACK_SPREADS * float(np.median(black_distances)) / MIN_INK_DISTANCE_SHARE
        inks = [replace(ink, strength=min(ink.strength, max(float(np.median(own_distances)), min_strength)))
                if len(own_distances := distances[letter_inks == number]) >= MIN_LETTERS_PER_INK else ink
                for number, ink in enumerate(inks, 1)]
    return inks


def _find_possible_ink_changes(letters: list[str]) -> tuple[int, list[int]]:
    """How many letters a word begins with that can be in an ink of their own (capitals, signs and figures before a
    small letter; of a word in capitals the first), and the places after them where another word may begin: after a
    stop, and at a capital after a small letter."""
    first_small_idx = next((idx for idx, letter in enumerate(letters) if any(c.islower() for c in letter)), None)
    lead_length = first_small_idx if first_small_idx is not None else 1 if letters[0][:1].isupper() else 0
    return lead_length, [idx for idx in range(lead_length + 1, len(letters)) if letters[idx][:1].isalpha() and (
        not letters[idx - 1][-1:].isalnum() or letters[idx][0].isupper() and letters[idx - 1][-1].islower())]


def _choose_word_inks(inks: np.ndarray, weight: np.ndarray, ink_count: int, whole_ink: int,
                      letters: list[str]) -> tuple[int, int, int]:
    """(ink of the first letters, letters in it, ink of the rest) for a word, which may change ink once: the choice that
    leaves the least of its ink unexplained. `inks`, `weight` and `letters` have a row per letter; whole_ink: the word's
    ink if it does not change."""
    by_ink = np.zeros((len(inks), ink_count))
    by_ink[np.arange(len(inks)), inks] = weight
    weight_before = np.concatenate((np.zeros((1, ink_count)), np.cumsum(by_ink, axis=0)))
    ink_totals = weight_before[-1]
    best, best_explained = (whole_ink, len(inks), whole_ink), ink_totals.max()
    lead_length, word_starts = _find_possible_ink_changes(letters)
    for change_idx in [*range(1, lead_length + 1), *word_starts]:
        weight_after = ink_totals - weight_before[change_idx]
        first_ink, rest_ink = int(weight_before[change_idx].argmax()), int(weight_after.argmax())
        if change_idx <= lead_length and first_ink == 0:
            continue  # books begin a black word with a red letter, never a red one with a black letter
        explained = weight_before[change_idx].max() + weight_after.max() - INK_CHANGE_COST_SHARE * ink_totals.sum()
        if explained > best_explained:
            best, best_explained = (first_ink, change_idx, rest_ink), explained
    return best


def _is_within_reach(hues: np.ndarray, hue: float, hue_reach: tuple[float, float]) -> np.ndarray:
    offsets = _measure_hue_offsets(hues, hue)
    return (offsets >= -hue_reach[0]) & (offsets <= hue_reach[1])


def _measure_hue_offsets(hues: np.ndarray, hue: float) -> np.ndarray:
    return (hues - hue + 180.0) % 360.0 - 180.0


def _compute_hues(lab_ab: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(lab_ab[:, 1], lab_ab[:, 0]))


def _find_page_black(lab_ab: np.ndarray, usual_ab: np.ndarray) -> np.ndarray:
    """The usual ink's a and b on one page, whose paper and light have a cast of their own."""
    near = lab_ab[np.hypot(*(lab_ab - usual_ab).T) < MIN_INK_DISTANCE_LAB * MIN_INK_DISTANCE_SHARE]
    return np.median(near, axis=0) if len(near) >= MIN_LETTERS_PER_INK else usual_ab
