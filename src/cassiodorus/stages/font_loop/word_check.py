"""Doubtful words set in the book's own rebuilt fonts and held against the scan: the font loop's word check.

For each word, the confusions recognizers make (letter_confusions.py) give other readings. One is worth asking about
only when the book makes it likely: it prints that word several times as often as the word that was read ("et"
against "ct"), or the languages' word lists know it and not the word read. This leaves 2% of the words. Each
reading is then drawn in the font of the word's style, warped a little sideways to allow for uneven spacing, and
compared with the scan. The word changes when another reading comes clearly nearer.

Neither half is enough alone (15 dev books, 45,060 words): by its shape, nearly one correct word in ten would lose
to some other word, and going by counts breaks more words than it mends. The more confident the recognizer was, the
clearer the font's answer has to be; near certainty is left alone, because a book prints rare words too. One fault
is the exception, "e" read for "c" or "c" for "e" where a scan lost the hairline or its PDF shows one for the other
(stages/ingest/reused_letters.py): the ink cannot tell and the reader is sure, so there the words decide
(LikelierReadings.is_lost_hairline).

Where the two readers (stages 3 and 5) disagree, the second one's word stands (Word.first keeps the other): it is
right seven times in eight. But it drops accents ("venc" for "venç"), takes a digit for a letter, and now and then
makes a word that is none ("eloaks" for "cloaks"). So the first reader's word is held against the scan too, and takes
its place when it tells one of these apart (is_first_reading_printed). On 28 training books that mended 48 of 1,090
such words and broke 6.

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

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cassiodorus.shared.core.worker_processes import run_in_order, create_process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, Glyph, Line, Page, Reading, Word, find_enclosing_box
from cassiodorus.shared.text.lexicon import load_lexicon, split_into_words
from .letter_confusions import list_confusions
from .rendered_fonts import RenderedFaces, find_font_paths
from .average_shapes import XHEIGHT_EM, _measure_line_xheights

log = logging.getLogger(__name__)
# times as often as the word read that the book prints another reading before it is asked about
MIN_PRINT_COUNT_RATIO = 3.0
MIN_SURE_CONFIDENCE = 0.95  # confidence from which a word is left alone, but for a lost hairline
MIN_LEAD_SHARES_BY_CONFIDENCE = ((0.9, 0.05),
                                 (MIN_SURE_CONFIDENCE,
                                  0.1))  # (confidence below, share by which another reading must come nearer)
# ...less this for each e times as often, past MIN_PRINT_COUNT_RATIO, that the book prints it
LEAD_DISCOUNT_PER_LOG_RATIO = 0.02
# the share for a reading that only takes an accent away: old spellings have more of them
MIN_ACCENT_LOSS_LEAD_SHARE = 0.2
# confidence that the first reader's word needs to be asked about where the second's differs
MIN_FIRST_READER_CONFIDENCE = 0.7
MIN_FIRST_READER_LEAD_SHARE = 0.08  # share by which it must come nearer when only accents or digits differ
# share by which a reading that the word lists know may be farther than one that they do not
MAX_KNOWN_WORD_LAG_SHARE = 0.1
HAIRLINE_PAIRS = frozenset({("c", "e"), ("e", "c")})  # letters that one hairline tells apart, which a scan can lose
# times as often that the book prints a word than one a hairline away, if the lists have neither
MIN_HAIRLINE_PRINT_COUNT_RATIO = 5.0
# among several nearer readings: what e times as many prints are worth, as a share of the distance
PRINT_COUNT_WEIGHT = 1 / 6
X_HEIGHT_PX = 20  # pixels per x-height at which words are compared
# x-heights above and below the baseline that are compared
COMPARED_ABOVE_X_HEIGHTS, COMPARED_BELOW_X_HEIGHTS = 2.4, 1.1
# x-heights beside a word's box searched for ink its misreading left out, up to half the gap
MAX_INK_BESIDE_WORD_X_HEIGHTS = 0.6
BLUR_SIGMA_PX = 1.0  # blur, in pixels at X_HEIGHT_PX, that forgives small differences of outline
MAX_LETTER_SHIFT_X_HEIGHTS = 0.25  # x-heights a letter may stand from its place in the font's spacing...
COLUMN_SHIFT_COST = 0.4  # ...and the cost of each column skipped or doubled for it
MIN_LETTER_INK_SHARE = 0.4  # share of full ink from which a pixel belongs to a letter
MIN_CONTRAST_GRAY_LEVELS = 40  # gray levels between a line's paper and its ink
MIN_X_HEIGHT_PX = 8  # pixels: smaller print shows too little
MIN_LISTED_WORD_LETTERS = 3  # letters of a word that a word list can vouch for
STROKE_LETTER_TRANSLATION = str.maketrans({c: base + "\u0335"
                                           for c, base in zip("ŁłØøĐđ", "LlOoDd")})  # accents that are no marks
HYPHENS = ("-", "¬")  # a word that ends in one goes on in the next line
MIN_PAGES_FOR_PROCESS_POOL = 60  # pages from which a book's pages are shared among processes


_shared_faces: _WordFaces | None = None  # the fonts a drawing process was started with


class LikelierReadings:
    """The readings of a word that the book makes likelier than the one read."""

    def __init__(self, counts: Counter, is_listed: Callable[[str], bool], confusion_pairs: Iterable[tuple[str, str]],
                 apostrophe: str = "'") -> None:
        self._counts, self._is_listed = counts, is_listed  # both of words as _split_into_words gives them
        self._pairs = [(read, printed.replace("'", apostrophe)) for read, printed in confusion_pairs]
        self._memo: dict[str, tuple[tuple[str, int, float], ...]] = {}

    def find_likelier(self, text: str) -> tuple[tuple[str, int, float], ...]:
        """Each reading, how often the book has it, and how many times likelier than the word read that makes it."""
        if text not in self._memo:
            own_prints = max((self._count_prints(text) or 0) - 1, 0)  # this print of it is no evidence
            readings: dict[str, tuple[int, float]] = {}
            # a letter by itself is not in the counts ("a" would lose to every word of two letters)
            is_checkable = any(c.isalpha() for c in text) and sum(c.isalnum() for c in text) > 1
            for read, printed in self._pairs if is_checkable else ():
                position = text.find(read)
                while position >= 0:
                    other_text = text[:position] + printed + text[position + len(read):]
                    # digits go ("1l" for "Il") but never stay or come: "41S." is a number, not a poor "4iS."
                    other_prints = None if any(c.isdigit() for c in other_text) else self._count_prints(other_text)
                    likelihood_ratio = ((other_prints or 0) + 0.5) / (own_prints + 0.5)
                    if (other_prints and likelihood_ratio >= MIN_PRINT_COUNT_RATIO
                        and _split_into_words(other_text) != _split_into_words(text)):
                        readings[other_text] = other_prints, likelihood_ratio
                    position = text.find(read, position + 1)
            self._memo[text] = tuple((other, *found) for other, found in readings.items())
        return self._memo[text]

    def is_lost_hairline(self, text: str, other_text: str, likelihood_ratio: float) -> bool:
        """Whether a word was read with e for c or c for e ("elassis"), as far as words can tell: the scan may show no
        difference, and the reader be sure all the same. A word in the lists stays, whatever the book has more often:
        "eum" is one and so is "cum". No other letters are changed so: where the lists know the other word alone, it was
        right 6 times and wrong once in 64 training books with these two, and mostly wrong with others ("Profetas")."""
        start, end, other_end = _find_changed_span(text, other_text)
        words, other_words = _split_into_words(text), _split_into_words(other_text)
        if ((text[start:end], other_text[start:other_end]) not in HAIRLINE_PAIRS or len(words) != 1
            or len(other_words) != 1 or len(other_words[0]) < MIN_LISTED_WORD_LETTERS):
            return False
        is_known, is_other_known = self._is_listed(words[0]), self._is_listed(other_words[0])
        return not is_known and (is_other_known or likelihood_ratio >= MIN_HAIRLINE_PRINT_COUNT_RATIO)

    def _count_prints(self, text: str) -> int | None:
        """How often the book prints the word, one more when a word list has it; None when it is no single word."""
        found_words = _split_into_words(text)
        return self._counts[found_words[0]] + self._is_listed(found_words[0]) if len(found_words) == 1 else None


class FontWordChecker:
    """The word check over a book whose fonts are built."""

    def __init__(self, workers: int = 1) -> None:
        self.workers = workers
        self.changes: list[tuple[int, str, str]] = []  # page, word before, word after

    def check(self, book: Book, fonts: list[Font], workspace: Workspace) -> int:
        """Changes the words another reading fits better; returns how many."""
        began = time.monotonic()
        paths = find_font_paths(book, fonts, workspace)
        if not paths:
            return 0
        faces, default_style = _WordFaces(paths), book.styles[0].id
        word_counts, apostrophe_counts = Counter(), Counter()
        for _, line, word_idx, _ in _find_text_words(book):
            word_counts.update(_split_into_words(line.words[word_idx].text))
            apostrophe_counts.update(c for c in line.words[word_idx].text if c in "'’")
        readings_by_script: dict[str, LikelierReadings] = {}  # by script: the confusions differ
        x_heights = _measure_line_xheights(book)
        is_listed = _build_word_list_check(book)
        # each with what the book says of its other readings; None: it has one, the first reader's
        doubts_by_page: dict[int, tuple[Page, list[tuple[Word, _DoubtfulWord,
                                                         list[tuple[int, float, bool]] | None]]]] = {}
        for page, line, word_idx, is_whole in _find_text_words(book):
            word, x_height = line.words[word_idx], x_heights.get(id(line), 0)
            style, script = word.style_id or default_style, word.script or line.script or "Latn"
            baseline = _measure_baseline(word.glyphs)
            if x_height < MIN_X_HEIGHT_PX or baseline is None or not faces.has(style, word.text):
                continue

            def build_doubtful_word(*other_texts: str) -> _DoubtfulWord:
                return _DoubtfulWord(style, (word.text, *other_texts), word.box,
                                     _find_search_span(line, word_idx, x_height), (line.box.x, line.box.right),
                                     baseline, x_height)

            if word.first and can_replace_second(word.first, word) and faces.has(style, word.first.text):
                doubts_by_page.setdefault(page.index, (page, []))[1].append((word, build_doubtful_word(word.first.text),
                                                                             None))
            if not is_whole or not unicodedata.is_normalized("NFC", word.text):
                continue
            if script not in readings_by_script:
                readings_by_script[script] = LikelierReadings(word_counts, is_listed, list_confusions(script),
                                                              "’" if apostrophe_counts["’"] > apostrophe_counts["'"]
                                                              else "'")
            likelier = readings_by_script[script]
            other_readings = [(*other, likelier.is_lost_hairline(word.text, other[0], other[2]))
                              for other in likelier.find_likelier(word.text) if faces.has(style, other[0])]
            if word.confidence >= MIN_SURE_CONFIDENCE:
                other_readings = [other for other in other_readings if other[-1]]
            if other_readings:
                doubts_by_page.setdefault(page.index,
                                          (page, []))[1].append((word,
                                                                 build_doubtful_word(*(o[0] for o in other_readings)),
                                                                             [o[1:] for o in other_readings]))
        jobs = ((str(workspace.to_absolute(page.images.gray)), [asked for _, asked, _ in found])
                for page, found in doubts_by_page.values())
        previous_change_count = len(self.changes)
        for (page, page_doubts), answers in zip(doubts_by_page.values(),
                                                self._compare_pages(jobs, paths, len(doubts_by_page))):
            for (word, doubtful_word, prints), distances in zip(page_doubts, answers):
                # the first reader's word stands there now
                if distances is None or word.text != doubtful_word.readings[0]:
                    continue
                if prints is None:
                    best_idx = (0 if is_first_reading_printed(doubtful_word.readings[1], word.text, distances,
                                                              is_listed) else None)
                else:
                    best_idx = choose_reading(word.confidence, doubtful_word.readings, distances, prints)
                if best_idx is None:
                    continue
                old_text, new_text = word.text, doubtful_word.readings[best_idx + 1]
                if set_word(word, new_text, functools.partial(faces.advance, doubtful_word.style),
                            doubtful_word.xh / XHEIGHT_EM):
                    self.changes.append((page.index, old_text, new_text))
                    log.debug("words: p%d %r -> %r", page.index, old_text, new_text)
        log.info("words: %d set in the book's fonts, %d changed (%.1f s)",
                 sum(len(f) for _, f in doubts_by_page.values()),
                 len(self.changes) - previous_change_count, time.monotonic() - began)
        return len(self.changes) - previous_change_count

    def _compare_pages(self, jobs: Iterable[tuple[str, list[_DoubtfulWord]]], paths: dict[str, str],
                       page_count: int) -> Iterator[list[list[float] | None]]:
        if self.workers > 1 and page_count >= MIN_PAGES_FOR_PROCESS_POOL:
            with create_process_pool(self.workers, _share_faces, paths) as pool:
                yield from run_in_order(pool, _compare_job, jobs, 2 * self.workers)
        else:
            faces = _WordFaces(paths)
            yield from (_compare_page(path, asked, faces) for path, asked in jobs)


def set_word(word: Word, text: str, measure_advance: Callable[[str], float], em_px: float) -> bool:
    """Gives the word another text. The letters that stay keep their glyphs; the new ones share the place of those
    they replace by their widths in the font (measure_advance: a text's width in ems; em_px: pixels per em). False, and
    nothing changed, when the word's glyphs do not spell it."""
    if not _is_spelled_by_glyphs(word):
        return False
    start, end, new_end = _find_changed_span(word.text, text)
    letters, old_glyphs = text[start:new_end], word.glyphs[start:end]
    source_glyphs = old_glyphs or word.glyphs[max(start - 1, 0):start + 1]  # letters put in between two others
    place_box = find_enclosing_box([g.box for g in source_glyphs])
    if not old_glyphs:  # the seam between the two
        seam = word.glyphs[start].box.x if start < len(word.glyphs) else place_box.right
        place_box = Box(seam, place_box.y, 1, place_box.h)
    widths = [max(measure_advance(c), 0.01) for c in letters]
    edges = ([place_box.x + place_box.w * sum(widths[:i]) / sum(widths) for i in range(len(widths) + 1)]
             if letters else [])
    # new origins go by the font's advances from a glyph whose origin is known: the nearest before, else the first
    # one replaced, else the one after; each with its place in the new text
    anchors = [(word.glyphs[i], i) for i in reversed(range(start))]
    anchors += [(g, start) for g in old_glyphs[:1]] + [(g, new_end) for g in word.glyphs[end:end + 1]]
    anchor = next(((g.origin, measure_advance(text[:at])) for g, at in anchors if g.origin is not None), None)
    new_glyphs = []
    for letter_idx, letter in enumerate(letters):
        x0 = round(edges[letter_idx])
        origin = anchor[0] + (measure_advance(text[:start + letter_idx]) - anchor[1]) * em_px if anchor else None
        new_glyphs.append(replace(source_glyphs[0], text=letter,
                                  box=Box(x0, place_box.y, max(round(edges[letter_idx + 1]) - x0, 1), place_box.h),
                                  confidence=min(g.confidence for g in source_glyphs), cluster_id=None, variant=0,
                                  origin=None if origin is None else round(origin, 2)))
    word.glyphs[start:end] = new_glyphs
    word.text = text
    return True


def choose_reading(confidence: float, readings: tuple[str, ...], distances: list[float],
                   prints: list[tuple[int, float, bool]]) -> int | None:
    """Which of the other readings (from 0) takes the place of the word read, if any. Readings and distances begin
    with the word read; prints says of each other reading how often the book has it, how many times likelier
    that makes it, and whether only a lost hairline lies between them."""
    own_distance = distances[0]
    if not math.isfinite(own_distance) or own_distance <= 0:
        return None
    best: tuple[float, int] | None = None
    for reading_idx, (other, distance, (print_count, likelihood_ratio, is_lost_hairline)) in enumerate(
            zip(readings[1:], distances[1:], prints)):
        lead = (own_distance - distance) / own_distance
        required_lead = (-MAX_KNOWN_WORD_LAG_SHARE if is_lost_hairline
                         else _compute_required_lead(confidence, readings[0], other, likelihood_ratio))
        if lead > required_lead:
            best = max(best or (-math.inf, 0), (lead + PRINT_COUNT_WEIGHT * math.log(print_count), reading_idx))
    return best[1] if best else None


def can_replace_second(first: Reading, word: Word) -> bool:
    """Whether the first reader's word could stand in the place of the second's: a whole one it was sure of."""
    first_length, second_length = (sum(map(str.isalnum, t)) for t in (first.text, word.text))
    return (first.confidence >= MIN_FIRST_READER_CONFIDENCE and abs(first_length - second_length) <= 1
            and " " not in first.text and _is_spelled_by_glyphs(word))


def is_first_reading_printed(first: str, second: str, distances: list[float], is_listed: Callable[[str], bool]) -> bool:
    """Whether the first reader's word is the one printed, by how far each is from the scan (the second's first) and by
    the word lists."""
    if not all(map(math.isfinite, distances)) or distances[0] <= 0:
        return False
    lead = (distances[0] - distances[1]) / distances[0]
    if _is_accent_variant(first, second) or _is_digit_variant(first, second):
        if lead > MIN_FIRST_READER_LEAD_SHARE:
            return True
    (first_word, *more_first), (second_word,
                                *more_second) = _split_into_words(first) or [""], _split_into_words(second) or [""]
    return (not more_first and not more_second and len(first_word) >= MIN_LISTED_WORD_LETTERS
            and first_word != second_word and is_listed(first_word) and not is_listed(second_word)
            and lead > -MAX_KNOWN_WORD_LAG_SHARE)


@dataclass(frozen=True)
class _DoubtfulWord:
    """A word and its readings, as a process that draws them needs it."""

    style: str
    readings: tuple[str, ...]  # the word as read, then the others
    box: Box
    search_span: tuple[int, int]  # page x its ink is looked for between
    line: tuple[int, int]  # page x of its line, whose paper and ink set the levels
    baseline: float
    xh: float


class _WordFaces(RenderedFaces):
    """The book's fonts, to draw words in."""

    def advance(self, style: str, text: str) -> float:
        """The width of the text in ems."""
        return self.font(style, 200).getlength(text) / 200

    def draw(self, style: str, text: str, row_count: int, baseline: int) -> np.ndarray:
        """The text's ink (0 to 1) at X_HEIGHT_PX pixels per x-height, on so many rows, trimmed at the sides."""
        font = self.font(style, round(X_HEIGHT_PX / XHEIGHT_EM))
        image = Image.new("L", (int(font.getlength(text)) + 2 * X_HEIGHT_PX, row_count), 0)
        ImageDraw.Draw(image).text((X_HEIGHT_PX, baseline), text, font=font, fill=255, anchor="ls")
        return _trim_columns(np.asarray(image, np.float32) / 255)


def _find_text_words(book: Book) -> Iterator[tuple[Page, Line, int, bool]]:
    """Every word of the book's text: its page, line and place in it, and whether it is whole (not one of the two
    parts of a word split at a line's end)."""
    for page in book.pages:
        is_split = False
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                for word_idx, word in enumerate(line.words):
                    is_second_part, is_split = is_split and word_idx == 0, word.text.endswith(HYPHENS)
                    yield page, line, word_idx, not is_split and not is_second_part


def _compute_required_lead(confidence: float, read: str, other: str, likelihood_ratio: float) -> float:
    """The share by which another reading must come nearer than the word read, `likelihood_ratio` times as often
    printed."""
    (plain, accent_count), (other_plain, other_accent_count) = _split_accents(read), _split_accents(other)
    if plain == other_plain and other_accent_count < accent_count:
        return MIN_ACCENT_LOSS_LEAD_SHARE
    lead = next((lead for below, lead in MIN_LEAD_SHARES_BY_CONFIDENCE if confidence < below), math.inf)
    return max(lead - LEAD_DISCOUNT_PER_LOG_RATIO * math.log(likelihood_ratio / MIN_PRINT_COUNT_RATIO), 0.0)


def _find_changed_span(before: str, after: str) -> tuple[int, int, int]:
    """Where two texts differ: (start, end in before, end in after)."""
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    tail_length = 0
    while tail_length < min(len(before), len(after)) - start and before[-1 - tail_length] == after[-1 - tail_length]:
        tail_length += 1
    return start, len(before) - tail_length, len(after) - tail_length


def _compare_page(path: str, doubtful_words: list[_DoubtfulWord], faces: _WordFaces) -> list[list[float] | None]:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return [None if gray is None else _measure_distances(gray, a, faces) for a in doubtful_words]


def _measure_distances(gray: np.ndarray, doubtful_word: _DoubtfulWord, faces: _WordFaces) -> list[float] | None:
    """How far each reading, set in the font, is from the scan. The word as read finds the height of the baseline."""
    word_scan = _extract_word_scan(gray, doubtful_word)
    if word_scan is None:
        return None
    scan, baseline = word_scan

    def measure_reading(text: str, baseline_row: int) -> float:
        drawn = faces.draw(doubtful_word.style, text, scan.shape[0], baseline_row)
        return (_measure_distance(cv2.GaussianBlur(drawn, (0, 0), BLUR_SIGMA_PX), scan)
                if drawn.shape[1] > 1 else math.inf)

    own_distance, baseline_row = min((measure_reading(doubtful_word.readings[0], baseline + d), baseline + d)
                                     for d in (0, -1, 1))
    return [own_distance, *(measure_reading(text, baseline_row) for text in doubtful_word.readings[1:])]


def _extract_word_scan(gray: np.ndarray, doubtful_word: _DoubtfulWord) -> tuple[np.ndarray, int] | None:
    """The word's ink on the page (0 to 1, at X_HEIGHT_PX pixels per x-height) and the row of its baseline; None when
    the page shows too little of it."""
    y0 = round(doubtful_word.baseline - COMPARED_ABOVE_X_HEIGHTS * doubtful_word.xh)
    y1 = round(doubtful_word.baseline + COMPARED_BELOW_X_HEIGHTS * doubtful_word.xh)
    if y0 < 0 or y1 > gray.shape[0]:
        return None
    line_gray = gray[y0:y1, max(doubtful_word.line[0], 0):doubtful_word.line[1]]
    if not line_gray.size:
        return None
    dark, paper = np.percentile(line_gray, (2, 90))
    if paper - dark < MIN_CONTRAST_GRAY_LEVELS:
        return None
    left = max(doubtful_word.search_span[0], 0)
    ink = np.clip((paper - gray[y0:y1, left:doubtful_word.search_span[1]].astype(np.float32)) / (paper - dark), 0, 1)
    baseline_row = round(doubtful_word.baseline) - y0
    ink = _trim_columns(_remove_foreign_ink(ink, (doubtful_word.box.x - left, doubtful_word.box.right - left),
                                            (baseline_row - round(doubtful_word.xh), baseline_row)))
    if ink.shape[1] < 3:
        return None
    scale = X_HEIGHT_PX / doubtful_word.xh
    size = max(round(ink.shape[1] * scale), 2), round(ink.shape[0] * scale)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.GaussianBlur(cv2.resize(ink, size, interpolation=interpolation), (0, 0),
                            BLUR_SIGMA_PX), round(COMPARED_ABOVE_X_HEIGHTS * X_HEIGHT_PX)


def _remove_foreign_ink(ink: np.ndarray, columns: tuple[int, int], rows: tuple[int, int]) -> np.ndarray:
    """The ink without what belongs to the lines above and below, the words beside it and the rules of the page:
    pieces that run off the edge and never enter the word's own columns within the x-height rows. Left in, they make
    the word look wider than it is, and the wider reading wins ("Dómine" for "Dómini")."""
    count, piece_labels, piece_boxes, _ = cv2.connectedComponentsWithStats((ink
                                                                            > MIN_LETTER_INK_SHARE).astype(np.uint8),
                                                                           connectivity=8)
    inside_labels = np.unique(piece_labels[max(rows[0], 0):rows[1], max(columns[0], 0):columns[1]])
    x, y, w, h = piece_boxes[:, :4].T
    is_cut_off = (x == 0) | (y == 0) | (x + w == ink.shape[1]) | (y + h == ink.shape[0])
    is_cut_off[0] = False  # the paper
    is_cut_off[inside_labels] = False
    if not is_cut_off.any():
        return ink
    is_foreign = is_cut_off[piece_labels]
    is_near_foreign = cv2.dilate(is_foreign.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # with its soft edge
    return np.where(is_foreign | (is_near_foreign & (piece_labels == 0)), 0, ink)


def _measure_distance(drawn: np.ndarray, scan: np.ndarray) -> float:
    """How far the drawn word is from the scanned one: the least sum of squared differences between columns, as
    each drawn column steps 0, 1 or 2 columns on in the scan, as a share of the scan's ink."""
    drawn_width, scan_width = drawn.shape[1], scan.shape[1]
    column_distances = (drawn ** 2).sum(0)[:, None] + (scan ** 2).sum(0)[None, :] - 2 * drawn.T @ scan
    max_shift = MAX_LETTER_SHIFT_X_HEIGHTS * X_HEIGHT_PX + abs(drawn_width - scan_width)
    costs = np.full(scan_width + 2, np.inf)  # best so far with the last drawn column on scan column j, at j + 2
    costs[2] = column_distances[0, 0]
    if scan_width > 1:
        costs[3] = column_distances[0, 1] + COLUMN_SHIFT_COST
    for drawn_column in range(1, drawn_width):
        expected_column = drawn_column * (scan_width - 1) / (drawn_width - 1)
        first_column = max(int(expected_column - max_shift), 0)
        end_column = min(int(expected_column + max_shift) + 2, scan_width)
        next_costs = np.full(scan_width + 2, np.inf)
        next_costs[first_column + 2:end_column + 2] = column_distances[drawn_column,
                                                                       first_column:end_column] + np.minimum(
            costs[first_column + 1:end_column + 1], np.minimum(costs[first_column + 2:end_column + 2],
                                                               costs[first_column:end_column]) + COLUMN_SHIFT_COST)
        costs = next_costs
    total_cost = (min(costs[scan_width + 1], costs[scan_width] + COLUMN_SHIFT_COST)
                  if scan_width > 1 else costs[scan_width + 1])
    return float(total_cost) / max(float((scan ** 2).sum()), 1.0)


def _build_word_list_check(book: Book) -> Callable[[str], bool]:
    lists = [load_lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS]
    return lambda word: any(word in known for known in lists)


def _measure_baseline(glyphs: list[Glyph]) -> float | None:
    baselines = [g.baseline for g in glyphs if g.baseline is not None]
    return float(np.median(baselines)) if baselines else None


def _find_search_span(line: Line, word_idx: int, x_height: float) -> tuple[int, int]:
    """Page x between which the ink of the line's word is looked for: a little beyond its box, up to half the gap
    to the next word."""
    box, reach = line.words[word_idx].box, MAX_INK_BESIDE_WORD_X_HEIGHTS * x_height
    left = (box.x - line.words[word_idx - 1].box.right) / 2 if word_idx else reach
    right = (line.words[word_idx + 1].box.x - box.right) / 2 if word_idx + 1 < len(line.words) else reach
    return round(box.x - min(max(left, 0), reach)), round(box.right + min(max(right, 0), reach)) + 1


def _is_accent_variant(first: str, second: str) -> bool:
    """Whether two readings differ in accents alone, of which the first has as many or more."""
    (plain, accent_count), (other_plain, other_accent_count) = (_split_accents(t.translate(STROKE_LETTER_TRANSLATION))
                                                                for t in (first, second))
    return first != second and plain == other_plain and accent_count >= other_accent_count


def _is_digit_variant(first: str, second: str) -> bool:
    """Whether two readings differ in their letters and figures, some of which are figures."""
    first_letters, second_letters = (re.sub(r"[\W_]", "", t).lower() for t in (first, second))
    return first_letters != second_letters and any(c.isdigit() for c in first_letters + second_letters)


def _split_into_words(text: str) -> list[str]:
    """The words of a text, in the form they are counted in: apostrophes are all one character."""
    return split_into_words(text.replace("’", "'"))


def _split_accents(text: str) -> tuple[str, int]:
    """The text without its accents, and how many it has."""
    decomposed = unicodedata.normalize("NFD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return plain, len(decomposed) - len(plain)


def _is_spelled_by_glyphs(word: Word) -> bool:
    return "".join(g.text for g in word.glyphs) == word.text and all(len(g.text) == 1 for g in word.glyphs)


def _share_faces(paths: dict[str, str]) -> None:
    global _shared_faces
    _shared_faces = _WordFaces(paths)


def _compare_job(job: tuple[str, list[_DoubtfulWord]]) -> list[list[float] | None]:
    return _compare_page(*job, _shared_faces)


def _trim_columns(ink: np.ndarray) -> np.ndarray:
    """The columns from the first to the last that hold ink."""
    inked_columns = np.flatnonzero(ink.max(axis=0) > MIN_LETTER_INK_SHARE)
    return ink[:, inked_columns[0]:inked_columns[-1] + 1] if len(inked_columns) else ink[:, :0]
