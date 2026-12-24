"""Stage 5's second reading: another reader's text for lines that Tesseract found and read (engines/fete_reader.py).

The second reader sees the whole page and errs less, but it knows no letter's place, and now and then it reads another
line than it was asked for, or goes on past the line's end. So:

- its text is taken when it is alike the first reading; a line it reads as something else stays as it
  was, unless the first reading is the one that is wrong (misread_lines.py);
- words it adds at a line's end that are the next line's beside it, such as the page numbers of a table of contents, go;
- so do words it says over and over in the middle of a line that has no room for them;
- its letters are fitted to the first reading's: the same letter keeps its box, letters read for others share theirs,
  and a letter the first reading lacked gets the ink beside its neighbours that no letter holds (unread_ink.py), else
  the free space there, or a share of theirs. Stage 6 finds the letters' exact edges in the ink.

Other words that the second reader left out go, and their print is held by no word: unclaimed_print.py, which runs next,
reads it again or keeps it as an image.

Blocks that the first reader was too unsure of are asked for too: isolated_unread.py says which of them are text.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Protocol

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (
    TEXT_REGIONS,
    Book,
    Box,
    Flag,
    Glyph,
    Line,
    Page,
    Reading,
    Region,
    Word,
    find_enclosing_box,
)
from cassiodorus.shared.model.line_measures import measure_book_line_height, measure_page_line_height
from cassiodorus.shared.text.writing_systems import split_graphemes
from .isolated_unread import is_unread, select_lines_to_ask, fill_unread_block
from cassiodorus.stages.first_read.script_boundaries import label_from_text
from .unread_ink import LooseInk, find_loose_ink, is_decoration
from .misread_lines import reread_line

log = logging.getLogger(__name__)
MIN_COMMON_LETTER_SHARE = 0.7  # share of letters the two readings have in common for the second to be taken
SECOND_READER_SCRIPTS = frozenset({"Latn", "Latf"})
HYPHEN_REPLACEMENTS = str.maketrans({"\u2e17": "-",
                                     "\u00ac": "-"})  # Fraktur's double hyphen, and a mark for a broken word
MIN_WORD_APART_GAP_LINE_HEIGHTS = 2.0  # line heights of space that set a word apart from the rest of its line...
# the confidence of signs known by their shape (table_reading.py), which the second reader does not overrule
KNOWN_SIGN_CONFIDENCE = 1.0
# two readings of this many letters are the same when they share this many of them
MIN_LETTERS_FOR_NEAR_MATCH, MIN_NEAR_MATCH_SHARE = 8, 0.9
ENTRY_SIGNS = "+†—–-="
DOUBLE_HYPHEN_PATTERN = re.compile(r"(?<=[^\W\d_])=")  # what it makes of Fraktur's hyphen
# ...and the confidence with which it was read, for it to stay when the second reader leaves it out
MIN_KEPT_WORD_CONFIDENCE = 0.5
MIN_LOOPED_WORDS = 4  # words added in one place, at least, that can be a loop of the second reader...
MAX_LOOP_DISTINCT_SHARE = 0.5  # ...and the share of them that are different words, at most
MIN_ADDED_WORDS_ROOM_SHARE = 0.5  # share of the width that added words need which is free there if they are printed
MAX_FAILED_PAGES_IN_A_ROW = 3  # pages in a row that the second reader may fail on before it is asked no more
MIN_SHARED_BOX_LETTER_WIDTHS = 0.7  # width of a box, in usual letters, that a letter read for fewer others needs
MIN_LOOSE_INK_LETTER_WIDTHS = 0.4  # width of loose ink, in usual letters, that a letter needs to be put on it
MIN_LETTERS_IN_DECORATION = 2  # letters that may stand among a page's decoration; a single one may be the drop cap
MIN_INNER_BLOCK_SHARE = 0.8  # share of a block within another one's box at which it is a part of that one's lines
MAX_EMPTY_WORD_EDGE_LETTER_WIDTHS = 2.0  # width, in the word's letters, that its box may reach beyond them on a side
# room for a letter, as a share of the usual on its page, under which a line was read out of specks (the second reader
# sees the page and repeats another line of it), told by so many letters and more, and by lines of so many
MIN_LETTER_ROOM_SHARE, MIN_LETTERS_IN_PHANTOM_LINE, MIN_LETTERS_FOR_USUAL_ROOM = 0.1, 3, 8
MIN_FREE_SPACE_LINE_HEIGHTS = 0.25  # line heights of free space that a letter needs to stand in it


class PageReader(Protocol):
    """A second reader of lines that are already found and read: it sees the page and returns text only, no places."""

    name: str
    kind: BackendKind

    def is_available(self) -> bool: ...

    def reads(self, languages: list[str]) -> bool: ...

    def read_lines(self, page: Page, lines: list[Line], languages: list[str], workspace: Workspace,
                   threads: int = 1) -> dict[str, tuple[str, list[float]]]:
        """Line id -> its text and a confidence for each character of it."""

    def close(self) -> None:
        """Lets go of what it holds, such as a graphics card; the next read_lines takes it again."""


def read_again(book: Book, reader: PageReader, workspace: Workspace, workers: int,
               doubtful: Mapping[str, Region] = MappingProxyType({})) -> tuple[Book, list[Flag]]:
    """The book's lines read by a second reader, page after page: it uses all workers for one page. Pages it fails on
    stay as they were. doubtful: what the first reader read, too unsure, of blocks kept as images, by region id."""
    line_height = measure_book_line_height(book)
    failure_flags: list[Flag] = []
    failures_in_a_row = 0

    def read_page_again(page: Page) -> tuple[Page, int, int, int]:
        nonlocal failures_in_a_row
        if failures_in_a_row < MAX_FAILED_PAGES_IN_A_ROW:
            try:
                page_result = _read_page(page, reader, book.languages, workspace, workers, doubtful,
                                         measure_page_line_height(page, line_height))
                failures_in_a_row = 0
                return page_result
            except (RuntimeError, OSError, ValueError) as error:
                failures_in_a_row += 1
                log.warning("page %d: no second reading: %s", page.index, error)
                failure_flags.append(Flag(page.index, f"no second reading: {error}"))
                reader.close()  # it starts anew for the next page
        else:
            failure_flags.append(Flag(page.index, "no second reading: it failed on the pages before"))
        return page, 0, 0, 0

    try:
        page_results = map_pages(1, "second reading", book.pages, read_page_again)
    finally:
        reader.close()
    line_count, changed_count, other_count = (sum(d[i] for d in page_results) for i in (1, 2, 3))
    if failure_flags:
        log.warning("second reading: %d of %d pages have none, and are as the first reader read them",
                    len(failure_flags), len(book.pages))
    return replace(book, pages=[page for page, *_ in page_results]), [
        Flag(
            -1,
            f"second reading ({reader.name}): {changed_count} of {line_count} lines read otherwise and taken, "
            f"{other_count} read "
            "as something else and left",
        ),
        *failure_flags,
    ]


def trim_to_entry(text: str, confidences: list[float], first_words: list[str]) -> tuple[str, list[float]]:
    """The second reading of a table's entry without last words that go beyond the first one: that saw all of the
    entry's print and nothing else, so they are another entry's."""
    first_bare = [w for w in map(_to_bare_letters, first_words) if w]
    while first_bare and len(second_bare := [w for w in map(_to_bare_letters, text.split())
                                             if w]) > len(first_bare) and difflib.SequenceMatcher(
            None, second_bare[-1], first_bare[-1], autojunk=False).ratio() < MIN_COMMON_LETTER_SHARE:
        text = text.rstrip().rsplit(None, 1)[0]
    while ((words := text.split()) and words[-1] in ENTRY_SIGNS
           and (not first_words or first_words[-1] not in ENTRY_SIGNS)):
        text = text.rstrip().rsplit(None, 1)[0] if len(words) > 1 else ""
    return text, confidences[:len(text)]


def drop_neighbor_words(text: str, confidences: list[float], own_words: list[str], left_readings: list[list[str]],
                        right_readings: list[list[str]]) -> tuple[str, list[float]]:
    """The second reading without the words of the lines on both sides that it went on to. left and right have the
    readings of those lines, as words, the first one first; own has the first reading of this one. The second reading
    of a line beside may not be kept, so words that only nearly match it stay: better twice in the book than lost."""
    after_count = max((_count_shared_words(text.split(), own_words, words, n == 0)
                       for n, words in enumerate(right_readings)), default=0)
    for _ in range(after_count):
        text = text.rstrip().rsplit(None, 1)[0]
    before_count = max((_count_shared_words(*map(_reverse_words, (text.split(), own_words, words)), n == 0)
                        for n, words in enumerate(left_readings)),
                       default=0)
    for _ in range(before_count):
        rest = text.lstrip().split(None, 1)[1]
        confidences = confidences[len(text) - len(rest):]
        text = rest
    return text, confidences[:len(text)]


def drop_looped_words(line: Line, text: str, confidences: list[float]) -> tuple[str, list[float]]:
    """The second reading of a line without words that it added to the first by saying the same few again and again
    ("u. ff. i. ff. i. ff. in" for "u. ff. in"), where the line has no room for them."""
    first_words = [_to_bare_letters(w.text) for w in line.words]
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    words = [_to_bare_letters(text[start:end]) for start, end in spans]
    letter_width = sum(w.box.w for w in line.words) / max(sum(len(w.text) for w in line.words), 1)
    for kind, first_start, _, start, end in reversed(
            difflib.SequenceMatcher(None, first_words, words, autojunk=False).get_opcodes()):
        added_words = [w for w in words[start:end] if w]
        if (kind != "insert" or len(added_words) < MIN_LOOPED_WORDS
            or len(set(added_words)) > MAX_LOOP_DISTINCT_SHARE * len(added_words)):
            continue
        room_start = line.words[first_start - 1].box.right if first_start else line.box.x
        room_end = line.words[first_start].box.x if first_start < len(line.words) else line.box.right
        text_start = spans[start][0]
        text_end = spans[end][0] if end < len(spans) else len(text)
        if room_end - room_start < MIN_ADDED_WORDS_ROOM_SHARE * (text_end - text_start) * letter_width:
            text = text[:text_start] + text[text_end:]
            confidences = confidences[:text_start] + confidences[text_end:]
    text = text.rstrip()
    return text, confidences[:len(text)]


def fit_second_reading(line: Line, text: str, confidences: list[float], loose: LooseInk | None = None) -> Line | None:
    """The line with the second reader's text in the first one's places; None when it reads as another line. loose: the
    page's ink that no letter of the first reading holds."""
    letters, letter_confidences = _split_into_letters(text, confidences)
    first_text, second_text = " ".join("".join(split_graphemes(w.text)) for w in line.words), "".join(letters)
    pairs = (first_text, second_text), (_drop_signs(first_text),
                                        _drop_signs(second_text))  # leaders are read with more or fewer dots
    if (not letters or max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
                           for a, b in pairs) < MIN_COMMON_LETTER_SHARE):
        return None
    words: list[list[_Letter]] = [[]]
    for letter in _fit_letters(line, letters, letter_confidences, loose):
        if letter:
            words[-1].append(letter)
        else:
            words.append([])
    for word in words:
        _gather_letters(word, line)
        if len(word) == 1 and _is_sign(line.words[word[0].word]):
            word[0].text = line.words[word[0].word].text
    words_by_origin: dict[int, set[int]] = {}  # word of the first reading -> the words that have its letters now
    for word_idx, word in enumerate(words):
        for letter in word:
            words_by_origin.setdefault(letter.word, set()).add(word_idx)
    placed_words: list[tuple[int, Word]] = [(m, w) for m, w in enumerate(line.words)
                                            if m not in words_by_origin and _is_kept(line, m)]
    for word_idx, word in enumerate(words):
        origins = [a.word for a in word]
        # words whose letters are all in this one: all of their print is its own
        boxes = [a.box for a in word] + [line.words[m].box for m in set(origins) if words_by_origin[m] == {word_idx}]
        main_origin, text = max(set(origins), key=origins.count), "".join(a.text for a in word)
        origin_words = [line.words[m] for m in sorted(set(origins))]
        first_reading = Reading(" ".join(w.text for w in origin_words), min(w.confidence for w in origin_words))
        placed_words.append((main_origin, replace(line.words[main_origin], text=text,
                                                  box=_drop_empty_edges(find_enclosing_box(boxes), word),
                                                  glyphs=[Glyph(a.text, a.box, a.confidence) for a in word],
                                                  confidence=sum(a.confidence for a in word) / len(word),
                                                  first=first_reading if first_reading.text != text
                                                  and all(words_by_origin[m] == {word_idx} for m in set(origins))
                                                  else None)))
    return replace(line, words=[w for _, w in sorted(placed_words, key=lambda o: o[0])])


def _drop_empty_edges(box: Box, letters: list[_Letter]) -> Box:
    """A word's box without what is left at its sides of letters that only the first reading had: it saw one in the
    picture of the drop cap before the word. Print that was a letter after all is found as unread ink."""
    of_letters = find_enclosing_box([letter.box for letter in letters])
    max_edge = MAX_EMPTY_WORD_EDGE_LETTER_WIDTHS * float(np.median([letter.box.w for letter in letters]))
    left = of_letters.x if of_letters.x - box.x > max_edge else box.x
    right = of_letters.right if box.right - of_letters.right > max_edge else box.right
    return Box(left, box.y, right - left, box.h)


@dataclass
class _Letter:
    text: str
    box: Box
    word: int  # its place in the line
    confidence: float


def _read_page(page: Page, reader, languages: list[str], workspace: Workspace, threads: int,
               doubtful: Mapping[str, Region], line_height: float) -> tuple[Page, int, int, int]:
    """The page read a second time; how many lines were asked for, how many read otherwise, and how many as another
    line. doubtful: what the first reader read of blocks that the page keeps as images."""
    regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines
               and (r.script is None or r.script in SECOND_READER_SCRIPTS)]
    lines = [ln for r in regions for ln in r.lines if ln.words and not ln.turned]
    image = (cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
             if page.images.bilevel else None)
    loose = find_loose_ink(page, image < 128, workspace.root, line_height) if image is not None else None
    # rows within another block are ends of its lines, such as the numbers of a list, and are read with these
    unread_lines = {r.id: select_lines_to_ask(r, doubtful.get(r.id), line_height,
                                              *((image < 128, loose.free) if loose is not None
                                                and not _is_inside_another(r, regions) else ()))
                    for r in page.regions
                    if is_unread(r) and (r.script is None or r.script in SECOND_READER_SCRIPTS)}
    asked_lines = [ln for asked in unread_lines.values() for ln in asked]
    if not lines and not asked_lines:
        return page, 0, 0, 0
    raw_readings = reader.read_lines(page, lines + asked_lines, languages, workspace, threads)

    fraktur_ids = {ln.id for r in regions if r.script == "Latf" for ln in r.lines}
    raw_readings = {i: ((DOUBLE_HYPHEN_PATTERN.sub("-", text)
                         if i in fraktur_ids else text).translate(HYPHEN_REPLACEMENTS), sure)
                    for i, (text, sure) in raw_readings.items()}

    def list_words(row: list[Line], nearest_idx: int) -> list[list[str]]:
        """The words of the lines on one side, and those of the nearest alone in the second reading."""
        if not row:
            return []
        return [[w for ln in row for w in ln.text.split()], raw_readings.get(row[nearest_idx].id, ("",))[0].split()]

    regions_alone = {r.id: fill_unread_block(r, doubtful.get(r.id), unread_lines[r.id], raw_readings, image < 128,
                                             loose.free, line_height,
                                             fit_second_reading)
                     for r in page.regions if r.id in unread_lines} if asked_lines and image is not None else {}
    entry_line_ids = {ln.id for r in regions if r.table is not None for ln in r.lines}
    lines_around = lines + [ln for r in regions_alone.values() if r is not None for ln in r.lines]
    # without the words of the lines beside each; whole_texts: an entry's not cut by its first reading
    trimmed_texts, whole_texts = {}, {}
    for line in lines:
        if line.id in raw_readings:
            left, right = _find_lines_beside(line, lines_around)
            own_words = line.text.split()
            trimmed_texts[line.id] = whole_texts[line.id] = drop_neighbor_words(*raw_readings[line.id], own_words,
                                                                                list_words(left, -1),
                                                                                list_words(right, 0))
            if line.id in entry_line_ids:
                trimmed_texts[line.id] = trim_to_entry(*trimmed_texts[line.id], own_words)

    def correct_line(line: Line) -> Line | None:
        """A line that the second reader reads as something else, when that is what is printed there."""
        if loose is None:
            return None
        other_texts = [t for o in lines_around if o is not line for t in (o.text, raw_readings.get(o.id, ("",))[0])]
        return reread_line(line, *whole_texts[line.id], other_texts, loose, line_height)

    changed_count = other_count = 0
    text_region_ids = {id(r) for r in regions}
    new_regions: list[Region] = []
    for region in page.regions:
        if id(region) not in text_region_ids:
            region_alone = regions_alone.get(region.id)
            new_regions.append(label_from_text(region_alone)[0] if region_alone else region)
            continue
        new_lines = []
        for line in region.lines:
            line_read = line
            if line.id in trimmed_texts and line.words:
                line_read = (fit_second_reading(line, *drop_looped_words(line, *trimmed_texts[line.id]), loose)
                             or correct_line(line))
            other_count += line_read is None
            line_read = line_read or line
            changed_count += line_read.text != line.text
            new_lines.append(line_read)
        region, _ = label_from_text(replace(region, lines=new_lines))
        new_regions.append(region)
    new_regions = _drop_phantom_lines(new_regions, page.regions)
    if loose is not None:
        loose.claim_letters_of_words([w for r in new_regions if r.type in TEXT_REGIONS and r.fallback_image is None
                                      for ln in r.lines for w in ln.words])
        for region in filter(is_decoration, page.regions):
            loose.clear_letters_from(region, workspace.root)
    return replace(page, regions=new_regions), len(lines), changed_count, other_count


def _drop_phantom_lines(new_regions: list[Region], old_regions: list[Region]) -> list[Region]:
    """The regions without lines whose words have next to no room for their letters; a block that was an image, and has
    no others, stays one."""
    letter_rooms = [room for r in new_regions for ln in r.lines
                    if (room := _measure_letter_room(ln, MIN_LETTERS_FOR_USUAL_ROOM)) is not None]
    if not letter_rooms:
        return new_regions
    min_room = MIN_LETTER_ROOM_SHARE * float(np.median(letter_rooms))
    kept_regions = []
    for region, old_region in zip(new_regions, old_regions):
        lines = [ln for ln in region.lines if ln.turned
                 or (room := _measure_letter_room(ln, MIN_LETTERS_IN_PHANTOM_LINE)) is None or room >= min_room]
        if len(lines) == len(region.lines) or region.table is not None:
            kept_regions.append(region)
        elif lines:
            kept_regions.append(replace(region, lines=lines))
        elif is_unread(old_region):
            kept_regions.append(old_region)
    return kept_regions


def _measure_letter_room(line: Line, min_letters: int) -> float | None:
    """The width that a line's words have for each of their letters, in pixels; None where it has too few of them."""
    letter_count = sum(c.isalnum() for w in line.words for c in w.text)
    return sum(w.box.w for w in line.words) / letter_count if letter_count >= min_letters else None


def _split_into_letters(text: str, confidences: list[float]) -> tuple[list[str], list[float]]:
    """The second reading as letters with their marks, each with its lowest confidence; spaces only between words."""
    letters: list[str] = []
    letter_confidences: list[float] = []
    for character_idx, character in enumerate(text.translate(HYPHEN_REPLACEMENTS)):
        confidence = confidences[character_idx] if character_idx < len(confidences) else 0.0
        if letters and unicodedata.category(character).startswith("M") and letters[-1] != " ":
            letters[-1] = unicodedata.normalize("NFC", letters[-1] + character)
            letter_confidences[-1] = min(letter_confidences[-1], confidence)
        elif not character.isspace():
            letters.append(unicodedata.normalize("NFC", character))
            letter_confidences.append(confidence)
        elif letters and letters[-1] != " ":
            letters.append(" ")
            letter_confidences.append(confidence)
    if letters and letters[-1] == " ":
        letters.pop()
        letter_confidences.pop()
    return letters, letter_confidences


def _fit_letters(line: Line, letters: list[str], letter_confidences: list[float],
                 loose: LooseInk | None) -> list[_Letter | None]:
    """The second reading's letters in the first one's places; None for a space."""
    first_letters: list[_Letter | None] = []
    for letter in _list_letters(line):
        if first_letters and first_letters[-1].word != letter.word:
            first_letters.append(None)
        first_letters.append(letter)
    placed_letters: list[_Letter | None] = []
    for operation, i0, i1, j0, j1 in _match_letters([a.text if a else " " for a in first_letters], letters):
        if operation == "equal":
            for letter, confidence in zip(first_letters[i0:i1], letter_confidences[j0:j1]):
                if letter:
                    letter.confidence = confidence
                placed_letters.append(letter)
            continue
        old_letters = [a for a in first_letters[i0:i1] if a]
        before = next((a for a in reversed(placed_letters) if a), None)
        after = next((a for a in first_letters[i1:] if a), None)
        word_idx = (before or after or old_letters[0]).word
        new_letters = [None if c == " " else _Letter(c, line.box, word_idx, confidence)
                       for c, confidence in zip(letters[j0:j1], letter_confidences[j0:j1])]
        inked_letters = [a for a in new_letters if a]
        if old_letters and inked_letters:
            boxes = [a.box for a in old_letters]
            if len(old_letters) != len(inked_letters):
                own_box = find_enclosing_box(boxes)
                if loose is not None and len(inked_letters) > len(old_letters) and (before or after):
                    x, right = _find_letter_room(len(inked_letters), own_box, before, after, line, loose,
                                                 len(new_letters) - len(inked_letters))
                    own_box = Box(x, own_box.y, right - x, own_box.h)
                boxes = _split_box(own_box, len(inked_letters))
            for letter_idx, (letter, box) in enumerate(zip(inked_letters, boxes)):
                letter.box, letter.word = box, old_letters[letter_idx * len(old_letters) // len(inked_letters)].word
        elif inked_letters:
            _put_between(inked_letters, before, after, line, loose, len(new_letters) - len(inked_letters))
        placed_letters += new_letters
    return placed_letters


def _match_letters(first_letters: list[str], letters: list[str]) -> list[tuple[str, int, int, int, int]]:
    """How the first reading becomes the second, as difflib's operations, with words that were added kept whole: "Psal."
    has the first full stop of "Psal. 71.", not the last, between which and its "l" there is no room for the number."""
    operations = [list(o) for o in difflib.SequenceMatcher(None, first_letters, letters, autojunk=False).get_opcodes()]
    for before, added, after in zip(operations, operations[1:], operations[2:]):
        if (before[0], added[0], after[0]) != ("equal", "insert", "equal"):
            continue
        _, first_idx, _, start, end = added
        for shift in _list_shifts(letters, before, added, after):
            if _is_whole_words(letters, start + shift, end + shift):
                before[2] = added[1] = added[2] = after[1] = first_idx + shift
                before[4] = added[3] = start + shift
                added[4] = after[3] = end + shift
                break
    return [tuple(operation) for operation in operations]


def _list_shifts(letters: list[str], before: list, added: list, after: list) -> list[int]:
    """By how many letters an addition can move and leave the text the same, nearest first; some letter of the matched
    ones on both sides stays."""
    _, _, _, start, end = added
    rightward = leftward = 0
    while rightward < after[4] - after[3] - 1 and letters[start + rightward] == letters[end + rightward]:
        rightward += 1
    while leftward < before[4] - before[3] - 1 and letters[start - leftward - 1] == letters[end - leftward - 1]:
        leftward += 1
    return sorted(range(-leftward, rightward + 1), key=abs)


def _is_whole_words(letters: list[str], start: int, end: int) -> bool:
    """Whether these letters are words with the space before or after them."""
    return ((letters[start] == " " and letters[end:end + 1] in ([" "], []))
            or (letters[end - 1] == " " and (start == 0 or letters[start - 1] == " ")))


def _list_letters(line: Line) -> list[_Letter]:
    """The first reading's letters with their boxes, spaces between words left out."""
    letters = []
    for word_idx, word in enumerate(line.words):
        texts = split_graphemes(word.text)
        if len(word.glyphs) == len(texts):
            boxes = [g.box for g in word.glyphs]
        else:  # shared out evenly
            edges = [word.box.x + word.box.w * i // max(len(texts), 1) for i in range(len(texts) + 1)]
            boxes = [Box(a, word.box.y, max(b - a, 1), word.box.h) for a, b in zip(edges, edges[1:])]
        letters += [_Letter(t, b, word_idx, word.confidence) for t, b in zip(texts, boxes)]
    return letters


def _gather_letters(letters: list[_Letter], line: Line) -> None:
    """Puts a word's letters that were matched to print far off beside its other ones: a
    full stop, say, is the same letter in the next column, but no word reaches across the space between them."""
    part_by_word, part_idx = {}, 0
    for word_idx, line_word in enumerate(line.words):
        part_idx += (
            word_idx > 0
            and line_word.box.x - line.words[word_idx - 1].box.right >= MIN_WORD_APART_GAP_LINE_HEIGHTS * line.box.h
        )
        part_by_word[word_idx] = part_idx
    letter_parts = [part_by_word[a.word] for a in letters]
    main_part = max(sorted(set(letter_parts)), key=letter_parts.count)
    main_letters = [a for a, n in zip(letters, letter_parts) if n == main_part]
    for strays, before, after in (([a for a, n in zip(letters, letter_parts) if n < main_part], None, main_letters[0]),
                                  ([a for a, n in zip(letters, letter_parts) if n > main_part], main_letters[-1],
                                   None)):
        if strays:
            _put_between(strays, before, after, line)
            for letter in strays:
                letter.word = (before or after).word


def _put_between(letters: list[_Letter], before: _Letter | None, after: _Letter | None, line: Line,
                 loose: LooseInk | None = None, space_count: int = 0) -> None:
    """Gives letters the first reading lacked their boxes: on loose ink there, else in the free space between the
    letters on both sides, or, when that is too narrow, in an even share of all their space."""
    if (loose is not None and (loose_span := _find_letter_room(len(letters), None, before, after, line, loose,
                                                               space_count))):
        row_box = find_enclosing_box([a.box for a in (before, after) if a])
        for letter, box in zip(letters, _split_box(Box(loose_span[0], row_box.y, loose_span[1] - loose_span[0],
                                                       row_box.h), len(letters))):
            letter.box = box
        return
    neighbors = [a for a in (before, after) if a]
    around_box = find_enclosing_box([a.box for a in neighbors])
    left = before.box.right if before else line.box.x
    right = after.box.x if after else line.box.right
    if right - left >= MIN_FREE_SPACE_LINE_HEIGHTS * line.box.h * len(letters):
        width = (min(right - left, min(a.box.w for a in neighbors) * len(letters))
                 if len(neighbors) == 1 else right - left)
        boxes = _split_box(Box(left if before else right - width, around_box.y, width, around_box.h), len(letters))
        for letter, box in zip(letters, boxes):
            letter.box = box
        return
    row_letters = [a for a in (before, *letters, after) if a]
    for letter, box in zip(row_letters, _split_box(around_box, len(row_letters))):
        letter.box = Box(box.x, letter.box.y, box.w, letter.box.h) if letter in neighbors else box


def _find_letter_room(letter_count: int, own_box: Box | None, before: _Letter | None, after: _Letter | None, line: Line,
                      loose: LooseInk, space_count: int) -> tuple[int, int] | None:
    """From where to where so many letters may stand, for which the first reading had only its own box or none: that
    and the loose ink between the letters on both sides, or, at the line's end, the loose ink that goes on there; where
    there is none, print that passed for decoration."""
    widths = sorted(g.box.w for w in line.words for g in w.glyphs) or [line.box.h // 2]
    usual_letter_width = widths[len(widths) // 2]
    if own_box is not None and own_box.w >= MIN_SHARED_BOX_LETTER_WIDTHS * usual_letter_width * letter_count:
        return own_box.x, own_box.right
    if own_box is not None and not (before and after):  # there may be print between that and the one neighbour, too
        inner_span = loose.find_between(line.box, *((before.box.right, own_box.x) if before
                                                    else (own_box.right, after.box.x)))
        if inner_span:
            own_box = own_box.union(Box(inner_span[0], own_box.y, inner_span[1] - inner_span[0], own_box.h))
        if own_box.w >= MIN_SHARED_BOX_LETTER_WIDTHS * usual_letter_width * letter_count:
            return own_box.x, own_box.right
    own_width = own_box.w if own_box else 0
    edge_box = own_box or (before or after).box
    place = (line.box, edge_box.right if before else edge_box.x, not before,
             usual_letter_width * letter_count + line.box.h * space_count / 2 - own_width, line.box.h, space_count > 0)
    loose_span = (loose.find_between(line.box, before.box.right, after.box.x) if before and after
                  else loose.beside(*place))
    min_width = MIN_LOOSE_INK_LETTER_WIDTHS * usual_letter_width * letter_count
    if (letter_count >= MIN_LETTERS_IN_DECORATION
            and own_width + (loose_span[1] - loose_span[0] if loose_span else 0) < min_width):
        found_letters = loose.find_decoration_beside(*place, min_width - own_width,
                                                     after.box.x if before and after else None)
        if found_letters:
            loose_span, piece_idxs = found_letters
            loose.letters_in_decoration.update(piece_idxs)
    if own_box is not None:
        return ((min(own_box.x, loose_span[0]), max(own_box.right, loose_span[1]))
                if loose_span else (own_box.x, own_box.right))
    return loose_span if loose_span and loose_span[1] - loose_span[0] >= min_width else None


def _is_kept(line: Line, word_idx: int) -> bool:
    """Whether a word of the first reading that the second left out stays: a sign known by its shape, or print far off
    from the rest of its line, such as the page's number beside a running title, which the second reader often stops
    short of."""
    word = line.words[word_idx]
    if _is_sign(word):
        return True
    words_before = [w for w in line.words[:word_idx] if _to_bare_letters(w.text)]  # a leader's dots do not count
    words_after = [w for w in line.words[word_idx + 1:] if _to_bare_letters(w.text)]
    gaps = [word.box.x - words_before[-1].box.right] if words_before else []
    gaps += [words_after[0].box.x - word.box.right] if words_after else []
    return (bool(gaps) and min(gaps) >= MIN_WORD_APART_GAP_LINE_HEIGHTS * line.box.h
            and word.confidence >= MIN_KEPT_WORD_CONFIDENCE and any(c.isalnum() for c in word.text))


def _is_inside_another(region: Region, others: list[Region]) -> bool:
    """Whether most of a block stands within the box of another one."""
    box = region.box
    return any(max(min(box.right, o.box.right) - max(box.x, o.box.x), 0)
               * max(min(box.bottom, o.box.bottom) - max(box.y, o.box.y), 0) >= MIN_INNER_BLOCK_SHARE * box.w * box.h
               for o in others if o is not region)


def _find_lines_beside(line: Line, lines: list[Line]) -> tuple[list[Line], list[Line]]:
    """The lines at the same height on the left and on the right, from left to right."""
    level_lines = [o for o in lines if o is not line
                   and 2 * (min(o.box.bottom, line.box.bottom) - max(o.box.y, line.box.y))
                   >= min(o.box.h, line.box.h)]
    middle_x = line.box.x + line.box.w / 2
    left = [o for o in level_lines if o.box.right <= middle_x and o.box.right <= line.box.x + line.box.h]
    right = [o for o in level_lines if o.box.x >= middle_x and o.box.x >= line.box.right - line.box.h]
    return sorted(left, key=lambda o: o.box.x), sorted(right, key=lambda o: o.box.x)


def _count_shared_words(words: list[str], own_words: list[str], words_beside: list[str], can_be_near: bool) -> int:
    """How many of the last words are the first ones of the line beside, and not the line's own by its first reading.
    Words may be parted otherwise in the two readings, and signs and dots do not count; can_be_near: nor does a letter
    in many."""
    joined_words, line_starts = "", set()
    for word in words_beside:
        joined_words += _to_bare_letters(word)
        line_starts.add(joined_words)
    own_letters = "".join(map(_to_bare_letters, own_words))
    for word_count in range(len(words) - 1, 0, -1):
        last_letters = "".join(map(_to_bare_letters, words[-word_count:]))
        if last_letters and _to_bare_letters(words[-word_count]) and any(_is_same_text(last_letters, s, can_be_near)
                                                                         for s in line_starts) and not _is_same_text(
                last_letters, own_letters[-len(last_letters):], can_be_near):
            return word_count
    return 0


def _drop_signs(text: str) -> str:
    """The words with a letter or figure in them; all when there is none."""
    return " ".join(w for w in text.split() if any(c.isalnum() for c in w)) or text


def _split_box(box: Box, count: int) -> list[Box]:
    edges = [box.x + box.w * i // count for i in range(count + 1)]
    return [Box(a, box.y, max(b - a, 1), box.h) for a, b in zip(edges, edges[1:])]


def _is_sign(word: Word) -> bool:
    return word.confidence >= KNOWN_SIGN_CONFIDENCE and len(word.text) == 1 and not word.text.isalnum()


def _is_same_text(a: str, b: str, can_be_near: bool) -> bool:
    """Whether two readings say the same: letter for letter, or nearly, when that will do and they are long."""
    if a == b or not can_be_near:
        return a == b
    is_long = min(len(a), len(b)) >= MIN_LETTERS_FOR_NEAR_MATCH and abs(len(a) - len(b)) <= 2
    return is_long and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= MIN_NEAR_MATCH_SHARE


def _reverse_words(words: list[str]) -> list[str]:
    return ["".join(reversed(split_graphemes(w))) for w in reversed(words)]


def _to_bare_letters(word: str) -> str:
    """The word's letters and figures alone, whichever way its accents are coded: one reader writes "ź" as two."""
    return "".join(c for c in unicodedata.normalize("NFC", word.casefold()) if c.isalnum())
