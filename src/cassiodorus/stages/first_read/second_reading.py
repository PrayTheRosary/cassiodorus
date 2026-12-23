"""Stage 3's second reading: another reader's text for lines that Tesseract found and read (engines/fete_reader.py).

The second reader sees the whole page and errs less, but it knows no letter's place, and now and then it reads another
line than it was asked for, or goes on past the line's end. So:

- its text is taken when it is ALIKE the first reading; a line it reads as something else stays as it was, unless the
  first reading is the one that is wrong (misread_lines.py);
- words it adds at a line's end that are the next line's beside it, such as the page numbers of a table of contents, go;
- its letters are fitted to the first reading's: the same letter keeps its box, letters read for others share theirs,
  and a letter the first reading lacked gets the ink beside its neighbours that no letter holds (unread_ink.py), else the
  free space there, or a share of theirs. Stage 4 finds the letters' exact edges in the ink.

Other words that the second reader left out go, and their print is held by no word: unclaimed_print.py, which runs next, reads
it again or keeps it as an image.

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

import cv2

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Glyph, Line, Page, Reading, Region, Word, enclosing
from cassiodorus.shared.model.line_measures import book_line_height, page_line_height
from cassiodorus.shared.text.writing_systems import graphemes
from .isolated_unread import is_unread, lines_to_ask, read_alone
from .script_boundaries import label_from_text
from .unread_ink import LooseInk, loose_ink
from .misread_lines import reread

log = logging.getLogger(__name__)
ALIKE = 0.7  # share of letters the two readings have in common for the second to be taken
SCRIPTS = frozenset({"Latn", "Latf"})
HYPHENS = str.maketrans({"\u2e17": "-", "\u00ac": "-"})  # Fraktur's double hyphen, and a mark for a broken word
FAR = 2.0  # line heights of space that set a word apart from the rest of its line...
SIGN = 1.0  # the confidence of signs known by their shape (table_reading.py), which the second reader does not overrule
LONG, NEARLY = 8, 0.9  # two readings of this many letters are the same when they share this many of them
SIGNS = "+†—–-="
DOUBLE_HYPHEN = re.compile(r"(?<=[^\W\d_])=")  # what it makes of Fraktur's hyphen
KEPT = 0.5  # ...and the confidence with which it was read, for it to stay when the second reader leaves it out
TRIES = 3  # pages in a row that the second reader may fail on before it is asked no more
ENOUGH = 0.7  # width of a box, in usual letters, that a letter read for fewer others needs
THIN = 0.4  # width of loose ink, in usual letters, that a letter needs to be put on it
ROOM = 0.25  # line heights of free space that a letter needs to stand in it


@dataclass
class _Letter:
    text: str
    box: Box
    word: int  # its place in the line
    confidence: float


def _letters(line: Line) -> list[_Letter]:
    """The first reading's letters with their boxes, spaces between words left out."""
    out = []
    for n, word in enumerate(line.words):
        texts = graphemes(word.text)
        if len(word.glyphs) == len(texts):
            boxes = [g.box for g in word.glyphs]
        else:  # shared out evenly
            edges = [word.box.x + word.box.w * i // max(len(texts), 1) for i in range(len(texts) + 1)]
            boxes = [Box(a, word.box.y, max(b - a, 1), word.box.h) for a, b in zip(edges, edges[1:])]
        out += [_Letter(t, b, n, word.confidence) for t, b in zip(texts, boxes)]
    return out


def _clean(text: str, confidences: list[float]) -> tuple[list[str], list[float]]:
    """The second reading as letters with their marks, each with its lowest confidence; spaces only between words."""
    letters: list[str] = []
    sure: list[float] = []
    for n, c in enumerate(text.translate(HYPHENS)):
        confidence = confidences[n] if n < len(confidences) else 0.0
        if letters and unicodedata.category(c).startswith("M") and letters[-1] != " ":
            letters[-1] = unicodedata.normalize("NFC", letters[-1] + c)
            sure[-1] = min(sure[-1], confidence)
        elif not c.isspace():
            letters.append(unicodedata.normalize("NFC", c))
            sure.append(confidence)
        elif letters and letters[-1] != " ":
            letters.append(" ")
            sure.append(confidence)
    if letters and letters[-1] == " ":
        letters.pop()
        sure.pop()
    return letters, sure


def _split(box: Box, count: int) -> list[Box]:
    edges = [box.x + box.w * i // count for i in range(count + 1)]
    return [Box(a, box.y, max(b - a, 1), box.h) for a, b in zip(edges, edges[1:])]


def _loose_beside(count: int, own: Box | None, before: _Letter | None, after: _Letter | None, line: Line,
                  loose: LooseInk, spaces: int) -> tuple[int, int] | None:
    """From where to where so many letters may stand, for which the first reading had only its own box or none: that
    and the loose ink between the letters on both sides, or, at the line's end, the loose ink that goes on there."""
    widths = sorted(g.box.w for w in line.words for g in w.glyphs) or [line.box.h // 2]
    usual = widths[len(widths) // 2]
    if own is not None and own.w >= ENOUGH * usual * count:
        return own.x, own.right
    if before and after:
        found = loose.between(line.box, before.box.right, after.box.x)
    else:
        edge = own or (before or after).box
        found = loose.beside(line.box, edge.right if before else edge.x, not before,
                             usual * count + line.box.h * spaces / 2 - (own.w if own else 0), line.box.h, spaces > 0)
    if own is not None:
        return (min(own.x, found[0]), max(own.right, found[1])) if found else (own.x, own.right)
    return found if found and found[1] - found[0] >= THIN * usual * count else None


def _put_between(texts: list[_Letter], before: _Letter | None, after: _Letter | None, line: Line,
                 loose: LooseInk | None = None, spaces: int = 0) -> None:
    """Gives letters the first reading lacked their boxes: on loose ink there, else in the free space between the
    letters on both sides, or, when that is too narrow, in an even share of all their space."""
    if loose is not None and (found := _loose_beside(len(texts), None, before, after, line, loose, spaces)):
        rows = enclosing([a.box for a in (before, after) if a])
        for a, box in zip(texts, _split(Box(found[0], rows.y, found[1] - found[0], rows.h), len(texts))):
            a.box = box
        return
    beside = [a for a in (before, after) if a]
    around = enclosing([a.box for a in beside])
    left = before.box.right if before else line.box.x
    right = after.box.x if after else line.box.right
    if right - left >= ROOM * line.box.h * len(texts):
        width = min(right - left, min(a.box.w for a in beside) * len(texts)) if len(beside) == 1 else right - left
        boxes = _split(Box(left if before else right - width, around.y, width, around.h), len(texts))
        for a, box in zip(texts, boxes):
            a.box = box
        return
    row = [a for a in (before, *texts, after) if a]
    for a, box in zip(row, _split(around, len(row))):
        a.box = Box(box.x, a.box.y, box.w, a.box.h) if a in beside else box


def _fitted(line: Line, letters: list[str], sure: list[float], loose: LooseInk | None) -> list[_Letter | None]:
    """The second reading's letters in the first one's places; None for a space."""
    first: list[_Letter | None] = []
    for a in _letters(line):
        if first and first[-1].word != a.word:
            first.append(None)
        first.append(a)
    placed: list[_Letter | None] = []
    matcher = difflib.SequenceMatcher(None, [a.text if a else " " for a in first], letters, autojunk=False)
    for op, i0, i1, j0, j1 in matcher.get_opcodes():
        if op == "equal":
            for a, confidence in zip(first[i0:i1], sure[j0:j1]):
                if a:
                    a.confidence = confidence
                placed.append(a)
            continue
        old = [a for a in first[i0:i1] if a]
        before = next((a for a in reversed(placed) if a), None)
        after = next((a for a in first[i1:] if a), None)
        beside = (before or after or old[0]).word
        new = [None if c == " " else _Letter(c, line.box, beside, confidence)
               for c, confidence in zip(letters[j0:j1], sure[j0:j1])]
        inked = [a for a in new if a]
        if old and inked:
            boxes = [a.box for a in old]
            if len(old) != len(inked):
                own = enclosing(boxes)
                if loose is not None and len(inked) > len(old) and (before or after):
                    x, right = _loose_beside(len(inked), own, before, after, line, loose, len(new) - len(inked))
                    own = Box(x, own.y, right - x, own.h)
                boxes = _split(own, len(inked))
            for k, (a, box) in enumerate(zip(inked, boxes)):
                a.box, a.word = box, old[k * len(old) // len(inked)].word
        elif inked:
            _put_between(inked, before, after, line, loose, len(new) - len(inked))
        placed += new
    return placed


def _bare(word: str) -> str:
    """The word's letters and figures alone, whichever way its accents are coded: one reader writes "ź" as two."""
    return "".join(c for c in unicodedata.normalize("NFC", word.casefold()) if c.isalnum())


def within_entry(text: str, confidences: list[float], own: list[str]) -> tuple[str, list[float]]:
    """The second reading of a table's entry without last words that go beyond the first one: that saw all of the
    entry's print and nothing else, so they are another entry's."""
    said = [w for w in map(_bare, own) if w]
    while said and len(told := [w for w in map(_bare, text.split()) if w]) > len(said) and difflib.SequenceMatcher(
            None, told[-1], said[-1], autojunk=False).ratio() < ALIKE:
        text = text.rstrip().rsplit(None, 1)[0]
    while (words := text.split()) and words[-1] in SIGNS and (not own or own[-1] not in SIGNS):
        text = text.rstrip().rsplit(None, 1)[0] if len(words) > 1 else ""
    return text, confidences[:len(text)]


def _backwards(words: list[str]) -> list[str]:
    return ["".join(reversed(graphemes(w))) for w in reversed(words)]


def _same(a: str, b: str, nearly: bool) -> bool:
    """Whether two readings say the same: letter for letter, or nearly, when that will do and they are long."""
    if a == b or not nearly:
        return a == b
    long = min(len(a), len(b)) >= LONG and abs(len(a) - len(b)) <= 2
    return long and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= NEARLY


def _shared(words: list[str], own: list[str], beside: list[str], nearly: bool) -> int:
    """How many of the last words are the first ones of the line beside, and not the line's own by its first reading.
    Words may be parted otherwise in the two readings, and signs and dots do not count; nearly: nor does a letter in
    many."""
    first, starts = "", set()
    for w in beside:
        first += _bare(w)
        starts.add(first)
    mine = "".join(map(_bare, own))
    for n in range(len(words) - 1, 0, -1):
        last = "".join(map(_bare, words[-n:]))
        if last and _bare(words[-n]) and any(_same(last, s, nearly) for s in starts) and not _same(
                last, mine[-len(last):], nearly):
            return n
    return 0


def without_neighbours(text: str, confidences: list[float], own: list[str], left: list[list[str]],
                       right: list[list[str]]) -> tuple[str, list[float]]:
    """The second reading without the words of the lines on both sides that it went on to. left and right have the
    readings of those lines, as words, the first one first; own has the first reading of this one. The second reading
    of a line beside may not be kept, so words that only nearly match it stay: better twice in the book than lost."""
    after = max((_shared(text.split(), own, words, n == 0) for n, words in enumerate(right)), default=0)
    for _ in range(after):
        text = text.rstrip().rsplit(None, 1)[0]
    before = max((_shared(*map(_backwards, (text.split(), own, words)), n == 0) for n, words in enumerate(left)),
                 default=0)
    for _ in range(before):
        rest = text.lstrip().split(None, 1)[1]
        confidences = confidences[len(text) - len(rest):]
        text = rest
    return text, confidences[:len(text)]


def _beside(line: Line, lines: list[Line]) -> tuple[list[Line], list[Line]]:
    """The lines at the same height on the left and on the right, from left to right."""
    level = [o for o in lines if o is not line and 2 * (min(o.box.bottom, line.box.bottom) - max(o.box.y, line.box.y))
             >= min(o.box.h, line.box.h)]
    middle = line.box.x + line.box.w / 2
    left = [o for o in level if o.box.right <= middle and o.box.right <= line.box.x + line.box.h]
    right = [o for o in level if o.box.x >= middle and o.box.x >= line.box.right - line.box.h]
    return sorted(left, key=lambda o: o.box.x), sorted(right, key=lambda o: o.box.x)


def _gather(word: list[_Letter], line: Line) -> None:
    """Puts a word's letters that were matched to print FAR off beside its other ones: a full stop, say, is the same
    letter in the next column, but no word reaches across the space between them."""
    parts, part = {}, 0
    for m, w in enumerate(line.words):
        part += m > 0 and w.box.x - line.words[m - 1].box.right >= FAR * line.box.h
        parts[m] = part
    of = [parts[a.word] for a in word]
    main = max(sorted(set(of)), key=of.count)
    own = [a for a, n in zip(word, of) if n == main]
    for strays, before, after in (([a for a, n in zip(word, of) if n < main], None, own[0]),
                                  ([a for a, n in zip(word, of) if n > main], own[-1], None)):
        if strays:
            _put_between(strays, before, after, line)
            for a in strays:
                a.word = (before or after).word


def _is_sign(word: Word) -> bool:
    return word.confidence >= SIGN and len(word.text) == 1 and not word.text.isalnum()


def _is_kept(line: Line, m: int) -> bool:
    """Whether a word of the first reading that the second left out stays: a sign known by its shape, or print far off
    from the rest of its line, such as the page's number beside a running title, which the second reader often stops
    short of."""
    word = line.words[m]
    if _is_sign(word):
        return True
    before = [w for w in line.words[:m] if _bare(w.text)]  # a leader's dots do not count
    after = [w for w in line.words[m + 1:] if _bare(w.text)]
    gaps = [word.box.x - before[-1].box.right] if before else []
    gaps += [after[0].box.x - word.box.right] if after else []
    return (bool(gaps) and min(gaps) >= FAR * line.box.h and word.confidence >= KEPT
            and any(c.isalnum() for c in word.text))


def _without_signs(text: str) -> str:
    """The words with a letter or figure in them; all when there is none."""
    return " ".join(w for w in text.split() if any(c.isalnum() for c in w)) or text


def second_reading(line: Line, text: str, confidences: list[float], loose: LooseInk | None = None) -> Line | None:
    """The line with the second reader's text in the first one's places; None when it reads as another line. loose: the
    page's ink that no letter of the first reading holds."""
    letters, sure = _clean(text, confidences)
    said, now = " ".join("".join(graphemes(w.text)) for w in line.words), "".join(letters)
    pairs = (said, now), (_without_signs(said), _without_signs(now))  # leaders are read with more or fewer dots
    if not letters or max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for a, b in pairs) < ALIKE:
        return None
    words: list[list[_Letter]] = [[]]
    for a in _fitted(line, letters, sure, loose):
        if a:
            words[-1].append(a)
        else:
            words.append([])
    for word in words:
        _gather(word, line)
        if len(word) == 1 and _is_sign(line.words[word[0].word]):
            word[0].text = line.words[word[0].word].text
    feeds: dict[int, set[int]] = {}  # word of the first reading -> the words that have its letters now
    for n, word in enumerate(words):
        for a in word:
            feeds.setdefault(a.word, set()).add(n)
    out: list[tuple[int, Word]] = [(m, w) for m, w in enumerate(line.words)
                                   if m not in feeds and _is_kept(line, m)]
    for n, word in enumerate(words):
        origins = [a.word for a in word]
        # words whose letters are all in this one: all of their print is its own
        boxes = [a.box for a in word] + [line.words[m].box for m in set(origins) if feeds[m] == {n}]
        most, text = max(set(origins), key=origins.count), "".join(a.text for a in word)
        read = [line.words[m] for m in sorted(set(origins))]
        first = Reading(" ".join(w.text for w in read), min(w.confidence for w in read))
        out.append((most, replace(line.words[most], text=text, box=enclosing(boxes),
                                  glyphs=[Glyph(a.text, a.box, a.confidence) for a in word],
                                  confidence=sum(a.confidence for a in word) / len(word),
                                  first=first if first.text != text and all(feeds[m] == {n} for m in set(origins))
                                  else None)))
    return replace(line, words=[w for _, w in sorted(out, key=lambda o: o[0])])


def _read_page(page: Page, reader, languages: list[str], workspace: Workspace, threads: int,
               doubtful: Mapping[str, Region], line_height: float) -> tuple[Page, int, int, int]:
    """The page read a second time; how many lines were asked for, how many read otherwise, and how many as another
    line. doubtful: what the first reader read of blocks that the page keeps as images."""
    regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines
               and (r.script is None or r.script in SCRIPTS)]
    lines = [ln for r in regions for ln in r.lines if ln.words and not ln.turned]
    unread = {r.id: lines_to_ask(r, doubtful.get(r.id), line_height) for r in page.regions
              if is_unread(r) and (r.script is None or r.script in SCRIPTS)}
    more = [ln for asked in unread.values() for ln in asked]
    if not lines and not more:
        return page, 0, 0, 0
    raw = reader.read_lines(page, lines + more, languages, workspace, threads)
    image = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE) if page.images.bilevel else None
    loose = loose_ink(page, image < 128, workspace.root, line_height) if image is not None else None

    fraktur = {ln.id for r in regions if r.script == "Latf" for ln in r.lines}
    raw = {i: ((DOUBLE_HYPHEN.sub("-", text) if i in fraktur else text).translate(HYPHENS), sure)
           for i, (text, sure) in raw.items()}

    def words(row: list[Line], nearest: int) -> list[list[str]]:
        """The words of the lines on one side, and those of the nearest alone in the second reading."""
        if not row:
            return []
        return [[w for ln in row for w in ln.text.split()], raw.get(row[nearest].id, ("",))[0].split()]

    alone = {r.id: read_alone(r, doubtful.get(r.id), unread[r.id], raw, image < 128, loose.free, line_height,
                              second_reading)
             for r in page.regions if r.id in unread} if more and image is not None else {}
    entries = {ln.id for r in regions if r.table is not None for ln in r.lines}
    around = lines + [ln for r in alone.values() if r is not None for ln in r.lines]
    texts, whole = {}, {}  # without the words of the lines beside each; whole: an entry's not cut by its first reading
    for line in lines:
        if line.id in raw:
            left, right = _beside(line, around)
            own = line.text.split()
            texts[line.id] = whole[line.id] = without_neighbours(*raw[line.id], own, words(left, -1), words(right, 0))
            if line.id in entries:
                texts[line.id] = within_entry(*texts[line.id], own)

    def put_right(line: Line) -> Line | None:
        """A line that the second reader reads as something else, when that is what is printed there."""
        if loose is None:
            return None
        others = [t for o in around if o is not line for t in (o.text, raw.get(o.id, ("",))[0])]
        return reread(line, *whole[line.id], others, loose, line_height)

    changed = other = 0
    mine = {id(r) for r in regions}
    out: list[Region] = []
    for region in page.regions:
        if id(region) not in mine:
            known = alone.get(region.id)
            out.append(label_from_text(known)[0] if known else region)
            continue
        new = []
        for line in region.lines:
            read = line
            if line.id in texts and line.words:
                read = second_reading(line, *texts[line.id], loose) or put_right(line)
            other += read is None
            read = read or line
            changed += read.text != line.text
            new.append(read)
        region, _ = label_from_text(replace(region, lines=new))
        out.append(region)
    return replace(page, regions=out), len(lines), changed, other


def read_again(book: Book, reader, workspace: Workspace, workers: int,
               doubtful: Mapping[str, Region] = MappingProxyType({})) -> tuple[Book, list[Flag]]:
    """The book's lines read by a second reader, page after page: it uses all workers for one page. Pages it fails on
    stay as they were. doubtful: what the first reader read, too unsure, of blocks kept as images, by region id."""
    height = book_line_height(book)
    failed: list[Flag] = []
    in_a_row = 0

    def read(page: Page) -> tuple[Page, int, int, int]:
        nonlocal in_a_row
        if in_a_row < TRIES:
            try:
                got = _read_page(page, reader, book.languages, workspace, workers, doubtful,
                                 page_line_height(page, height))
                in_a_row = 0
                return got
            except (RuntimeError, OSError, ValueError) as error:
                in_a_row += 1
                log.warning("page %d: no second reading: %s", page.index, error)
                failed.append(Flag(page.index, f"no second reading: {error}"))
                reader.close()  # it starts anew for the next page
        else:
            failed.append(Flag(page.index, "no second reading: it failed on the pages before"))
        return page, 0, 0, 0

    try:
        done = map_pages(1, "second reading", book.pages, read)
    finally:
        reader.close()
    lines, changed, other = (sum(d[i] for d in done) for i in (1, 2, 3))
    if failed:
        log.warning("second reading: %d of %d pages have none, and are as the first reader read them", len(failed),
                    len(book.pages))
    return replace(book, pages=[page for page, *_ in done]), [
        Flag(-1, f"second reading ({reader.name}): {changed} of {lines} lines read otherwise and taken, {other} read "
                 "as something else and left"), *failed]
