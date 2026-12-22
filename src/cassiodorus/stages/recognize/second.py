"""Stage 3's second reading: another reader's text for lines that Tesseract found and read (engines/fete.py).

The second reader sees the whole page and errs less, but it knows no letter's place, and now and then it reads another
line than it was asked for, or goes on past the line's end. So:

- its text is taken when it is ALIKE the first reading; a line it reads as something else stays as it was;
- words it adds at a line's end that are the next line's beside it, such as the page numbers of a table of contents, go;
- its letters are fitted to the first reading's: the same letter keeps its box, letters read for others share theirs,
  and a letter the first reading lacked gets the free space beside its neighbours, or a share of theirs. Stage 4 finds
  the letters' exact edges in the ink.

Other words that the second reader left out go, and their print is held by no word: leftovers.py, which runs next, reads
it again or keeps it as an image.
"""

from __future__ import annotations

import difflib
import logging
import unicodedata
from dataclasses import dataclass, replace

from cassiodorus.shared.core.pages import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Flag, Glyph, Line, Page, Region, Word, enclosing
from cassiodorus.shared.text.scripts import graphemes
from .boundaries import label_from_text

log = logging.getLogger(__name__)
ALIKE = 0.7  # share of letters the two readings have in common for the second to be taken
SCRIPTS = frozenset({"Latn", "Latf"})
HYPHENS = str.maketrans({"\u2e17": "-", "\u00ac": "-"})  # Fraktur's double hyphen, and a mark for a broken word
FAR = 2.0  # line heights of space that set a word apart from the rest of its line...
KEPT = 0.5  # ...and the confidence with which it was read, for it to stay when the second reader leaves it out
TRIES = 3  # pages in a row that the second reader may fail on before it is asked no more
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


def _put_between(texts: list[_Letter], before: _Letter | None, after: _Letter | None, line: Line) -> None:
    """Gives letters the first reading lacked their boxes: in the free space between the letters on both sides, or, when
    that is too narrow, in an even share of all their space."""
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


def _fitted(line: Line, letters: list[str], sure: list[float]) -> list[_Letter | None]:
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
                boxes = _split(enclosing(boxes), len(inked))
            for k, (a, box) in enumerate(zip(inked, boxes)):
                a.box, a.word = box, old[k * len(old) // len(inked)].word
        elif inked:
            _put_between(inked, before, after, line)
        placed += new
    return placed


def _bare(word: str) -> str:
    return "".join(c for c in word.casefold() if c.isalnum())


def _shared(words: list[str], own: list[str], beside: list[str]) -> int:
    """How many of the last words are the first ones of the line beside, and not the line's own by its first reading."""
    for n in range(min(len(words) - 1, len(beside)), 0, -1):
        last = [_bare(w) for w in words[-n:]]
        if any(last) and last == [_bare(w) for w in beside[:n]] and last != [_bare(w) for w in own[-n:]]:
            return n
    return 0


def without_neighbours(text: str, confidences: list[float], own: list[str], left: list[list[str]],
                       right: list[list[str]]) -> tuple[str, list[float]]:
    """The second reading without the words of the lines on both sides that it went on to. left and right have the
    readings of those lines, as words; own has the first reading of this one."""
    after = max((_shared(text.split(), own, words) for words in right), default=0)
    for _ in range(after):
        text = text.rstrip().rsplit(None, 1)[0]
    before = max((_shared(text.split()[::-1], own[::-1], words[::-1]) for words in left), default=0)
    for _ in range(before):
        rest = text.lstrip().split(None, 1)[1]
        confidences = confidences[len(text) - len(rest):]
        text = rest
    return text, confidences[:len(text)]


def _beside(line: Line, lines: list[Line]) -> tuple[Line | None, Line | None]:
    """The nearest lines at the same height on the left and on the right."""
    level = [o for o in lines if o is not line and 2 * (min(o.box.bottom, line.box.bottom) - max(o.box.y, line.box.y))
             >= min(o.box.h, line.box.h)]
    middle = line.box.x + line.box.w / 2
    left = [o for o in level if o.box.right <= middle and o.box.right <= line.box.x + line.box.h]
    right = [o for o in level if o.box.x >= middle and o.box.x >= line.box.right - line.box.h]
    return max(left, key=lambda o: o.box.right, default=None), min(right, key=lambda o: o.box.x, default=None)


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


def _is_kept(line: Line, m: int) -> bool:
    """Whether a word of the first reading that the second left out stays: print far off from the rest of its line,
    such as the page's number beside a running title, which the second reader often stops short of."""
    word = line.words[m]
    gaps = [word.box.x - line.words[m - 1].box.right] if m else []
    gaps += [line.words[m + 1].box.x - word.box.right] if m + 1 < len(line.words) else []
    return (bool(gaps) and min(gaps) >= FAR * line.box.h and word.confidence >= KEPT
            and any(c.isalnum() for c in word.text))


def second_reading(line: Line, text: str, confidences: list[float]) -> Line | None:
    """The line with the second reader's text in the first one's places; None when it reads as another line."""
    letters, sure = _clean(text, confidences)
    said, now = " ".join("".join(graphemes(w.text)) for w in line.words), "".join(letters)
    if not letters or difflib.SequenceMatcher(None, said, now, autojunk=False).ratio() < ALIKE:
        return None
    words: list[list[_Letter]] = [[]]
    for a in _fitted(line, letters, sure):
        if a:
            words[-1].append(a)
        else:
            words.append([])
    for word in words:
        _gather(word, line)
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
        most = max(set(origins), key=origins.count)
        out.append((most, replace(line.words[most], text="".join(a.text for a in word), box=enclosing(boxes),
                                  glyphs=[Glyph(a.text, a.box, a.confidence) for a in word],
                                  confidence=sum(a.confidence for a in word) / len(word))))
    return replace(line, words=[w for _, w in sorted(out, key=lambda o: o[0])])


def _read_page(page: Page, reader, languages: list[str], workspace: Workspace,
               threads: int) -> tuple[Page, int, int, int]:
    """The page read a second time; how many lines were asked for, how many read otherwise, and how many as another
    line."""
    regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines
               and (r.script is None or r.script in SCRIPTS)]
    lines = [ln for r in regions for ln in r.lines if ln.words]
    if not lines:
        return page, 0, 0, 0
    raw = reader.read_lines(page, lines, languages, workspace, threads)

    def words(line: Line | None) -> list[list[str]]:
        """A line's words in both readings."""
        return [] if line is None else [line.text.split()] + ([raw[line.id][0].split()] if line.id in raw else [])

    texts = {}
    for line in lines:
        if line.id in raw:
            left, right = _beside(line, lines)
            texts[line.id] = without_neighbours(*raw[line.id], line.text.split(), words(left), words(right))
    changed = other = 0
    mine = {id(r) for r in regions}
    out: list[Region] = []
    for region in page.regions:
        if id(region) not in mine:
            out.append(region)
            continue
        new = []
        for line in region.lines:
            read = second_reading(line, *texts[line.id]) if line.id in texts and line.words else line
            other += read is None
            read = read or line
            changed += read.text != line.text
            new.append(read)
        region, _ = label_from_text(replace(region, lines=new))
        out.append(region)
    return replace(page, regions=out), len(lines), changed, other


def read_again(book: Book, reader, workspace: Workspace, workers: int) -> tuple[Book, list[Flag]]:
    """The book's lines read by a second reader, page after page: it uses all workers for one page. Pages it fails on
    stay as they were."""
    failed: list[Flag] = []
    in_a_row = 0

    def read(page: Page) -> tuple[Page, int, int, int]:
        nonlocal in_a_row
        if in_a_row < TRIES:
            try:
                got = _read_page(page, reader, book.languages, workspace, workers)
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
    return replace(book, pages=[page for page, *_ in done]), [
        Flag(-1, f"second reading ({reader.name}): {changed} of {lines} lines read otherwise and taken, {other} read "
                 "as something else and left"), *failed]
