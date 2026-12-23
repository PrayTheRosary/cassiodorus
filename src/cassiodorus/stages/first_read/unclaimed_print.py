"""Stage 3's check that no print was left out: ink that neither a word nor an image holds.

Recognition drops print without saying so: a word whose box was cut short lost its first letter ("entralprovinzen"), a
figure alone in a table's column or a heading in bold was taken for noise, a word was stretched over three others. Short
rules, table lines and single large letters are too small to be decoration. After the pages are read and their decoration
is found, every piece of ink larger than a speck is accounted for (shared/model/ink_claims.py):

- pieces of a letter's size are gathered into stretches of a row and read again, with the words beside them for context.
  Words that are read over these letters with confidence become text: in place of the words that stood there and said
  less, in the row of a line, or in a line of their own. The other words stay as they were;
- a word that says as much as is printed there was read right and only its box was short: the box grows;
- other print between the text's sides, or beside decoration, is kept as an image of its ink, as it is printed;
- ink over a large part of the page is a picture: a plate on a leaf without text, or a frame whose
  side runs off the scan. A shadow or a stain never is as large;
- what stands outside the text's sides and cannot be read, touches the scan's edge or is paler than print is a
  shadow, dust or a stain. It is left out and marked in the page's `dirt` image, so that the check at the end
  (emit/ink_check.py) knows that it was seen.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.hocr_parser import mean_confidence
from cassiodorus.shared.engines.unread_print import add_lines
from cassiodorus.shared.model import (TEXT_REGIONS, Box, Flag, Line, Page, Provenance, Region, RegionType, Word,
                                      enclosing)
from cassiodorus.shared.model.ink_claims import Pieces, crowded, own_letters, page_pieces, text_words
from cassiodorus.shared.model.line_measures import page_line_height
from cassiodorus.shared.text.writing_systems import Support, script_info
from .script_boundaries import label_from_text
from .page_decoration import ink_region
from .reader_routing import Router

ROW_GAP = 1.2  # line heights between letters of one stretch
SAME_ROW = 0.5  # share of the lower one's height that two things in one row have in common
CLEAR = 0.3  # share of a stretch's width that the words of its own row cover at most: they stand beside it
TOUCH = 0.25  # line heights between a letter and the word it may belong to
ABOVE = 0.5  # line heights above a line's baseline at which its letters end at the highest, such as a note's number
CONTEXT = 1.0  # line heights to both sides within which words are read along with a stretch
OUTSIDE = 2.0  # line heights beside a region within which a stretch still belongs to its line
ONE_LETTER = 1.3  # line heights that a letter is tall at most
ONE_ROW = 1.6  # line heights that a row is tall at most; a taller box took in two rows, which cannot be read as one
BRIDGE = 0.16  # line heights that the place is thick at most where a letter touches what is no text...
LETTER_LEAST = 0.4, 0.15  # ...those that the letter is tall and wide at least...
IN_WORD, OFF_LINE = 0.8, 0.12  # ...the share of it that lies in its word's box, and how far it stands off the line
SIDES, MARGIN = 0.4, 0.25  # line heights around a stretch that is read alone
SURE, SURE_LETTER = 0.75, 0.9  # confidence that several letters, or one alone, are read with to become text...
LIKELY, LIKELY_LETTERS = 0.5, 4  # confidence that is enough for this many letters when as many pieces are printed
OUTER_LETTERS = 3  # ...and outside the text's sides, where shadows are, this many letters with the higher one
KEEPS = 0.6  # share of the letters of a well-read word that a new reading still has...
WHOLE_LINE = 5  # letters read over words of the same height are a line of their own when they are this many
WELL_READ = 0.5  # ...unless the word was read with less confidence than this
LINE_LETTERS, LINE_TRUST = 3, 0.6  # a line of this many letters, read this well, shows where the text's sides are
BESIDE_TEXT = 1.0  # line heights outside the text's sides that are still inside
BESIDE_IMAGE = 0.5  # line heights from decoration within which ink belongs to it
PALE = 0.5  # ink whose darkness is under this share of the text's is no print
PLATE = 0.05  # share of the page that a picture covers at least (dirt: 0.021 at most on 784 pages; pictures: 0.31)
PLATE_SIDE = 0.05  # share of the page's width that it is wide and high at least: shadows at an edge are narrower
PLATE_GAP = 1 / 60  # share of the page's width across which its ink belongs together
STROKES = frozenset("1lIi")  # one of these alone is as likely a piece of a rule or a shadow

ReadAlone = Callable[[np.ndarray, Box, str], list[Line]]  # an image of part of the page, where it is, a name


@dataclass
class Leftovers:
    """What became of the ink of one page that nothing held."""

    words: int = 0  # words found or completed
    boxes: int = 0  # words whose box grew
    images: int = 0  # pieces kept as an image
    plates: int = 0  # pictures that take up a large part of the page
    dirt: int = 0  # pieces that are no print
    crowded: list[str] = field(default_factory=list)  # words over more print than they say, which could not be read


@dataclass
class _Stretch:
    """Letters of one row that no word holds, or that a crowded word took in."""

    pieces: list[int]
    box: Box
    line: Line | None = None  # the line in whose row it stands
    across: bool = False  # whether words of that line stand over it
    crowded: Word | None = None


def _letters(words: list[Word]) -> str:
    return "".join(c for w in words for c in w.text if c.isalnum())


def _trust(words: list[Word]) -> float:
    return mean_confidence([Line("", Box(0, 0, 0, 0), words)])


def _row_share(a: Box, b: Box) -> float:
    return (min(a.bottom, b.bottom) - max(a.y, b.y)) / max(min(a.h, b.h), 1)


def _gap(a: Box, b: Box) -> int:
    return max(a.x - b.right, b.x - a.right)


def _box(pieces: Pieces, i: int) -> Box:
    return Box(*map(int, pieces.stats[i, :4]))


def _over(word: Word, pieces: Pieces, i: int) -> bool:
    return word.box.x <= pieces.centres[i][0] < word.box.right


def _stands_on(box: Box, line: Line, size: float) -> bool:
    """Whether a box may stand on a line's baseline."""
    if line.baseline is None or not line.baseline.points:
        return True
    base = line.baseline.y_at(box.x + box.w // 2)
    return box.y < base and box.bottom > base - ABOVE * size


def _line_beside(box: Box, regions: list[Region], size: float) -> tuple[Line | None, bool]:
    """The line in whose row the box stands: the nearest one, in a region it is in or right beside. Also whether words
    of it stand over the box, so that it may be a line of its own."""
    best, over = None, None
    for region in regions:
        inside = region.box.x <= box.x + box.w / 2 < region.box.right
        for line in region.lines:
            row = [w.box for w in line.words if w.box.h <= ONE_ROW * size and _row_share(w.box, box) >= SAME_ROW]
            if not _stands_on(box, line, size):
                continue
            if row and sum(max(-_gap(b, box), 0) for b in row) > CLEAR * box.w:
                over = line
            elif row:
                gap = min(_gap(b, box) for b in row)
                if (inside or gap <= OUTSIDE * size) and (best is None or gap < best[0]):
                    best = gap, line
    return (over, True) if over is not None else (None if best is None else best[1], False)


def _stretches(pieces: Pieces, free: np.ndarray, regions: list[Region], over: list[Word],
               size: float) -> list[_Stretch]:
    """The unheld letters by rows, and the crowded words."""
    letters = pieces.letters(size)
    rows: list[_Stretch] = []
    for i in sorted(np.flatnonzero(free & letters), key=lambda i: pieces.stats[i, 0]):
        box = _box(pieces, i)
        near = [s for s in rows if _gap(s.box, box) < ROW_GAP * size and _row_share(s.box, box) >= SAME_ROW]
        if near:
            row = min(near, key=lambda s: _gap(s.box, box))
            row.pieces.append(int(i))
            row.box = row.box.union(box)
        else:
            rows.append(_Stretch([int(i)], box))
    for row in rows:
        row.line, row.across = _line_beside(row.box, regions, size)
    lines = [line for region in regions for line in region.lines]
    words = [w for line in lines for w in line.words]
    for word in over:
        line = next(ln for ln in lines if any(w is word for w in ln.words))
        rows.append(_Stretch(own_letters(pieces, word, words, size), word.box, line, crowded=word))
    return rows


def _alone(row: _Stretch, near: list[Word], pieces: Pieces, gray: np.ndarray, size: float) -> tuple[np.ndarray, Box]:
    """The part of the page with the stretch and the words near it, without the ink of other rows and of images; and
    where it is."""
    height, width = gray.shape
    row_box = enclosing([row.box, *(w.box for w in near)])
    x0, y0 = max(int(row_box.x - SIDES * size), 0), max(int(row_box.y - MARGIN * size), 0)
    x1, y1 = min(int(row_box.right + SIDES * size), width), min(int(row_box.bottom + MARGIN * size), height)
    crop, labels = gray[y0:y1, x0:x1].copy(), pieces.labels[y0:y1, x0:x1]
    here = np.unique(labels)
    middle, own = pieces.stats[here, 1] + pieces.stats[here, 3] / 2, np.isin(here, row.pieces)
    other = (middle < row_box.y) | (middle > row_box.bottom) | pieces.image[here] | (pieces.stats[here, 3] > 1.7 * size)
    other &= ~own & (here > 0)
    if other.any():
        away = cv2.dilate(np.isin(labels, here[other]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        crop[away & ~np.isin(labels, here[own])] = np.percentile(crop, 75)
    return crop, Box(x0, y0, x1 - x0, y1 - y0)


def _replaced(row: _Stretch, near: list[Word], new: list[Word]) -> list[Word]:
    """The words of the line that stand where the new ones do."""
    out = [row.crowded] if row.crowded else []
    for w in near:
        across = sum(max(-_gap(w.box, n.box), 0) for n in new)
        if across >= SAME_ROW * w.box.w and w is not row.crowded:
            out.append(w)
    return sorted(out, key=lambda w: w.box.x)


def _says_all(word: Word, box: Box, pieces: Pieces, size: float) -> bool:
    """Whether a word has at least as many letters as are printed in a box."""
    x, y = pieces.centres[pieces.letters(size)].T
    printed = (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
    return len(_letters([word])) >= np.count_nonzero(printed)


def _widened(row: _Stretch, near: list[Word], pieces: Pieces, size: float) -> tuple[Word, Word] | None:
    """The word next to the stretch, as it was and with its box over the stretch, when it says all that is printed in
    both."""
    word = min(near, key=lambda w: _gap(w.box, row.box))
    grown = word.box.union(row.box)
    return (word, replace(word, box=grown)) if _says_all(word, grown, pieces, size) else None


def _shared(a: str, b: str) -> int:
    """How many letters two readings share, in order."""
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())


def _is_other(new: list[Word], near: list[Word]) -> bool:
    """Whether what was read is a line's worth and says something else than the words near it."""
    said = _letters(new)
    others = [was for w in near if (was := _letters([w]))]
    return len(said) >= WHOLE_LINE and all(_shared(said, was) < KEEPS * min(len(said), len(was)) for was in others)


def _is_better(new: list[Word], old: list[Word], count: int) -> bool:
    """Whether the new words say more than the old ones in their place; count: the letters nobody held."""
    now, was = _letters(new), _letters(old)
    if not len(was) < len(now) <= len(was) + 2 * count + 1 or _trust(new) < SURE:
        return False
    return _shared(was, now) >= KEEPS * len(was) or _trust(old) < WELL_READ


def _is_text(new: list[Word], row: _Stretch, between: bool) -> bool:
    """Whether what was read where no word was is text; between: whether it stands between the text's sides."""
    letters = _letters(new)
    if not between:
        return len(letters) >= OUTER_LETTERS and _trust(new) >= SURE_LETTER and row.box.h < row.box.w
    if len(letters) == 1:  # a letter alone on its row is a mark, but a figure may be the page's number
        return (_trust(new) >= SURE_LETTER and letters not in STROKES
                and (row.line is not None or letters.isdigit()))
    as_printed = len(letters) >= LIKELY_LETTERS and abs(len(letters) - len(row.pieces)) <= 1
    return bool(letters) and _trust(new) >= (LIKELY if as_printed else SURE) and len(letters) <= 2 * len(row.pieces) + 1


def _with_new_words(page: Page, changes: dict[int, tuple[Line, list[Word], list[Word]]]) -> Page:
    """The page with words replaced: for some lines, by id(), the words that go and those that come."""
    regions = []
    for region in page.regions:
        if any(id(line) in changes for line in region.lines):
            lines = []
            for line in region.lines:
                _, old, new = changes.get(id(line), (line, [], []))
                if old or new:
                    words = sorted([w for w in line.words if not any(w is o for o in old)] + new, key=lambda w: w.box.x)
                    line = replace(line, words=words, box=line.box.union(enclosing([w.box for w in words])))
                lines.append(line)
            box = region.box.union(enclosing([ln.box for ln in lines]))
            region, _ = label_from_text(replace(region, lines=lines, box=box))
        regions.append(region)
    return replace(page, regions=regions)


def _in_rows(found: list[Line], regions: list[Region]) -> list[Line]:
    """The lines found, those in one row of a region made one."""
    out: list[tuple[Line, str | None]] = []
    for new in sorted(found, key=lambda ln: ln.box.x):
        home = next((r.id for r in regions if r.box.x <= new.box.x + new.box.w / 2 < r.box.right
                     and r.box.y <= new.box.y + new.box.h / 2 < r.box.bottom), None)
        i = next((i for i, (line, where) in enumerate(out)
                  if home and where == home and _row_share(line.box, new.box) >= SAME_ROW), None)
        if i is None:
            out.append((new, home))
        else:
            line = out[i][0]
            out[i] = replace(line, words=[*line.words, *new.words], box=line.box.union(new.box)), home
    return [line for line, _ in out]


def _with_new_lines(page: Page, found: list[Line], script: str | None) -> Page:
    """The page with lines read where no line was: put between the lines of a region, or in a region of their own."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    texts = [r for r in ordered if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines]
    owner = {ln.id: r for r in texts for ln in r.lines}
    changed, new_before = {}, {}
    waiting: list[Region] = []
    blocks = [(r.box, r.type, list(r.lines)) for r in texts]
    for box, rtype, lines in add_lines(blocks, [[line] for line in _in_rows(found, texts)]):
        region = next((owner[ln.id] for ln in lines if ln.id in owner), None)
        if region is None:
            region = Region(f"p{page.index:04d}-left{len(waiting) + sum(map(len, new_before.values()))}", rtype, box,
                            script=script, confidence=mean_confidence(lines))
            waiting.append(label_from_text(replace(region, lines=lines))[0])
        else:
            changed[region.id], _ = label_from_text(replace(region, lines=lines, box=box.union(region.box)))
            new_before[region.id], waiting = waiting, []
    out = []
    for region in ordered:
        out += [*new_before.get(region.id, []), changed.get(region.id, region)]
    out = [*out, *waiting] if texts else [*waiting, *out]
    return replace(page, regions=[r if r.reading_order is None and r.type not in TEXT_REGIONS
                                  else replace(r, reading_order=n) for n, r in enumerate(out)])


def _sides(page: Page) -> tuple[int, int] | None:
    """Where the page's text begins and ends from side to side; also text that was kept as an image."""
    boxes = [ln.box for r in page.regions if r.type in TEXT_REGIONS for ln in r.lines
             if len(_letters(ln.words)) >= LINE_LETTERS and mean_confidence([ln]) >= LINE_TRUST]
    boxes += [r.box for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is not None]
    return (min(b.x for b in boxes), max(b.right for b in boxes)) if boxes else None


def _between(pieces: Pieces, sides: tuple[int, int] | None, size: float) -> np.ndarray:
    """The pieces that stand between the text's sides and not at the scan's edge."""
    x, y, w, h = pieces.stats[:, :4].T
    height, width = pieces.labels.shape
    if sides is None:
        return np.zeros(len(x), bool)
    return ((x >= sides[0] - BESIDE_TEXT * size) & (x + w <= sides[1] + BESIDE_TEXT * size)
            & (x > 0) & (y > 0) & (x + w < width) & (y + h < height))


def _beside_decoration(pieces: Pieces, size: float) -> np.ndarray:
    """The pieces beside decoration, such as thin parts of a frame, and not at the scan's edge."""
    x, y, w, h = pieces.stats[:, :4].T
    height, width = pieces.labels.shape
    if not pieces.image[1:].any():
        return np.zeros(len(x), bool)
    reach = 2 * int(BESIDE_IMAGE * size) + 1
    near = cv2.dilate(pieces.image[pieces.labels].astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    return ((np.bincount(pieces.labels[near], minlength=len(x)) > 0)
            & (x > 0) & (y > 0) & (x + w < width) & (y + h < height))


def _dark(pieces: Pieces, gray: np.ndarray) -> np.ndarray:
    """The pieces that are as dark as print."""
    tone = np.bincount(pieces.labels.ravel(), gray.ravel(), len(pieces.stats)) / np.maximum(pieces.stats[:, 4], 1)
    text = pieces.text.copy()
    text[0] = False
    if not text.any():
        return np.ones(len(tone), bool)
    paper = float(np.percentile(gray[::4, ::4], 90))
    return paper - tone >= PALE * (paper - float(np.average(tone[text], weights=pieces.stats[text, 4])))


def _meet(a: Box, b: Box) -> bool:
    return a.x < b.right and b.x < a.right and a.y < b.bottom and b.y < a.bottom


def _plates(pieces: Pieces, free: np.ndarray) -> list[tuple[Box, np.ndarray]]:
    """The large areas of ink that nothing holds, each with its pieces."""
    height, width = pieces.labels.shape
    if pieces.stats[free, 4].sum() < PLATE * PLATE_SIDE * height * width:  # far less than any picture has
        return []
    k = max(round(PLATE_GAP * width), 3) | 1
    ink = free[pieces.labels]
    _, areas, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink.astype(np.uint8), np.ones((k, k), np.uint8)))
    out = []
    for n in range(1, len(stats)):
        if (stats[n, 2] - k) * (stats[n, 3] - k) >= PLATE * height * width:
            ys, xs = np.nonzero(ink & (areas == n))
            box = Box(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)
            if min(box.w, box.h) >= PLATE_SIDE * width:
                out.append((box, np.bincount(pieces.labels[ys, xs], minlength=len(free)) > 0))
    return out


def _with_wider_boxes(page: Page, pieces: Pieces, left: np.ndarray, size: float) -> tuple[Page, list[int]]:
    """The page with boxes over the pieces left that are parts of words, and those pieces: a loop that broke off its
    letter, or a letter that touches one of the next row, which leaves both words without it."""
    held: list[int] = []
    grown: dict[int, Box] = {}  # id(word) -> its box now
    lines = [line for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None for line in r.lines]
    for i in np.flatnonzero(left):
        box = _box(pieces, i)
        if box.w > ONE_ROW * size or box.h > 2 * ONE_ROW * size or not (pieces.partly[i] or box.h > ONE_LETTER * size):
            continue
        found = []
        for line in lines:
            if line.box.y >= box.bottom or line.box.bottom <= box.y:
                continue
            words = [w for w in line.words if w.box.y < box.bottom and w.box.bottom > box.y
                     and _gap(w.box, box) <= TOUCH * size]
            if words:
                found.append(min(words, key=lambda w: _gap(w.box, box)))
        letters = box.h > ONE_LETTER * size  # of two rows, which touch
        if len(found) < (2 if letters else 1):
            continue
        for word in found if letters else [max(found, key=lambda w: _row_share(w.box, box))]:
            b = grown.get(id(word), word.box)
            wide = b.union(box)
            grown[id(word)] = Box(wide.x, b.y, wide.w, b.h) if letters else wide
        held.append(int(i))
    if not grown:
        return page, held
    return replace(page, regions=[replace(r, lines=[
        replace(line, words=[replace(w, box=grown.get(id(w), w.box)) for w in line.words]) for line in r.lines])
        for r in page.regions]), held


def _with_lost_letters(page: Page, before: Pieces, root: Path, size: float) -> tuple[Page, Pieces, np.ndarray]:
    """The page after words were replaced: a letter that the words before held and the new ones do not goes to the word
    beside it, if that says as much. Also the pieces of its ink as they are held now, and those still free."""
    pieces = page_pieces(page, root, size)
    was_held = before.text if len(before.text) == len(pieces.text) else np.zeros(len(pieces.text), bool)
    letters = pieces.letters(size)
    free = pieces.free(size)
    grown: dict[int, Box] = {}  # id(word) -> its box now
    lines = [line for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None for line in r.lines]
    for i in np.flatnonzero(free & was_held & letters):
        box = _box(pieces, i)
        near = [w for line in lines for w in line.words
                if _gap(w.box, box) <= TOUCH * size and _row_share(w.box, box) >= SAME_ROW]
        if near:
            word = min(near, key=lambda w: _gap(grown.get(id(w), w.box), box))
            wide = grown.get(id(word), word.box).union(box)
            if _says_all(word, wide, pieces, size):
                grown[id(word)] = wide
    if grown:
        page = replace(page, regions=[replace(r, lines=[
            replace(line, words=[replace(w, box=grown.get(id(w), w.box)) for w in line.words]) for line in r.lines])
            for r in page.regions])
        pieces = page_pieces(page, root, size)
        free = pieces.free(size)
    return page, pieces, free


def _read_rows(page: Page, pieces: Pieces, rows: list[_Stretch], gray: np.ndarray, between: np.ndarray, size: float,
               read: ReadAlone) -> tuple[Page, Leftovers, list[int]]:
    """The page with what the stretches say, and the pieces that words hold now."""
    done, held, found = Leftovers(), [], []
    changes: dict[int, tuple[Line, list[Word], list[Word]]] = {}
    for n, row in enumerate(rows):
        near = [] if row.line is None else [
            w for w in row.line.words if w is row.crowded or w.box.h <= ONE_ROW * size
            and _gap(w.box, row.box) <= CONTEXT * size and _row_share(w.box, row.box) > 0]
        if row.line is not None:  # what was changed already is not changed again
            _, gone, came = changes.get(id(row.line), (row.line, [], []))
            near = [w for w in near if not any(w is o for o in gone)]
        if row.box.h <= 1.25 * ONE_ROW * size:
            crop, box = _alone(row, near, pieces, gray, size)
            lines = read(crop, box, f"left{n}-{box.x}-{box.y}")
            new = [w for ln in lines for w in ln.words
                   if _letters([w]) and any(_over(w, pieces, i) for i in row.pieces)]
        else:
            new = []
        covered = [i for i in row.pieces if any(_over(w, pieces, i) for w in new)]
        if len(covered) < SAME_ROW * len(row.pieces):
            new = []
        old = _replaced(row, near, new)
        better = bool(old) and _is_better(new, old, len(row.pieces))
        if row.across and not better and _is_other(new, near):
            row.line, near = None, []  # the words over it are another row's
        if row.line is None:
            if new and _is_text(new, row, bool(between[row.pieces].all())):
                new.sort(key=lambda w: w.box.x)
                found.append(Line(f"p{page.index:04d}-left{n}", enclosing([w.box for w in new]), new))
                held += covered
                done.words += len(new)
            continue
        wide = _widened(row, near, pieces, size) if near and row.crowded is None else None
        again = next((w for w in near if new and _letters([w]) == _letters(new)), None)  # it was put beside its print
        apart = not row.across and (wide is None or _gap(wide[0].box, row.box) > TOUCH * size)
        if better or (not old and new and again is None and apart
                      and _is_text(new, row, bool(between[row.pieces].all()))):
            changes[id(row.line)] = row.line, [*gone, *old], [*came, *new]
            held += covered
            done.words += len(new)
        elif row.crowded is not None:
            done.crowded.append(row.crowded.text)
        elif again is not None or wide is not None or row.across and near:
            was = wide[0] if wide else again or min(near, key=lambda w: _gap(w.box, row.box))
            now = replace(was, box=was.box.union(row.box))
            changes[id(row.line)] = row.line, [*gone, was], [*came, now]
            held += row.pieces
            done.boxes += 1
    if changes:
        page = _with_new_words(page, changes)
    if found:
        script = next((r.script for r in page.regions if r.type in TEXT_REGIONS and r.lines), None)
        page = _with_new_lines(page, found, script)
    return page, done, held


def _reader(page: Page, router: Router, workspace: Workspace) -> ReadAlone | None:
    """The page's first recognizer that reads part of a page alone; None when its script is not fully supported."""
    script = next((r.script for r in page.regions if r.type in TEXT_REGIONS and r.script), None)
    if script is not None and script_info(script).support != Support.FULL:
        return None
    region = Region("", RegionType.TEXT, Box(0, 0, page.width, page.height), script=script)
    reader = next((r for r in router.candidates(region) if hasattr(r, "read_alone")), None)
    return None if reader is None else lambda image, box, name: reader.read_alone(page, image, box, name, workspace)


def _entries(regions: list[Region]) -> set[str]:
    """The lines of the entries in tables' bodies. Each was read with all of its print and nothing else (table_reading.py), so
    what is left beside it, the end of a rule say, is no letter of it."""
    return {i for r in regions if r.table is not None for c in r.table.cells if c.row >= r.table.head
            for i in c.line_ids}


def _around(box: Box, size: float) -> tuple[slice, slice]:
    """The part of the page two line heights around a box."""
    reach = round(2 * size)
    return slice(max(box.y - reach, 0), box.bottom + reach), slice(max(box.x - reach, 0), box.right + reach)


def _touching_letter(ink: np.ndarray, box: Box, foot: float, size: float) -> np.ndarray:
    """What of the ink around a word's box is a letter in it that touches something larger beside it, as a mask of the
    page's part `_around`. Thin bridges are broken, and what they held goes with the part it is nearest to. A letter
    stands where the others of its line do, at `foot`; an ornament's part that reaches into the box does not."""
    y, x = (s.start for s in _around(box, size))
    around = ink[_around(box, size)].astype(np.uint8)
    inside = np.s_[max(box.y, 0) - y:box.bottom - y, max(box.x, 0) - x:box.right - x]
    k = 2 * round(BRIDGE * size / 2) + 1  # they are serifs: thin up and down, and as long as you like
    opened = cv2.morphologyEx(around, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    low, wide = LETTER_LEAST
    parts = (stats[:, 3] >= low * size) & (stats[:, 2] >= wide * size)
    parts[0] = False
    if not parts.any():
        return np.zeros_like(around, bool)
    within = np.bincount(labels[inside].ravel(), minlength=count) >= IN_WORD * stats[:, 4]
    stands = np.abs(stats[:, 1] + stats[:, 3] + y - foot) <= OFF_LINE * size
    letters = parts & within & stands & (stats[:, 3] <= ONE_LETTER * size)
    seeds = np.where(parts[labels], 0, 1).astype(np.uint8)
    _, nearest = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    part_of = np.zeros(int(nearest.max()) + 1, int)
    part_of[nearest[seeds == 0]] = labels[seeds == 0]
    return letters[part_of[nearest]] & (around > 0)


def _shown(pieces: Pieces, kept: np.ndarray, page: Page, size: float) -> np.ndarray:
    """The ink of the kept pieces, as a mask, without the letters of words that touch them: those are set as text, and
    would be printed twice (the N of "IN" beside a drop cap)."""
    ink = kept[pieces.labels]
    x, y = pieces.centres[letters := pieces.letters(size)].T
    feet = pieces.stats[letters, 1] + pieces.stats[letters, 3]
    set_as_text = {id(w) for w in text_words(page)}
    for line in (line for region in page.regions for line in region.lines):
        touched = [w.box for w in line.words if id(w) in set_as_text
                   and ink[max(w.box.y, 0):w.box.bottom, max(w.box.x, 0):w.box.right].any()]
        if not touched:
            continue
        of_line = np.zeros(len(feet), bool)
        for box in (w.box for w in line.words):
            of_line |= (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
        if of_line.any():
            foot = float(np.median(feet[of_line]))
            for box in touched:
                ink[_around(box, size)] &= ~_touching_letter(ink, box, foot, size)
    return np.where(ink, 255, 0).astype(np.uint8)


def claim_leftovers(page: Page, book_height: float, router: Router, workspace: Workspace) -> tuple[Page, Leftovers]:
    """The page with all of its print in words or images, and what was done for that."""
    size = page_line_height(page, book_height)
    pieces = page_pieces(page, workspace.root, size) if size > 0 else None
    if pieces is None or not page.images.gray:
        return page, Leftovers()
    free = pieces.free(size)
    over = crowded(pieces, text_words(page), size)
    if not free.any() and not over:
        return page, Leftovers()
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != pieces.labels.shape:
        return page, Leftovers()
    between, dark = _between(pieces, _sides(page), size), _dark(pieces, gray)
    done, read = Leftovers(), _reader(page, router, workspace)
    if read is not None:
        texts = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.lines]
        rows = _stretches(pieces, free & dark, texts, over, size)
        entries = _entries(texts)
        rows = [r for r in rows if r.line is None or r.line.id not in entries]
        page, done, held = _read_rows(page, pieces, rows, gray, between, size, read)
        if held:
            page, pieces, free = _with_lost_letters(page, pieces, workspace.root, size)
            between, dark = _between(pieces, _sides(page), size), _dark(pieces, gray)
        page, held = _with_wider_boxes(page, pieces, free & dark, size)
        free[held] = False
        done.boxes += len(held)
    kept = free & (dark & between | _beside_decoration(pieces, size))
    words = text_words(page)
    for n, (box, parts) in enumerate(_plates(pieces, free & ~kept)):
        if any(_meet(w.box, box) for w in words):  # a frame around the text: only its ink is shown
            kept |= parts
            continue
        if not words:  # a leaf of its own: whole, with the thin frame and the engraver's name, which are often paler
            box = Box(0, 0, page.width, page.height)
        done.plates += 1
        plate = Region(f"p{page.index:04d}-plate{n}", RegionType.FIGURE, box,
                       provenance=[Provenance("first_read", "leftovers")])
        page = replace(page, regions=[*(r for r in page.regions if box.union(r.box) != box), plate])
        x, y, w, h = pieces.stats[:, :4].T
        free &= ~parts & ~((x >= box.x) & (y >= box.y) & (x + w <= box.right) & (y + h <= box.bottom))
        kept &= free
        if not words:
            break
    if kept.any():
        shown = ink_region(page, _shown(pieces, kept, page, size), workspace, "leftover",
                           "print that could not be read, rules and marks")
        if shown is None:
            kept[:] = False
        else:
            page = replace(page, regions=[*page.regions, shown[0]])
    dirt = free & ~kept
    if dirt.any():
        path = workspace.page_dir(page.index) / "dirt.png"
        cv2.imwrite(str(path), np.where(dirt[pieces.labels], 255, 0).astype(np.uint8), [cv2.IMWRITE_PNG_BILEVEL, 1])
        page = replace(page, images=replace(page.images, dirt=workspace.rel(path)))
    done.images, done.dirt = int(np.count_nonzero(kept)), int(np.count_nonzero(dirt))
    return page, done


def leftover_flags(pages: list[Page], done: list[Leftovers]) -> list[Flag]:
    words, boxes = sum(d.words for d in done), sum(d.boxes for d in done)
    images, dirt = sum(d.images for d in done), sum(d.dirt for d in done)
    plates = [p.index for p, d in zip(pages, done) if d.plates]
    if not (words or boxes or images or plates or dirt):
        return []
    return [Flag(-1, f"print that nothing held: {words} words read, {boxes} words' boxes widened, {images} pieces "
                     f"kept as images, {dirt} pieces taken for shadows and stains"),
            *(Flag(i, "a picture on a page of its own, or that nothing else held") for i in plates),
            *(Flag(p.index, f"more is printed under {d.crowded} than these words say") for p, d in zip(pages, done)
              if d.crowded)]
