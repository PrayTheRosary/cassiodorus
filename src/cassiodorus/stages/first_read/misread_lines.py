"""Lines that the first reader got so wrong that the second one's reading seems to be of another line.

"Festa Januarii." was read as "Festa =", "genuflectitur" as "t w", "xiv" in a table as "xwv". The second reader mostly
has them right, but now and then it does read the line above or below. Its text is the line's when it is sure of it,
when all that the first one was sure of is in it, when no other line of the page says the same, and when it is about as
long as the print. Its words are then put on the ink (isolated_unread.py), as the first reading's letters are of no use.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from cassiodorus.shared.model import Box, Line, enclosing
from .isolated_unread import is_sure, line_alone, usual_width
from .unread_ink import LooseInk

SURE = 0.95  # mean confidence of the second reading
TRUSTED = 0.8, 4  # confidence and letters of a first reading's word that has to be in the second: "m" may be "iii"
ALIKE = 0.7  # share of letters that two readings have in common when they are of the same print
LONG = 8  # letters of a line that other lines are searched for; shorter ones say the same by chance, as in tables
LETTER = 0.4  # about how many line heights a usual letter is wide...
FITS = 0.5, 1.4  # ...and how many times as wide as such letters the print is, without the spaces
ONE_ROW = 1.6  # line heights that a word is tall at most; a taller box took in two rows
LOW = 0.6  # line heights of a line whose words are lower: signs, or what was seen of its letters


def _bare(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _alike(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _keeps_what_was_sure(line: Line, text: str) -> bool:
    """Whether the words that the first reader was sure of are in the second reading."""
    said, words = _bare(text), [_bare(w) for w in text.split()]
    sure = [b for w in line.words if w.confidence >= TRUSTED[0] and len(b := _bare(w.text)) >= TRUSTED[1]]
    return all(b in said or any(_alike(b, w) >= ALIKE for w in words) for b in sure)


def _is_anothers(text: str, others: Iterable[str]) -> bool:
    """Whether another line of the page says the same."""
    said = _bare(text)
    return len(said) >= LONG and any(_alike(said, _bare(other)) >= ALIKE for other in others)


def _print_of(line: Line, wide: float, loose: LooseInk, line_height: float) -> tuple[Box, np.ndarray] | None:
    """Where the line's print stands, and its ink alone: in the first reading's words, and loose ink beside them when
    they are less wide than the text needs."""
    boxes = [w.box for w in line.words if w.box.h <= ONE_ROW * line_height]
    if not boxes:
        return None
    own = enclosing(boxes)
    if own.h < LOW * line_height:  # a dot was all that was read
        own = own.union(Box(own.x, round(own.bottom - LOW * line_height), own.w, 1))
    for left in (True, False):
        if own.w < wide and (more := loose.beside(own, own.x if left else own.right, left, wide - own.w, line_height,
                                                  True)):
            own = own.union(Box(more[0], own.y, more[1] - more[0], own.h))
    x, y = max(own.x, 0), max(own.y, 0)
    own = Box(x, y, min(own.right, loose.ink.shape[1]) - x, min(own.bottom, loose.ink.shape[0]) - y)
    if own.w <= 0 or not 0 < own.h <= ONE_ROW * line_height:
        return None
    mine = np.zeros_like(loose.ink)
    for b in boxes:
        mine[max(b.y, 0):b.bottom, max(b.x, 0):b.right] = True
    area = np.s_[own.y:own.bottom, own.x:own.right]
    page = np.zeros_like(loose.ink)
    page[area] = loose.free[area] | (mine[area] & loose.ink[area])
    return own, page


def reread(line: Line, text: str, confidences: list[float], others: Iterable[str], loose: LooseInk,
           line_height: float) -> Line | None:
    """The line with the second reader's text where it is the better reading of the same print, else None. others: what
    both readers say of the page's other lines; loose: the page's print, and which of it no letter of the first reading
    holds."""
    if (not is_sure([(text, confidences)]) or sum(confidences) < SURE * len(confidences)
            or not _keeps_what_was_sure(line, text) or _is_anothers(text, others)):
        return None
    letter = LETTER * line_height
    found = _print_of(line, usual_width(text) * letter, loose, line_height)
    if found is None:
        return None
    own, page = found
    needed = sum(usual_width(w) for w in text.split()) * letter
    if not FITS[0] * needed <= np.count_nonzero(page[own.y:own.bottom].any(axis=0)) <= FITS[1] * needed:
        return None
    new = line_alone(replace(line, box=own), text, confidences, page, line_height)
    return new and replace(new, box=line.box.union(enclosing([w.box for w in new.words])))
