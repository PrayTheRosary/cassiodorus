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

from cassiodorus.shared.model import Box, Line, find_enclosing_box
from .isolated_unread import is_sure, place_words_by_ink, estimate_line_width
from .unread_ink import LooseInk

MIN_MEAN_CONFIDENCE = 0.95  # mean confidence of the second reading
# confidence and letters of a first reading's word that has to be in the second: "m" may be "iii"
MIN_SURE_WORD_CONFIDENCE_AND_LETTERS = 0.8, 4
MIN_COMMON_LETTER_SHARE = 0.7  # share of letters that two readings have in common when they are of the same print
# letters of a line that other lines are searched for; shorter ones say the same by chance, as in tables
MIN_LETTERS_TO_COMPARE_LINES = 8
USUAL_LETTER_WIDTH_LINE_HEIGHTS = 0.4  # about how many line heights a usual letter is wide...
# ...and how many times as wide as such letters the print is, without the spaces
MIN_MAX_PRINT_TO_TEXT_WIDTH_RATIO = 0.5, 1.4
MAX_ROW_HEIGHT_LINE_HEIGHTS = 1.6  # line heights that a word is tall at most; a taller box took in two rows
# share of the width a text needs beyond the line's words that letters among the page's decoration have to fill
MIN_DECORATION_WIDTH_SHARE = 0.4
# line heights of a line whose words are lower: signs, or what was seen of its letters
MIN_PRINT_HEIGHT_LINE_HEIGHTS = 0.6


def reread_line(line: Line, text: str, confidences: list[float], other_texts: Iterable[str], loose: LooseInk,
                line_height: float) -> Line | None:
    """The line with the second reader's text where it is the better reading of the same print, else None. other_texts:
    what both readers say of the page's other lines; loose: the page's print, and which of it no letter of the first
    reading holds."""
    if (not is_sure([(text, confidences)]) or sum(confidences) < MIN_MEAN_CONFIDENCE * len(confidences)
            or not _has_all_sure_words(line, text) or _is_text_of_another_line(text, other_texts)):
        return None
    letter_width = USUAL_LETTER_WIDTH_LINE_HEIGHTS * line_height
    line_print = _find_line_print(line, estimate_line_width(text) * letter_width, loose, line_height)
    if line_print is None:
        return None
    print_box, line_ink, letters_in_decoration = line_print
    needed_width = sum(estimate_line_width(w) for w in text.split()) * letter_width
    if (
        not MIN_MAX_PRINT_TO_TEXT_WIDTH_RATIO[0] * needed_width
        <= np.count_nonzero(line_ink[print_box.y : print_box.bottom].any(axis=0))
        <= MIN_MAX_PRINT_TO_TEXT_WIDTH_RATIO[1] * needed_width
    ):
        return None
    new_line = place_words_by_ink(replace(line, box=print_box), text, confidences, line_ink, line_height)
    if new_line is None:
        return None
    loose.letters_in_decoration.update(letters_in_decoration)
    return replace(new_line, box=line.box.union(find_enclosing_box([w.box for w in new_line.words])))


def _find_line_print(line: Line, needed_width: float, loose: LooseInk,
                     line_height: float) -> tuple[Box, np.ndarray, list[int]] | None:
    """Where the line's print stands, and its ink alone: in the first reading's words, and loose ink beside them when
    they are less wide than the text needs, or else letters that passed for decoration; and which pieces of the
    decoration those are."""
    boxes = [w.box for w in line.words if w.box.h <= MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height]
    if not boxes:
        return None
    print_box = find_enclosing_box(boxes)
    if print_box.h < MIN_PRINT_HEIGHT_LINE_HEIGHTS * line_height:  # a dot was all that was read
        print_box = print_box.union(Box(print_box.x,
                                        round(print_box.bottom - MIN_PRINT_HEIGHT_LINE_HEIGHTS * line_height),
                                        print_box.w, 1))
    letters_in_decoration: list[int] = []
    for is_left in (True, False):
        if print_box.w >= needed_width:
            break
        place = (print_box, print_box.x if is_left else print_box.right, is_left, needed_width - print_box.w,
                 line_height, True)
        loose_span = loose.beside(*place)
        if loose_span is None and (found_letters := loose.find_decoration_beside(
                *place, MIN_DECORATION_WIDTH_SHARE * (needed_width - print_box.w))):
            loose_span, piece_idxs = found_letters
            letters_in_decoration += piece_idxs
        if loose_span:
            print_box = print_box.union(Box(loose_span[0], print_box.y, loose_span[1] - loose_span[0], print_box.h))
    x, y = max(print_box.x, 0), max(print_box.y, 0)
    print_box = Box(x, y, min(print_box.right, loose.ink.shape[1]) - x, min(print_box.bottom, loose.ink.shape[0]) - y)
    if print_box.w <= 0 or not 0 < print_box.h <= MAX_ROW_HEIGHT_LINE_HEIGHTS * line_height:
        return None
    in_words = np.zeros_like(loose.ink)
    for word_box in boxes:
        in_words[max(word_box.y, 0):word_box.bottom, max(word_box.x, 0):word_box.right] = True
    print_area = np.s_[print_box.y:print_box.bottom, print_box.x:print_box.right]
    line_ink = np.zeros_like(loose.ink)
    line_ink[print_area] = loose.free[print_area] | (in_words[print_area] & loose.ink[print_area])
    return print_box, line_ink | loose.draw_decoration(letters_in_decoration), letters_in_decoration


def _has_all_sure_words(line: Line, text: str) -> bool:
    """Whether the words that the first reader was sure of are in the second reading."""
    bare_text, bare_words = _to_bare_letters(text), [_to_bare_letters(w) for w in text.split()]
    sure_words = [bare_word for w in line.words if w.confidence >= MIN_SURE_WORD_CONFIDENCE_AND_LETTERS[0]
                  and len(bare_word := _to_bare_letters(w.text)) >= MIN_SURE_WORD_CONFIDENCE_AND_LETTERS[1]]
    return all(b in bare_text or any(_measure_likeness(b, w) >= MIN_COMMON_LETTER_SHARE for w in bare_words)
               for b in sure_words)


def _is_text_of_another_line(text: str, other_texts: Iterable[str]) -> bool:
    """Whether another line of the page says the same."""
    bare_text = _to_bare_letters(text)
    return (len(bare_text) >= MIN_LETTERS_TO_COMPARE_LINES
            and any(_measure_likeness(bare_text, _to_bare_letters(other)) >= MIN_COMMON_LETTER_SHARE
                    for other in other_texts))


def _to_bare_letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _measure_likeness(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
