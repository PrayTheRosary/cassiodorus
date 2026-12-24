"""Lines that a book repeats at the same place of its pages, such as a signature with the name of the volume. They
were printed from standing type, so the pages vote on their font: a line's own few letters can point to a wrong one."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

from cassiodorus.shared.model import Book, Line, Page

# a word that names a line; short ones and numbers change, or are misread
WORD_PATTERN = re.compile(r"[^\W\d_]{4,}[.,:;]?")
MIN_REPEATS = 5  # pages with the same words at the same height, from which they are standing type
MAX_HEIGHT_DIFFERENCE_SHARE = 0.015  # of the page's height, between two such lines
MIN_USUAL_FONT_SHARE = 0.6  # of these lines that agree on a font


def settle_repeated_fonts(book: Book) -> Book:
    """The book with each repeated line in the font that most of its copies have."""
    copies: dict[tuple[str, int], Counter[str]] = {}
    for page in book.pages:
        for line in page.lines():
            name, font = _name_line(line), _find_only_font(line)
            if name and font:
                for band in _list_bands(page, line):
                    copies.setdefault((name, band), Counter())[font] += 1
    usual_fonts = {}
    for key, fonts in copies.items():
        font, count = fonts.most_common(1)[0]
        if len(fonts) > 1 and fonts.total() >= MIN_REPEATS and count >= MIN_USUAL_FONT_SHARE * fonts.total():
            usual_fonts[key] = font
    if not usual_fonts:
        return book
    return replace(book, pages=[_settle_page(page, usual_fonts) for page in book.pages])


def _settle_page(page: Page, usual_fonts: dict[tuple[str, int], str]) -> Page:
    changed: dict[str, Line] = {}
    for line in page.lines():
        name, font = _name_line(line), _find_only_font(line)
        usual_font = next((usual_fonts[name, band] for band in _list_bands(page, line) if (name, band) in usual_fonts),
                          None) if font else None
        if usual_font and usual_font != font:
            changed[line.id] = replace(line, words=[replace(word, style_id=usual_font) for word in line.words])
    if not changed:
        return page
    return replace(page, regions=[replace(region, lines=[changed.get(line.id, line) for line in region.lines])
                                  for region in page.regions])


def _name_line(line: Line) -> str:
    """The line's longer words: what stays the same on each page where it is repeated."""
    return " ".join(word.text.rstrip(".,:;") for word in line.words if WORD_PATTERN.fullmatch(word.text))


def _find_only_font(line: Line) -> str | None:
    """The font of all the line's words; None when it has several, or shapes that only its own font has."""
    fonts = {word.style_id for word in line.words}
    if len(fonts) != 1 or any(glyph.style_id or glyph.variant for word in line.words for glyph in word.glyphs):
        return None
    return fonts.pop()


def _list_bands(page: Page, line: Line) -> tuple[int, int]:
    """The two bands of the page's height, half overlapping, in which the line stands: two lines at nearly the same
    height share one."""
    height = (line.box.y + line.box.h / 2) / (page.height * MAX_HEIGHT_DIFFERENCE_SHARE)
    return 2 * int(height), 2 * int(height + 0.5) + 1
