"""The words a born-digital PDF page is set in, with their boxes (Poppler's pdftotext).

Only pages with text of their own are read (sources.has_own_text): a scan's OCR layer is somebody
else's reading of the page, of unknown quality, and is left alone.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import pikepdf

from .sources import _run, has_own_text


@dataclass(frozen=True)
class LayerWord:
    """One word of a page's text; its box in fractions of the page's width and height, origin top-left.
    The box is the font's (ascender to descender), taller than the word's ink."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float


PAGE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)">')
WORD = re.compile(r'<word xMin="([-\d.]+)" yMin="([-\d.]+)" xMax="([-\d.]+)" yMax="([-\d.]+)">(.*?)</word>', re.S)


def parse_bbox(xhtml: str) -> list[LayerWord]:
    """The words in `pdftotext -bbox` output for one page. Read with expressions, not an XML parser:
    a PDF's text can hold characters XML does not allow."""
    page = PAGE.search(xhtml)
    if page is None:
        return []
    width, height = float(page.group(1)), float(page.group(2))
    if width <= 0 or height <= 0:
        return []
    words = []
    for x0, y0, x1, y1, text in WORD.findall(xhtml):
        text = html.unescape(text).strip()
        if text:
            words.append(LayerWord(text, float(x0) / width, float(y0) / height, float(x1) / width,
                                   float(y1) / height))
    return words


def layer_words(pdf: Path, number: int) -> list[LayerWord] | None:
    """The words of page `number` (1-based) in the order pdftotext gives them; None when the page has no
    text of its own (a scan, with or without an OCR layer)."""
    with pikepdf.open(pdf) as doc:
        if not has_own_text(doc, number):
            return None
    return parse_bbox(_run(["pdftotext", "-f", str(number), "-l", str(number), "-bbox", str(pdf), "-"]))
