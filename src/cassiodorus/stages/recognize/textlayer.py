"""Born-digital PDF pages: the text the page is set in replaces the text read from its picture.

The recognizer still reads the rendered page, and its lines, baselines and glyph boxes are kept; only
the words change. Each word of the PDF's text goes to the read line its centre lies in and takes the
glyph boxes under it. The read also checks the PDF's text: a font whose character table is wrong
gives text that looks nothing like the page, so the PDF's text is used only on a page where it
agrees with the read (MIN_AGREEMENT); elsewhere the read stands and the page is flagged.
"""

from __future__ import annotations

import difflib
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.stages.ingest.textlayer import LayerWord, layer_words
from cassiodorus.shared.model import TEXT_REGIONS, Box, Direction, Glyph, Line, Page, Provenance, Region, Word, enclosing
from cassiodorus.shared.text.scripts import graphemes, text_script
from .boundaries import _compatible

MIN_AGREEMENT = 0.6  # share of letters the PDF's text and the read must have in common, line by line
# (20 pages of two born-digital documents, a pdfTeX paper and an IRS booklet: 0.94 to 1.00 on every page;
# no PDF with a wrong character table has been tried, so the threshold itself is a guess)
SLACK = 0.5  # of a line's height: how far beside its place the PDF may put a word. pdftotext's boxes are
# off by up to 3 points for some fonts (an IRS booklet's "If" at a line's start, 17 pixels left of its ink)


@dataclass(frozen=True)
class LayerUse:
    """What became of one page's PDF text."""

    used: bool
    agreement: float  # 0..1, see MIN_AGREEMENT
    words: int  # words of the PDF's text placed in read lines
    unplaced: int  # its words lying in no read line: not in the output either way
    changed: int  # read lines whose text the PDF's text changed


@dataclass(frozen=True)
class _Placed:
    text: str
    box: Box  # page pixels


def _pixels(word: LayerWord, page: Page) -> _Placed:
    x0, y0 = round(word.x0 * page.width), round(word.y0 * page.height)
    x1, y1 = round(word.x1 * page.width), round(word.y1 * page.height)
    return _Placed(word.text, Box(x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)))


def _beside(x: float, box: Box) -> float:
    """How far x lies outside the box's width; 0 inside."""
    return max(box.x - x, x - box.right, 0)


def _line_of(word: _Placed, lines: list[Line]) -> int | None:
    """Index of the line the word's centre lies in, or beside within SLACK of the line's height; of
    several, the one it is least beside, then the one whose middle is nearest."""
    cx, cy = word.box.x + word.box.w / 2, word.box.y + word.box.h / 2
    near = [i for i, ln in enumerate(lines)
            if ln.box.y <= cy <= ln.box.bottom and _beside(cx, ln.box) <= SLACK * ln.box.h]
    if not near:
        return None
    return min(near, key=lambda i: (_beside(cx, lines[i].box), abs(lines[i].box.y + lines[i].box.h / 2 - cy)))


def _slices(box: Box, parts: list[str]) -> list[Glyph]:
    """One glyph per letter, the box cut into equal widths: where the read's glyphs do not match the letters."""
    edges = [box.x + round(i * box.w / len(parts)) for i in range(len(parts) + 1)]
    return [Glyph(text, Box(edges[i], box.y, max(edges[i + 1] - edges[i], 1), box.h))
            for i, text in enumerate(parts)]


def _script(text: str, inherited: str | None) -> str | None:
    from_text = text_script(text)
    keep = from_text is None or (inherited is not None and _compatible(from_text, inherited))
    return inherited if keep else from_text


def _reset(line: Line, placed: list[_Placed], inherited: str | None) -> Line:
    """The line with the PDF's words in place of the read ones: each takes the read glyphs whose centres
    lie under it, letter for letter when there are as many glyphs as letters, else their box in equal
    slices (or the PDF's own box where the read saw nothing). A glyph goes to the word it lies under,
    or nearest beside within SLACK."""
    placed = sorted(placed, key=lambda w: w.box.x)
    claimed: list[list[tuple[Glyph, Word]]] = [[] for _ in placed]
    for word in line.words:
        for g in word.glyphs:
            x = g.box.x + g.box.w / 2
            at = min(range(len(placed)), key=lambda i: _beside(x, placed[i].box))
            if _beside(x, placed[at].box) <= SLACK * line.box.h:
                claimed[at].append((g, word))
    words = []
    for new, under in zip(placed, claimed):
        under.sort(key=lambda gw: gw[0].box.x)
        parts = graphemes(new.text)
        if len(under) == len(parts):
            glyphs = [replace(g, text=text, confidence=1.0) for (g, _), text in zip(under, parts)]
        else:
            glyphs = _slices(enclosing([g.box for g, _ in under]) if under else new.box, parts)
        source = under[0][1] if under else None
        words.append(Word("".join(parts), enclosing([g.box for g in glyphs]), 1.0,
                          source.style_id if source else None, glyphs, _script(new.text, inherited),
                          source.language if source else None))
    return replace(line, words=words)


def _agreement(pairs: list[tuple[str, str]]) -> float:
    """Share of letters in common between the PDF's text and the read, over the lines both have."""
    total = sum(len(mine) for mine, _ in pairs)
    if not total:
        return 0.0
    return sum(difflib.SequenceMatcher(None, mine, read, autojunk=False).ratio() * len(mine)
               for mine, read in pairs) / total


def _source_page(page: Page) -> int:
    """The 1-based page of the source file this page's master image was made from (pages/0007/master.png)."""
    return int(Path(page.images.master).parent.name) + 1


@dataclass(frozen=True)
class PdfTextLayer:
    """Stage 3's text-layer tool for PDFs (Poppler). `read` gives a source page's words, None for a scan."""

    read: Callable[[Path, int], list[LayerWord] | None] = layer_words
    name = "pdf-text-layer"

    def available(self) -> bool:
        return shutil.which("pdftotext") is not None

    def correct(self, page: Page, workspace: Workspace) -> tuple[Page, LayerUse | None]:
        """The page with its words taken from the PDF's text where that agrees with the read, and what
        was done; (page, None) when the source is not a PDF or the page has no text of its own."""
        source = workspace.source
        if source.suffix.lower() != ".pdf" or not source.is_file():
            return page, None
        found = self.read(source, _source_page(page))
        if not found:
            return page, None
        # left-to-right lines only: the order of a right-to-left line's words and glyphs is the recognizer's
        targets = [(ri, li) for ri, region in enumerate(page.regions) if region.type in TEXT_REGIONS
                   for li, line in enumerate(region.lines) if line.direction == Direction.LTR]
        lines = [page.regions[ri].lines[li] for ri, li in targets]
        by_line: dict[int, list[_Placed]] = {}
        unplaced = 0
        for word in (_pixels(w, page) for w in found):
            at = _line_of(word, lines)
            if at is None:
                unplaced += 1
            else:
                by_line.setdefault(at, []).append(word)
        pairs = [(" ".join(w.text for w in sorted(words, key=lambda w: w.box.x)), lines[at].text)
                 for at, words in by_line.items()]
        agreement = _agreement(pairs)
        placed = len(found) - unplaced
        if agreement < MIN_AGREEMENT:
            return page, LayerUse(False, agreement, placed, unplaced, 0)
        regions = list(page.regions)
        changed = 0
        for at, words in by_line.items():
            ri, li = targets[at]
            region = regions[ri]
            line = _reset(region.lines[li], words, region.lines[li].script or region.script)
            changed += line.text != region.lines[li].text
            regions[ri] = replace(region, lines=[line if i == li else ln for i, ln in enumerate(region.lines)])
        touched = {targets[at][0] for at in by_line}
        for ri in touched:
            region = regions[ri]
            confidences = [w.confidence for ln in region.lines for w in ln.words]
            regions[ri] = replace(region, confidence=sum(confidences) / len(confidences),
                                  provenance=[*region.provenance, Provenance("recognize", self.name)])
        return replace(page, regions=regions), LayerUse(True, agreement, placed, unplaced, changed)
