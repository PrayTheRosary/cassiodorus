"""Fonts for a book's drop caps, built from their prints like the text's fonts are (font_builder.py).

Stage 3 names the prints of each design of initials and its letter. Designs of one height make a face; a letter with a
second design of that height goes into the next face. Each print then has a style, and an origin and baseline in the
face, for stage 7 to set it as text. A print that is unlike its design's average (a letter of another design), one that
text reaches into (the I of "IN", when the two touch), and a design that is a picture rather than a letter keep none:
they stay in the page's decoration, as printed.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Baseline, Book, Box, Font, Glyph, Line, Page, TextStyle
from .font_file import _spacing, _write_font
from .letter_outlines import _trace
from .letter_positions import set_origins
from .average_shapes import XHEIGHT_EM, _average, _Print, _Shape

log = logging.getLogger(__name__)
CAP_HEIGHT = 1.45  # an initial's height in x-heights of its font, where capitals are about as tall in most faces
SAME_HEIGHT = 0.06  # designs of one face are equally tall to within this share
TAILED = frozenset("JQ")  # letters that may reach below the line others stand on
MOST_PIECES = 60  # outlines of a letter; a pictorial initial has hundreds
LIKENESS = 0.6  # a print set in its design's glyph correlates with the design's average by at least this
FEWEST = 3  # prints a design is averaged from
REACH = 0.12  # share of an initial's width that a word beside it may reach into its box
STYLE = "initials"  # styles and fonts of initials are named this and a number


@dataclass
class _Design:
    letter: str
    prints: list[tuple[int, Glyph]]  # (page, print)
    height: float  # inches


@dataclass
class _Face:
    height: float  # inches: that of its commonest design
    designs: dict[str, _Design]  # by letter


def _alone(box: Box, page: Page) -> bool:
    """Whether no word of the page's text reaches into an initial's box."""
    for region in page.regions:
        if region.type in TEXT_REGIONS and region.box.x < box.right and region.box.right > box.x:
            for line in region.lines:
                for b in (w.box for w in line.words):
                    across = min(b.right, box.right) - max(b.x, box.x)
                    down = min(b.bottom, box.bottom) - max(b.y, box.y)
                    if across > REACH * box.w and down > 0.3 * b.h:
                        return False
    return True


def _designs(book: Book) -> list[_Design]:
    """The commonest first."""
    found: dict[str, list[tuple[int, Glyph]]] = defaultdict(list)
    dpi = {}
    for page in book.pages:
        dpi[page.index] = page.dpi
        for initial in page.initials:
            if not _alone(initial.letter.box, page):
                continue
            found[initial.letter.cluster_id].append((page.index, initial.letter))
    made = [_Design(ps[0][1].text, ps, float(np.median([g.box.h / dpi[n] for n, g in ps]))) for ps in found.values()
            if len(ps) >= FEWEST]
    return sorted(made, key=lambda d: -len(d.prints))


def _faces(designs: list[_Design]) -> list[_Face]:
    faces: list[_Face] = []
    for design in designs:
        for face in faces:
            tail = design.letter in TAILED and design.height > face.height
            if design.letter not in face.designs and (tail and design.height < 1.4 * face.height
                                                      or abs(design.height / face.height - 1) <= SAME_HEIGHT):
                face.designs[design.letter] = design
                break
        else:
            faces.append(_Face(design.height, {design.letter: design}))
    return faces


def _prints(face: _Face, dpi: dict[int, float]) -> dict[str, list[_Print]]:
    """The face's prints, each on a line of its own: its box, and a baseline that a tail reaches below."""
    out = {}
    for letter, design in face.designs.items():
        tail = max(design.height - face.height, 0.0) if letter in TAILED else 0.0
        out[letter] = []
        for n, glyph in design.prints:
            b = glyph.box
            foot = b.bottom - tail * dpi[n]
            line = Line(f"initial-{n}-{b.x}-{b.y}", b)
            out[letter].append(_Print(n, line, letter, b.x, b.right, face.height * dpi[n] / CAP_HEIGHT, False,
                                      Baseline(((b.x, foot), (b.right, foot))), glyphs=(glyph,)))
    return out


def _build(book: Book, face: _Face, style: TextStyle, path: Path, workspace: Workspace, workers: int) -> int:
    """Write the face's font and place its prints in it; how many are set."""
    prints = _prints(face, {page.index: page.dpi for page in book.pages})
    every = [p for ps in prints.values() for p in ps]
    shapes: dict[str, _Shape] = _average(book, workspace, prints, every, workers)
    for shape in shapes.values():
        shape.clip, shape.margin = True, 0.0  # what stands beside the box is text
        _trace(shape)
    shapes = {key: s for key, s in shapes.items() if 0 < len(s.contours) <= MOST_PIECES}
    if not shapes:
        return 0
    words = [[p] for p in every if p.key in shapes and p.score >= LIKENESS]
    spacing = _spacing(words, shapes)
    _write_font(path, "Cassiodorus", style.id, shapes, spacing)
    set_origins(words, shapes, spacing)
    done = 0
    for (p,) in words:
        if p.glyphs[0].origin is not None:
            p.glyphs[0].style_id = style.id
            done += 1
    return done


def build_initials(book: Book, workspace: Workspace, workers: int = 1) -> int:
    """Add to the book, in place, the fonts of its initials and their styles, and place the initials they set. Returns
    how many that are."""
    done = 0
    for n, face in enumerate(_faces(_designs(book))):
        # the size at which the font's letters stand as tall as the prints: an em holds 1 / XHEIGHT_EM x-heights
        style = TextStyle(f"{STYLE}{n}", f"{STYLE}{n}", face.height * 72 / CAP_HEIGHT / XHEIGHT_EM)
        path = workspace.stage_dir(4, "font_loop") / "fonts" / f"{style.id}.otf"
        placed = _build(book, face, style, path, workspace, workers)
        if placed:
            book.styles.append(style)
            book.fonts.append(Font(style.font_id, "Cassiodorus", style.id, path=workspace.rel(path),
                                   glyph_count=len(face.designs)))
        done += placed
        log.info("font loop: initials %.2f in tall, %s: %d of %d prints set", face.height,
                 "".join(sorted(face.designs)), placed, sum(len(d.prints) for d in face.designs.values()))
    return done
