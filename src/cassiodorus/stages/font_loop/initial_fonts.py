"""Fonts for a book's drop caps, built from their prints like the text's fonts are (font_builder.py).

Stage 5 names the prints of each design of initials and its letter. Designs of one height make a face; a letter with a
second design of that height goes into the next face. Each print then has a style, and an origin and baseline in the
face, for stage 9 to set it as text. A print that is unlike its design's average (a letter of another design), one that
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
from .font_file import _measure_spacing, _write_font
from .letter_outlines import _trace_outline
from .letter_positions import set_origins
from .loop_files import find_font_path
from .average_shapes import XHEIGHT_EM, _average_prints, _Print, _Shape

log = logging.getLogger(__name__)
# an initial's height in x-heights of its font, where capitals are about as tall in most faces
CAP_HEIGHT_X_HEIGHTS = 1.45
MAX_HEIGHT_DIFFERENCE_SHARE = 0.06  # designs of one face are equally tall to within this share
TAILED_LETTERS = frozenset("JQ")  # letters that may reach below the line others stand on
MAX_OUTLINES_PER_LETTER = 60  # outlines of a letter; a pictorial initial has hundreds
MIN_PRINT_CORRELATION = 0.6  # a print set in its design's glyph correlates with the design's average by at least this
MIN_DESIGN_PRINTS = 3  # prints a design is averaged from
MAX_WORD_REACH_SHARE = 0.12  # share of an initial's width that a word beside it may reach into its box
STYLE_NAME_PREFIX = "initials"  # styles and fonts of initials are named this and a number


def build_initial_fonts(book: Book, workspace: Workspace, workers: int = 1) -> int:
    """Add to the book, in place, the fonts of its initials and their styles, and place the initials they set. Returns
    how many that are."""
    total_placed = 0
    for face_idx, face in enumerate(_group_into_faces(_collect_designs(book))):
        # the size at which the font's letters stand as tall as the prints: an em holds 1 / XHEIGHT_EM x-heights
        style = TextStyle(f"{STYLE_NAME_PREFIX}{face_idx}", f"{STYLE_NAME_PREFIX}{face_idx}",
                          face.height * 72 / CAP_HEIGHT_X_HEIGHTS / XHEIGHT_EM)
        path = find_font_path(workspace, f"{style.id}.otf")
        placed_count = _build_face_font(book, face, style, path, workspace, workers)
        if placed_count:
            book.styles.append(style)
            book.fonts.append(Font(style.font_id, "Cassiodorus", style.id, path=workspace.to_relative(path),
                                   glyph_count=len(face.designs)))
        total_placed += placed_count
        log.info("font loop: initials %.2f in tall, %s: %d of %d prints set", face.height,
                 "".join(sorted(face.designs)), placed_count, sum(len(d.prints) for d in face.designs.values()))
    return total_placed


@dataclass
class _InitialDesign:
    letter: str
    prints: list[tuple[int, Glyph]]  # (page, print)
    height: float  # inches


@dataclass
class _InitialsFace:
    height: float  # inches: that of its commonest design
    designs: dict[str, _InitialDesign]  # by letter


def _group_into_faces(designs: list[_InitialDesign]) -> list[_InitialsFace]:
    faces: list[_InitialsFace] = []
    for design in designs:
        for face in faces:
            has_tail = design.letter in TAILED_LETTERS and design.height > face.height
            if design.letter not in face.designs and (has_tail and design.height < 1.4 * face.height
                                                      or abs(design.height / face.height - 1)
                                                      <= MAX_HEIGHT_DIFFERENCE_SHARE):
                face.designs[design.letter] = design
                break
        else:
            faces.append(_InitialsFace(design.height, {design.letter: design}))
    return faces


def _collect_designs(book: Book) -> list[_InitialDesign]:
    """The commonest first."""
    prints_by_design: dict[str, list[tuple[int, Glyph]]] = defaultdict(list)
    dpi_by_page = {}
    for page in book.pages:
        dpi_by_page[page.index] = page.dpi
        for initial in page.initials:
            if not _is_clear_of_text(initial.letter.box, page):
                continue
            prints_by_design[initial.letter.cluster_id].append((page.index, initial.letter))
    designs = [_InitialDesign(ps[0][1].text, ps, float(np.median([g.box.h / dpi_by_page[n] for n, g in ps])))
               for ps in prints_by_design.values() if len(ps) >= MIN_DESIGN_PRINTS]
    return sorted(designs, key=lambda d: -len(d.prints))


def _is_clear_of_text(box: Box, page: Page) -> bool:
    """Whether no word of the page's text reaches into an initial's box."""
    for region in page.regions:
        if region.type in TEXT_REGIONS and region.box.x < box.right and region.box.right > box.x:
            for line in region.lines:
                for word_box in (w.box for w in line.words):
                    overlap_width = min(word_box.right, box.right) - max(word_box.x, box.x)
                    overlap_height = min(word_box.bottom, box.bottom) - max(word_box.y, box.y)
                    if overlap_width > MAX_WORD_REACH_SHARE * box.w and overlap_height > 0.3 * word_box.h:
                        return False
    return True


def _build_face_font(book: Book, face: _InitialsFace, style: TextStyle, path: Path, workspace: Workspace,
                     workers: int) -> int:
    """Write the face's font and place its prints in it; how many are set."""
    prints = _build_prints(face, {page.index: page.dpi for page in book.pages})
    all_prints = [p for ps in prints.values() for p in ps]
    shapes: dict[str, _Shape] = _average_prints(book, workspace, prints, all_prints, workers)
    for shape in shapes.values():
        shape.clip, shape.margin = True, 0.0  # what stands beside the box is text
        _trace_outline(shape)
    shapes = {key: s for key, s in shapes.items() if 0 < len(s.contours) <= MAX_OUTLINES_PER_LETTER}
    if not shapes:
        return 0
    words = [[p] for p in all_prints if p.key in shapes and p.score >= MIN_PRINT_CORRELATION]
    spacing = _measure_spacing(words, shapes)
    _write_font(path, "Cassiodorus", style.id, shapes, spacing)
    set_origins(words, shapes, spacing)
    placed_count = 0
    for (print_,) in words:
        if print_.glyphs[0].origin is not None:
            print_.glyphs[0].style_id = style.id
            placed_count += 1
    return placed_count


def _build_prints(face: _InitialsFace, dpi_by_page: dict[int, float]) -> dict[str, list[_Print]]:
    """The face's prints, each on a line of its own: its box, and a baseline that a tail reaches below."""
    prints = {}
    for letter, design in face.designs.items():
        tail_height = max(design.height - face.height, 0.0) if letter in TAILED_LETTERS else 0.0
        prints[letter] = []
        for page_idx, glyph in design.prints:
            box = glyph.box
            baseline_y = box.bottom - tail_height * dpi_by_page[page_idx]
            line = Line(f"initial-{page_idx}-{box.x}-{box.y}", box)
            prints[letter].append(_Print(page_idx, line, letter, box.x, box.right,
                                         face.height * dpi_by_page[page_idx] / CAP_HEIGHT_X_HEIGHTS, False,
                                         Baseline(((box.x, baseline_y), (box.right, baseline_y))), glyphs=(glyph,)))
    return prints
