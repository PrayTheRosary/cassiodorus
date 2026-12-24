"""Blocks of text as LaTeX boxes.

The rebuilt fonts carry the book's letters, their spacing, kerning and ligatures, so LaTeX can set its text as the
printer did: a column of lines is one box (\\cebox) with its measured place and width, a type size and a leading. Inside
it stands plain text in paragraphs, with the book's own line breaks (\\cebr); TeX justifies the lines between the edges
of the box. No letter, word or line has a place of its own.

- `measure_type_sizes`: how large each line's type is. The widths of its words tell this better than the height of its
  letters does, and lines of about one size are of one type, in the whole book.
- `build_text_blocks`: the lines of a page as columns, each with the edges that most of its lines keep. How a line
  stands between them says what it is: justified, the last of a paragraph, indented, beside a drop cap, centered, set
  right.
- A gap much wider than the others of its line is a \\hfill or \\hspace, one about twice as wide a double space
  (\\cegap), as many printers put after a sentence. Letterspaced words are set in their
  font loaded with wider letters (Faces), capitals in a narrow or wide cut are scaled (words.widened).
- A line that does not fit even with narrow word spaces, or whose font was not rebuilt, is scaled to its width
  (\\cefit).
"""

from __future__ import annotations

import itertools
import statistics
import unicodedata
from collections import Counter
from collections.abc import Container
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from cassiodorus.shared.model import (FURNITURE_REGIONS, TEXT_REGIONS, Book, Direction, Glyph, Line, Page, Region,
                                      TextStyle, Word)
from cassiodorus.shared.model import to_alternate_character, fit_ink_baseline
from cassiodorus.shared.text.writing_systems import get_script_info
from .latex_fonts import MAX_LINE_DISTANCE_FONT_SIZES, LETTER_SPACING_STEP_EM
from .style_runs import split_style_runs
from .latex_words import (STRETCHED_WIDTH_RATIOS, FontCommands, to_points, color_tex, find_language, measure_line_sizes,
                          load_metrics, has_one_style, find_run_font, build_run_tex, set_text,
                          measure_width_ratio, find_word_fonts, build_word_tex)

MIN_WIDTH_FOR_SIZE_EM = 4.0  # em of letters that a line needs for their width to tell its size...
MAX_SIZE_DISAGREEMENT_SHARE = 0.08  # ...and by how much of it that may differ from the size its letters' height tells
MAX_SAME_TYPE_DIFFERENCE_SHARE = 0.06  # share by which sizes differ at most in lines of one type
# share by which a page's type differs to be scaled as a whole, and the lines that tell
MIN_PAGE_SCALE_CHANGE_SHARE, MIN_LINES_FOR_PAGE_SCALE = 0.01, 5
SIZE_AGREEMENT_SHARE = 0.015  # share within which the lines that agree on a type's size are counted
WORD_SPACE_EM, MIN_WORD_SPACE_EM = 0.3, 0.13  # em between words, and at least in a full line
# em by which a line's letters stand apart to be letterspaced, and how many steps from letter to letter tell...
MIN_LINE_LETTERSPACING_EM, MIN_STEPS_FOR_LETTERSPACING = 0.03, 6
MIN_LETTER_ADVANCE_EM, MAX_STEP_MISFIT_EM = 0.1, 0.3  # bounds, so that a misread letter does not outweigh the others
# times its printed width that a line by itself is wide in its font when it is a narrow cut of it
MIN_NARROW_CUT_WIDTH_RATIO = 1.06
MIN_WORD_LETTERSPACING_EM, MIN_STEPS_IN_SPACED_WORD = 0.07, 2  # ...and those of a word in a line that is not
# letterspacing parts all letters alike: at least this share of the steps differ from its middle value by at most so
# many em, or that share of it. Gaps between syllables under chant do not, nor letters measured in wrong places
MIN_EVEN_STEPS_SHARE, MAX_UNEVENNESS_EM, MAX_UNEVENNESS_SHARE = 0.75, 0.06, 0.4
# ...or, in a word of so many steps, fewer than this share are no wider than this and none is wider than that: a font
# that was cast from spaced and from ordinary print has the spacing in the width of some of its letters
MIN_STEPS_OF_UNEVEN_WORD, MAX_CLOSE_STEPS_SHARE, MAX_CLOSE_STEP_EM, MAX_SPACED_STEP_EM = 4, 0.25, 0.04, 0.5
MAX_LETTERSPACING_EM = 0.8  # em; what stands farther apart is no word, but a frame or a signature read as letters
EDGE_TOLERANCE_EM = 0.35  # em within which lines begin or end at one edge...
MAX_OFF_GRID_LEADINGS = 0.12  # leadings by which a line may miss its place in its column by chance
SHARED_EDGE_TOLERANCE_EM = 0.2  # em by which two columns may miss a common edge by chance
MIN_EDGE_LINES_SHARE = 0.1  # ...and the share of a column's lines, two at least, that show where it is
MAX_FULL_LINE_GAP_EM = 0.6  # em from the right edge within which a line is full
MIN_LINES_BESIDE = 3  # lines of a column beside another that a title may run over
# share of their distance from the edge by which lines beside a drop cap or a picture differ at most
MAX_HANG_DIFFERENCE_SHARE = 0.3
MIN_INSET_EM = 0.8  # em from an edge from which a line keeps clear of it
MIN_OFF_CENTER_DIFFERENCE_EM = 1.0  # em that a line's distances from both edges differ to be centered elsewhere
MIN_CENTERED_LINES_SHARE = 0.8  # share of a column's lines, three at least, whose middles agree if it is centered...
MAX_SAME_EDGE_LINES_SHARE = 0.5  # ...and the most of them that begin, or end, at one place
MIN_SET_RIGHT_INDENT_SHARE = 0.45  # share of the width from which on a line that ends at the right edge is set right
MIN_LINE_STEP_FONT_SIZES, MAX_LINE_STEP_FONT_SIZES = 0.5, 2.6  # font sizes from a line to the next of its column
SCALED_LINE_SLACK_PT = 0.1  # bp less than its room for a scaled line
MAX_OUTSIDE_COLUMN_EM = 3.0  # em by which a line may stand out of its column's edges
# leadings by which a paragraph's line may stand off its place, and by which one alone may be measured off
MAX_DRIFT_LEADINGS, MAX_ODD_LINE_DRIFT_LEADINGS = 0.2, 0.3
MIN_PARAGRAPH_SHIFT_EM = 0.1  # em by which a paragraph stands off its box's leading to be moved
# em between columns that stand close, and the lines of them that a book needs to have
MAX_CLOSE_COLUMN_GAP_EM, MIN_CLOSE_COLUMN_LINES = 1.0, 20
CLOSE_COLUMN_SAMPLE_PAGES = 100  # pages looked at for them
# how much larger than needed the fonts' nominal size is, and its least share of the true
NOMINAL_SIZE_MARGIN_RATIO, MIN_NOMINAL_SIZE_SHARE = 1.03, 0.5
# em, and times the line's usual one, from which on a gap between words is wide...
MIN_WIDE_GAP_EM, MIN_WIDE_GAP_RATIO = 1.2, 3.0
MIN_WIDE_GAP_BESIDE_ONE_EM = 0.8  # ...where the line has only one other gap
MIN_LINES_FOR_WORD_SPACE = 4  # lines not justified that a column needs to tell how far their words stand apart
# em more than the usual space from which on words are parted in a line that is not justified
MIN_PARTED_EXTRA_SPACE_EM = 0.25
# em by which the words of a heading, a verse or a last line stand farther apart or closer than their column's to have a
# word space of their own, if their widest gap is at most so many times the narrowest and none is wider than this
MIN_OWN_SPACE_CHANGE_EM, MAX_EVEN_GAPS_RATIO, MAX_OWN_SPACE_EM = 0.1, 1.5, 2.0
SENTENCE_ENDS = ".:;!?\"')»«”“’—–-"
# ...and from which on it is a double space after a sentence; em of a usual one
MIN_SENTENCE_GAP_RATIO, MIN_USUAL_GAP_EM = 1.6, 0.2

LATEX_MACROS = [
    f"\\newcommand\\cewordspace{{{WORD_SPACE_EM}}}\\newcommand\\cespace[1]{{\\renewcommand\\cewordspace{{#1}}}}",
    # \cesize{size}{leading}: type of this size (bp); its word spaces stretch and shrink as lines need
    "\\newcommand\\cesize[2]{\\fontsize{#1bp}{#2bp}\\selectfont"
    "\\spaceskip=\\cewordspace\\dimexpr#1bp\\relax plus 3\\dimexpr#1bp\\relax"
    f" minus\\dimexpr\\cewordspace\\dimexpr#1bp\\relax-{MIN_WORD_SPACE_EM}\\dimexpr#1bp\\relax\\relax}}",
    # a paragraph's lines end where the book's do (\cebr) and nowhere else
    "\\newcount\\cebreaks \\directlua{luatexbase.add_to_callback('pre_linebreak_filter', function(head)"
    " if tex.count.cebreaks == 1 then for glue in node.traverse_id(node.id('glue'), head) do"
    " local stop = node.new('penalty') stop.penalty = 10000 head = node.insert_before(head, glue, stop) end end"
    " return head end, 'cebreaks')}",
    # \cebox{width}{size}{leading}{text}: a column of text, its place that of its first baseline
    "\\newcommand\\cebox[4]{\\vtop{\\hsize=#1bp\\parindent=0pt\\parskip=0pt\\lineskiplimit=-\\maxdimen\\frenchspacing"
    "\\cebreaks=1\\pretolerance=10000\\tolerance=10000\\hyphenpenalty=10000\\exhyphenpenalty=10000"
    "\\hbadness=10000\\hfuzz=0.5bp\\cesize{#2}{#3}#4}}",
    "\\newcommand\\cebr{\\unskip\\penalty-10000\\ignorespaces}",  # the line ends here and fills its width
    # so does the last one of a paragraph (no group around \par: the room for a drop cap would outlast it)
    "\\newcommand\\cefull{\\parfillskip=0pt\\par\\parfillskip=0pt plus1fil\\relax}",
    "\\newcommand\\ceindent[1]{\\leavevmode\\hbox to#1bp{}\\ignorespaces}",
    # \cehang{width}{lines}: the paragraph's first lines leave room at their left; \cedrop{right}{down}{letter}: there
    "\\newcommand\\cehang[2]{\\hangindent=#1bp\\hangafter=-#2\\relax}",
    "\\newcommand\\cedrop[3]{\\leavevmode\\hbox to0pt{\\kern#1bp\\lower#2bp\\hbox{#3}\\hss}\\ignorespaces}",
    # a double space, which justification stretches twice as much
    "\\newcommand\\cegap{\\hskip\\spaceskip\\hskip\\spaceskip}",
    # \cefit{width}{text}: a line scaled to its width where it does not fit with narrow word spaces; with its usual ones
    # where that is much, as in a font that is not the book's
    "\\newcommand\\cefit[2]{\\leavevmode{\\skip0=\\spaceskip\\spaceskip=\\dimexpr\\skip0-\\glueshrink\\skip0\\relax"
    "\\setbox0\\hbox{#2}\\ifdim.97\\wd0>#1bp\\setbox0\\hbox{\\spaceskip=\\skip0 #2}\\fi"
    "\\ifdim\\wd0>#1bp\\ifdim\\ht0>0pt\\resizebox{#1bp}{\\height}{\\box0}\\else\\hbox to#1bp{\\box0\\hss}\\fi"
    "\\else\\hbox to#1bp{\\spaceskip=1\\spaceskip plus1fil\\relax#2}\\fi}}",
]


def build_text_blocks(page: Page, regions: list[Region], sizes: dict[tuple[int, str], float],
                      drop_caps: dict[str, tuple[float, float, str]], font_commands: FontCommands,
                      styles: dict[str, TextStyle]) -> list[str]:
    """The regions' text as boxes on the page, in reading order."""
    return [_build_column_tex(page, column, drop_caps, font_commands, styles)
            for column in _build_page_columns(page, regions, sizes, drop_caps, font_commands, styles)]


def measure_type_sizes(book: Book, font_commands: FontCommands,
                       styles: dict[str, TextStyle]) -> dict[tuple[int, str], float]:
    """The type size of every line of text (bp), by page index and line. A page that was photographed from nearer or
    farther than the others has larger or smaller type, all of it by the same share."""
    line_keys, sizes, measured_sizes = [], [], []
    for page in book.pages:
        for region in page.regions:
            if region.type not in TEXT_REGIONS or not region.lines or region.fallback_image is not None:
                continue
            sizes_by_height = measure_line_sizes(region, page.dpi, font_commands)
            for line in region.lines:
                size = sizes_by_height[line.id]
                steps = [s for w in line.words if not _find_own_size(w, styles)
                         for s in _measure_letter_steps(w, page.dpi, font_commands)]
                letters_em = sum(s.em for s in steps)
                if (letters_em >= MIN_WIDTH_FOR_SIZE_EM
                    and abs((size_by_width := sum(s.measured for s in steps) / letters_em) / size - 1)
                    <= MAX_SIZE_DISAGREEMENT_SHARE):
                    size = size_by_width
                measured_sizes.append(size if letters_em >= MIN_WIDTH_FOR_SIZE_EM else np.nan)
                line_keys.append((page.index, line.id))
                sizes.append(size)
    if not sizes:
        return {}
    page_indices, all_sizes, scales = np.array([index for index, _ in line_keys]), np.array(sizes), np.ones(len(sizes))
    ratios = np.array(measured_sizes) / _even_type_sizes(all_sizes)
    for page_index in np.unique(page_indices):
        page_ratios = ratios[(page_indices == page_index) & ~np.isnan(ratios)]
        if (len(page_ratios) >= MIN_LINES_FOR_PAGE_SCALE
            and abs(np.median(page_ratios) - 1) > MIN_PAGE_SCALE_CHANGE_SHARE):
            scales[page_indices == page_index] = np.median(page_ratios)
    return dict(zip(line_keys, np.round(_even_type_sizes(all_sizes / scales) * scales, 2).tolist()))


def build_line_tex(page: Page, line: Line, size: float, font_commands: FontCommands,
                   styles: dict[str, TextStyle]) -> tuple[float, float, str] | None:
    """A line by itself, such as a table's entry: where it begins (bp), its baseline's page y (px), and its TeX."""
    row = _build_row(page, line, size, font_commands, styles)
    if row is None:
        return None
    base_command = find_run_font(row.words[0], split_style_runs(row.words[0])[0].style_id, font_commands)
    text = _build_row_tex(row, row.right - row.left, False, WORD_SPACE_EM, base_command, font_commands, styles,
                          page.dpi)
    return row.left, row.y * page.dpi / 72, f"{base_command}\\cesize{{{size:.2f}}}{{{size * 1.2:.2f}}}{text}"


def choose_nominal_size(book: Book, sizes: dict[tuple[int, str], float], font_commands: FontCommands,
                        styles: dict[str, TextStyle]) -> float:
    """The share of its true size that the rebuilt fonts' nominal one gets (Faces): 1 unless the book's columns stand so
    close together that readers of the PDF would take their words for neighbours."""
    gaps, leadings = [], []
    for page in book.pages[::max(len(book.pages) // CLOSE_COLUMN_SAMPLE_PAGES, 1)]:
        regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.type not in FURNITURE_REGIONS
                   and r.table is None and r.fallback_image is None]
        columns = [c for c in _build_page_columns(page, regions, sizes, (), font_commands, styles) if len(c.rows) > 2]
        for column in columns:
            top, bottom = column.rows[0].y, column.rows[-1].y
            gaps_beside = [c.left - column.right for c in columns if c.left > (column.left + column.right) / 2
                           and c.rows[0].y < bottom and c.rows[-1].y > top]
            if gaps_beside:
                gaps += [min(gaps_beside) / column.size] * len(column.rows)
                leadings += [column.leadings[column.size] / column.size] * len(column.rows)
    if len(gaps) < MIN_CLOSE_COLUMN_LINES or statistics.median(gaps) >= MAX_CLOSE_COLUMN_GAP_EM:
        return 1.0
    return min(max(NOMINAL_SIZE_MARGIN_RATIO * statistics.median(leadings) / MAX_LINE_DISTANCE_FONT_SIZES,
                   MIN_NOMINAL_SIZE_SHARE), 1.0)


class _LetterStep(NamedTuple):
    """How far a letter stands from the one before."""

    measured: float  # bp on the page
    em: float  # in its font
    is_between_letters: bool  # rather than to or from a punctuation mark


@dataclass
class _Row:
    """A line of a block, in bp on the page."""

    line: Line
    words: list[Word]  # from left to right
    left: float
    right: float
    y: float  # its baseline, down from the page's top
    size: float
    letters: float | None = None  # bp that its letters are wide in their fonts; None when some are not rebuilt
    letterspacings: list[float] = field(default_factory=list)  # em by which each word's letters stand apart
    wide: float = 1.0  # times as wide as their font has them
    first_word_right: float = 0.0
    first_word_letters: float | None = None  # bp that those of its first word are wide


@dataclass
class _Paragraph:
    kind: str  # "text", "center" or "right"
    rows: list[_Row]
    indent: float = 0.0  # bp, of its first line
    # bp that its first `hung_line_count` lines keep clear at their left, or at their right when below 0
    hang_width: float = 0.0
    hung_line_count: int = 0
    full: bool = False  # whether its last line is


@dataclass
class _Column:
    rows: list[_Row]
    left: float = 0.0
    right: float = 0.0
    size: float = 0.0
    leadings: dict[float, float] = field(default_factory=dict)  # bp from line to line, by the size of the type
    space: float = WORD_SPACE_EM  # em between words in lines that are not justified
    is_centered: bool = False  # whether its lines stand about one middle, whatever their widths
    paragraphs: list[_Paragraph] = field(default_factory=list)


def _build_column_tex(page: Page, column: _Column, drop_caps: dict[str, tuple[float, float, str]],
                      font_commands: FontCommands, styles: dict[str, TextStyle]) -> str:
    """The \\put of a column's box. drop_caps: the drop caps by the line they stand beside: page x and baseline (bp),
    and the letter; those that are set with it are taken out."""
    width, size = column.right - column.left, column.size
    font_counts = Counter(find_run_font(w, split_style_runs(w)[0].style_id, font_commands) for r in column.rows
                          for w in r.words)
    base_command, parts, last_baseline = font_counts.most_common(1)[0][0], [], 0.0  # the baseline of the last line set
    for paragraph in column.paragraphs:
        rows = paragraph.rows
        row_leading = column.leadings[rows[0].size]
        shift = rows[0].y - last_baseline - row_leading
        if not parts:
            last_baseline = rows[0].y - row_leading
        elif abs(shift) > MIN_PARAGRAPH_SHIFT_EM * size:
            parts.append(f"\\vskip{shift:.1f}bp")
            last_baseline += shift
        row_texts = []
        for row_idx, row in enumerate(rows):
            room = width - (paragraph.hang_width if row_idx < paragraph.hung_line_count else 0.0) - (paragraph.indent
                                                                                                     if row_idx == 0
                                                                                                     else 0.0)
            is_filled = paragraph.kind == "text" and (row_idx < len(rows) - 1 or paragraph.full)
            row_texts.append(_build_row_tex(row, room, is_filled, column.space, base_command, font_commands, styles,
                                            page.dpi))
        text = "\\cebr\n".join(row_texts)
        if rows[0].size != size:
            text = f"\\cesize{{{rows[0].size:.2f}}}{{{row_leading:.2f}}}{text}"
        prefix = (f"\\cehang{{{paragraph.hang_width:.1f}}}{{{paragraph.hung_line_count}}}"
                  if paragraph.hung_line_count else "")
        if paragraph.kind != "text":
            text = f"{{{'\\centering' if paragraph.kind == 'center' else '\\raggedleft'}{prefix} {text}\\par}}"
        else:
            if drop_cap := drop_caps.pop(rows[0].line.id, None):
                x, y, letter = drop_cap
                prefix += f"\\cedrop{{{x - column.left - paragraph.hang_width:.1f}}}{{{y - rows[0].y:.1f}}}{{{letter}}}"
            if abs(paragraph.indent) > 0.05:
                prefix += f"\\ceindent{{{paragraph.indent:.1f}}}"
            text = prefix + text + ("\\cefull" if paragraph.full else "\\par")
            text = f"{{{text}}}" if rows[0].size != size else text
        parts.append(text)
        last_baseline += row_leading * len(rows)
    page_height = to_points(page.height, page.dpi)
    # the font before its size: LuaLaTeX loads the font that is current at every new size, and FreeSerif takes 10 MB
    space_command = f"\\cespace{{{column.space:.2f}}}" if column.space != WORD_SPACE_EM else ""
    return (f"\\put({column.left:.2f},{page_height - column.rows[0].y:.2f}){{{base_command}{space_command}"
            f"\\cebox{{{width:.1f}}}{{{size:.2f}}}{{{column.leadings[size]:.2f}}}{{%\n" + "\n".join(parts) + "}}")


def _even_type_sizes(sizes: np.ndarray) -> np.ndarray:
    """The sizes, those of about one size made the same: the one that most lines agree on, then the next."""
    evened_sizes, is_left = sizes.copy(), np.ones(len(sizes), bool)
    sorted_sizes = np.sort(sizes)
    while is_left.any():
        remaining_sizes = sorted_sizes if is_left.all() else np.sort(sizes[is_left])
        agreeing_lines = np.searchsorted(remaining_sizes, remaining_sizes * (1 + SIZE_AGREEMENT_SHARE),
                                         "right") - np.searchsorted(remaining_sizes,
                                                                    remaining_sizes * (1 - SIZE_AGREEMENT_SHARE))
        peak = remaining_sizes[agreeing_lines.argmax()]
        is_one_type = is_left & (np.abs(sizes / peak - 1) <= MAX_SAME_TYPE_DIFFERENCE_SHARE)
        evened_sizes[is_one_type] = round(float(np.median(sizes[is_left & (np.abs(sizes / peak - 1)
                                                                           <= SIZE_AGREEMENT_SHARE)])), 2)
        is_left &= ~is_one_type
    return evened_sizes


def _build_row_tex(row: _Row, room: float, is_filled: bool, word_space: float, base_command: str,
                   font_commands: FontCommands, styles: dict[str, TextStyle], dpi: float) -> str:
    """A line's text, scaled to its width where it would not fit."""
    tex, current_style, text = "", None, ""

    def close() -> None:
        nonlocal tex, text
        if current_style and text:
            key, ink = current_style
            tex += color_tex(ink, build_run_tex(key, text, Direction.LTR) if key else text)
        text = ""

    own_space = None if is_filled else _measure_own_space(row, dpi, word_space, font_commands)
    word_space = own_space or word_space
    gaps = [" "] * (len(row.words) - 1) if own_space else _choose_gaps(row, dpi, is_filled, word_space, font_commands)
    space_count = len(gaps) + sum(gap.startswith("\\cegap") for gap in gaps)
    for word, letterspacing, gap in zip(row.words, row.letterspacings, ["", *gaps]):
        for piece_idx, (key, ink, piece) in enumerate(
                _split_word(word, row, letterspacing, base_command, font_commands, styles)):
            gap_before = gap if piece_idx == 0 else ""
            if (key, ink) != current_style or gap_before.startswith("\\"):
                close()
                tex, current_style, text = tex + gap_before, (key, ink), piece
            else:
                text += gap_before + piece
    close()
    if row.wide != 1.0:
        tex = f"\\scalebox{{{row.wide:.3f}}}[1]{{{tex}}}"
    if own_space:
        tex = f"{{\\spaceskip={own_space * row.size:.1f}bp\\relax {tex}}}"
    if row.letters is None:  # in a font whose widths are not the book's
        return f"\\cefit{{{max(row.right - row.left, 0.5):.1f}}}{{{tex}}}"
    if (not is_filled
        and row.letters + space_count * word_space * row.size > (row.right - row.left) * MIN_NARROW_CUT_WIDTH_RATIO):
        return f"\\cefit{{{row.right - row.left:.1f}}}{{{tex}}}"
    if is_filled and row.letters + space_count * MIN_WORD_SPACE_EM * row.size > room:
        return f"\\cefit{{{room - SCALED_LINE_SLACK_PT:.1f}}}{{{tex}}}"
    return tex


def _measure_own_space(row: _Row, dpi: float, word_space: float, font_commands: FontCommands) -> float | None:
    """The space between a line's words, in em of its font, where they stand evenly apart but clearly farther or closer
    than those of its column: what the line's letters leave of its width. Where that is far more than the gaps between
    the words, the line's end is dirt, and the gaps tell."""
    if row.letters is None or len(row.words) < 2:
        return None
    gaps = _measure_word_gaps(row, dpi, font_commands)
    last_word = row.words[-1]
    paper_after = (load_metrics(find_word_fonts(last_word, font_commands)[0]).right(last_word.text)
                   * row.size * row.wide)  # the line's right end is its ink's
    space = (row.right + paper_after - row.left - row.letters) / len(gaps) / row.size / row.wide
    if space * row.size * row.wide > MAX_EVEN_GAPS_RATIO * max(gaps):
        space = sum(gaps) / len(gaps) / row.size / row.wide
    if (min(gaps) <= 0 or max(gaps) > MAX_EVEN_GAPS_RATIO * min(gaps)
            or not MIN_WORD_SPACE_EM < space < MAX_OWN_SPACE_EM):
        return None
    return space if abs(space - word_space) >= MIN_OWN_SPACE_CHANGE_EM else None


def _measure_word_gaps(row: _Row, dpi: float, font_commands: FontCommands) -> list[float]:
    """The spaces between a line's words (bp), without the room that their letters bring."""
    fonts = [load_metrics(find_word_fonts(w, font_commands)[0]) for w in row.words]
    return [to_points(w.box.x - v.box.right, dpi) - (a.right(v.text) + b.left(w.text)) * row.size * row.wide
            for a, b, v, w in zip(fonts, fonts[1:], row.words, row.words[1:])]


def _choose_gaps(row: _Row, dpi: float, is_filled: bool, word_space: float, font_commands: FontCommands) -> list[str]:
    """What stands between the row's words: a space, or a wide gap."""
    gaps = [to_points(b.box.x - a.box.right, dpi) for a, b in zip(row.words, row.words[1:])]
    if not gaps:
        return []
    if not is_filled and row.letters is not None:  # syllables under the notes of a chant stand where their notes do
        wide_gaps = _measure_word_gaps(row, dpi, font_commands)
        if any(gap > (word_space + MIN_PARTED_EXTRA_SPACE_EM) * row.size for gap in wide_gaps):
            return [f"\\hspace{{{gap / row.wide:.1f}bp}}"
                    if gap > (word_space + MIN_PARTED_EXTRA_SPACE_EM) * row.size else " " for gap in wide_gaps]
        return [" "] * len(gaps)
    usual_gap = (max(float(np.quantile(gaps, 0.25)), MIN_USUAL_GAP_EM * row.size)
                 if len(gaps) > 2 else WORD_SPACE_EM * row.size)
    min_wide_gap = max(MIN_WIDE_GAP_EM * row.size, MIN_WIDE_GAP_RATIO * usual_gap)
    if len(gaps) == 2:  # the narrower one tells how much justification widened them
        min_wide_gap = max(MIN_WIDE_GAP_BESIDE_ONE_EM * row.size, MIN_WIDE_GAP_RATIO * min(gaps))
    wide_gaps = [g > min_wide_gap for g in gaps]
    if is_filled and all(wide_gaps):  # few words in a justified line
        return [" "] * len(gaps)
    spaces = ["\\cegap " if len(gaps) > 2 and gap > MIN_SENTENCE_GAP_RATIO * usual_gap
              and word.text[-1] in SENTENCE_ENDS else " " for word, gap in zip(row.words, gaps)]
    if is_filled and sum(wide_gaps) == 1:
        return ["\\hfill " if w else space for w, space in zip(wide_gaps, spaces)]
    return [f"\\hspace{{{g / row.wide:.1f}bp}}" if w else space for g, w, space in zip(gaps, wide_gaps, spaces)]


def _split_word(word: Word, row: _Row, letterspacing: float, base_command: str, font_commands: FontCommands,
                styles: dict[str, TextStyle]) -> list[tuple[tuple, str | None, str]]:
    """A word's text by font, size, language and direction, and ink."""
    script_direction = get_script_info(word.script).direction if word.script else Direction.LTR
    if (not has_one_style(word) or script_direction != Direction.LTR
        or "".join(g.text for g in word.glyphs) != word.text):
        return [((), None, build_word_tex(word, font_commands, styles))]
    command = find_run_font(word, split_style_runs(word)[0].style_id, font_commands)
    own_size = _find_own_size(word, styles)
    font_path = font_commands.get("@" + command, "")
    face = font_commands.get_spaced_command(command, round(letterspacing / LETTER_SPACING_STEP_EM))
    part_key = ("" if face == base_command else face, own_size if own_size
                and abs(own_size / row.size - 1) > 0.02 else None, find_language(word),
                Direction.LTR)
    parts: list[tuple[tuple, str | None, str]] = []
    second_shapes: set[str] = set()
    for glyph in word.glyphs:
        character, ink = _choose_character(glyph), glyph.ink or word.ink
        if character != unicodedata.normalize("NFC", glyph.text):
            character = font_commands.faces.letter(font_path, character)
            second_shapes.add(character)
        if parts and parts[-1][1] == ink:
            parts[-1] = (part_key, ink, parts[-1][2] + character)
        else:
            parts.append((part_key, ink, character))
    return [(key, ink, set_text(text, command, font_commands, second_shapes)) for key, ink, text in parts]


def _build_page_columns(page: Page, regions: list[Region], sizes: dict[tuple[int, str], float],
                        drop_caps: Container[str], font_commands: FontCommands,
                        styles: dict[str, TextStyle]) -> list[_Column]:
    rows = [(row, region.type in FURNITURE_REGIONS) for region in regions for line in region.lines
            if (row := _build_row(page, line, sizes[page.index, line.id], font_commands, styles))]
    columns = _part_spanning_lines(_group_columns(rows))
    for column in columns:
        _measure_column(column)
        _even_line_steps(column)
    _share_edges(columns)
    for column in columns:
        column.paragraphs = _split_paragraphs(column, drop_caps)
        column.space = _measure_word_space(column)
    return columns


def _build_row(page: Page, line: Line, size: float, font_commands: FontCommands,
               styles: dict[str, TextStyle]) -> _Row | None:
    words = sorted((w for w in line.words if w.text), key=lambda w: w.box.x)
    if not words:
        return None
    dpi, baseline = page.dpi, fit_ink_baseline(line)
    letter_baselines = [g.baseline for w in words for g in w.glyphs if g.baseline is not None]
    y = (statistics.median(letter_baselines)
         if letter_baselines else baseline.interpolate_y(line.box.x + line.box.w / 2) if baseline else line.box.bottom)
    first_origin = words[0].glyphs[0].origin if words[0].glyphs else None
    first_box = words[0].box
    # its box may hold dirt or part of a picture
    left = first_box.x if first_origin is None or first_origin > first_box.right else first_origin
    row = _Row(line, words, to_points(left, dpi), to_points(words[-1].box.right, dpi), to_points(y, dpi), size,
               first_word_right=to_points(first_box.right, dpi))
    row.wide = measure_width_ratio(line, size, dpi, font_commands)
    own_sizes = [_find_own_size(w, styles) for w in words]
    steps_by_word = [_measure_letter_steps(w, dpi, font_commands) for w in words]
    steps = [s for own_size, word_steps in zip(own_sizes, steps_by_word) if not own_size for s in word_steps]
    if row.wide > 1.0 and len(steps) >= MIN_STEPS_FOR_LETTERSPACING:
        row.wide = _fit_width_ratio(steps, size)
    row.letterspacings = [0.0] * len(words)
    if row.wide == 1.0:
        row.letterspacings = _measure_letterspacings(steps_by_word, [own_size or size for own_size in own_sizes],
                                                     line.text.isupper())
    elif font_path := find_word_fonts(words[0],
                                      font_commands)[0]:  # their origins are those of letters as wide as the font's
        row.left = to_points(first_box.x, dpi) - load_metrics(font_path).left(words[0].text) * size * row.wide
    font_paths = [find_word_fonts(w, font_commands)[0] for w in words]
    if all(font_paths):
        texts = ["".join(map(_choose_character, w.glyphs)) if w.glyphs else w.text for w in words]
        ems = [load_metrics(path).advance(text) + letterspacing * len(text)
               for path, text, letterspacing in zip(font_paths, texts, row.letterspacings)]
        word_letters = [row.wide * em * (own_size or size) for em, own_size in zip(ems, own_sizes)]
        row.letters, row.first_word_letters = sum(word_letters), word_letters[0]
    return row


def _measure_letter_steps(word: Word, dpi: float, font_commands: FontCommands) -> list[_LetterStep]:
    """How far each letter of a word stands from the one before. Empty where stage 4 did not measure it."""
    font_path, _ = find_word_fonts(word, font_commands)
    if not font_path or not has_one_style(word) or "".join(g.text for g in word.glyphs) != word.text:
        return []
    font, steps = load_metrics(font_path), []
    for first, second in zip(word.glyphs, word.glyphs[1:]):
        if first.origin is not None and second.origin is not None:
            first_character, second_character = _choose_character(first), _choose_character(second)
            steps.append(_LetterStep(
                to_points(second.origin - first.origin, dpi),
                font.advance(first_character + second_character) - font.advance(second_character),
                first.text[-1:].isalnum() and second.text[:1].isalnum()))
    return steps


def _group_columns(rows: list[tuple[_Row, bool]]) -> list[_Column]:
    """The lines (each with whether it is the page's furniture) as columns, in the order they are read. A line goes to
    the column that it shares most of its width with. A column that begins with a title over two has room for the lines
    of both; so where two have the same room, it goes to the one whose last line it stands under."""
    columns: list[tuple[_Column, bool]] = []
    for row, is_furniture in rows:
        best_column, best_fit = None, (0, 0.0)
        for column, is_furniture_column in columns[-4:]:
            row_above = column.rows[-1]
            left, right = _measure_reach(column.rows)
            larger_size, em = max(row.size, row_above.size), column.rows[0].size
            if (is_furniture or is_furniture_column
                or not MIN_LINE_STEP_FONT_SIZES * larger_size < row.y - row_above.y < MAX_LINE_STEP_FONT_SIZES
                * larger_size):
                continue
            if row.left < left - MAX_OUTSIDE_COLUMN_EM * em or row.right > right + MAX_OUTSIDE_COLUMN_EM * em:
                continue
            overlap = min(row.right, right) - max(row.left, left)
            overlap_above = min(row.right, row_above.right) - max(row.left, row_above.left)
            if overlap > 0 and (fit := (round(overlap), overlap_above)) > best_fit:
                best_column, best_fit = column, fit
        if best_column is None:
            columns.append((_Column([row]), is_furniture))
        else:
            best_column.rows.append(row)
    return [column for column, _ in columns]


def _part_spanning_lines(columns: list[_Column]) -> list[_Column]:
    """Parts the lines that run over the column beside theirs, as a title over both does, from the lines above and
    below them in one column: its box would be too narrow for them."""
    reaches = [_measure_reach(column.rows) for column in columns]
    parted_columns = []
    for column in columns:
        rows, em = column.rows, column.rows[-1].size
        beside = [(other.rows, *reach) for other, reach in zip(columns, reaches)
                  if other is not column and len(other.rows) >= MIN_LINES_BESIDE
                  and other.rows[0].y < rows[-1].y and other.rows[-1].y > rows[0].y]
        spans_others = [any(row.left < right - em and row.right > left + em
                            and all(abs(other.y - row.y) > MIN_LINE_STEP_FONT_SIZES * em for other in others)
                            for others, left, right in beside) for row in rows]
        if all(spans_others):
            parted_columns.append(column)
            continue
        for _, run in itertools.groupby(zip(rows, spans_others), key=lambda pair: pair[1]):
            parted_columns.append(_Column([row for row, _ in run]))
    return parted_columns


def _measure_column(column: _Column) -> None:
    """The column's edges, type size and leadings."""
    rows = column.rows
    column.size = em = Counter(r.size for r in rows).most_common(1)[0][0]
    column.is_centered = _is_centered(rows)
    column.left, column.right = _measure_reach(rows) if column.is_centered else _find_edges(rows)
    stretches = [list(stretch) for _, stretch in itertools.groupby(rows, key=lambda r: r.size)]
    leadings = {size: _measure_leading([s for s in stretches if s[0].size == size]) for size in {r.size for r in rows}}
    main_leading = leadings[em] or 1.2 * em
    column.leadings = {size: round(leading or main_leading * size / em, 2) for size, leading in leadings.items()}


def _is_centered(rows: list[_Row]) -> bool:
    """Whether lines of different widths stand about one middle, as on a title page. Two that happen to end at one place
    would else pass for the column's edge."""
    if len(rows) < 3:
        return False
    em = Counter(r.size for r in rows).most_common(1)[0][0]
    middles = [(r.left + r.right) / 2 for r in rows]
    middle = statistics.median(middles)
    max_offset = MIN_OFF_CENTER_DIFFERENCE_EM * em / 2
    if sum(abs(x - middle) < max_offset for x in middles) < MIN_CENTERED_LINES_SHARE * len(rows):
        return False
    return all(sum(abs(y - x) < EDGE_TOLERANCE_EM * em for y in places) <= MAX_SAME_EDGE_LINES_SHARE * len(rows)
               for places in ([r.left for r in rows], [r.right for r in rows]) for x in places)


def _find_edges(rows: list[_Row]) -> tuple[float, float]:
    em = Counter(r.size for r in rows).most_common(1)[0][0]
    left, right = _find_edge([r.left for r in rows], -1, em), _find_edge([r.right for r in rows], 1, em)
    if len(rows) < 3 or right - left < 2 * em:
        return min(r.left for r in rows), max(r.right for r in rows)
    return left, right


def _find_edge(places: list[float], outward: int, em: float) -> float:
    """The outermost place where several lines begin or end: most may stand beside a picture. Where no two agree, the
    outermost of all."""
    near_places = [[y for y in places if abs(y - x) < EDGE_TOLERANCE_EM * em] for x in places]
    agreed_places = [(outward * x, n) for x, n in zip(places, near_places)
                     if len(n) >= max(2, MIN_EDGE_LINES_SHARE * len(places))]
    if not agreed_places:
        return outward * max(outward * x for x in places)
    furthest = max(x for x, _ in agreed_places)
    return statistics.median(max((n for x, n in agreed_places if furthest - x < EDGE_TOLERANCE_EM * em), key=len))


def _measure_leading(stretches: list[list[_Row]]) -> float | None:
    """How far lines that follow each other stand apart; None where none do. Taken between lines far from each other,
    and the middle of many pairs, for the first and last line alone may each be measured a little off."""
    steps = [below.y - above.y for stretch in stretches for above, below in zip(stretch, stretch[1:])]
    if not steps:
        return None
    usual_step = statistics.median(steps)
    slopes = [(b.y - a.y) / half_length for stretch in stretches for run in _group_by_leading(stretch, usual_step)
              if (half_length := len(run) // 2) for a, b in zip(run, run[half_length:])]
    return statistics.median(slopes or [usual_step])


def _even_line_steps(column: _Column) -> None:
    """Sets lines that follow each other at their type's leading exactly so far apart, as a whole where they were: the
    first one's measure alone would place the box."""
    for size, stretch in itertools.groupby(column.rows, key=lambda r: r.size):
        leading = column.leadings[size]
        for run in _group_by_leading(list(stretch), leading):
            first_baseline = statistics.median(row.y - n * leading for n, row in enumerate(run))
            for row_idx, row in enumerate(run):
                row.y = first_baseline + row_idx * leading


def _group_by_leading(rows: list[_Row], leading: float) -> list[list[_Row]]:
    """The lines in groups that follow each other at this leading."""
    groups = [rows[:1]]
    for above, below in zip(rows, rows[1:]):
        if abs(below.y - above.y - leading) < MAX_OFF_GRID_LEADINGS * leading:
            groups[-1].append(below)
        else:
            groups.append([below])
    return groups


def _share_edges(columns: list[_Column]) -> None:
    """Columns above each other that nearly share an edge get the same one, that of the longest. So does a column with a
    line that reaches the other's edge: two of its short lines may end at one place by chance, and its full line would
    be squeezed into their width."""
    aligned_columns: list[_Column] = []
    for column in sorted(columns, key=lambda c: -len(c.rows)):
        if len(column.rows) > 1:
            tolerance = SHARED_EDGE_TOLERANCE_EM * column.size
            if not column.is_centered:
                left, right = min(r.left for r in column.rows), max(r.right for r in column.rows)
                if any(abs(c.left - left) < tolerance for c in aligned_columns):
                    column.left = left
                if any(abs(c.right - right) < tolerance for c in aligned_columns):
                    column.right = right
            column.left = next((c.left for c in aligned_columns if abs(c.left - column.left) < tolerance), column.left)
            column.right = next((c.right for c in aligned_columns if abs(c.right - column.right) < tolerance),
                                column.right)
        if len(column.rows) > 2:
            aligned_columns.append(column)


def _split_paragraphs(column: _Column, drop_caps: Container[str]) -> list[_Paragraph]:
    """The column's lines as paragraphs; `drop_caps`: ids of the lines that begin beside one."""
    paragraphs, rows, em, row_idx = [], column.rows, column.size, 0
    from_left = [(r.left - column.left) / em for r in rows]
    from_right = [(column.right - r.right) / em for r in rows]
    while row_idx < len(rows):
        left_gap, right_gap = from_left[row_idx], from_right[row_idx]
        if (len(rows) == 1 or column.is_centered or (left_gap > MIN_INSET_EM and right_gap > MIN_INSET_EM
                               and abs(left_gap - right_gap) < max((left_gap + right_gap) / 4, 1.0))):
            is_off_center = abs(left_gap - right_gap) > MIN_OFF_CENTER_DIFFERENCE_EM  # as beside a picture
            paragraphs.append(_Paragraph("center", [rows[row_idx]], hung_line_count=int(is_off_center),
                                         hang_width=(left_gap - right_gap) * em if is_off_center else 0.0))
            row_idx += 1
            continue
        # lines that begin and end at the same places are a block, as beside a picture; the upper one may be indented
        is_in_block = any(0 <= n and n + 1 < len(rows) and max(from_right[n:n + 2]) < MAX_FULL_LINE_GAP_EM
                          and -EDGE_TOLERANCE_EM < from_left[n] - from_left[n + 1] < 2 * MIN_INSET_EM
                          for n in (row_idx - 1, row_idx))
        if (right_gap < MAX_FULL_LINE_GAP_EM and not is_in_block
            and left_gap > MIN_SET_RIGHT_INDENT_SHARE * (column.right - column.left) / em):
            paragraphs.append(_Paragraph("right", [rows[row_idx]]))
            row_idx += 1
            continue
        hung = row_idx
        # a line that begins left of those beside a drop cap or a picture stands above it
        stands_above = (row_idx + 1 < len(rows) and from_left[row_idx + 1] - left_gap > MAX_FULL_LINE_GAP_EM
                        and rows[row_idx].line.id not in drop_caps)
        while (not stands_above and hung < len(rows) and from_left[hung] > MIN_INSET_EM
               and (from_right[hung] < MAX_FULL_LINE_GAP_EM or hung > row_idx)):
            gap_above = from_left[hung - 1]
            if (hung - row_idx > 1 and abs(from_left[hung] - gap_above) >= max(MAX_FULL_LINE_GAP_EM,
                                                                               MAX_HANG_DIFFERENCE_SHARE * gap_above)):
                break
            hung += 1
        end_idx = row_idx
        while (
            end_idx + 1 < len(rows)
            and from_right[end_idx] < MAX_FULL_LINE_GAP_EM
            and rows[end_idx + 1].size == rows[end_idx].size
            and _is_on_grid(rows, row_idx, end_idx + 1, column.leadings[rows[row_idx].size])
            and (-MIN_INSET_EM < from_left[end_idx + 1] < EDGE_TOLERANCE_EM
                 or end_idx + 1 < hung and not _is_indented(from_left[end_idx:end_idx + 3]))
        ):
            end_idx += 1
        paragraph_rows, hung = rows[row_idx:end_idx + 1], min(hung, end_idx + 1) - row_idx
        hang_width = statistics.median(r.left for r in paragraph_rows[1:hung]) - column.left if hung > 1 else 0.0
        indent = paragraph_rows[0].left - column.left - hang_width
        aligned_count = sum(abs(x - from_left[row_idx]) < EDGE_TOLERANCE_EM for x in from_left)
        if ((not -MAX_FULL_LINE_GAP_EM < indent / em < 2 * MIN_INSET_EM)
            if hung > 1 else indent < EDGE_TOLERANCE_EM * em and aligned_count < 2
            and not _begins_outside(paragraph_rows[0], -indent)):
            indent = 0.0  # where a letter was measured, not where the line begins
        paragraphs.append(_Paragraph("text", paragraph_rows, indent, hang_width, hung if hung > 1 else 0,
                                     from_right[end_idx] < MAX_FULL_LINE_GAP_EM))
        row_idx = end_idx + 1
    return paragraphs


def _is_on_grid(rows: list[_Row], first_idx: int, row_idx: int, leading: float) -> bool:
    """Whether a line stands where the leading puts it in the paragraph that begins with `first_idx`. A line measured
    off its place does when the next one is back in its own: small steps would else add up."""
    drifts = [abs(rows[n].y - rows[first_idx].y - (n - first_idx) * leading) / leading
              for n in range(row_idx, min(row_idx + 2, len(rows)))]
    return drifts[0] < MAX_DRIFT_LEADINGS or (len(drifts) > 1 and drifts[0] < MAX_ODD_LINE_DRIFT_LEADINGS
                                              and drifts[1] < MAX_DRIFT_LEADINGS)


def _is_indented(from_left: list[float]) -> bool:
    """Whether the second of three lines beside a picture (em from the edge) begins a paragraph: set in between two."""
    return (len(from_left) == 3 and abs(from_left[2] - from_left[0]) < EDGE_TOLERANCE_EM
            and from_left[1] - max(from_left[0], from_left[2]) > MAX_FULL_LINE_GAP_EM)


def _begins_outside(row: _Row, distance: float) -> bool:
    """Whether a line is printed so far (bp) left of its column, and not dirt taken for part of its first word: that
    would be too wide for its letters."""
    if row.first_word_letters is None or distance < MAX_FULL_LINE_GAP_EM * row.size:
        return False
    return row.first_word_letters > row.first_word_right - row.left - distance / 2


def _measure_word_space(column: _Column) -> float:
    """The space between words where no line had to be filled, in em: verse is often set wider than other text."""
    loose_rows = [row for p in column.paragraphs for n, row in enumerate(p.rows)
                  if p.kind != "text" or (n == len(p.rows) - 1 and not p.full)]
    spaces = [(row.right - row.left - row.letters) / (len(row.words) - 1) / row.size
              for row in loose_rows if row.letters and len(row.words) > 2]
    spaces = [s for s in spaces if MIN_WORD_SPACE_EM < s < MIN_WIDE_GAP_EM]
    if len(spaces) < MIN_LINES_FOR_WORD_SPACE or abs(statistics.median(spaces) - WORD_SPACE_EM) < 0.04:
        return WORD_SPACE_EM
    return round(statistics.median(spaces), 2)


def _find_own_size(word: Word, styles: dict[str, TextStyle]) -> float | None:
    style = styles.get(split_style_runs(word)[0].style_id or "")
    return style.size_pt if style else None


def _choose_character(glyph: Glyph) -> str:
    """The character of its font that a letter is set with: a second shape's is a private one."""
    text = unicodedata.normalize("NFC", glyph.text)
    return (glyph.variant and to_alternate_character(text)) or text


def _fit_width_ratio(steps: list[_LetterStep], size: float) -> float:
    """How many times as wide as in their font the letters of a line are that take more room: 1 where they are only set
    apart. A wide cut widens an M more than an I; letterspacing adds the same to both."""
    measured_em, font_em = np.array([(step.measured / size, step.em) for step in steps]).T
    width_ratio = float(np.median(measured_em / np.maximum(font_em, MIN_LETTER_ADVANCE_EM)))
    if width_ratio <= STRETCHED_WIDTH_RATIOS[1]:
        return 1.0
    misfits = [float(np.mean(np.minimum(np.abs(measured_em - expected_em), MAX_STEP_MISFIT_EM)))
               for expected_em in (font_em * width_ratio, font_em + np.median(measured_em - font_em))]
    return width_ratio if misfits[0] < misfits[1] else 1.0


def _measure_letterspacings(steps_by_word: list[list[_LetterStep]], sizes: list[float],
                            is_in_capitals: bool) -> list[float]:
    """How much farther apart than in their font the letters of each word of a line were set, in em. `sizes` are the
    words' type sizes. Punctuation does not tell: many printers left it close to the word."""
    gaps_by_word = [[step.measured / size - step.em for step in steps if step.is_between_letters]
                    for steps, size in zip(steps_by_word, sizes)]
    line_gaps = [gap for gaps in gaps_by_word for gap in gaps]
    if len(line_gaps) >= MIN_STEPS_FOR_LETTERSPACING:
        letterspacing = statistics.median(line_gaps)
        # a heading in capitals, which are of many widths, never measures evenly
        if (MIN_LINE_LETTERSPACING_EM <= letterspacing <= MAX_LETTERSPACING_EM
            and (is_in_capitals or _is_even(line_gaps, letterspacing))):
            return [letterspacing] * len(sizes)
    letterspacings = [_find_word_letterspacing(gaps) for gaps in gaps_by_word]
    # two letters alone tell little, but beside a spaced word they are spaced when they stand as far apart
    return [next((neighbor for neighbor in (*letterspacings[max(word_idx - 1, 0):word_idx],
                                            *letterspacings[word_idx + 1:word_idx + 2])
                  if neighbor and abs(gaps[0] - neighbor) <= _get_unevenness_limit(neighbor)), 0.0)
            if 1 <= len(gaps) < MIN_STEPS_IN_SPACED_WORD else letterspacing
            for word_idx, (gaps, letterspacing) in enumerate(zip(gaps_by_word, letterspacings))]


def _find_word_letterspacing(gaps: list[float]) -> float:
    """The em by which a word's letters were set apart that stand `gaps` farther from each other than in their font: 0
    where that is little, or where they do not all stand apart."""
    if len(gaps) < MIN_STEPS_IN_SPACED_WORD:
        return 0.0
    letterspacing = statistics.median(gaps)
    if not MIN_WORD_LETTERSPACING_EM <= letterspacing <= MAX_LETTERSPACING_EM:
        return 0.0
    close_count = sum(gap <= MAX_CLOSE_STEP_EM for gap in gaps)
    is_apart_throughout = (len(gaps) >= MIN_STEPS_OF_UNEVEN_WORD and max(gaps) <= MAX_SPACED_STEP_EM
                           and close_count < MAX_CLOSE_STEPS_SHARE * len(gaps))
    return letterspacing if is_apart_throughout or _is_even(gaps, letterspacing) else 0.0


def _is_even(gaps: list[float], letterspacing: float) -> bool:
    even_count = sum(abs(gap - letterspacing) <= _get_unevenness_limit(letterspacing) for gap in gaps)
    return even_count >= MIN_EVEN_STEPS_SHARE * len(gaps)


def _get_unevenness_limit(letterspacing: float) -> float:
    return max(MAX_UNEVENNESS_EM, MAX_UNEVENNESS_SHARE * letterspacing)


def _measure_reach(rows: list[_Row]) -> tuple[float, float]:
    """How far a column's lines reach to either side, but for a tenth of them: a title over both columns, which begins
    the first, or a line cut wrongly would make it as wide as the page, and it would take the other's lines."""
    outlier_count = len(rows) // 10
    return sorted(r.left for r in rows)[outlier_count], sorted(r.right for r in rows)[-1 - outlier_count]
