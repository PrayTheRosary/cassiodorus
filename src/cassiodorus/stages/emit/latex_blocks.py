"""Blocks of text as LaTeX boxes.

The rebuilt fonts carry the book's letters, their spacing, kerning and ligatures, so LaTeX can set its text as the
printer did: a column of lines is one box (\\cebox) with its measured place and width, a type size and a leading. Inside
it stands plain text in paragraphs, with the book's own line breaks (\\cebr); TeX justifies the lines between the edges
of the box. No letter, word or line has a place of its own.

- `type_sizes`: how large each line's type is. The widths of its words tell this better than the height of its letters
  does, and lines of about one size are of one type, in the whole book.
- `text_blocks`: the lines of a page as columns, each with the edges that most of its lines keep. How a line stands
  between them says what it is: justified, the last of a paragraph, indented, beside a drop cap, centered, set right.
- A gap much wider than the others of its line is a \\hfill or \\hspace, one about twice as wide a double space
  (\\cegap), as many printers put after a sentence. Letterspaced words have a wider face of their
  font (Faces), capitals in a narrow or wide cut are scaled (words.widened).
- A line that does not fit even with narrow word spaces, or whose font was not rebuilt, is scaled to its width
  (\\cefit).
"""

from __future__ import annotations

import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from cassiodorus.shared.model import (FURNITURE, TEXT_REGIONS, Book, Direction, Glyph, Line, Page, Region, TextStyle,
                                      Word)
from cassiodorus.shared.model import alternate, ink_baseline
from cassiodorus.shared.text.writing_systems import script_info
from .latex_fonts import LINES_APART, STEP
from .style_runs import style_runs
from .latex_words import (FontCommands, bp, inked, language, line_sizes, metrics, one_style, run_font, run_tex, set_text,
                          tex_escape, widened, word_fonts, word_tex)

TOLD = 4.0  # em of letters that a line needs for their width to tell its size...
NEAR = 0.08  # ...and by how much of it that may differ from the size its letters' height tells
ONE_TYPE = 0.06  # share by which sizes differ at most in lines of one type
SCALED, SCALE_LINES = 0.01, 5  # share by which a page's type differs to be scaled as a whole, and the lines that tell
PEAK = 0.015  # share within which the lines that agree on a type's size are counted
SPACE, LEAST_SPACE = 0.3, 0.13  # em between words, and at least in a full line
SPACED, SPACED_LETTERS = 0.03, 6  # em by which a line's letters stand apart to be letterspaced, and how many tell...
NARROW = 1.06  # times its printed width that a line by itself is wide in its font when it is a narrow cut of it
SPACED_WORD, WORD_LETTERS = 0.07, 4  # ...and those of a word in a line that is not
EDGE = 0.35  # em within which lines begin or end at one edge...
OFF_GRID = 0.12  # leadings by which a line may miss its place in its column by chance
ALIGNED = 0.2  # em by which two columns may miss a common edge by chance
AGREED = 0.1  # ...and the share of a column's lines, two at least, that show where it is
FULL = 0.6  # em from the right edge within which a line is full
HUNG = 0.3  # share of their distance from the edge by which lines beside a drop cap or a picture differ at most
INSET = 0.8  # em from an edge from which a line keeps clear of it
SET_RIGHT = 0.45  # share of the width from which on a line that ends at the right edge is set right
STEP_LEAST, STEP_MOST = 0.5, 2.6  # font sizes from a line to the next of its column
ROUNDED = 0.1  # bp less than its room for a scaled line
ASIDE = 3.0  # em by which a line may stand out of its column's edges
UNEVEN = 1.3  # times the leading, or less than its share, from line to line where a new paragraph begins
SHIFTED = 0.1  # em by which a paragraph stands off its box's leading to be moved
CLOSE, CLOSE_LINES = 1.0, 20  # em between columns that stand close, and the lines of them that a book needs to have
CLOSE_PAGES = 100  # pages looked at for them
JOINED, SMALLEST = 1.03, 0.5  # how much larger than needed the fonts' nominal size is, and its least share of the true
WIDE_GAP, WIDER = 1.2, 3.0  # em, and times the line's usual one, from which on a gap between words is wide...
LOOSE_LINES = 4  # lines not justified that a column needs to tell how far their words stand apart
PARTED = 0.25  # em more than the usual space from which on words are parted in a line that is not justified
SENTENCE_ENDS = ".:;!?\"')»«”“’—–-"
AFTER_SENTENCE, LEAST_GAP = 1.6, 0.2  # ...and from which on it is a double space after a sentence; em of a usual one

MACROS = [
    f"\\newcommand\\cewordspace{{{SPACE}}}\\newcommand\\cespace[1]{{\\renewcommand\\cewordspace{{#1}}}}",
    # \cesize{size}{leading}: type of this size (bp); its word spaces stretch and shrink as lines need
    "\\newcommand\\cesize[2]{\\fontsize{#1bp}{#2bp}\\selectfont"
    "\\spaceskip=\\cewordspace\\dimexpr#1bp\\relax plus 3\\dimexpr#1bp\\relax"
    f" minus\\dimexpr\\cewordspace\\dimexpr#1bp\\relax-{LEAST_SPACE}\\dimexpr#1bp\\relax\\relax}}",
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
    spacing: float = 0.0  # em by which its letters stand apart
    wide: float = 1.0  # times as wide as their font has them


@dataclass
class _Paragraph:
    kind: str  # "text", "center" or "right"
    rows: list[_Row]
    indent: float = 0.0  # bp, of its first line
    hang: float = 0.0  # bp that its first `hung` lines keep clear at their left
    hung: int = 0
    full: bool = False  # whether its last line is


@dataclass
class _Column:
    rows: list[_Row]
    left: float = 0.0
    right: float = 0.0
    size: float = 0.0
    leading: float = 0.0  # bp from line to line
    space: float = SPACE  # em between words in lines that are not justified
    paragraphs: list[_Paragraph] = field(default_factory=list)


def _char(glyph: Glyph) -> str:
    """The character of its font that a letter is set with: a second shape's is a private one."""
    text = unicodedata.normalize("NFC", glyph.text)
    return (glyph.variant and alternate(text)) or text


def _steps(word: Word, dpi: float, font_cmds: FontCommands) -> list[tuple[float, float]]:
    """How far each letter of a word stands from the one before: measured (bp), and in its font (em). Empty where stage
    4 did not measure it."""
    path, _ = word_fonts(word, font_cmds)
    if not path or not one_style(word) or "".join(g.text for g in word.glyphs) != word.text:
        return []
    font, out = metrics(path), []
    for first, second in zip(word.glyphs, word.glyphs[1:]):
        if first.origin is not None and second.origin is not None:
            a, b = _char(first), _char(second)
            out.append((bp(second.origin - first.origin, dpi), font.advance(a + b) - font.advance(b)))
    return out


def _own_size(word: Word, styles: dict[str, TextStyle]) -> float | None:
    style = styles.get(style_runs(word)[0].style_id or "")
    return style.size_pt if style else None


def _of_one_type(sizes: np.ndarray) -> np.ndarray:
    """The sizes, those of about one size made the same: the one that most lines agree on, then the next."""
    out, left = sizes.copy(), np.ones(len(sizes), bool)
    order = np.sort(sizes)
    while left.any():
        rest = order if left.all() else np.sort(sizes[left])
        count = np.searchsorted(rest, rest * (1 + PEAK), "right") - np.searchsorted(rest, rest * (1 - PEAK))
        peak = rest[count.argmax()]
        one = left & (np.abs(sizes / peak - 1) <= ONE_TYPE)
        out[one] = round(float(np.median(sizes[left & (np.abs(sizes / peak - 1) <= PEAK)])), 2)
        left &= ~one
    return out


def type_sizes(book: Book, font_cmds: FontCommands, styles: dict[str, TextStyle]) -> dict[tuple[int, str], float]:
    """The type size of every line of text (bp), by page index and line. A page that was photographed from nearer or
    farther than the others has larger or smaller type, all of it by the same share."""
    keys, sizes, telling = [], [], []
    for page in book.pages:
        for region in page.regions:
            if region.type not in TEXT_REGIONS or not region.lines or region.fallback_image is not None:
                continue
            by_height = line_sizes(region, page.dpi, font_cmds)
            for line in region.lines:
                size = by_height[line.id]
                steps = [s for w in line.words if not _own_size(w, styles) for s in _steps(w, page.dpi, font_cmds)]
                em = sum(s[1] for s in steps)
                if em >= TOLD and abs((told := sum(s[0] for s in steps) / em) / size - 1) <= NEAR:
                    size = told
                telling.append(size if em >= TOLD else np.nan)
                keys.append((page.index, line.id))
                sizes.append(size)
    if not sizes:
        return {}
    pages, found, scale = np.array([index for index, _ in keys]), np.array(sizes), np.ones(len(sizes))
    ratios = np.array(telling) / _of_one_type(found)
    for index in np.unique(pages):
        known = ratios[(pages == index) & ~np.isnan(ratios)]
        if len(known) >= SCALE_LINES and abs(np.median(known) - 1) > SCALED:
            scale[pages == index] = np.median(known)
    return dict(zip(keys, np.round(_of_one_type(found / scale) * scale, 2).tolist()))


def _apart(steps: list[tuple[float, float]], size: float) -> float:
    """How much farther apart than in their font letters stand, in em."""
    return statistics.median(measured / size - em for measured, em in steps) if steps else 0.0


def _row(page: Page, line: Line, size: float, font_cmds: FontCommands, styles: dict[str, TextStyle]) -> _Row | None:
    words = sorted((w for w in line.words if w.text), key=lambda w: w.box.x)
    if not words:
        return None
    dpi, base = page.dpi, ink_baseline(line)
    feet = [g.baseline for w in words for g in w.glyphs if g.baseline is not None]
    y = statistics.median(feet) if feet else base.y_at(line.box.x + line.box.w / 2) if base else line.box.bottom
    origin = words[0].glyphs[0].origin if words[0].glyphs else None
    first = words[0].box
    left = first.x if origin is None or origin > first.right else origin  # its box may hold dirt or part of a picture
    row = _Row(line, words, bp(left, dpi), bp(words[-1].box.right, dpi), bp(y, dpi), size)
    row.wide = widened(line, size, dpi, font_cmds)
    if row.wide == 1.0:
        steps = [s for w in words if not _own_size(w, styles) for s in _steps(w, dpi, font_cmds)]
        spacing = _apart(steps, size) if len(steps) >= SPACED_LETTERS else 0.0
        row.spacing = spacing if spacing >= SPACED else 0.0
    elif path := word_fonts(words[0], font_cmds)[0]:  # their origins are those of letters as wide as the font's
        row.left = bp(first.x, dpi) - metrics(path).left(words[0].text) * size * row.wide
    paths = [word_fonts(w, font_cmds)[0] for w in words]
    if all(paths):
        texts = ["".join(map(_char, w.glyphs)) if w.glyphs else w.text for w in words]
        ems = [metrics(path).advance(text) + row.spacing * len(text) for path, text in zip(paths, texts)]
        row.letters = row.wide * sum(em * (_own_size(w, styles) or size) for em, w in zip(ems, words))
    return row


def _edge(places: list[float], outer: int, em: float) -> float:
    """The outermost place where several lines begin or end: most may stand beside a picture. Where no two agree, the
    outermost of all."""
    near = [[y for y in places if abs(y - x) < EDGE * em] for x in places]
    agreed = [(outer * x, n) for x, n in zip(places, near) if len(n) >= max(2, AGREED * len(places))]
    if not agreed:
        return outer * max(outer * x for x in places)
    furthest = max(x for x, _ in agreed)
    return statistics.median(max((n for x, n in agreed if furthest - x < EDGE * em), key=len))


def _reach(rows: list[_Row]) -> tuple[float, float]:
    """How far a column's lines reach to either side, but for a tenth of them: a title over both columns, which begins
    the first, or a line cut wrongly would make it as wide as the page, and it would take the other's lines."""
    odd = len(rows) // 10
    return sorted(r.left for r in rows)[odd], sorted(r.right for r in rows)[-1 - odd]


def _columns(rows: list[tuple[_Row, bool]]) -> list[_Column]:
    """The lines (each with whether it is the page's furniture) as columns, in the order they are read."""
    columns: list[tuple[_Column, bool]] = []
    for row, furniture in rows:
        best, most = None, 0.0
        for column, of_page in columns[-4:]:
            above = column.rows[-1]
            left, right = _reach(column.rows)
            large, em = max(row.size, above.size), column.rows[0].size
            if furniture or of_page or not STEP_LEAST * large < row.y - above.y < STEP_MOST * large:
                continue
            if row.left < left - ASIDE * em or row.right > right + ASIDE * em:
                continue
            if (over := min(row.right, right) - max(row.left, left)) > most:
                best, most = column, over
        if best is None:
            columns.append((_Column([row]), furniture))
        else:
            best.rows.append(row)
    return [column for column, _ in columns]


def _runs(rows: list[_Row], leading: float) -> list[list[_Row]]:
    """The lines in groups that follow each other at this leading."""
    out = [rows[:1]]
    for above, below in zip(rows, rows[1:]):
        if abs(below.y - above.y - leading) < OFF_GRID * leading:
            out[-1].append(below)
        else:
            out.append([below])
    return out


def _leading(rows: list[_Row], other: float) -> float:
    """How far the lines stand apart; `other` for a single line. Taken between lines far from each other, and the middle
    of many pairs, for the first and last line alone may each be measured a little off."""
    steps = [below.y - above.y for above, below in zip(rows, rows[1:])]
    if not steps:
        return round(other, 2)
    usual = statistics.median(steps)
    slopes = [(b.y - a.y) / half for run in _runs(rows, usual) if (half := len(run) // 2)
              for a, b in zip(run, run[half:])]
    return round(statistics.median(slopes or [usual]), 2)


def _measure(column: _Column) -> None:
    """The column's edges, type size and leading."""
    rows = column.rows
    column.size = em = Counter(r.size for r in rows).most_common(1)[0][0]
    column.left, column.right = _edge([r.left for r in rows], -1, em), _edge([r.right for r in rows], 1, em)
    if len(rows) < 3 or column.right - column.left < 2 * em:
        column.left, column.right = min(r.left for r in rows), max(r.right for r in rows)
    column.leading = _leading(rows, 1.2 * em)


def _even_steps(column: _Column) -> None:
    """Sets lines that follow each other at the column's leading exactly so far apart, as a whole where they were: the
    first one's measure alone would place the box."""
    for run in _runs(column.rows, column.leading):
        top = statistics.median(row.y - n * column.leading for n, row in enumerate(run))
        for n, row in enumerate(run):
            row.y = top + n * column.leading


def _share_edges(columns: list[_Column]) -> None:
    """Columns above each other that nearly share an edge get the same one, that of the longest."""
    done: list[_Column] = []
    for column in sorted(columns, key=lambda c: -len(c.rows)):
        if len(column.rows) > 1:
            near = ALIGNED * column.size
            column.left = next((c.left for c in done if abs(c.left - column.left) < near), column.left)
            column.right = next((c.right for c in done if abs(c.right - column.right) < near), column.right)
        if len(column.rows) > 2:
            done.append(column)


def _paragraphs(column: _Column) -> list[_Paragraph]:
    out, rows, em, i = [], column.rows, column.size, 0
    from_left = [(r.left - column.left) / em for r in rows]
    from_right = [(column.right - r.right) / em for r in rows]
    while i < len(rows):
        a, z = from_left[i], from_right[i]
        if len(rows) == 1 or (a > INSET and z > INSET and abs(a - z) < max((a + z) / 4, 1.0)):
            out.append(_Paragraph("center", [rows[i]]))
            i += 1
            continue
        if z < FULL and a > SET_RIGHT * (column.right - column.left) / em:
            out.append(_Paragraph("right", [rows[i]]))
            i += 1
            continue
        hung = i
        while hung < len(rows) and from_left[hung] > INSET and (from_right[hung] < FULL or hung > i):
            above = from_left[hung - 1]
            if hung - i > 1 and abs(from_left[hung] - above) >= max(FULL, HUNG * above):
                break
            hung += 1
        end, usual = i, (column.leading, column.leading * rows[i].size / em)
        while end + 1 < len(rows) and from_right[end] < FULL and rows[end + 1].size == rows[end].size \
                and min(usual) / UNEVEN < rows[end + 1].y - rows[end].y < UNEVEN * max(usual) \
                and (-INSET < from_left[end + 1] < EDGE or end + 1 < hung):
            end += 1
        lines, hung = rows[i:end + 1], min(hung, end + 1) - i
        hang = statistics.median(r.left for r in lines[1:hung]) - column.left if hung > 1 else 0.0
        indent = lines[0].left - column.left - hang
        alike = sum(abs(x - from_left[i]) < EDGE for x in from_left)
        if (not -FULL < indent / em < 2 * INSET) if hung > 1 else indent < EDGE * em and alike < 2:
            indent = 0.0  # where a letter was measured, not where the line begins
        out.append(_Paragraph("text", lines, indent, hang, hung if hung > 1 else 0, from_right[end] < FULL))
        i = end + 1
    return out


def _word_space(column: _Column) -> float:
    """The space between words where no line had to be filled, in em: verse is often set wider than other text."""
    loose = [row for p in column.paragraphs for n, row in enumerate(p.rows)
             if p.kind != "text" or (n == len(p.rows) - 1 and not p.full)]
    spaces = [(row.right - row.left - row.letters) / (len(row.words) - 1) / row.size
              for row in loose if row.letters and len(row.words) > 2]
    spaces = [s for s in spaces if LEAST_SPACE < s < WIDE_GAP]
    if len(spaces) < LOOSE_LINES or abs(statistics.median(spaces) - SPACE) < 0.04:
        return SPACE
    return round(statistics.median(spaces), 2)


def _word_parts(word: Word, row: _Row, base: str, font_cmds: FontCommands, styles: dict[str, TextStyle],
                dpi: float) -> list[tuple[tuple, str | None, str]]:
    """A word's text by font, size, language and direction, and ink."""
    script = script_info(word.script).direction if word.script else Direction.LTR
    if not one_style(word) or script != Direction.LTR or "".join(g.text for g in word.glyphs) != word.text:
        return [((), None, word_tex(word, font_cmds, styles))]
    cmd, own, spacing = run_font(word, style_runs(word)[0].style_id, font_cmds), _own_size(word, styles), row.spacing
    if not spacing and row.wide == 1.0 and len(word.text) >= WORD_LETTERS:
        apart = _apart(_steps(word, dpi, font_cmds), own or row.size)
        spacing = apart if apart >= SPACED_WORD else 0.0
    path, face = font_cmds.get("@" + cmd, ""), font_cmds.spaced(cmd, round(spacing / STEP))
    key = ("" if face == base else face, own if own and abs(own / row.size - 1) > 0.02 else None, language(word),
           Direction.LTR)
    parts: list[tuple[tuple, str | None, str]] = []
    for glyph in word.glyphs:
        char, ink = _char(glyph), glyph.ink or word.ink
        char = font_cmds.faces.letter(path, char) if char != unicodedata.normalize("NFC", glyph.text) else char
        if parts and parts[-1][1] == ink:
            parts[-1] = (key, ink, parts[-1][2] + char)
        else:
            parts.append((key, ink, char))
    private = font_cmds.faces.folder is not None and any("\ue000" <= c <= "\uf8ff" for *_, text in parts for c in text)
    return [(key, ink, tex_escape(text) if private else set_text(text, cmd, font_cmds)) for key, ink, text in parts]


def _gaps(row: _Row, dpi: float, filled: bool, space: float, font_cmds: FontCommands) -> list[str]:
    """What stands between the row's words: a space, or a wide gap."""
    gaps = [bp(b.box.x - a.box.right, dpi) for a, b in zip(row.words, row.words[1:])]
    if not gaps:
        return []
    if not filled and row.letters is not None:  # syllables under the notes of a chant stand where their notes do
        fonts = [metrics(word_fonts(w, font_cmds)[0]) for w in row.words]
        beside = [(a.right(v.text) + b.left(w.text)) * row.size * row.wide
                  for a, b, v, w in zip(fonts, fonts[1:], row.words, row.words[1:])]
        wide = [gap - paper for gap, paper in zip(gaps, beside)]
        if any(gap > (space + PARTED) * row.size for gap in wide):
            return [f"\\hspace{{{gap / row.wide:.1f}bp}}" if gap > (space + PARTED) * row.size else " " for gap in wide]
        return [" "] * len(gaps)
    usual = max(float(np.quantile(gaps, 0.25)), LEAST_GAP * row.size) if len(gaps) > 2 else SPACE * row.size
    wide = [g > max(WIDE_GAP * row.size, WIDER * usual) for g in gaps]
    if filled and all(wide):  # few words in a justified line
        return [" "] * len(gaps)
    spaces = ["\\cegap " if len(gaps) > 2 and gap > AFTER_SENTENCE * usual and word.text[-1] in SENTENCE_ENDS else " "
              for word, gap in zip(row.words, gaps)]
    if filled and sum(wide) == 1:
        return ["\\hfill " if w else space for w, space in zip(wide, spaces)]
    return [f"\\hspace{{{g / row.wide:.1f}bp}}" if w else space for g, w, space in zip(gaps, wide, spaces)]


def _row_tex(row: _Row, room: float, filled: bool, space: float, base: str, font_cmds: FontCommands,
             styles: dict[str, TextStyle], dpi: float) -> str:
    """A line's text, scaled to its width where it would not fit."""
    out, current, text = "", None, ""

    def close() -> None:
        nonlocal out, text
        if current and text:
            key, ink = current
            out += inked(ink, run_tex(key, text, Direction.LTR) if key else text)
        text = ""

    gaps = _gaps(row, dpi, filled, space, font_cmds)
    spaces = len(gaps) + sum(gap.startswith("\\cegap") for gap in gaps)
    for word, gap in zip(row.words, ["", *gaps]):
        for n, (key, ink, piece) in enumerate(_word_parts(word, row, base, font_cmds, styles, dpi)):
            before = gap if n == 0 else ""
            if (key, ink) != current or before.startswith("\\"):
                close()
                out, current, text = out + before, (key, ink), piece
            else:
                text += before + piece
    close()
    if row.wide != 1.0:
        out = f"\\scalebox{{{row.wide:.3f}}}[1]{{{out}}}"
    if row.letters is None:  # in a font whose widths are not the book's
        return f"\\cefit{{{max(row.right - row.left, 0.5):.1f}}}{{{out}}}"
    if not filled and row.letters + spaces * space * row.size > (row.right - row.left) * NARROW:
        return f"\\cefit{{{row.right - row.left:.1f}}}{{{out}}}"
    if filled and row.letters + spaces * LEAST_SPACE * row.size > room:
        return f"\\cefit{{{room - ROUNDED:.1f}}}{{{out}}}"
    return out


def _column_tex(page: Page, column: _Column, drops: dict[str, tuple[float, float, str]], font_cmds: FontCommands,
                styles: dict[str, TextStyle]) -> str:
    """The \\put of a column's box. drops: the drop caps by the line they stand beside: page x and baseline (bp), and
    the letter; those that are set with it are taken out."""
    width, size, leading = column.right - column.left, column.size, column.leading
    fonts = Counter(run_font(w, style_runs(w)[0].style_id, font_cmds) for r in column.rows for w in r.words)
    base, parts, y = fonts.most_common(1)[0][0], [], 0.0  # the baseline of the last line set
    for paragraph in column.paragraphs:
        rows = paragraph.rows
        apart = leading if rows[0].size == size else _leading(rows, leading * rows[0].size / size)
        off = rows[0].y - y - apart
        if not parts:
            y = rows[0].y - apart
        elif abs(off) > SHIFTED * size:
            parts.append(f"\\vskip{off:.1f}bp")
            y += off
        texts = []
        for n, row in enumerate(rows):
            room = width - (paragraph.hang if n < paragraph.hung else 0.0) - (paragraph.indent if n == 0 else 0.0)
            filled = paragraph.kind == "text" and (n < len(rows) - 1 or paragraph.full)
            texts.append(_row_tex(row, room, filled, column.space, base, font_cmds, styles, page.dpi))
        text = "\\cebr\n".join(texts)
        if rows[0].size != size:
            text = f"\\cesize{{{rows[0].size:.2f}}}{{{apart:.2f}}}{text}"
        if paragraph.kind != "text":
            text = f"{{{'\\centering' if paragraph.kind == 'center' else '\\raggedleft'} {text}\\par}}"
        else:
            before = f"\\cehang{{{paragraph.hang:.1f}}}{{{paragraph.hung}}}" if paragraph.hung else ""
            if drop := drops.pop(rows[0].line.id, None):
                x, foot, letter = drop
                before += f"\\cedrop{{{x - column.left - paragraph.hang:.1f}}}{{{foot - rows[0].y:.1f}}}{{{letter}}}"
            if abs(paragraph.indent) > 0.05:
                before += f"\\ceindent{{{paragraph.indent:.1f}}}"
            text = before + text + ("\\cefull" if paragraph.full else "\\par")
            text = f"{{{text}}}" if rows[0].size != size else text
        parts.append(text)
        y += apart * len(rows)
    height = bp(page.height, page.dpi)
    # the font before its size: LuaLaTeX loads the font that is current at every new size, and FreeSerif takes 10 MB
    space = f"\\cespace{{{column.space:.2f}}}" if column.space != SPACE else ""
    return (f"\\put({column.left:.2f},{height - column.rows[0].y:.2f}){{{base}{space}"
            f"\\cebox{{{width:.1f}}}{{{size:.2f}}}{{{leading:.2f}}}{{%\n" + "\n".join(parts) + "}}")


def line_text(page: Page, line: Line, size: float, font_cmds: FontCommands,
              styles: dict[str, TextStyle]) -> tuple[float, float, str] | None:
    """A line by itself, such as a table's entry: where it begins (bp), its baseline's page y (px), and its TeX."""
    row = _row(page, line, size, font_cmds, styles)
    if row is None:
        return None
    base = run_font(row.words[0], style_runs(row.words[0])[0].style_id, font_cmds)
    text = _row_tex(row, row.right - row.left, False, SPACE, base, font_cmds, styles, page.dpi)
    return row.left, row.y * page.dpi / 72, f"{base}\\cesize{{{size:.2f}}}{{{size * 1.2:.2f}}}{text}"


def _page_columns(page: Page, regions: list[Region], sizes: dict[tuple[int, str], float], font_cmds: FontCommands,
                  styles: dict[str, TextStyle]) -> list[_Column]:
    rows = [(row, region.type in FURNITURE) for region in regions for line in region.lines
            if (row := _row(page, line, sizes[page.index, line.id], font_cmds, styles))]
    columns = _columns(rows)
    for column in columns:
        _measure(column)
        _even_steps(column)
    _share_edges(columns)
    for column in columns:
        column.paragraphs = _paragraphs(column)
        column.space = _word_space(column)
    return columns


def nominal_size(book: Book, sizes: dict[tuple[int, str], float], font_cmds: FontCommands,
                 styles: dict[str, TextStyle]) -> float:
    """The share of its true size that the rebuilt fonts' nominal one gets (Faces): 1 unless the book's columns stand so
    close together that readers of the PDF would take their words for neighbours."""
    gaps, leadings = [], []
    for page in book.pages[::max(len(book.pages) // CLOSE_PAGES, 1)]:
        regions = [r for r in page.regions if r.type in TEXT_REGIONS and r.type not in FURNITURE and r.table is None
                   and r.fallback_image is None]
        columns = [c for c in _page_columns(page, regions, sizes, font_cmds, styles) if len(c.rows) > 2]
        for column in columns:
            top, bottom = column.rows[0].y, column.rows[-1].y
            beside = [c.left - column.right for c in columns if c.left > (column.left + column.right) / 2
                      and c.rows[0].y < bottom and c.rows[-1].y > top]
            if beside:
                gaps += [min(beside) / column.size] * len(column.rows)
                leadings += [column.leading / column.size] * len(column.rows)
    if len(gaps) < CLOSE_LINES or statistics.median(gaps) >= CLOSE:
        return 1.0
    return min(max(JOINED * statistics.median(leadings) / LINES_APART, SMALLEST), 1.0)


def text_blocks(page: Page, regions: list[Region], sizes: dict[tuple[int, str], float],
                drops: dict[str, tuple[float, float, str]], font_cmds: FontCommands,
                styles: dict[str, TextStyle]) -> list[str]:
    """The regions' text as boxes on the page, in reading order."""
    return [_column_tex(page, column, drops, font_cmds, styles)
            for column in _page_columns(page, regions, sizes, font_cmds, styles)]
