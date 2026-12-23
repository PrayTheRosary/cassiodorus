"""Page-for-page LuaLaTeX: every scanned page becomes one PDF page of the same size.

Each text line is placed at its measured baseline, and each word at its measured left edge, scaled
horizontally to its measured width, so words stand where they stand in the scan and the text stays
selectable. The font size comes from the x-height of the letters, one size per block (see _line_sizes).
Figures and fallback regions are placed as images at their measured boxes, and printed rules are drawn as lines
of their measured length and thickness.

Inside a line, the font, size, language and direction switch wherever a word (or part of a word)
changes style, language or script. Directions use LuaTeX's own \\textdir, so no bidi package is
needed; languages use polyglossia, for hyphenation patterns and language-specific typesetting rules.
Text is set in the fonts stage 4 rebuilt from the book (typography.fonts, on by default). A word without a style of
its own takes the body style's (the book's first), when that font is for the word's script. A letter the
book did not print often enough to rebuild is set in FreeSerif (in TeX Live, all four scripts). FreeSerif
stays the main font: polyglossia wants the main font to cover every script the book's languages use.
Without rebuilt fonts, all text is FreeSerif.
"""

from __future__ import annotations

import functools
import itertools
import math
import statistics
import unicodedata
from dataclasses import replace
from pathlib import Path

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from cassiodorus.shared.model import (FURNITURE, TEXT_REGIONS, Book, Direction, Glyph, Line, Page, Region, Rule,
                                      TextStyle, Word, alternate, ink_baseline)
from cassiodorus.shared.text.scripts import POLYGLOSSIA, script_info
from .faces import COLUMNS_APART, LINES_APART, STEP, Faces
from .runs import style_runs
from .tabular import PREAMBLE, table_tex

PLACEHOLDER_FONT = "FreeSerif"
XHEIGHT_EM = 0.46  # FreeSerif: ink height of x-height letters per em (x 0.45, round letters 0.47)
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
MIN_XHEIGHT_SAMPLES = 3  # letters a line needs before its x-height counts
OWN_SIZE_SAMPLES = 8  # letters a line needs before it may differ from its block's size, or...
OWN_SIZE_CAPITALS = 5  # ...so many when it has no x-height letters, and is measured by its font's...
OWN_SIZE_CHANGE = 0.2  # ...by more than this share
STRETCH_SAMPLES = 5  # capitals that a line needs, and no other letters, before they are set narrower or wider than
STRETCHED = 0.85, 1.2  # their font has them: when they are printed so many times as wide, or beyond

_TEX_ESCAPES = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
                "^": r"\textasciicircum{}", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}"}


def tex_escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


# polyglossia options: no space of its own before French ; : ! ? or inside guillemets (the scan's spacing
# is set word by word)
LANGUAGE_OPTIONS = {"french": "autospacing=false,autospaceguillemets=false"}
SPACE = "\\char32 "  # after each word but a line's last, as a letter of its own, for the PDF's text
WORD_GAP = 0.16  # font sizes before the next word that a word ends at the latest, for a space to be seen between them
BESIDE = 15.0  # line heights up or down within which a line of the next column is looked for
LATER = 0.25  # em: how much later than printed a column's lines may begin for the PDF
COLUMN, EVEN = 4, 0.5  # lines that begin within so much of an em, for a column
AHEAD = 1.5  # em: the next column begins at most so far after a line's end...
BEHIND = 0.5  # ...or before it
CLOSE_LINES = 20  # lines of a book with a column close beside them before its fonts get a smaller nominal size
COLUMN_PAGES = 100  # pages looked at for them
JOINED = 1.03  # how much larger than needed to join the lines of a column that size is
SMALLEST = 0.5  # the smallest one, as a share of the true size
CLEAR = 0.03  # em: how much farther apart than needed columns are kept


def _bp(px: float, dpi: float) -> float:
    return px * 72.0 / dpi


# what a rebuilt font falls back to for characters it lacks, by its style's slant and weight
FALLBACKS = {(False, False): ("\\cefallback", PLACEHOLDER_FONT), (True, False): ("\\cefallbackit", "FreeSerifItalic"),
             (False, True): ("\\cefallbackbf", "FreeSerifBold"), (True, True): ("\\cefallbackbi", "FreeSerifBoldItalic")}


class FontCommands(dict[str, str]):
    """What _font_commands says of the document's fonts, and the fonts."""

    faces: Faces = Faces()


class _Bearings:
    """Side bearings of a rebuilt font's glyphs, in em: a word is placed so that its ink, not its first
    glyph's origin, starts at the measured left edge, and scaled so that its ink spans the measured width."""

    def __init__(self, path: Path):
        font = TTFont(str(path))
        self._cmap = font.getBestCmap()
        self._hmtx = font["hmtx"].metrics
        self._glyphs = font.getGlyphSet()
        self._upm = font["head"].unitsPerEm

    def has(self, ch: str) -> bool:
        return ord(ch) in self._cmap

    @functools.lru_cache(maxsize=None)
    def _bounds(self, ch: str) -> tuple[float, float] | None:
        name = self._cmap.get(ord(ch)) if len(ch) == 1 else None
        if name is None:
            return None
        pen = BoundsPen(self._glyphs)
        self._glyphs[name].draw(pen)
        if pen.bounds is None:
            return None
        advance = self._hmtx[name][0]
        return pen.bounds[0] / self._upm, (advance - pen.bounds[2]) / self._upm

    @functools.lru_cache(maxsize=None)
    def height(self, ch: str) -> float | None:
        """The glyph's ink height in em, or None when the font has no glyph for the character."""
        name = self._cmap.get(ord(ch)) if len(ch) == 1 else None
        if name is None:
            return None
        pen = BoundsPen(self._glyphs)
        self._glyphs[name].draw(pen)
        return (pen.bounds[3] - pen.bounds[1]) / self._upm if pen.bounds else None

    def width(self, ch: str) -> float | None:
        """The glyph's ink width in em, or None when the font has no glyph for the character."""
        sides = self._bounds(ch)
        return self._hmtx[self._cmap[ord(ch)]][0] / self._upm - sum(sides) if sides else None

    def left(self, text: str) -> float:
        b = self._bounds(text[:1]) if text else None
        return b[0] if b else 0.0

    def right(self, text: str) -> float:
        b = self._bounds(text[-1:]) if text else None
        return b[1] if b else 0.0


@functools.lru_cache(maxsize=8)
def _bearings(path: str) -> _Bearings:
    return _Bearings(Path(path))


def _fallback(book: Book) -> list[str]:
    """With rebuilt fonts: the fonts for the characters they lack (_set_text)."""
    if not any(f.path for f in book.fonts):
        return []
    return [f"\\newfontfamily{cmd}{{{font}}}[Renderer=HarfBuzz]" for cmd, font in FALLBACKS.values()]


def _font_commands(book: Book, root: Path, faces: Faces) -> tuple[list[str], FontCommands]:
    """\\newfontfamily for each rebuilt font; maps style id -> font switch command, and each command
    -> the font file (as "@" + command) and -> the switch to its fallback font (as "!" + command)."""
    preamble, by_style = [], FontCommands()
    by_style.faces = faces
    fonts = {f.id: f for f in book.fonts if f.path}
    for i, font in enumerate(fonts.values()):
        path = (root / font.path).resolve()
        cmd = f"\\cefont{chr(ord('A') + i % 26)}{i // 26 or ''}"
        style = next((s for s in book.styles if s.font_id == font.id), None)
        preamble.append(f"\\newfontfamily{cmd}{{{path.name}}}[{faces.options(path)}]")
        by_style["@" + cmd] = str(path)
        by_style["!" + cmd], _ = FALLBACKS[(style.italic, style.bold) if style else (False, False)]
        for style in book.styles:
            if style.font_id == font.id:
                by_style[style.id] = cmd
    if book.styles and book.styles[0].id in by_style:
        body = fonts[book.styles[0].font_id]
        for script in body.scripts or ["*"]:
            by_style[f"*{script}"] = by_style[book.styles[0].id]  # words without a style, by script
    return preamble, by_style


def _set_text(text: str, cmd: str, font_cmds: dict[str, str]) -> str:
    """The text escaped for TeX, to be set in the font of `cmd`: a letter that font lacks, with its accents, is
    switched to the fallback font. (Fonts given a fallback of their own load it whole at every size: a book of
    825 pages with 641 sizes took LuaLaTeX over 15 GB, for 407 letters.)"""
    path = font_cmds.get("@" + cmd)
    if not path:
        return tex_escape(text)
    letters: list[str] = []
    for ch in text:
        if letters and unicodedata.combining(ch):
            letters[-1] += ch
        else:
            letters.append(ch)
    font = _bearings(path)
    runs = itertools.groupby(letters, lambda letter: all(
        ch.isspace() or font.has(ch) for ch in unicodedata.normalize("NFC", letter)))
    return "".join(tex_escape("".join(run)) if has else f"{{{font_cmds['!' + cmd]} {tex_escape(''.join(run))}}}"
                   for has, run in runs)


def _language_options(lang: str) -> str:
    return f"[{LANGUAGE_OPTIONS[lang]}]" if lang in LANGUAGE_OPTIONS else ""


def _language(word: Word) -> str:
    """polyglossia name: the word's language, else the default language of a non-Latin script, else none."""
    if word.language:
        return POLYGLOSSIA.get(word.language.split("-")[0], "")
    if word.script and word.script not in ("Latn", "Latf"):
        return script_info(word.script).polyglossia
    return ""


def _languages(book: Book) -> set[str]:
    return {lang for page in book.pages for region in page.regions for line in region.lines
            for word in line.words if (lang := _language(word))}


def _run_tex(key: tuple[str, float | None, str, Direction], text: str, line_dir: Direction) -> str:
    font, size, lang, direction = key
    face = (font + " " if font else "")
    if size:
        face += f"\\fontsize{{{size:.2f}bp}}{{{size * 1.2:.2f}bp}}\\selectfont "
    # The font goes inside \textlang: polyglossia resets the font when it switches language.
    body = f"\\textlang{{{lang}}}{{{face}{text}}}" if lang else face + text
    turn = "" if direction == line_dir else ("\\textdir TRT " if direction == Direction.RTL else "\\textdir TLT ")
    return f"{{{turn}{body}}}" if turn or (face and not lang) else body


def _inked(ink: str | None, tex: str) -> str:
    return f"\\textcolor{{{ink}}}{{{tex}}}" if ink else tex


def _one_style(word: Word) -> bool:
    """Whether the word is in one style, whatever its inks."""
    return len({run.style_id for run in style_runs(word)}) == 1


def _x_heights(line: Line) -> list[float]:
    """Ink heights of the line's x-height letters (a c e m n o r s u v w x z, unaccented), in pixels: each that of its
    type, where stage 4 found it."""
    return [line.x_height or g.box.h for w in line.words for g in w.glyphs if g.text in XHEIGHT_LETTERS and g.box.h > 0]


def _run_font(word: Word, style_id: str | None, font_cmds: dict[str, str]) -> str:
    """The switch to the font of a run of the word: its style's, else its script's body font; "" for the placeholder."""
    if style_id:
        return font_cmds.get(style_id, "")
    return font_cmds.get(f"*{word.script}") or font_cmds.get("**", "")


def _word_fonts(word: Word, font_cmds: dict[str, str]) -> tuple[str, str]:
    """The font files of the word's first and last letters ("" for the placeholder)."""
    runs = style_runs(word)
    first, last = (font_cmds.get("@" + _run_font(word, r.style_id, font_cmds), "") for r in (runs[0], runs[-1]))
    return first, last


def _font_x_heights(line: Line, font_cmds: dict[str, str]) -> list[float]:
    """The line's x-height in pixels as each of its letters in a rebuilt font tells it: its ink height
    over its glyph's ink height in the font (a small capital by its own glyph), times XHEIGHT_EM."""
    out = []
    for word in line.words:
        path, _ = _word_fonts(word, font_cmds)
        if not path or not _one_style(word):
            continue
        for g in word.glyphs:
            text = unicodedata.normalize("NFC", g.text)
            if g.box.h <= 0 or len(text) != 1 or not text.isalnum():
                continue
            height = _bearings(path).height((g.variant and alternate(text)) or text)
            if height and height >= 0.2:
                out.append(g.box.h / height * XHEIGHT_EM)
    return out


def _line_sizes(region: Region, dpi: float, font_cmds: dict[str, str] | None = None) -> dict[str, float]:
    """Font size in bp for each line of a region, from the x-height of its letters.

    A block is set at one size, its lines' median, so a line without round letters or one touching a drop
    cap is not set smaller or larger than its neighbours. A line keeps its own size only where it has
    letters enough to show one that clearly differs (a heading inside a block), or where stage 4 knows its type's size.
    Lines of a block with no x-height letters are sized by their letters against their glyphs in a rebuilt font (a line
    of small capitals), else by their box height. So is a line without x-height letters in a block that has some, where
    it clearly differs: a heading in capitals above a line of small print."""
    heights = {ln.id: _x_heights(ln) for ln in region.lines}
    medians = [statistics.median(h) for h in heights.values() if len(h) >= MIN_XHEIGHT_SAMPLES]
    block = statistics.median(medians) if medians else None
    sizes = {}
    for ln in region.lines:
        h = heights[ln.id]
        needed = OWN_SIZE_SAMPLES
        if len(h) < MIN_XHEIGHT_SAMPLES and block and font_cmds:
            h, needed = _font_x_heights(ln, font_cmds), OWN_SIZE_CAPITALS
        own = statistics.median(h) if len(h) >= MIN_XHEIGHT_SAMPLES else None
        if ln.x_height:
            x_height = ln.x_height
        elif own and (block is None or (len(h) >= needed and abs(own - block) > OWN_SIZE_CHANGE * block)):
            x_height = own
        else:
            x_height = block
        if not x_height and font_cmds:
            measured = _font_x_heights(ln, font_cmds)
            x_height = statistics.median(measured) if len(measured) >= MIN_XHEIGHT_SAMPLES else None
        size = _bp(x_height, dpi) / XHEIGHT_EM if x_height else _bp(ln.box.h, dpi) * 0.72
        sizes[ln.id] = max(size, 4.0)
    return sizes


def _stretch(line: Line, size: float, dpi: float, font_cmds: dict[str, str]) -> float:
    """How many times as wide as their font has them the letters of a line in capitals are printed: 1 unless they
    clearly are. A heading in a narrow or wide cut of type is often set in the font of the text."""
    if any(c.islower() for w in line.words for c in w.text):
        return 1.0
    ratios = []
    for word in line.words:
        path, _ = _word_fonts(word, font_cmds)
        if not path or not _one_style(word):
            continue
        for g in word.glyphs:
            text = unicodedata.normalize("NFC", g.text)
            if g.box.w > 0 and len(text) == 1 and text.isalnum():
                width = _bearings(path).width((g.variant and alternate(text)) or text)
                if width and width >= 0.05:
                    ratios.append(_bp(g.box.w, dpi) / (width * size))
    if len(ratios) < STRETCH_SAMPLES:
        return 1.0
    ratio = statistics.median(ratios)
    return 1.0 if STRETCHED[0] <= ratio <= STRETCHED[1] else ratio


def _word_tex(word: Word, font_cmds: dict[str, str], styles: dict[str, TextStyle]) -> str:
    """A word's text with a switch wherever its font, size, language, direction or ink changes."""
    lang = _language(word)
    direction = script_info(word.script).direction if word.script else Direction.LTR
    groups: list[tuple[tuple[str, float | None, str, Direction], str | None, str]] = []  # and ink, text
    for run in style_runs(word):
        style = styles.get(run.style_id or "")
        cmd = _run_font(word, run.style_id, font_cmds)
        key = (cmd, style.size_pt if style else None, lang, direction)
        if groups and groups[-1][:2] == (key, run.ink):
            groups[-1] = (key, run.ink, groups[-1][2] + _set_text(run.text, cmd, font_cmds))
        else:
            groups.append((key, run.ink, _set_text(run.text, cmd, font_cmds)))
    return "".join(_inked(ink, _run_tex(key, text, Direction.LTR)) for key, ink, text in groups)


def _placed_units(word: Word, font_cmds: dict[str, str]) -> list[tuple[float, str, float | None, str | None]] | None:
    """Where the font builder measured the word's letters: (origin x in page pixels, text (a second shape's
    private-use character), baseline y, ink) for each glyph with an origin, a glyph without one (a
    ligature's later letters) going with the one before. None
    when the word cannot be set letter by letter: its first glyph unmeasured, its glyphs not spelling
    it, more than one style, not in a rebuilt font, or not left to right."""
    glyphs = word.glyphs
    if not glyphs or glyphs[0].origin is None or "".join(g.text for g in glyphs) != word.text:
        return None
    if not _one_style(word) or (word.script and script_info(word.script).direction != Direction.LTR):
        return None
    first, _ = _word_fonts(word, font_cmds)
    if not first:
        return None
    cmd = _run_font(word, style_runs(word)[0].style_id, font_cmds)
    units: list[tuple[float, str, float | None, str | None]] = []
    for g in glyphs:
        if g.origin is not None:
            # the font's second shape for the letter (a small capital) is under a private-use character
            text = (g.variant and alternate(unicodedata.normalize("NFC", g.text))) or _set_text(g.text, cmd, font_cmds)
            units.append((g.origin, text, g.baseline, g.ink or word.ink))
        else:
            units[-1] = (units[-1][0], units[-1][1] + _set_text(g.text, cmd, font_cmds), *units[-1][2:])
    return units


def _stretched(word: Word, units: list[tuple[float, str, float | None, str | None]], stretch: float, size: float,
               dpi: float, font_cmds: dict[str, str]) -> list[tuple[float, str, float | None, str | None]]:
    """The word's units moved for letters set so many times as wide, each about the middle of where it was measured."""
    first, _ = _word_fonts(word, font_cmds)
    out = []
    for g, (origin, text, baseline, ink) in zip((g for g in word.glyphs if g.origin is not None), units):
        char = unicodedata.normalize("NFC", g.text)
        char = (g.variant and alternate(char)) or char
        width = _bearings(first).width(char) if len(char) == 1 else None
        if width:
            origin += (_bearings(first).left(char) + width / 2) * size * (1 - stretch) * dpi / 72
        out.append((origin, text, baseline, ink))
    return out


def _linked(word: Word, units: list[tuple[float, str, float | None, str | None]], stretch: float, size: float,
            dpi: float, font_cmds: dict[str, str], begin: float | None = None, end: float | None = None,
            ) -> list[tuple[float, str, float | None, str | None]]:
    """The word's units with each letter as wide as the next one stands after it, so that the PDF's text holds together
    (Faces); for the PDF, it begins at page x `begin` at the earliest and ends at `end` at the latest."""
    path, _ = _word_fonts(word, font_cmds)
    em = size * stretch * dpi / 72
    letters: list[str] = []  # each unit's letter, or the letters of its ligature
    for g in word.glyphs:
        char = unicodedata.normalize("NFC", g.text)
        if g.origin is None:
            letters[-1] += char
        else:
            letters.append((g.variant and alternate(char)) or char)
    out = []
    for i, ((origin, text, baseline, ink), char) in enumerate(zip(units, letters)):
        if isinstance(font_cmds, FontCommands):
            lead = math.ceil((begin - origin) / em / STEP) if i == 0 and begin is not None and begin > origin else 0
            at = origin + lead * STEP * em
            room = (units[i + 1][0] - at) / em if i + 1 < len(units) else None
            most = (end - at) / em if room is None and end is not None else None
            copy = font_cmds.faces.letter(path, char, room, most, lead)
            if copy != char:
                origin, text = at, copy
        out.append((origin, f"\\scalebox{{{stretch:.3f}}}[1]{{{text}}}" if stretch != 1.0 else text, baseline, ink))
    return out


def _placed_word_tex(word: Word, units: list[tuple[float, str, float | None, str | None]], dpi: float,
                     font_cmds: dict[str, str], styles: dict[str, TextStyle], space: bool,
                     rises: list[float] | None = None) -> str:
    """The word, with a space after it when `space`, each unit in a box of no width at its origin, raised by its rise
    (bp): the pen ends at the last origin."""
    run = style_runs(word)[0]
    style = styles.get(run.style_id or "")
    cmd = _run_font(word, run.style_id, font_cmds)
    parts, inks = [], {ink for *_, ink in units}
    for i, (origin, text, _, ink) in enumerate(units):
        text = _inked(ink, text) if len(inks) > 1 else text
        if space and i == len(units) - 1:
            text += SPACE
        if i:
            parts.append(f"\\kern{_bp(origin - units[i - 1][0], dpi):.2f}bp")
        rise = rises[i] if rises else 0.0
        parts.append(f"\\rlap{{\\raisebox{{{rise:.2f}bp}}{{{text}}}}}" if abs(rise) >= 0.05 else f"\\rlap{{{text}}}")
    tex = _run_tex((cmd, style.size_pt if style else None, _language(word), Direction.LTR), "".join(parts),
                   Direction.LTR)
    return _inked(inks.pop(), tex) if len(inks) == 1 else tex


def _begins(word: Word) -> float:
    """Page x where a word begins: its first letter's origin, which can stand a little before its ink."""
    origin = word.glyphs[0].origin if word.glyphs else None
    return word.box.x if origin is None else min(origin, word.box.x)


def _set_line(page: Page, line: Line, size: float, font_cmds: dict[str, str], styles: dict[str, TextStyle],
              bounds: tuple[float | None, float | None] = (None, None)) -> tuple[float, float, str] | None:
    """A line's TeX, and where it begins: page x in bp and its baseline's page y in pixels. Each word stands at its
    measured left edge, scaled to its measured width. None for a line without words. For the PDF's text, the line
    begins and ends within `bounds` (page x).

    Words are placed left to right by position whatever the line's direction; a right-to-left word turns
    its own text direction."""
    dpi = page.dpi
    words = sorted((w for w in line.words if w.text), key=lambda w: w.box.x)
    if not words:
        return None
    base = ink_baseline(line)
    base_y = base.y_at(line.box.x) if base else line.box.bottom
    parts, x, cursor, past = [], None, words[0].box.x, 0.0
    stretch = _stretch(line, size, dpi, font_cmds)
    tight = WORD_GAP * size * dpi / 72 * (font_cmds.faces.em if isinstance(font_cmds, FontCommands) else 1.0)
    for n, word in enumerate(words):
        units = _placed_units(word, font_cmds)
        if units:
            style = styles.get(style_runs(word)[0].style_id or "")
            own = (style and style.size_pt) or size
            if stretch != 1.0:
                units = _stretched(word, units, stretch, size, dpi, font_cmds)
            end = bounds[1] if n == len(words) - 1 else _begins(words[n + 1]) - tight
            units = _linked(word, units, stretch, own, dpi, font_cmds, bounds[0] if n == 0 else None, end)
        rise = _bp(base_y - base.y_at(word.box.x + word.box.w / 2), dpi) if base else 0.0
        if units:  # each letter where its print stands
            if x is None:
                x = _bp(units[0][0], dpi)
            else:
                gap = _bp(units[0][0] - cursor, dpi) - past
                if abs(gap) >= 0.01:
                    parts.append(f"\\kern{gap:.2f}bp")
            # each letter on the baseline its print stands on, else on the line's
            rises = [_bp(base_y - (y if y is not None else (base.y_at(x) if base else base_y)), dpi)
                     for x, _, y, _ in units]
            parts.append(_placed_word_tex(word, units, dpi, font_cmds, styles, space=n < len(words) - 1, rises=rises))
            cursor, past = units[-1][0], 0.0
            continue
        # with a rebuilt font, a word's ink starts and ends inside its glyphs by their outer side bearings
        first, last = _word_fonts(word, font_cmds)
        left = _bearings(first).left(word.text) * size if first else 0.0
        right = _bearings(last).right(word.text) * size if last else 0.0
        if x is None:
            x = _bp(word.box.x, dpi) - left
        else:
            gap = _bp(word.box.x - cursor, dpi) - left - past
            if abs(gap) >= 0.01:
                parts.append(f"\\kern{gap:.2f}bp")
        width = max(_bp(word.box.w, dpi) + left + right, 0.5)
        tex = f"\\cew{{{width:.2f}bp}}{{{_word_tex(word, font_cmds, styles)}}}"
        parts.append(f"\\raisebox{{{rise:.2f}bp}}{{{tex}}}" if abs(rise) >= 0.05 else tex)
        if n < len(words) - 1:
            parts.append(f"\\rlap{{{SPACE}}}")
        cursor, past = word.box.x + word.box.w, right
    # the line's own font before its size: LuaLaTeX loads the font that is current at every new size, and
    # FreeSerif takes 10 MB each time (a book of 825 pages has 641 sizes)
    font = _run_font(words[0], style_runs(words[0])[0].style_id, font_cmds)
    return x, base_y, f"{font}\\fontsize{{{size:.2f}bp}}{{{size * 1.2:.2f}bp}}\\selectfont {''.join(parts)}"


def _line(page: Page, line: Line, size: float, font_cmds: dict[str, str], styles: dict[str, TextStyle],
          bounds: tuple[float | None, float | None] = (None, None)) -> str:
    """One \\put per line at its baseline."""
    placed = _set_line(page, line, size, font_cmds, styles, bounds)
    if placed is None:
        return ""
    x, base_y, tex = placed
    return f"\\put({x:.2f},{_bp(page.height - base_y, page.dpi):.2f}){{{tex}}}"


def _set_turned(page: Page, line: Line, size: float, font_cmds: dict[str, str],
                styles: dict[str, TextStyle]) -> tuple[float, float, str] | None:
    """A line printed sideways, that reads upwards: its TeX, turned, with its lower left corner's place."""
    words = [w for w in sorted(line.words, key=lambda w: -w.box.bottom) if w.text]
    if not words:
        return None
    parts, at = [], line.box.bottom
    for word in words:
        if at - word.box.bottom > 0:
            parts.append(f"\\kern{_bp(at - word.box.bottom, page.dpi):.2f}bp")
        parts.append(f"\\cew{{{max(_bp(word.box.h, page.dpi), 0.5):.2f}bp}}{{{_word_tex(word, font_cmds, styles)}}}")
        at = word.box.y
    font = _run_font(words[0], style_runs(words[0])[0].style_id, font_cmds)
    return _bp(line.box.x, page.dpi), line.box.bottom, (
        f"{font}\\fontsize{{{size:.2f}bp}}{{{size * 1.2:.2f}bp}}\\selectfont "
        f"\\rotatebox{{{line.turned}}}{{{''.join(parts)}}}")


def _table(page: Page, region: Region, font_cmds: dict[str, str],
           styles: dict[str, TextStyle]) -> tuple[str, list[int]]:
    """A table, and which of the page's rules it draws."""
    sizes = _line_sizes(replace(region, lines=[ln for ln in region.lines if not ln.turned]), page.dpi, font_cmds)

    def set_line(line: Line) -> tuple[float, float, str] | None:
        if line.turned:
            usual = statistics.median(sizes.values()) if sizes else _bp(line.box.w, page.dpi)
            placed = _set_turned(page, line, min(_bp(line.box.w, page.dpi), usual), font_cmds, styles)
        else:
            placed = _set_line(page, line, sizes[line.id], font_cmds, styles)
        return placed and (placed[0] * page.dpi / 72.0, *placed[1:])

    return table_tex(page, region, set_line)


def _initial(page: Page, letter: Glyph, font_cmds: dict[str, str], styles: dict[str, TextStyle]) -> str:
    """One \\put for a drop cap, in its font, where its print stands."""
    size, cmd = styles[letter.style_id].size_pt, font_cmds[letter.style_id]
    char = alternate(letter.text) if letter.variant else letter.text
    if len(char) == 1 and isinstance(font_cmds, FontCommands):
        char = font_cmds.faces.letter(font_cmds["@" + cmd], char)
    text = _inked(letter.ink, tex_escape(char))
    x, y = _bp(letter.origin, page.dpi), _bp(page.height - letter.baseline, page.dpi)
    return (f"\\put({x:.2f},{y:.2f}){{{cmd}\\fontsize{{{size:.2f}bp}}{{{size:.2f}bp}}\\selectfont {text}}}")


def _image(page: Page, region: Region, path: str | None, root: Path) -> str:
    dpi = page.dpi
    x, y = _bp(region.box.x, dpi), _bp(page.height - region.box.bottom, dpi)
    w, h = _bp(region.box.w, dpi), _bp(region.box.h, dpi)
    if path:
        return f"\\put({x:.2f},{y:.2f}){{\\includegraphics[width={w:.2f}bp,height={h:.2f}bp]{{{(root / path).resolve()}}}}}"
    return f"\\put({x:.2f},{y:.2f}){{\\framebox({w:.2f},{h:.2f}){{}}}}"  # crop not produced yet


def _rule(page: Page, rule: Rule) -> str:
    x0, y0, x1, y1 = (_bp(v, page.dpi) for v in (rule.x0, page.height - rule.y0, rule.x1, page.height - rule.y1))
    line = f"\\linethickness{{{_bp(rule.thickness, page.dpi):.2f}bp}}\\Line({x0:.2f},{y0:.2f})({x1:.2f},{y1:.2f})"
    return f"\\put(0,0){{{_inked(rule.ink, line)}}}"


def _body_lines(page: Page) -> list[tuple[Region, Line]]:
    """The lines of the page's body that are set as text, from left to right."""
    return [(r, ln) for r in page.regions if r.type in TEXT_REGIONS and r.type not in FURNITURE and r.table is None
            and r.fallback_image is None for ln in r.lines if not ln.turned and any(w.text for w in ln.words)]


def _next_columns(page: Page, sizes: dict[str, float]) -> tuple[list[Line], np.ndarray, np.ndarray, np.ndarray]:
    """The body's lines, where each begins and ends (page x), and, for each that has another column close beside it,
    where that begins, else NaN."""
    lines = [ln for _, ln in _body_lines(page) if ln.id in sizes]
    left = np.array([min(_begins(w) for w in ln.words if w.text) for ln in lines], np.float64)
    right = np.array([max(w.box.right for w in ln.words if w.text) for ln in lines], np.float64)
    middle = np.array([ln.box.y + ln.box.h / 2 for ln in lines])
    following = np.full(len(lines), np.nan)
    for n, line in enumerate(lines):
        em = sizes[line.id] * page.dpi / 72
        near = (left >= right[n] - BEHIND * em) & (left <= right[n] + AHEAD * em) & (left > (left[n] + right[n]) / 2)
        beside = near & (np.abs(middle - middle[n]) <= BESIDE * line.box.h)
        columns = [x for x in np.unique(left[beside]) if ((left >= x) & (left <= x + EVEN * em)).sum() >= COLUMN]
        if columns:
            following[n] = columns[0]
    return lines, left, right, following


def _bounds(page: Page, sizes: dict[str, float], nominal: float) -> dict[str, tuple[float | None, float | None]]:
    """Where lines beside a close column have to begin or end (page x) for readers of the PDF to keep the two apart:
    what is missing between them is taken from both alike."""
    lines, left, right, following = _next_columns(page, sizes)
    begin: dict[str, float] = {}
    end: dict[str, float] = {}
    starts = np.unique(following[~np.isnan(following)])
    while len(starts):
        start = starts[0]
        em = max(sizes[lines[n].id] for n in np.flatnonzero(following == start)) * page.dpi / 72
        before = np.flatnonzero((following >= start) & (following <= start + em))  # one column, a little uneven
        starts = starts[starts > start + em]
        apart = (COLUMNS_APART * nominal + CLEAR) * em
        missing = apart - (start - right[before].max())
        if missing <= 0:
            continue
        first = start + min(missing / 2, LATER * em)
        end.update({lines[n].id: first - apart for n in before})
        begin.update({lines[n].id: first for n in np.flatnonzero((left >= start) & (left < first))})
    return {id_: (begin.get(id_), end.get(id_)) for id_ in begin.keys() | end.keys()}


def _nominal_size(book: Book, font_cmds: dict[str, str]) -> float:
    """The share of its true size that the rebuilt fonts' nominal one gets (Faces): 1 unless the book's columns stand so
    close together that their words would be taken for neighbours."""
    gaps, pitches = [], []
    for page in book.pages[::max(len(book.pages) // COLUMN_PAGES, 1)]:
        sizes = {id_: size for r in page.regions if r.type in TEXT_REGIONS and r.lines
                 for id_, size in _line_sizes(r, page.dpi, font_cmds).items()}
        lines, _, right, following = _next_columns(page, sizes)
        regions = {ln.id: region.id for region, ln in _body_lines(page)}
        for n in np.flatnonzero(~np.isnan(following)):
            line, em = lines[n], sizes[lines[n].id] * page.dpi / 72
            gaps.append((following[n] - right[n]) / em)
            if n and regions[lines[n - 1].id] == regions[line.id]:
                above = lines[n - 1].box
                pitches.append((line.box.y - above.y + (line.box.h - above.h) / 2) / em)
    if len(gaps) < CLOSE_LINES or not pitches or statistics.median(gaps) >= COLUMNS_APART + CLEAR:
        return 1.0
    return min(max(JOINED * statistics.median(pitches) / LINES_APART, SMALLEST), 1.0)


def _page(page: Page, font_cmds: dict[str, str], styles: dict[str, TextStyle], root: Path) -> list[str]:
    w, h = _bp(page.width, page.dpi), _bp(page.height, page.dpi)
    out = [f"% page {page.index + 1}" + (f" (printed {page.label})" if page.label else ""),
           f"\\pagewidth={w:.2f}bp \\pageheight={h:.2f}bp",
           # a box of no height holds the page's picture: TeX's page builder never sees it overflow, so
           # one scanned page is exactly one output page
           f"\\vbox to 0pt{{\\hbox{{\\begin{{picture}}({w:.2f},{h:.2f})(0,0)"]
    tables = {r.id: _table(page, r, font_cmds, styles) for r in page.regions
              if r.table is not None and r.fallback_image is None}
    in_tables = {n for _, drawn in tables.values() for n in drawn}
    out += [_rule(page, rule) for n, rule in enumerate(page.rules) if n not in in_tables]
    text = [r for r in page.regions if r.type in TEXT_REGIONS and r.fallback_image is None and r.id not in tables]
    sizes = {id_: size for r in text for id_, size in _line_sizes(r, page.dpi, font_cmds).items()}
    em = font_cmds.faces.em if isinstance(font_cmds, FontCommands) else 1.0
    bounds = _bounds(page, sizes, em)
    initials: dict[str | None, list[str]] = {}
    for i in page.initials:
        if i.letter.style_id in font_cmds and i.letter.origin is not None and i.letter.baseline is not None:
            initials.setdefault(i.line_id, []).append(_initial(page, i.letter, font_cmds, styles))
    for region in sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0)):
        if region.fallback_image is not None or region.type not in TEXT_REGIONS:
            out.append(_image(page, region, region.fallback_image, root))
        elif region.id in tables:
            out.append(tables[region.id][0])
            held = {i for cell in region.table.cells for i in cell.line_ids}
            rest = [ln for ln in region.lines if ln.id not in held]  # print found in the table later
            late = _line_sizes(replace(region, lines=rest), page.dpi, font_cmds) if rest else {}
            out += [tex for ln in rest if (tex := _line(page, ln, late[ln.id], font_cmds, styles))]
        else:
            for line in region.lines:
                out += initials.pop(line.id, [])  # before the word it begins, as it is read
                if tex := _line(page, line, sizes[line.id], font_cmds, styles, bounds.get(line.id, (None, None))):
                    out.append(tex)
    out += [tex for rest in initials.values() for tex in rest]
    out += ["\\end{picture}}\\vss}", "\\newpage"]
    return out


def book_to_latex(book: Book, workspace_root: Path, fonts_dir: Path | None = None) -> str:
    """One LuaLaTeX document, one output page per scanned page. The fonts as it uses them are written to `fonts_dir`,
    a folder beside it; without one it uses the rebuilt fonts as they are."""
    faces = Faces()
    if fonts_dir is not None:
        faces = Faces(fonts_dir, _nominal_size(book, _font_commands(book, workspace_root, faces)[1]))
    fonts, font_cmds = _font_commands(book, workspace_root, faces)
    styles = {s.id: s for s in book.styles}
    default = POLYGLOSSIA.get(book.languages[0], "english") if book.languages else "english"
    others = sorted(_languages(book) - {default})
    lines = [
        f"% Cassiodorus page-for-page edition of {book.title or book.id}",
        "\\documentclass{article}",
        "\\usepackage{fontspec}",
        "\\usepackage{graphicx}",
        *(["\\usepackage{pict2e}"] if any(page.rules for page in book.pages) else []),  # lines of any slope
        *(PREAMBLE if any(r.table for page in book.pages for r in page.regions) else []),
        "\\usepackage{polyglossia}",
        *(["\\usepackage{color}"] if book.inks else []),
        *(f"\\definecolor{{{ink.id}}}{{RGB}}{{{','.join(map(str, ink.rgb))}}}" for ink in book.inks),
        f"\\setmainfont{{{PLACEHOLDER_FONT}}}",
        *_fallback(book),
        f"\\setdefaultlanguage{_language_options(default)}{{{default}}}",
        *[f"\\setotherlanguage{_language_options(lang)}{{{lang}}}" for lang in others if lang in LANGUAGE_OPTIONS],
        *([f"\\setotherlanguages{{{','.join(plain)}}}"] if (plain := [lang for lang in others if lang not in LANGUAGE_OPTIONS])
          else []),
        *fonts,
        "\\setlength{\\unitlength}{1bp}",
        # \\cew{width}{word}: the word scaled horizontally to its measured width; a word with no height
        # (an underscore) or no width is placed unscaled
        "\\newcommand\\cew[2]{\\setbox0\\hbox{#2}\\ifdim\\wd0>0pt\\ifdim\\ht0>0pt"
        "\\resizebox{#1}{\\height}{\\box0}\\else\\hbox to #1{\\box0\\hss}\\fi\\else\\hbox to #1{\\hss}\\fi}",
        "\\hoffset=-1in \\voffset=-1in \\oddsidemargin=0pt \\evensidemargin=0pt \\topmargin=0pt",
        "\\headheight=0pt \\headsep=0pt \\footskip=0pt \\parindent=0pt",
        "\\pagestyle{empty}",
        "\\topskip=0pt \\parskip=0pt",
        "\\begin{document}",
    ]
    for page in book.pages:
        # page size may change per page; text area follows it
        lines.append(f"\\textwidth={_bp(page.width, page.dpi):.2f}bp \\textheight={_bp(page.height, page.dpi):.2f}bp")
        lines.extend(_page(page, font_cmds, styles, workspace_root))
    lines.append("\\end{document}")
    faces.write()
    return "\n".join(lines) + "\n"
