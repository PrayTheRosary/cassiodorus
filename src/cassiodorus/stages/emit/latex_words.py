"""Words as LaTeX: the fonts they are set in, their sizes, and the switches of font, size, language, direction and ink.

Text is set in the fonts stage 4 rebuilt from the book (font_loop.fonts, on by default). A word without a style of
its own takes the body style's (the book's first), when that font is for the word's script. A letter the
book did not print often enough to rebuild is set in FreeSerif (in TeX Live, all four scripts). FreeSerif
stays the main font: polyglossia wants the main font to cover every script the book's languages use.
Without rebuilt fonts, all text is FreeSerif.

Directions use LuaTeX's own \\textdir, so no bidi package is needed; languages use polyglossia, for hyphenation patterns
and language-specific typesetting rules.
"""

from __future__ import annotations

import functools
import itertools
import statistics
import unicodedata
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from cassiodorus.shared.model import Book, Direction, Line, Region, TextStyle, Word, alternate
from cassiodorus.shared.text.writing_systems import POLYGLOSSIA, script_info
from .latex_fonts import Faces
from .style_runs import style_runs

PLACEHOLDER_FONT = "FreeSerif"
XHEIGHT_EM = 0.46  # FreeSerif: ink height of x-height letters per em (x 0.45, round letters 0.47)
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
MIN_XHEIGHT_SAMPLES = 3  # letters a line needs before its x-height counts
OWN_SIZE_SAMPLES = 8  # letters a line needs before it may differ from its block's size, or...
OWN_SIZE_CAPITALS = 5  # ...so many when it has no x-height letters, and is measured by its font's...
OWN_SIZE_CHANGE = 0.2  # ...by more than this share
STRETCH_SAMPLES = 5  # capitals that a line needs, and no other letters, before they are set narrower or wider than
STRETCHED = 0.85, 1.2  # their font has them: when they are printed so many times as wide, or beyond...
MISREAD = 0.4, 2.0  # ...but not beyond this: such letters are not what they were read as

_TEX_ESCAPES = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
                "^": r"\textasciicircum{}", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}",
                "[": "{[}"}  # a font's switch takes what stands in brackets after it for options


def tex_escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


# polyglossia options: no space of its own before French ; : ! ? or inside guillemets (the scan's spacing
# is set word by word)
LANGUAGE_OPTIONS = {"french": "autospacing=false,autospaceguillemets=false"}


def bp(px: float, dpi: float) -> float:
    return px * 72.0 / dpi


# what a rebuilt font falls back to for characters it lacks, by its style's slant and weight
FALLBACKS = {(False, False): ("\\cefallback", PLACEHOLDER_FONT), (True, False): ("\\cefallbackit", "FreeSerifItalic"),
             (False, True): ("\\cefallbackbf", "FreeSerifBold"),
             (True, True): ("\\cefallbackbi", "FreeSerifBoldItalic")}


def _subtables(font: TTFont, table: str, attribute: str) -> list:
    """The font's rules of one kind: pairs of letters to kern (PairSet), or ligatures."""
    if table not in font or font[table].table.LookupList is None:
        return []
    found = (getattr(s, "ExtSubTable", s) for lookup in font[table].table.LookupList.Lookup for s in lookup.SubTable)
    return [s for s in found if hasattr(s, attribute)]


class Metrics:
    """The sizes of a rebuilt font's glyphs, and how wide it sets text, in em."""

    def __init__(self, path: Path):
        font = TTFont(str(path))
        self._cmap = font.getBestCmap()
        self._hmtx = font["hmtx"].metrics
        self._glyphs = font.getGlyphSet()
        self._upm = font["head"].unitsPerEm
        self._kerning = {(first, pair.SecondGlyph): pair.Value1.XAdvance
                         for s in _subtables(font, "GPOS", "PairSet")
                         for first, pairs in zip(s.Coverage.glyphs, s.PairSet)
                         for pair in pairs.PairValueRecord if pair.Value1}
        self._ligatures = {(first, *rule.Component): rule.LigGlyph for s in _subtables(font, "GSUB", "ligatures")
                           for first, rules in s.ligatures.items() for rule in rules}
        self._longest = max(map(len, self._ligatures), default=1)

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

    @functools.lru_cache(maxsize=1 << 16)
    def advance(self, text: str) -> float:
        """How far the pen moves over the text, with the font's ligatures and kerning."""
        names = [self._cmap.get(ord(ch), "") for ch in text]
        set_: list[str] = []
        while names:
            longest = min(self._longest, len(names))
            size = next((n for n in range(longest, 1, -1) if tuple(names[:n]) in self._ligatures), 1)
            set_.append(self._ligatures[tuple(names[:size])] if size > 1 else names[0])
            del names[:size]
        width = sum(self._hmtx[name][0] if name else self._upm / 2 for name in set_)
        return (width + sum(self._kerning.get(pair, 0) for pair in zip(set_, set_[1:]))) / self._upm

    def left(self, text: str) -> float:
        b = self._bounds(text[:1]) if text else None
        return b[0] if b else 0.0

    def right(self, text: str) -> float:
        b = self._bounds(text[-1:]) if text else None
        return b[1] if b else 0.0


@functools.lru_cache(maxsize=64)
def metrics(path: str) -> Metrics:
    return Metrics(Path(path))


def fallback_fonts(book: Book) -> list[str]:
    """With rebuilt fonts: the fonts for the characters they lack (set_text)."""
    if not any(f.path for f in book.fonts):
        return []
    return [f"\\newfontfamily{cmd}{{{font}}}[Renderer=HarfBuzz]" for cmd, font in FALLBACKS.values()]


def _letters(n: int) -> str:
    """A number as letters: TeX's commands have no digits."""
    return (_letters(n // 26 - 1) if n >= 26 else "") + chr(ord("A") + n % 26)


class FontCommands(dict[str, str]):
    """The document's fonts: style id -> font switch command, "*" + script -> the one for words without a style, and
    each command -> its font file (as "@" + command) and the switch to its fallback font (as "!" + command)."""

    def __init__(self, book: Book, root: Path, faces: Faces):
        super().__init__()
        self.faces = faces
        self.preamble: list[str] = []  # \newfontfamily for each font
        fonts = {f.id: f for f in book.fonts if f.path}
        for i, font in enumerate(fonts.values()):
            style = next((s for s in book.styles if s.font_id == font.id), None)
            cmd = self._declare(f"\\cefont{_letters(i)}", (root / font.path).resolve(), 0)
            self["!" + cmd], _ = FALLBACKS[(style.italic, style.bold) if style else (False, False)]
            self.update({style.id: cmd for style in book.styles if style.font_id == font.id})
        if book.styles and book.styles[0].id in self:
            body = fonts[book.styles[0].font_id]
            self.update({f"*{script}": self[book.styles[0].id] for script in body.scripts or ["*"]})

    def _declare(self, cmd: str, path: Path, steps: int) -> str:
        name, options = self.faces.options(path, steps)
        self.preamble.append(f"\\newfontfamily{cmd}{{{name}}}[{options}]")
        self["@" + cmd] = str(path)
        return cmd

    def spaced(self, cmd: str, steps: int) -> str:
        """The switch to this font with its letters so many STEPs farther apart."""
        if not steps or "@" + cmd not in self:
            return cmd
        wide = f"{cmd}{'wide' if steps > 0 else 'close'}{_letters(abs(steps) - 1)}"
        if "@" + wide not in self:
            self._declare(wide, Path(self["@" + cmd]), steps)
            self["!" + wide] = self["!" + cmd]
        return wide


def set_text(text: str, cmd: str, font_cmds: dict[str, str]) -> str:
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
    font = metrics(path)
    runs = itertools.groupby(letters, lambda letter: all(
        ch.isspace() or font.has(ch) for ch in unicodedata.normalize("NFC", letter)))
    return "".join(tex_escape("".join(run)) if has else f"{{{font_cmds['!' + cmd]} {tex_escape(''.join(run))}}}"
                   for has, run in runs)


def language_options(lang: str) -> str:
    return f"[{LANGUAGE_OPTIONS[lang]}]" if lang in LANGUAGE_OPTIONS else ""


def language(word: Word) -> str:
    """polyglossia name: the word's language, else the default language of a non-Latin script, else none."""
    if word.language:
        return POLYGLOSSIA.get(word.language.split("-")[0], "")
    if word.script and word.script not in ("Latn", "Latf"):
        return script_info(word.script).polyglossia
    return ""


def languages(book: Book) -> set[str]:
    return {lang for page in book.pages for region in page.regions for line in region.lines
            for word in line.words if (lang := language(word))}


def run_tex(key: tuple[str, float | None, str, Direction], text: str, line_dir: Direction) -> str:
    font, size, lang, direction = key
    face = (font + " " if font else "")
    if size:
        face += f"\\fontsize{{{size:.2f}bp}}{{{size * 1.2:.2f}bp}}\\selectfont "
    # The font goes inside \textlang: polyglossia resets the font when it switches language.
    body = f"\\textlang{{{lang}}}{{{face}{text}}}" if lang else face + text
    turn = "" if direction == line_dir else ("\\textdir TRT " if direction == Direction.RTL else "\\textdir TLT ")
    return f"{{{turn}{body}}}" if turn or (face and not lang) else body


def inked(ink: str | None, tex: str) -> str:
    return f"\\textcolor{{{ink}}}{{{tex}}}" if ink else tex


def one_style(word: Word) -> bool:
    """Whether the word is in one style, whatever its inks."""
    return len({run.style_id for run in style_runs(word)}) == 1


def _x_heights(line: Line) -> list[float]:
    """Ink heights of the line's x-height letters (a c e m n o r s u v w x z, unaccented), in pixels: each that of its
    type, where stage 4 found it."""
    return [line.x_height or g.box.h for w in line.words for g in w.glyphs if g.text in XHEIGHT_LETTERS and g.box.h > 0]


def run_font(word: Word, style_id: str | None, font_cmds: dict[str, str]) -> str:
    """The switch to the font of a run of the word: its style's, else its script's body font; "" for the placeholder."""
    if style_id:
        return font_cmds.get(style_id, "")
    return font_cmds.get(f"*{word.script}") or font_cmds.get("**", "")


def word_fonts(word: Word, font_cmds: dict[str, str]) -> tuple[str, str]:
    """The font files of the word's first and last letters ("" for the placeholder)."""
    runs = style_runs(word)
    first, last = (font_cmds.get("@" + run_font(word, r.style_id, font_cmds), "") for r in (runs[0], runs[-1]))
    return first, last


def _font_x_heights(line: Line, font_cmds: dict[str, str]) -> list[float]:
    """The line's x-height in pixels as each of its letters in a rebuilt font tells it: its ink height
    over its glyph's ink height in the font (a small capital by its own glyph), times XHEIGHT_EM."""
    out = []
    for word in line.words:
        path, _ = word_fonts(word, font_cmds)
        if not path or not one_style(word):
            continue
        for g in word.glyphs:
            text = unicodedata.normalize("NFC", g.text)
            if g.box.h <= 0 or len(text) != 1 or not text.isalnum():
                continue
            height = metrics(path).height((g.variant and alternate(text)) or text)
            if height and height >= 0.2:
                out.append(g.box.h / height * XHEIGHT_EM)
    return out


def line_sizes(region: Region, dpi: float, font_cmds: dict[str, str] | None = None) -> dict[str, float]:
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
        size = bp(x_height, dpi) / XHEIGHT_EM if x_height else bp(ln.box.h, dpi) * 0.72
        sizes[ln.id] = max(size, 4.0)
    return sizes


def widened(line: Line, size: float, dpi: float, font_cmds: dict[str, str]) -> float:
    """How many times as wide as their font has them the letters of a line in capitals are printed: 1 unless they
    clearly are. A heading in a narrow or wide cut of type is often set in the font of the text."""
    if any(c.islower() for w in line.words for c in w.text):
        return 1.0
    ratios = []
    for word in line.words:
        path, _ = word_fonts(word, font_cmds)
        if not path or not one_style(word):
            continue
        for g in word.glyphs:
            text = unicodedata.normalize("NFC", g.text)
            if g.box.w > 0 and len(text) == 1 and text.isalnum():
                width = metrics(path).width((g.variant and alternate(text)) or text)
                if width and width >= 0.05:
                    ratios.append(bp(g.box.w, dpi) / (width * size))
    if len(ratios) < STRETCH_SAMPLES:
        return 1.0
    ratio = statistics.median(ratios)
    cut = MISREAD[0] <= ratio < STRETCHED[0] or STRETCHED[1] < ratio <= MISREAD[1]
    return ratio if cut else 1.0


def word_tex(word: Word, font_cmds: dict[str, str], styles: dict[str, TextStyle]) -> str:
    """A word's text with a switch wherever its font, size, language, direction or ink changes."""
    lang = language(word)
    direction = script_info(word.script).direction if word.script else Direction.LTR
    groups: list[tuple[tuple[str, float | None, str, Direction], str | None, str]] = []  # and ink, text
    for run in style_runs(word):
        style = styles.get(run.style_id or "")
        cmd = run_font(word, run.style_id, font_cmds)
        key = (cmd, style.size_pt if style else None, lang, direction)
        if groups and groups[-1][:2] == (key, run.ink):
            groups[-1] = (key, run.ink, groups[-1][2] + set_text(run.text, cmd, font_cmds))
        else:
            groups.append((key, run.ink, set_text(run.text, cmd, font_cmds)))
    return "".join(inked(ink, run_tex(key, text, Direction.LTR)) for key, ink, text in groups)
