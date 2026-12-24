"""Words as LaTeX: the fonts they are set in, their sizes, and the switches of font, size, language, direction and ink.

Text is set in the fonts stage 6 rebuilt from the book (font_loop.fonts, on by default). A word without a style of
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
from collections.abc import Collection
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from cassiodorus.shared.model import Book, Direction, Line, Region, TextStyle, Word, to_alternate_character
from cassiodorus.shared.text.writing_systems import POLYGLOSSIA_LANGUAGES, get_script_info
from .latex_fonts import Faces
from .style_runs import split_style_runs

PLACEHOLDER_FONT = "FreeSerif"
XHEIGHT_EM = 0.46  # FreeSerif: ink height of x-height letters per em (x 0.45, round letters 0.47)
XHEIGHT_LETTERS = frozenset("acemnorsuvwxz")
MIN_XHEIGHT_SAMPLES = 3  # letters a line needs before its x-height counts
MIN_OWN_SIZE_LETTERS = 8  # letters a line needs before it may differ from its block's size, or...
MIN_OWN_SIZE_CAPITALS = 5  # ...so many when it has no x-height letters, and is measured by its font's...
MIN_OWN_SIZE_CHANGE_SHARE = 0.2  # ...by more than this share
# capitals that a line needs, and no other letters, before they are set narrower or wider than
MIN_CAPITALS_FOR_STRETCH = 5
STRETCHED_WIDTH_RATIOS = 0.85, 1.2  # their font has them: when they are printed so many times as wide, or beyond...
MISREAD_WIDTH_RATIOS = 0.4, 2.0  # ...but not beyond this: such letters are not what they were read as

_TEX_ESCAPES = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
                "^": r"\textasciicircum{}", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}",
                "[": "{[}"}  # a font's switch takes what stands in brackets after it for options


# polyglossia options: no space of its own before French ; : ! ? or inside guillemets (the scan's spacing
# is set word by word)
LANGUAGE_OPTIONS = {"french": "autospacing=false,autospaceguillemets=false"}


# what a rebuilt font falls back to for characters it lacks, by its style's slant and weight
FALLBACK_FONTS_BY_STYLE = {(False, False): ("\\cefallback", PLACEHOLDER_FONT),
                           (True, False): ("\\cefallbackit", "FreeSerifItalic"),
                           (False, True): ("\\cefallbackbf", "FreeSerifBold"),
                           (True, True): ("\\cefallbackbi", "FreeSerifBoldItalic")}


class FontMetrics:
    """The sizes of a rebuilt font's glyphs, and how wide it sets text, in em."""

    def __init__(self, path: Path):
        font = TTFont(str(path))
        self._cmap = font.getBestCmap()
        self._hmtx = font["hmtx"].metrics
        self._glyphs = font.getGlyphSet()
        self._units_per_em = font["head"].unitsPerEm
        self._kerning = {(first, pair.SecondGlyph): pair.Value1.XAdvance
                         for s in _find_subtables(font, "GPOS", "PairSet")
                         for first, pairs in zip(s.Coverage.glyphs, s.PairSet)
                         for pair in pairs.PairValueRecord if pair.Value1}
        self._ligatures = {(first, *rule.Component): rule.LigGlyph for s in _find_subtables(font, "GSUB", "ligatures")
                           for first, rules in s.ligatures.items() for rule in rules}
        self._longest_ligature = max(map(len, self._ligatures), default=1)

    def has(self, letter: str) -> bool:
        return ord(letter) in self._cmap

    @functools.lru_cache(maxsize=None)
    def height(self, letter: str) -> float | None:
        """The glyph's ink height in em, or None when the font has no glyph for the character."""
        glyph_name = self._cmap.get(ord(letter)) if len(letter) == 1 else None
        if glyph_name is None:
            return None
        pen = BoundsPen(self._glyphs)
        self._glyphs[glyph_name].draw(pen)
        return (pen.bounds[3] - pen.bounds[1]) / self._units_per_em if pen.bounds else None

    def width(self, letter: str) -> float | None:
        """The glyph's ink width in em, or None when the font has no glyph for the character."""
        sides = self._measure_side_bearings(letter)
        return self._hmtx[self._cmap[ord(letter)]][0] / self._units_per_em - sum(sides) if sides else None

    @functools.lru_cache(maxsize=1 << 16)
    def advance(self, text: str) -> float:
        """How far the pen moves over the text, with the font's ligatures and kerning."""
        glyph_names = [self._cmap.get(ord(ch), "") for ch in text]
        set_glyphs: list[str] = []
        while glyph_names:
            longest = min(self._longest_ligature, len(glyph_names))
            glyph_count = next((n for n in range(longest, 1, -1) if tuple(glyph_names[:n]) in self._ligatures), 1)
            set_glyphs.append(self._ligatures[tuple(glyph_names[:glyph_count])] if glyph_count > 1 else glyph_names[0])
            del glyph_names[:glyph_count]
        width = sum(self._hmtx[name][0] if name else self._units_per_em / 2 for name in set_glyphs)
        return (width + sum(self._kerning.get(pair, 0)
                            for pair in zip(set_glyphs, set_glyphs[1:]))) / self._units_per_em

    def left(self, text: str) -> float:
        b = self._measure_side_bearings(text[:1]) if text else None
        return b[0] if b else 0.0

    def right(self, text: str) -> float:
        b = self._measure_side_bearings(text[-1:]) if text else None
        return b[1] if b else 0.0

    @functools.lru_cache(maxsize=None)
    def _measure_side_bearings(self, letter: str) -> tuple[float, float] | None:
        glyph_name = self._cmap.get(ord(letter)) if len(letter) == 1 else None
        if glyph_name is None:
            return None
        pen = BoundsPen(self._glyphs)
        self._glyphs[glyph_name].draw(pen)
        if pen.bounds is None:
            return None
        advance = self._hmtx[glyph_name][0]
        return pen.bounds[0] / self._units_per_em, (advance - pen.bounds[2]) / self._units_per_em


class FontCommands(dict[str, str]):
    """The document's fonts: style id -> font switch command, "*" + script -> the one for words without a style, and
    each command -> its font file (as "@" + command) and the switch to its fallback font (as "!" + command)."""

    def __init__(self, book: Book, root: Path, faces: Faces):
        super().__init__()
        self.faces = faces
        self.preamble: list[str] = []  # \newfontfamily for each font
        fonts = {f.id: f for f in book.fonts if f.path}
        for font_idx, font in enumerate(fonts.values()):
            style = next((s for s in book.styles if s.font_id == font.id), None)
            command = self._declare(f"\\cefont{_to_letters(font_idx)}", (root / font.path).resolve(), 0)
            self["!" + command], _ = FALLBACK_FONTS_BY_STYLE[(style.italic, style.bold) if style else (False, False)]
            self.update({style.id: command for style in book.styles if style.font_id == font.id})
        if book.styles and book.styles[0].id in self:
            body_font = fonts[book.styles[0].font_id]
            self.update({f"*{script}": self[book.styles[0].id] for script in body_font.scripts or ["*"]})

    def get_spaced_command(self, command: str, steps: int) -> str:
        """The switch to this font with its letters so many `LETTER_SPACING_STEP_EM` farther apart."""
        if not steps or "@" + command not in self:
            return command
        spaced_command = f"{command}{'wide' if steps > 0 else 'close'}{_to_letters(abs(steps) - 1)}"
        if "@" + spaced_command not in self:
            self._declare(spaced_command, Path(self["@" + command]), steps)
            self["!" + spaced_command] = self["!" + command]
        return spaced_command

    def _declare(self, command: str, path: Path, steps: int) -> str:
        name, options = self.faces.get_file_and_options(path, steps)
        self.preamble.append(f"\\newfontfamily{command}{{{name}}}[{options}]")
        self["@" + command] = str(path)
        return command


def build_word_tex(word: Word, font_commands: dict[str, str], styles: dict[str, TextStyle]) -> str:
    """A word's text with a switch wherever its font, size, language, direction or ink changes."""
    language = find_language(word)
    direction = get_script_info(word.script).direction if word.script else Direction.LTR
    groups: list[tuple[tuple[str, float | None, str, Direction], str | None, str]] = []  # and ink, text
    for run in split_style_runs(word):
        style = styles.get(run.style_id or "")
        command = find_run_font(word, run.style_id, font_commands)
        key = (command, style.size_pt if style else None, language, direction)
        if groups and groups[-1][:2] == (key, run.ink):
            groups[-1] = (key, run.ink, groups[-1][2] + set_text(run.text, command, font_commands))
        else:
            groups.append((key, run.ink, set_text(run.text, command, font_commands)))
    return "".join(color_tex(ink, build_run_tex(key, text, Direction.LTR)) for key, ink, text in groups)


def set_text(text: str, command: str, font_commands: dict[str, str], second_shapes: Collection[str] = ()) -> str:
    """The text escaped for TeX, to be set in the font of `command`: a letter that font lacks, with its accents, is
    switched to the fallback font. `second_shapes` are characters the font is given when it is written. (Fonts given a fallback of their own load it whole at every size: a book of
    825 pages with 641 sizes took LuaLaTeX over 15 GB, for 407 letters.)"""
    font_path = font_commands.get("@" + command)
    if not font_path:
        return escape_tex(text)
    letters: list[str] = []
    for character in text:
        if letters and unicodedata.combining(character):
            letters[-1] += character
        else:
            letters.append(character)
    font = load_metrics(font_path)
    runs = itertools.groupby(letters, lambda letter: all(
        ch.isspace() or ch in second_shapes or font.has(ch) for ch in unicodedata.normalize("NFC", letter)))
    return "".join(escape_tex("".join(run)) if has else f"{{{font_commands['!' + command]} {escape_tex(''.join(run))}}}"
                   for has, run in runs)


def escape_tex(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


def color_tex(ink: str | None, tex: str) -> str:
    return f"\\textcolor{{{ink}}}{{{tex}}}" if ink else tex


def build_run_tex(key: tuple[str, float | None, str, Direction], text: str, line_direction: Direction) -> str:
    font, size, language, direction = key
    font_switch = (font + " " if font else "")
    if size:
        font_switch += f"\\fontsize{{{size:.2f}bp}}{{{size * 1.2:.2f}bp}}\\selectfont "
    # The font goes inside \textlang: polyglossia resets the font when it switches language.
    body = f"\\textlang{{{language}}}{{{font_switch}{text}}}" if language else font_switch + text
    direction_switch = ("" if direction == line_direction else ("\\textdir TRT "
                                                                if direction == Direction.RTL else "\\textdir TLT "))
    return f"{{{direction_switch}{body}}}" if direction_switch or (font_switch and not language) else body


def declare_fallback_fonts(book: Book) -> list[str]:
    """With rebuilt fonts: the fonts for the characters they lack (set_text)."""
    if not any(f.path for f in book.fonts):
        return []
    return [f"\\newfontfamily{cmd}{{{font}}}[Renderer=HarfBuzz]" for cmd, font in FALLBACK_FONTS_BY_STYLE.values()]


def format_language_options(language: str) -> str:
    return f"[{LANGUAGE_OPTIONS[language]}]" if language in LANGUAGE_OPTIONS else ""


def find_languages(book: Book) -> set[str]:
    return {lang for page in book.pages for region in page.regions for line in region.lines
            for word in line.words if (lang := find_language(word))}


def find_language(word: Word) -> str:
    """polyglossia name: the word's language, else the default language of a non-Latin script, else none."""
    if word.language:
        return POLYGLOSSIA_LANGUAGES.get(word.language.split("-")[0], "")
    if word.script and word.script not in ("Latn", "Latf"):
        return get_script_info(word.script).polyglossia
    return ""


def measure_line_sizes(region: Region, dpi: float, font_commands: dict[str, str] | None = None) -> dict[str, float]:
    """Font size in bp for each line of a region, from the x-height of its letters.

    A block is set at one size, its lines' median, so a line without round letters or one touching a drop
    cap is not set smaller or larger than its neighbours. A line keeps its own size only where it has
    letters enough to show one that clearly differs (a heading inside a block), or where stage 6 knows its type's size.
    Lines of a block with no x-height letters are sized by their letters against their glyphs in a rebuilt font (a line
    of small capitals), else by their box height. So is a line without x-height letters in a block that has some, where
    it clearly differs: a heading in capitals above a line of small print."""
    x_heights_by_line = {ln.id: _measure_x_heights(ln) for ln in region.lines}
    line_medians = [statistics.median(h) for h in x_heights_by_line.values() if len(h) >= MIN_XHEIGHT_SAMPLES]
    block_x_height = statistics.median(line_medians) if line_medians else None
    sizes = {}
    for line in region.lines:
        x_heights = x_heights_by_line[line.id]
        min_letters = MIN_OWN_SIZE_LETTERS
        if len(x_heights) < MIN_XHEIGHT_SAMPLES and block_x_height and font_commands:
            x_heights, min_letters = _estimate_x_heights(line, font_commands), MIN_OWN_SIZE_CAPITALS
        own_x_height = statistics.median(x_heights) if len(x_heights) >= MIN_XHEIGHT_SAMPLES else None
        if line.x_height:
            x_height = line.x_height
        elif (own_x_height and (block_x_height is None or (len(x_heights) >= min_letters
                                                           and abs(own_x_height - block_x_height)
                                                           > MIN_OWN_SIZE_CHANGE_SHARE * block_x_height))):
            x_height = own_x_height
        else:
            x_height = block_x_height
        if not x_height and font_commands:
            font_x_heights = _estimate_x_heights(line, font_commands)
            x_height = statistics.median(font_x_heights) if len(font_x_heights) >= MIN_XHEIGHT_SAMPLES else None
        size = to_points(x_height, dpi) / XHEIGHT_EM if x_height else to_points(line.box.h, dpi) * 0.72
        sizes[line.id] = max(size, 4.0)
    return sizes


def measure_width_ratio(line: Line, size: float, dpi: float, font_commands: dict[str, str]) -> float:
    """How many times as wide as their font has them the letters of a line in capitals are printed: 1 unless they
    clearly are. A heading in a narrow or wide cut of type is often set in the font of the text."""
    if any(c.islower() for w in line.words for c in w.text):
        return 1.0
    ratios = []
    for word in line.words:
        font_path, _ = find_word_fonts(word, font_commands)
        if not font_path or not has_one_style(word):
            continue
        for glyph in word.glyphs:
            letter = unicodedata.normalize("NFC", glyph.text)
            if glyph.box.w > 0 and len(letter) == 1 and letter.isalnum():
                font_width = load_metrics(font_path).width((glyph.variant and to_alternate_character(letter)) or letter)
                if font_width and font_width >= 0.05:
                    ratios.append(to_points(glyph.box.w, dpi) / (font_width * size))
    if len(ratios) < MIN_CAPITALS_FOR_STRETCH:
        return 1.0
    ratio = statistics.median(ratios)
    is_stretched = (MISREAD_WIDTH_RATIOS[0] <= ratio < STRETCHED_WIDTH_RATIOS[0]
                    or STRETCHED_WIDTH_RATIOS[1] < ratio <= MISREAD_WIDTH_RATIOS[1])
    return ratio if is_stretched else 1.0


def find_word_fonts(word: Word, font_commands: dict[str, str]) -> tuple[str, str]:
    """The font files of the word's first and last letters ("" for the placeholder)."""
    runs = split_style_runs(word)
    first, last = (font_commands.get("@" + find_run_font(word, r.style_id, font_commands), "")
                   for r in (runs[0], runs[-1]))
    return first, last


def find_run_font(word: Word, style_id: str | None, font_commands: dict[str, str]) -> str:
    """The switch to the font of a run of the word: its style's, else its script's body font; "" for the placeholder."""
    if style_id:
        return font_commands.get(style_id, "")
    return font_commands.get(f"*{word.script}") or font_commands.get("**", "")


def has_one_style(word: Word) -> bool:
    """Whether the word is in one style, whatever its inks."""
    return len({run.style_id for run in split_style_runs(word)}) == 1


@functools.lru_cache(maxsize=64)
def load_metrics(path: str) -> FontMetrics:
    return FontMetrics(Path(path))


def to_points(px: float, dpi: float) -> float:
    return px * 72.0 / dpi


def _estimate_x_heights(line: Line, font_commands: dict[str, str]) -> list[float]:
    """The line's x-height in pixels as each of its letters in a rebuilt font tells it: its ink height
    over its glyph's ink height in the font (a small capital by its own glyph), times XHEIGHT_EM."""
    x_heights = []
    for word in line.words:
        font_path, _ = find_word_fonts(word, font_commands)
        if not font_path or not has_one_style(word):
            continue
        for glyph in word.glyphs:
            letter = unicodedata.normalize("NFC", glyph.text)
            if glyph.box.h <= 0 or len(letter) != 1 or not letter.isalnum():
                continue
            glyph_height = load_metrics(font_path).height((glyph.variant and to_alternate_character(letter)) or letter)
            if glyph_height and glyph_height >= 0.2:
                x_heights.append(glyph.box.h / glyph_height * XHEIGHT_EM)
    return x_heights


def _to_letters(n: int) -> str:
    """A number as letters: TeX's commands have no digits."""
    return (_to_letters(n // 26 - 1) if n >= 26 else "") + chr(ord("A") + n % 26)


def _measure_x_heights(line: Line) -> list[float]:
    """Ink heights of the line's x-height letters (a c e m n o r s u v w x z, unaccented), in pixels: each that of its
    type, where stage 6 found it."""
    return [line.x_height or g.box.h for w in line.words for g in w.glyphs if g.text in XHEIGHT_LETTERS and g.box.h > 0]


def _find_subtables(font: TTFont, table: str, attribute: str) -> list:
    """The font's rules of one kind: pairs of letters to kern (PairSet), or ligatures."""
    if table not in font or font[table].table.LookupList is None:
        return []
    subtables = (getattr(s, "ExtSubTable", s) for lookup in font[table].table.LookupList.Lookup
                 for s in lookup.SubTable)
    return [s for s in subtables if hasattr(s, attribute)]
