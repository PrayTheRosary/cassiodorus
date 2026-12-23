"""The rebuilt fonts as the finished PDF has them, so that its text can be selected, searched and copied.

A PDF holds letters at their places, and most readers work out its words and columns from these alone. Poppler (XReader,
Evince, Okular) begins a new word where a letter stands more than 0.1 of the font size after the end of the one before,
or 0.2 before it; it takes two words for neighbours in a column when less than 0.7 of the font size lies between them,
and two lines for neighbours when their baselines are up to 1.5 font sizes apart. (Text given beside the letters, as
ActualText, is no way out: a word that has it is painted as an empty box when it is selected.)

Letters stand where the scan has them, so the fonts are fitted to that, in copies of their own:

- A letter whose neighbour stands nearer or farther than its font puts it is set with a copy of its glyph, of the same
  shape and text, that is so wide.
- The nominal size of a font is only a name: the same letters can be 10 pt of one font or 7 pt of another with larger
  glyphs. In a book whose columns stand close together the fonts get as small a size as still joins the lines.
- Where columns are still closer than one font size, the last letters of the one's lines are set with narrower copies,
  and the first letters of the other's with copies that begin a little later. (From 0.7 to one font size up to three
  words beside a column are taken into it, but not more.)
"""

from __future__ import annotations

from pathlib import Path

from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.scaleUpem import scale_upem

from cassiodorus.shared.model import ALT_BASE

LINES_APART, COLUMNS_APART = 1.5, 1.0  # font sizes between the lines of a column at most, and between columns at least
APART, OVER = 0.07, 0.12  # font sizes that a letter may stand after the end of the one before, or before it, as it is
STEP = 0.04  # em: the copies' widths are multiples of it
ABOVE, BELOW = 0.75, 0.25  # em above and below the baseline that a selected line is colored
FIRST_COPY, LAST_COPY = 0xE000, 0xF8FF  # the copies' code points (Private Use Area)


class _Copies:
    """One font, and the copies of its glyphs asked for so far."""

    def __init__(self, path: Path):
        self.path = path
        font = TTFont(str(path))
        self.cmap = font.getBestCmap()
        self.widths = {name: advance / font["head"].unitsPerEm for name, (advance, _) in font["hmtx"].metrics.items()}
        self.made: dict[tuple[str, int, int], int] = {}  # (glyph, width and lead in steps) -> code point

    def write(self, folder: Path, em: float) -> None:
        font = TTFont(str(self.path))
        top = font["CFF "].cff.topDictIndex[0]
        strings, metrics, upm = top.CharStrings, font["hmtx"].metrics, font["head"].unitsPerEm
        tables = [t.cmap for t in font["cmap"].tables if t.isUnicode()]
        shapes = font.getGlyphSet()
        for (glyph, steps, lead), code in self.made.items():
            name = f"{glyph}.w{steps}l{lead}"  # LuaTeX takes a private character's text from its name, up to the point
            pen, before = T2CharStringPen(round(steps * STEP * upm), shapes), round(lead * STEP * upm)
            shapes[glyph].draw(TransformPen(pen, (1, 0, 0, 1, -before, 0)) if lead else pen)
            strings.charStringsIndex.append(pen.getCharString(private=top.Private, globalSubrs=strings.globalSubrs))
            strings.charStrings[name] = len(strings.charStringsIndex) - 1
            top.charset.append(name)
            metrics[name] = (round(steps * STEP * upm), metrics[glyph][1] - before)  # as in the glyph, where LuaTeX reads it
            for cmap in tables:
                cmap[code] = name
        font.setGlyphOrder(top.charset)
        font["maxp"].numGlyphs = len(top.charset)
        head, more = font["hhea"], font["OS/2"]
        head.ascent = more.sTypoAscender = more.usWinAscent = round(ABOVE * upm)
        head.descent = more.sTypoDescender = -round(BELOW * upm)
        more.usWinDescent = round(BELOW * upm)
        if em != 1.0:
            scale_upem(font, round(upm / em))
            font["head"].unitsPerEm = upm
            top.FontMatrix = [1 / upm, 0, 0, 1 / upm, 0, 0]
        font.save(str(folder / self.path.name))


class Faces:
    """The fonts of one document. Without a folder to write them to, they are used as they are."""

    def __init__(self, folder: Path | None = None, em: float = 1.0):
        self.folder = folder
        self.em = em if folder else 1.0  # the fonts' nominal size, as a share of their true one
        self._fonts: dict[str, _Copies] = {}

    def _font(self, path: str) -> _Copies:
        if path not in self._fonts:
            self._fonts[path] = _Copies(Path(path))
        return self._fonts[path]

    def options(self, path: Path) -> str:
        """fontspec's options for the font of this file. (Not in LuaTeX's HarfBuzz mode, polyglossia's usual one, which
        does not take a copy's text from its name.)"""
        if self.folder is None:
            return f"Path={path.parent}/"
        self._font(str(path))
        scale = f",Scale={self.em:.4f}" if self.em != 1.0 else ""
        return f"Path={self.folder.name}/,Renderer=Node{scale}"

    def letter(self, path: str, text: str, room: float | None = None, most: float | None = None, lead: int = 0) -> str:
        """What to set a letter, or a ligature's letters, with when the next letter's origin stands `room` em after its own, or the last
        letter of a line may end `most` em after it at the latest. With a `lead` its shape stands so many steps before its
        origin."""
        if self.folder is None:
            return text
        font = self._font(path)
        glyph = font.cmap.get(ord(text)) if len(text) == 1 else "_".join(f"uni{ord(c):04X}" for c in text)
        if glyph not in font.widths:
            return text
        width = max(font.widths[glyph] - lead * STEP, 0.0)
        steps = None
        if room is not None and not width - OVER * self.em <= room <= width + APART * self.em:
            steps = max(2 * round(room / STEP / 2), 0)  # fewer copies: LuaTeX holds each font once per size
        elif most is not None and width > most:
            steps = max(int(most / STEP), 0)
        elif lead or ord(text[0]) >= ALT_BASE:  # a second shape: only a copy tells the PDF its text
            steps = round(width / STEP)
        if steps is None:
            return text
        key = glyph, steps, lead
        if key not in font.made and FIRST_COPY + len(font.made) > LAST_COPY:
            return text
        return chr(font.made.setdefault(key, FIRST_COPY + len(font.made)))

    def write(self) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        for font in self._fonts.values():
            font.write(self.folder, self.em)
