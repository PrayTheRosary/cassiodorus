"""The rebuilt fonts as the finished PDF has them.

The document's text is plain text in LaTeX boxes: letter spacing, kerning and ligatures are the font's. Three things are
fitted to the document, in copies of the fonts beside it:

- *Nominal size.* A PDF holds letters at their places, and most readers work out its words and columns from these alone.
  Poppler (XReader, Evince, Okular) takes two words for neighbours in a column when less than 0.7 of the font size lies
  between them, and two lines for neighbours when their baselines are up to 1.5 font sizes apart. But the size of a font
  is only a name: the same letters can be 10 pt of one font or 7 pt of another with larger glyphs. In a book whose
  columns stand close together the fonts get as small a size as still joins the lines (`em`).
  Up to three words beside a short block are taken into it from 0.7 to one font size away, so where the columns are that
  close the first and last letter of each line has a form without the paper at its outer side (MARGINS): the letters
  stand where they did, but the words end sooner and begin later.
- *Letterspaced type* (headings, words set apart in Fraktur) has a face of its own, whose every letter is so much wider:
  spacing between the letters would part them for such readers.
- *Second shapes* of letters (a small capital under the capital's name) have characters that LuaTeX passes on to the PDF
  as the letter they are.
"""

from __future__ import annotations

import io
import itertools
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.scaleUpem import scale_upem

from cassiodorus.shared.model import ALT_BASE

LINES_APART, COLUMNS_APART = 1.5, 0.7  # font sizes between the lines of a column at most, and between columns at least
STEP = 0.02  # em: letterspaced faces are made for multiples of it
ABOVE, BELOW = 0.75, 0.25  # em above and below the baseline that a selected line is colored
FIRST_SHAPE = 0xE000  # the second shapes' characters (Private Use Area)
FIRST_FORM, LAST_FORM = 0xE200, 0xF8FF  # those of the letters at a margin
TRIMMED = 0.06  # em of its ink that a letter at a margin leaves out of its width
AT_BEGIN, AT_END = ".begin", ".end"  # what their glyphs' names end in
MARGINS = "margins.lua"
_MARGINS = """-- The first and last letters of a box's lines, set in their forms for the margin (made by Cassiodorus)
local glyph, hlist = node.id("glyph"), node.id("hlist")

local function form(g, side)
  local font = font.getfont(g.font)
  local raw = font and font.shared and font.shared.rawdata
  local letter = raw and raw.descriptions[g.char]
  return letter and letter.name and raw.resources.unicodes[letter.name .. side]
end

local function kern(width)
  local k = node.new("kern", 1)
  k.kern = width
  return k
end

-- the outermost letter of a box, and the box it stands in: a scaled line is a box in the line
local function outermost(box, last)
  local found, holder
  for n in node.traverse(box.head) do
    local g, b
    if n.id == glyph then g, b = n, box elseif n.id == hlist then g, b = outermost(n, last) end
    if g then
      found, holder = g, b
      if not last then break end
    end
  end
  return found, holder
end

local function trim(line)
  local last, box = outermost(line, true)
  local char = last and form(last, ".end")
  if char then
    local width = last.width
    last.char = char
    box.head = node.insert_after(box.head, last, kern(width - last.width))
  end
  local first
  first, box = outermost(line, false)
  char = first and first ~= last and form(first, ".begin")
  if char then
    local width = first.width
    first.char = char
    box.head = node.insert_before(box.head, first, kern(width - first.width))
  end
end

luatexbase.add_to_callback("post_linebreak_filter", function(head)
  if tex.count.cebreaks == 1 then
    for line in node.traverse_id(hlist, head) do trim(line) end
  end
  return head
end, "cemargins")
"""


def _spaced(font: TTFont, by: float) -> None:
    """Every letter of the font set wider by so many em, but not the last of a line, and no two joined."""
    top, upm, metrics = font["CFF "].cff.topDictIndex[0], font["head"].unitsPerEm, font["hmtx"].metrics
    shapes = font.getGlyphSet()
    for name in font.getGlyphOrder():
        if name.endswith(AT_END):
            continue
        width, left = metrics[name]
        width = max(width + round(by * upm), 0)
        pen = T2CharStringPen(width, shapes)  # LuaTeX reads the width inside the glyph
        shapes[name].draw(pen)
        drawn = pen.getCharString(private=top.Private, globalSubrs=top.CharStrings.globalSubrs)
        top.CharStrings.charStringsIndex[top.CharStrings.charStrings[name]] = drawn
        metrics[name] = (width, left)
    if "GSUB" in font:
        del font["GSUB"]


def _at_margins(font: TTFont) -> None:
    """Two more forms of every letter, for a line's ends: one that begins at its ink and one that ends there."""
    top, upm, metrics = font["CFF "].cff.topDictIndex[0], font["head"].unitsPerEm, font["hmtx"].metrics
    strings, shapes, code = top.CharStrings, font.getGlyphSet(), FIRST_FORM
    cmaps = [table.cmap for table in font["cmap"].tables if table.isUnicode()]
    for name in list(font.getGlyphOrder()):
        pen = BoundsPen(shapes)
        shapes[name].draw(pen)
        if pen.bounds is None or code + 1 > LAST_FORM:
            continue
        width, left = metrics[name]
        inside = round(TRIMMED * upm)
        forms = (AT_BEGIN, width - left - inside, left + inside), (AT_END, pen.bounds[2] - inside, 0)
        for side, new, before in forms:
            drawn = T2CharStringPen(max(round(new), 0), shapes)
            shapes[name].draw(TransformPen(drawn, (1, 0, 0, 1, -before, 0)))
            strings.charStringsIndex.append(drawn.getCharString(private=top.Private, globalSubrs=strings.globalSubrs))
            strings.charStrings[name + side] = len(strings.charStringsIndex) - 1
            top.charset.append(name + side)
            metrics[name + side] = (max(round(new), 0), left - before)
            for cmap in cmaps:
                cmap[code] = name + side
            code += 1
    font.setGlyphOrder(top.charset)
    font["maxp"].numGlyphs = len(top.charset)


class Faces:
    """The fonts of one document. Without a folder to write them to, they are used as they are."""

    def __init__(self, folder: Path | None = None, em: float = 1.0):
        self.folder = folder
        self.em = em if folder else 1.0  # the fonts' nominal size, as a share of their true one
        self._shapes: dict[str, dict[str, str]] = {}  # each font's second shapes used: their character -> the PDF's
        self._made: dict[tuple[str, int], str] = {}  # (font, steps wider) -> its file's name

    def options(self, path: Path, steps: int = 0) -> tuple[str, str]:
        """The file of this font with its letters so many STEPs farther apart, and fontspec's options for it."""
        if self.folder is None:
            return path.name, f"Path={path.parent}/" + (f",LetterSpace={100 * steps * STEP:.0f}" if steps else "")
        name = self._made.setdefault((str(path), steps), f"{path.stem}{f'-{steps:+d}' if steps else ''}{path.suffix}")
        scale = f",Scale={self.em:.4f}" if self.em != 1.0 else ""
        # not LuaTeX's HarfBuzz mode, polyglossia's usual one: it does not take a private character's text from its name
        return name, f"Path={self.folder.name}/,Renderer=Node{scale}"

    def letter(self, path: str, char: str) -> str:
        """The character to set `char` with."""
        if self.folder is None or len(char) != 1 or ord(char) < ALT_BASE:
            return char
        shapes = self._shapes.setdefault(path, {})
        return shapes.setdefault(char, chr(FIRST_SHAPE + len(shapes)))

    def preamble(self) -> list[str]:
        return [] if self.em == 1.0 else [f"\\directlua{{dofile('{self.folder.name}/{MARGINS}')}}"]

    def _prepared(self, path: str) -> bytes:
        """The font with its nominal size, its second shapes' characters, and how high a selected line is colored."""
        font = TTFont(path)
        upm = font["head"].unitsPerEm
        for cmap in (table.cmap for table in font["cmap"].tables if table.isUnicode()):
            cmap.update({ord(char): cmap[ord(shape)] for shape, char in self._shapes.get(path, {}).items()
                         if ord(shape) in cmap})
        head, more = font["hhea"], font["OS/2"]
        head.ascent = more.sTypoAscender = more.usWinAscent = round(ABOVE * upm)
        head.descent = more.sTypoDescender = -round(BELOW * upm)
        more.usWinDescent = round(BELOW * upm)
        if self.em != 1.0:
            _at_margins(font)
            scale_upem(font, round(upm / self.em))
            font["head"].unitsPerEm = upm
            font["CFF "].cff.topDictIndex[0].FontMatrix = [1 / upm, 0, 0, 1 / upm, 0, 0]
        out = io.BytesIO()
        font.save(out)
        return out.getvalue()

    def write(self) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.em != 1.0:
            (self.folder / MARGINS).write_text(_MARGINS, encoding="utf-8")
        for path, faces in itertools.groupby(sorted(self._made), key=lambda made: made[0]):
            plain = self._prepared(path)
            for _, steps in faces:
                font = TTFont(io.BytesIO(plain))
                if steps:
                    _spaced(font, steps * STEP / self.em)
                font.save(str(self.folder / self._made[path, steps]))
