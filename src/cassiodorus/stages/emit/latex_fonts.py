"""The rebuilt fonts as the finished PDF has them.

The document's text is plain text in LaTeX boxes: kerning and ligatures are the font's. Three things are
fitted to the document, in the fonts' files beside it, one for each printed font, and as they are loaded:

- *Nominal size.* A PDF holds letters at their places, and most readers work out its words and columns from these alone.
  Poppler (XReader, Evince, Okular) takes two words for neighbours in a column when less than 0.7 of the font size lies
  between them, and two lines for neighbours when their baselines are up to 1.5 font sizes apart. But the size of a font
  is only a name: the same letters can be 10 pt of one font or 7 pt of another with larger glyphs. In a book whose
  columns stand close together the fonts get as small a size as still joins the lines (`em`).
  Up to three words beside a short block are taken into it from 0.7 to one font size away, so where the columns are that
  close the first and last letter of each line has a form without the paper at its outer side (MARGIN_SCRIPT_NAME): the
  letters stand where they did, but the words end sooner and begin later.
- *Letterspaced type* (headings, words set apart in Fraktur) is the same font file, loaded with every letter so much
  wider (SPACING_SCRIPT_NAME). LaTeX's own letterspacing puts gaps between the letters, and such readers part a word at
  gaps of 0.1 em.
- *Second shapes* of letters (a small capital under the capital's name) have characters that LuaTeX passes on to the PDF
  as the letter they are.
"""

from __future__ import annotations

from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.scaleUpem import scale_upem

from cassiodorus.shared.model import ALTERNATE_CODE_POINT_OFFSET

MAX_LINE_DISTANCE_FONT_SIZES = 1.5  # font sizes between the lines of a column at most
LETTER_SPACING_STEP_EM = 0.02  # em: type is letterspaced by multiples of it
# em above and below the baseline that a selected line is colored
SELECTION_ASCENT_EM, SELECTION_DESCENT_EM = 0.75, 0.25
SECOND_SHAPE_BASE_CODE = 0xE000  # the second shapes' characters (Private Use Area)
FIRST_MARGIN_FORM_CODE, LAST_MARGIN_FORM_CODE = 0xE200, 0xF8FF  # those of the letters at a margin
MARGIN_TRIM_EM = 0.14  # em of its ink that a letter at a margin leaves out of its width
LINE_BEGIN_SUFFIX, LINE_END_SUFFIX = ".begin", ".end"  # what their glyphs' names end in
MARGIN_SCRIPT_NAME, SPACING_SCRIPT_NAME = "margins.lua", "letterspacing.lua"
# LuaTeX puts a font into the PDF once for each full name, with the widths of the letters it was loaded with
_SPACING_LUA = """-- "cespacing=X" loads a font with its letters X em wider, but for the last of a line (by Cassiodorus)
local function widen(font, _, em)
  local extra = tonumber(em) * font.parameters.size
  local descriptions = font.shared.rawdata.descriptions
  for char, letter in next, font.characters do
    local name = descriptions[char] and descriptions[char].name or ""
    if letter.width and not name:find("%.end$") then letter.width = math.max(letter.width + extra, 0) end
  end
  font.fullname = (font.fullname or font.name) .. " spaced " .. em
end

fonts.constructors.features.otf.register{name = "cespacing", description = "letters set apart",
                                         manipulators = {node = widen}}
"""
_MARGIN_LUA = """-- The first and last letters of a box's lines, set in their forms for the margin (made by Cassiodorus)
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


class Faces:
    """The fonts of one document. Without a folder to write them to, they are used as they are."""

    def __init__(self, folder: Path | None = None, em: float = 1.0):
        self.folder = folder
        self.em = em if folder else 1.0  # the fonts' nominal size, as a share of their true one
        self._second_shapes: dict[str,
                                  dict[str, str]] = {}  # each font's second shapes used: their character -> the PDF's
        self._font_paths: set[Path] = set()
        self._has_spaced_type = False

    def get_file_and_options(self, path: Path, steps: int = 0) -> tuple[str, str]:
        """The file of this font, and fontspec's options to load it with its letters so many `LETTER_SPACING_STEP_EM`
        farther apart."""
        if self.folder is None:
            return path.name, f"Path={path.parent}/" + (f",LetterSpace={100 * steps * LETTER_SPACING_STEP_EM:.0f}"
                                                        if steps else "")
        self._font_paths.add(path)
        self._has_spaced_type |= steps != 0
        # no letters joined where they stand apart
        spacing = f",RawFeature={{cespacing={steps * LETTER_SPACING_STEP_EM / self.em:.4f},-liga}}" if steps else ""
        scale = f",Scale={self.em:.4f}" if self.em != 1.0 else ""
        # not LuaTeX's HarfBuzz mode, polyglossia's usual one: it does not take a private character's text from its name
        return path.name, f"Path={self.folder.name}/,Renderer=Node{scale}{spacing}"

    def letter(self, path: str, char: str) -> str:
        """The character to set `char` with."""
        if self.folder is None or len(char) != 1 or ord(char) < ALTERNATE_CODE_POINT_OFFSET:
            return char
        second_shapes = self._second_shapes.setdefault(path, {})
        return second_shapes.setdefault(char, chr(SECOND_SHAPE_BASE_CODE + len(second_shapes)))

    def preamble(self) -> list[str]:
        """What loads the scripts, before the fonts are declared."""
        return [f"\\directlua{{dofile('{self.folder.name}/{name}')}}" for name in self._choose_scripts()]

    def write(self) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        for name, script in self._choose_scripts().items():
            (self.folder / name).write_text(script, encoding="utf-8")
        for old_file in self.folder.glob("*.otf"):  # of an earlier run
            if old_file.name not in {font_path.name for font_path in self._font_paths}:
                old_file.unlink()
        for font_path in sorted(self._font_paths):
            self._prepare_font(str(font_path)).save(str(self.folder / font_path.name))

    def _choose_scripts(self) -> dict[str, str]:
        return (({MARGIN_SCRIPT_NAME: _MARGIN_LUA} if self.em != 1.0 else {})
                | ({SPACING_SCRIPT_NAME: _SPACING_LUA} if self._has_spaced_type else {}))

    def _prepare_font(self, font_path: str) -> TTFont:
        """The font with its nominal size, its second shapes' characters, and how high a selected line is colored."""
        font = TTFont(font_path)
        units_per_em = font["head"].unitsPerEm
        for cmap in (table.cmap for table in font["cmap"].tables if table.isUnicode()):
            cmap.update({ord(char): cmap[ord(shape)] for shape, char in self._second_shapes.get(font_path, {}).items()
                         if ord(shape) in cmap})
        hhea_table, os2_table = font["hhea"], font["OS/2"]
        hhea_table.ascent = os2_table.sTypoAscender = os2_table.usWinAscent = round(SELECTION_ASCENT_EM * units_per_em)
        hhea_table.descent = os2_table.sTypoDescender = -round(SELECTION_DESCENT_EM * units_per_em)
        os2_table.usWinDescent = round(SELECTION_DESCENT_EM * units_per_em)
        if self.em != 1.0:
            _add_margin_forms(font)
            _enlarge(font, round(units_per_em / self.em))
            font["head"].unitsPerEm = units_per_em
            font["CFF "].cff.topDictIndex[0].FontMatrix = [1 / units_per_em, 0, 0, 1 / units_per_em, 0, 0]
        return font


def _enlarge(font: TTFont, units_per_em: int) -> None:
    """The font with this many units to its em. scale_upem rounds each step of an outline by itself, and the errors add
    up along it: an initial of 2,477 steps came out more than twice as wide, and torn. So the outlines are drawn anew,
    each point rounded where it stands."""
    ratio, glyph_set, pen_by_name = units_per_em / font["head"].unitsPerEm, font.getGlyphSet(), {}
    for glyph_name in font.getGlyphOrder():
        pen_by_name[glyph_name] = T2CharStringPen(round(font["hmtx"].metrics[glyph_name][0] * ratio), None)
        glyph_set[glyph_name].draw(TransformPen(pen_by_name[glyph_name], (ratio, 0, 0, ratio, 0, 0)))
    scale_upem(font, units_per_em)
    top_dict = font["CFF "].cff.topDictIndex[0]
    for glyph_name, pen in pen_by_name.items():
        top_dict.CharStrings[glyph_name] = pen.getCharString(private=top_dict.Private,
                                                             globalSubrs=top_dict.CharStrings.globalSubrs)


def _add_margin_forms(font: TTFont) -> None:
    """Two more forms of every letter, for a line's ends: one that begins at its ink and one that ends there."""
    top_dict, units_per_em, metrics = font["CFF "].cff.topDictIndex[0], font["head"].unitsPerEm, font["hmtx"].metrics
    charstrings, glyph_set, next_code = top_dict.CharStrings, font.getGlyphSet(), FIRST_MARGIN_FORM_CODE
    cmaps = [table.cmap for table in font["cmap"].tables if table.isUnicode()]
    for glyph_name in list(font.getGlyphOrder()):
        bounds_pen = BoundsPen(glyph_set)
        glyph_set[glyph_name].draw(bounds_pen)
        if bounds_pen.bounds is None or next_code + 1 > LAST_MARGIN_FORM_CODE:
            continue
        width, left_bearing = metrics[glyph_name]
        trim = round(MARGIN_TRIM_EM * units_per_em)
        forms = (LINE_BEGIN_SUFFIX, width - left_bearing - trim, left_bearing + trim), (LINE_END_SUFFIX,
                                                                                        bounds_pen.bounds[2] - trim, 0)
        for suffix, form_width, shift in forms:
            form_pen = T2CharStringPen(max(round(form_width), 0), glyph_set)
            glyph_set[glyph_name].draw(TransformPen(form_pen, (1, 0, 0, 1, -shift, 0)))
            charstrings.charStringsIndex.append(form_pen.getCharString(private=top_dict.Private,
                                                                       globalSubrs=charstrings.globalSubrs))
            charstrings.charStrings[glyph_name + suffix] = len(charstrings.charStringsIndex) - 1
            top_dict.charset.append(glyph_name + suffix)
            metrics[glyph_name + suffix] = (max(round(form_width), 0), left_bearing - shift)
            for cmap in cmaps:
                cmap[next_code] = glyph_name + suffix
            next_code += 1
    font.setGlyphOrder(top_dict.charset)
    font["maxp"].numGlyphs = len(top_dict.charset)
