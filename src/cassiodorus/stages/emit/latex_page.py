"""Page-for-page LuaLaTeX: every scanned page becomes one PDF page, of the book's usual size (page_margins.py).

Text is set as LaTeX sets it: each column of lines is a box at its measured place, with the book's type size, leading
and line breaks, and plain text in the rebuilt fonts (latex_blocks.py, latex_words.py, latex_fonts.py). Tables are LaTeX tables of the
printed size (latex_tables.py). Figures and fallback regions are placed as images at their measured boxes, and printed rules
are drawn as lines of their measured length and thickness.
"""

from __future__ import annotations

import statistics
from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.model import TEXT_REGIONS, Book, Glyph, Line, Page, Region, Rule, TextStyle, alternate
from cassiodorus.shared.text.writing_systems import POLYGLOSSIA
from .latex_blocks import MACROS, line_text, nominal_size, text_blocks, type_sizes
from .latex_fonts import Faces
from .page_margins import Sheet
from .style_runs import style_runs
from .latex_tables import PREAMBLE, table_tex
from .latex_words import (LANGUAGE_OPTIONS, PLACEHOLDER_FONT, FontCommands, bp, fallback_fonts, inked, language_options,
                          languages, line_sizes, run_font, tex_escape, word_tex)


def _set_turned(page: Page, line: Line, size: float, font_cmds: FontCommands,
                styles: dict[str, TextStyle]) -> tuple[float, float, str] | None:
    """A line printed sideways, that reads upwards: its TeX, turned, with its lower left corner's place."""
    words = [w for w in sorted(line.words, key=lambda w: -w.box.bottom) if w.text]
    if not words:
        return None
    font = run_font(words[0], style_runs(words[0])[0].style_id, font_cmds)
    text = " ".join(word_tex(word, font_cmds, styles) for word in words)
    return bp(line.box.x, page.dpi), line.box.bottom, (
        f"{font}\\cesize{{{size:.2f}}}{{{size * 1.2:.2f}}}"
        f"\\rotatebox{{{line.turned}}}{{\\cefit{{{max(bp(line.box.h, page.dpi), 0.5):.1f}}}{{{text}}}}}")


def _table(page: Page, region: Region, font_cmds: FontCommands,
           styles: dict[str, TextStyle]) -> tuple[str, list[int]]:
    """A table, and which of the page's rules it draws."""
    sizes = line_sizes(replace(region, lines=[ln for ln in region.lines if not ln.turned]), page.dpi, font_cmds)

    def set_line(line: Line) -> tuple[float, float, str] | None:
        if line.turned:
            usual = statistics.median(sizes.values()) if sizes else bp(line.box.w, page.dpi)
            placed = _set_turned(page, line, min(bp(line.box.w, page.dpi), usual), font_cmds, styles)
        else:
            placed = line_text(page, line, sizes[line.id], font_cmds, styles)
        return placed and (placed[0] * page.dpi / 72.0, *placed[1:])

    return table_tex(page, region, set_line)


def _drop_cap(page: Page, letter: Glyph, font_cmds: FontCommands,
              styles: dict[str, TextStyle]) -> tuple[float, float, str]:
    """A drop cap in its font, and where its print stands: page x and its baseline (bp)."""
    size, cmd = styles[letter.style_id].size_pt, font_cmds[letter.style_id]
    char = font_cmds.faces.letter(font_cmds["@" + cmd], alternate(letter.text) if letter.variant else letter.text)
    text = f"{cmd}\\fontsize{{{size:.2f}bp}}{{{size:.2f}bp}}\\selectfont {inked(letter.ink, tex_escape(char))}"
    return bp(letter.origin, page.dpi), bp(letter.baseline, page.dpi), text


def _image(page: Page, region: Region, path: str | None, root: Path) -> str:
    dpi = page.dpi
    x, y = bp(region.box.x, dpi), bp(page.height - region.box.bottom, dpi)
    w, h = bp(region.box.w, dpi), bp(region.box.h, dpi)
    if path:
        size = f"width={w:.2f}bp,height={h:.2f}bp"
        return f"\\put({x:.2f},{y:.2f}){{\\includegraphics[{size}]{{{(root / path).resolve()}}}}}"
    return f"\\put({x:.2f},{y:.2f}){{\\framebox({w:.2f},{h:.2f}){{}}}}"  # crop not produced yet


def _rule(page: Page, rule: Rule) -> str:
    x0, y0, x1, y1 = (bp(v, page.dpi) for v in (rule.x0, page.height - rule.y0, rule.x1, page.height - rule.y1))
    line = f"\\linethickness{{{bp(rule.thickness, page.dpi):.2f}bp}}\\Line({x0:.2f},{y0:.2f})({x1:.2f},{y1:.2f})"
    return f"\\put(0,0){{{inked(rule.ink, line)}}}"


def _page(page: Page, sheet: Sheet, sizes: dict[tuple[int, str], float], font_cmds: FontCommands,
          styles: dict[str, TextStyle], root: Path) -> list[str]:
    h = bp(page.height, page.dpi)
    # the picture's lower left corner, in the page's own coordinates: all that is on the page moves with it
    left, foot = 0.0 - sheet.right, h + sheet.down - sheet.height
    out = [f"% page {page.index + 1}" + (f" (printed {page.label})" if page.label else ""),
           f"\\pagewidth={sheet.width:.2f}bp \\pageheight={sheet.height:.2f}bp",
           # a box of no height holds the page's picture: TeX's page builder never sees it overflow, so
           # one scanned page is exactly one output page
           f"\\vbox to 0pt{{\\hbox{{\\begin{{picture}}({sheet.width:.2f},{sheet.height:.2f})({left:.2f},{foot:.2f})"]
    tables = {r.id: _table(page, r, font_cmds, styles) for r in page.regions
              if r.table is not None and r.fallback_image is None}
    in_tables = {n for _, drawn in tables.values() for n in drawn}
    out += [_rule(page, rule) for n, rule in enumerate(page.rules) if n not in in_tables]
    drops: dict[str, tuple[float, float, str]] = {}
    alone = []  # drop caps that no line begins with
    for i in page.initials:
        if i.letter.style_id in font_cmds and i.letter.origin is not None and i.letter.baseline is not None:
            drop = _drop_cap(page, i.letter, font_cmds, styles)
            if i.line_id is None or drops.setdefault(i.line_id, drop) is not drop:
                alone.append(drop)
    blocks: list[Region] = []  # regions of text one after the other, set together

    def set_blocks() -> None:
        out.extend(text_blocks(page, blocks, sizes, drops, font_cmds, styles))
        blocks.clear()

    for region in sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0)):
        if region.fallback_image is not None or region.type not in TEXT_REGIONS:
            out.append(_image(page, region, region.fallback_image, root))
        elif region.id in tables:
            set_blocks()
            out.append(tables[region.id][0])
            held = {i for cell in region.table.cells for i in cell.line_ids}
            if rest := [ln for ln in region.lines if ln.id not in held]:  # print found in the table later
                blocks.append(replace(region, lines=rest, table=None))
                set_blocks()
        else:
            blocks.append(region)
    set_blocks()
    out += [f"\\put({x:.2f},{h - y:.2f}){{{text}}}" for x, y, text in [*drops.values(), *alone]]
    out += ["\\end{picture}}\\vss}", "\\newpage"]
    return out


def book_to_latex(book: Book, workspace_root: Path, fonts_dir: Path | None = None,
                  sheets: dict[int, Sheet] | None = None) -> str:
    """One LuaLaTeX document, one output page per scanned page. The fonts as it uses them are written to `fonts_dir`,
    a folder beside it; without one it uses the rebuilt fonts as they are. `sheets` (page_margins.py) says how large each
    page is, by its index, and how its print moves on it; without them pages are as they were scanned."""
    styles = {s.id: s for s in book.styles}
    font_cmds = FontCommands(book, workspace_root, Faces())
    sizes = type_sizes(book, font_cmds, styles)
    faces = Faces()
    if fonts_dir is not None:
        faces = Faces(fonts_dir, nominal_size(book, sizes, font_cmds, styles))
    font_cmds = FontCommands(book, workspace_root, faces)
    pages = []
    for page in book.pages:
        sheet = (sheets or {}).get(page.index) or Sheet(bp(page.width, page.dpi), bp(page.height, page.dpi))
        # page size may change per page; text area follows it
        pages.append(f"\\textwidth={sheet.width:.2f}bp \\textheight={sheet.height:.2f}bp")
        pages.extend(_page(page, sheet, sizes, font_cmds, styles, workspace_root))
    faces.write()
    default = POLYGLOSSIA.get(book.languages[0], "english") if book.languages else "english"
    others = sorted(languages(book) - {default})
    plain = [lang for lang in others if lang not in LANGUAGE_OPTIONS]
    return "\n".join([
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
        *fallback_fonts(book),
        f"\\setdefaultlanguage{language_options(default)}{{{default}}}",
        *[f"\\setotherlanguage{language_options(lang)}{{{lang}}}" for lang in others if lang in LANGUAGE_OPTIONS],
        *([f"\\setotherlanguages{{{','.join(plain)}}}"] if plain else []),
        *font_cmds.preamble,
        "\\setlength{\\unitlength}{1bp}",
        *MACROS,
        *faces.preamble(),
        "\\hoffset=-1in \\voffset=-1in \\oddsidemargin=0pt \\evensidemargin=0pt \\topmargin=0pt",
        "\\headheight=0pt \\headsep=0pt \\footskip=0pt \\parindent=0pt",
        "\\pagestyle{empty}",
        "\\topskip=0pt \\parskip=0pt",
        "\\begin{document}",
        *pages,
        "\\end{document}",
    ]) + "\n"
