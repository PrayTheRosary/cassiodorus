"""Page-for-page LuaLaTeX: every scanned page becomes one PDF page, of the book's usual size (page_margins.py).

Text is set as LaTeX sets it: each column of lines is a box at its measured place, with the book's type size, leading
and line breaks, and plain text in the rebuilt fonts (latex_blocks.py, latex_words.py, latex_fonts.py). Tables are LaTeX
tables of the printed size (latex_tables.py). Figures and fallback regions are placed as images at their measured boxes,
and printed rules are drawn as lines of their measured length and thickness.
"""

from __future__ import annotations

import os
import statistics
from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.model import (
    TEXT_REGIONS,
    Book,
    Glyph,
    Line,
    Page,
    Region,
    Rule,
    TextStyle,
    to_alternate_character,
)
from cassiodorus.shared.text.writing_systems import POLYGLOSSIA_LANGUAGES
from .latex_blocks import LATEX_MACROS, build_line_tex, choose_nominal_size, build_text_blocks, measure_type_sizes
from .latex_fonts import Faces
from .page_margins import Sheet
from .style_runs import split_style_runs
from .latex_tables import TABLE_PREAMBLE, build_table_tex
from .latex_words import (LANGUAGE_OPTIONS, PLACEHOLDER_FONT, FontCommands, to_points, declare_fallback_fonts,
                          color_tex, format_language_options,
                          find_languages, measure_line_sizes, find_run_font, escape_tex, build_word_tex)


def convert_book_to_latex(book: Book, workspace_root: Path, fonts_dir: Path | None = None,
                          sheets: dict[int, Sheet] | None = None) -> str:
    """One LuaLaTeX document, one output page per scanned page. The fonts as it uses them are written to `fonts_dir`,
    a folder beside it, from which it names its images too, so that the output can be moved; without one it uses the
    rebuilt fonts as they are, and full paths. `sheets` (page_margins.py) says how large
    each page is, by its index, and how its print moves on it; without them pages are as they were scanned."""
    styles = {s.id: s for s in book.styles}
    font_commands = FontCommands(book, workspace_root, Faces())
    sizes = measure_type_sizes(book, font_commands, styles)
    faces = Faces()
    if fonts_dir is not None:
        faces = Faces(fonts_dir, choose_nominal_size(book, sizes, font_commands, styles))
    font_commands = FontCommands(book, workspace_root, faces)
    page_tex = []
    for page in book.pages:
        sheet = ((sheets or {}).get(page.index) or Sheet(to_points(page.width, page.dpi),
                                                         to_points(page.height, page.dpi)))
        # page size may change per page; text area follows it
        page_tex.append(f"\\textwidth={sheet.width:.2f}bp \\textheight={sheet.height:.2f}bp")
        image_paths = {r.fallback_image: _name_image(workspace_root / r.fallback_image, fonts_dir and fonts_dir.parent)
                       for r in page.regions if r.fallback_image}
        page_tex.extend(_build_page(page, sheet, sizes, font_commands, styles, image_paths))
    faces.write()
    default_language = POLYGLOSSIA_LANGUAGES.get(book.languages[0], "english") if book.languages else "english"
    other_languages = sorted(find_languages(book) - {default_language})
    plain_languages = [lang for lang in other_languages if lang not in LANGUAGE_OPTIONS]
    return "\n".join([
        f"% Cassiodorus page-for-page edition of {book.title or book.id}",
        "\\documentclass{article}",
        "\\usepackage{fontspec}",
        "\\usepackage{graphicx}",
        *(["\\usepackage{pict2e}"] if any(page.rules for page in book.pages) else []),  # lines of any slope
        *(TABLE_PREAMBLE if any(r.table for page in book.pages for r in page.regions) else []),
        "\\usepackage{polyglossia}",
        *(["\\usepackage{color}"] if book.inks else []),
        *(f"\\definecolor{{{ink.id}}}{{RGB}}{{{','.join(map(str, ink.rgb))}}}" for ink in book.inks),
        f"\\setmainfont{{{PLACEHOLDER_FONT}}}",
        *declare_fallback_fonts(book),
        f"\\setdefaultlanguage{format_language_options(default_language)}{{{default_language}}}",
        *[f"\\setotherlanguage{format_language_options(lang)}{{{lang}}}" for lang in other_languages
          if lang in LANGUAGE_OPTIONS],
        *([f"\\setotherlanguages{{{','.join(plain_languages)}}}"] if plain_languages else []),
        *faces.preamble(),
        *font_commands.preamble,
        "\\setlength{\\unitlength}{1bp}",
        *LATEX_MACROS,
        "\\hoffset=-1in \\voffset=-1in \\oddsidemargin=0pt \\evensidemargin=0pt \\topmargin=0pt",
        "\\headheight=0pt \\headsep=0pt \\footskip=0pt \\parindent=0pt",
        "\\pagestyle{empty}",
        "\\topskip=0pt \\parskip=0pt",
        "\\begin{document}",
        *page_tex,
        "\\end{document}",
    ]) + "\n"


def _build_page(page: Page, sheet: Sheet, sizes: dict[tuple[int, str], float], font_commands: FontCommands,
                styles: dict[str, TextStyle], image_paths: dict[str, str]) -> list[str]:
    page_height = to_points(page.height, page.dpi)
    # the picture's lower left corner, in the page's own coordinates: all that is on the page moves with it
    left, bottom = 0.0 - sheet.right, page_height + sheet.down - sheet.height
    page_tex = [
        f"% page {page.index + 1}" + (f" (printed {page.label})" if page.label else ""),
        f"\\pagewidth={sheet.width:.2f}bp \\pageheight={sheet.height:.2f}bp",
        # a box of no height holds the page's picture: TeX's page builder never sees it overflow, so
        # one scanned page is exactly one output page
        f"\\vbox to 0pt{{\\hbox{{\\begin{{picture}}({sheet.width:.2f},{sheet.height:.2f})({left:.2f},{bottom:.2f})",
    ]
    tables = {r.id: _build_table(page, r, font_commands, styles) for r in page.regions
              if r.table is not None and r.fallback_image is None}
    table_rule_indices = {n for _, drawn in tables.values() for n in drawn}
    page_tex += [_build_rule(page, rule) for n, rule in enumerate(page.rules) if n not in table_rule_indices]
    drop_caps: dict[str, tuple[float, float, str]] = {}
    unplaced_drop_caps = []  # drop caps that no line begins with
    for initial in page.initials:
        if (initial.letter.style_id in font_commands and initial.letter.origin is not None
            and initial.letter.baseline is not None):
            drop_cap = _build_drop_cap(page, initial.letter, font_commands, styles)
            if initial.line_id is None or drop_caps.setdefault(initial.line_id, drop_cap) is not drop_cap:
                unplaced_drop_caps.append(drop_cap)
    pending_regions: list[Region] = []  # regions of text one after the other, set together

    def set_blocks() -> None:
        page_tex.extend(build_text_blocks(page, pending_regions, sizes, drop_caps, font_commands, styles))
        pending_regions.clear()

    for region in sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0)):
        if region.fallback_image is not None or region.type not in TEXT_REGIONS:
            page_tex.append(_build_image(page, region, image_paths.get(region.fallback_image or "")))
        elif region.id in tables:
            set_blocks()
            page_tex.append(tables[region.id][0])
            cell_line_ids = {i for cell in region.table.cells for i in cell.line_ids}
            if loose_lines := [ln for ln in region.lines
                               if ln.id not in cell_line_ids]:  # print found in the table later
                pending_regions.append(replace(region, lines=loose_lines, table=None))
                set_blocks()
        else:
            pending_regions.append(region)
    set_blocks()
    page_tex += [f"\\put({x:.2f},{page_height - y:.2f}){{{text}}}"
                 for x, y, text in [*drop_caps.values(), *unplaced_drop_caps]]
    page_tex += ["\\end{picture}}\\vss}", "\\newpage"]
    return page_tex


def _build_table(page: Page, region: Region, font_commands: FontCommands,
                 styles: dict[str, TextStyle]) -> tuple[str, list[int]]:
    """A table, and which of the page's rules it draws."""
    sizes = measure_line_sizes(replace(region, lines=[ln for ln in region.lines if not ln.turned]), page.dpi,
                               font_commands)

    def set_line(line: Line) -> tuple[float, float, str] | None:
        if line.turned:
            usual_size = statistics.median(sizes.values()) if sizes else to_points(line.box.w, page.dpi)
            placed = _build_turned_line(page, line, min(to_points(line.box.w, page.dpi), usual_size), font_commands,
                                        styles)
        else:
            placed = build_line_tex(page, line, sizes[line.id], font_commands, styles)
        return placed and (placed[0] * page.dpi / 72.0, *placed[1:])

    return build_table_tex(page, region, set_line)


def _build_turned_line(page: Page, line: Line, size: float, font_commands: FontCommands,
                       styles: dict[str, TextStyle]) -> tuple[float, float, str] | None:
    """A line printed sideways: its TeX, turned, with the place of its left corner where it begins: the lower one of a
    line that reads upwards, the upper one of one that reads downwards."""
    is_downward = line.turned == 270
    words = [w for w in sorted(line.words, key=lambda w: w.box.y if is_downward else -w.box.bottom) if w.text]
    if not words:
        return None
    font = find_run_font(words[0], split_style_runs(words[0])[0].style_id, font_commands)
    text = " ".join(build_word_tex(word, font_commands, styles) for word in words)
    return to_points(line.box.x, page.dpi), line.box.y if is_downward else line.box.bottom, (
        f"{font}\\cesize{{{size:.2f}}}{{{size * 1.2:.2f}}}"
        f"\\rotatebox{{{line.turned}}}{{\\cefit{{{max(to_points(line.box.h, page.dpi), 0.5):.1f}}}{{{text}}}}}")


def _name_image(path: Path, tex_folder: Path | None) -> str:
    """An image's path as the document in this folder names it: from there on, or in full without one."""
    return Path(os.path.relpath(path.resolve(), tex_folder.resolve())).as_posix() if tex_folder else str(path.resolve())


def _build_image(page: Page, region: Region, path: str | None) -> str:
    dpi = page.dpi
    x, y = to_points(region.box.x, dpi), to_points(page.height - region.box.bottom, dpi)
    w, h = to_points(region.box.w, dpi), to_points(region.box.h, dpi)
    if path:
        size_options = f"width={w:.2f}bp,height={h:.2f}bp"
        return f"\\put({x:.2f},{y:.2f}){{\\includegraphics[{size_options}]{{{path}}}}}"
    return f"\\put({x:.2f},{y:.2f}){{\\framebox({w:.2f},{h:.2f}){{}}}}"  # crop not produced yet


def _build_rule(page: Page, rule: Rule) -> str:
    x0, y0, x1, y1 = (to_points(v, page.dpi) for v in (rule.x0, page.height - rule.y0, rule.x1, page.height - rule.y1))
    line = f"\\linethickness{{{to_points(rule.thickness, page.dpi):.2f}bp}}\\Line({x0:.2f},{y0:.2f})({x1:.2f},{y1:.2f})"
    return f"\\put(0,0){{{color_tex(rule.ink, line)}}}"


def _build_drop_cap(page: Page, letter: Glyph, font_commands: FontCommands,
                    styles: dict[str, TextStyle]) -> tuple[float, float, str]:
    """A drop cap in its font, and where its print stands: page x and its baseline (bp)."""
    size, font = styles[letter.style_id].size_pt, font_commands[letter.style_id]
    character = font_commands.faces.letter(font_commands["@" + font], to_alternate_character(letter.text)
                                           if letter.variant else letter.text)
    tex = f"{font}\\fontsize{{{size:.2f}bp}}{{{size:.2f}bp}}\\selectfont {color_tex(letter.ink, escape_tex(character))}"
    return to_points(letter.origin, page.dpi), to_points(letter.baseline, page.dpi), tex
