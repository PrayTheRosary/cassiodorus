"""Page-for-page LuaLaTeX: every scanned page becomes one PDF page of the same size.

Each text line is placed at its measured baseline and stretched to its measured width (stretchable
interword spaces), so line breaks match the scan exactly and the text stays selectable. Figures and
fallback regions are placed as images at their measured boxes.

Inside a line, the font, size, language and direction switch wherever a word (or part of a word)
changes style, language or script. Directions use LuaTeX's own \\textdir, so no bidi package is
needed; languages use polyglossia, for hyphenation patterns and language-specific typesetting rules.
Until rebuilt fonts exist, text is set in FreeSerif (in TeX Live), which covers all four scripts.
"""

from __future__ import annotations

from pathlib import Path

from ..model import TEXT_REGIONS, Book, Direction, Line, Page, Region, TextStyle, Word
from ..scripts import POLYGLOSSIA, script_info
from .runs import style_runs

PLACEHOLDER_FONT = "FreeSerif"

_TEX_ESCAPES = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
                "^": r"\textasciicircum{}", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}"}


def tex_escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


def _bp(px: float, dpi: float) -> float:
    return px * 72.0 / dpi


def _font_commands(book: Book, root: Path) -> tuple[list[str], dict[str, str]]:
    """\\newfontfamily for each rebuilt font; maps style id -> font switch command."""
    preamble, by_style = [], {}
    fonts = {f.id: f for f in book.fonts if f.path}
    for i, font in enumerate(fonts.values()):
        path = (root / font.path).resolve()
        cmd = f"\\cefont{chr(ord('A') + i % 26)}{i // 26 or ''}"
        preamble.append(f"\\newfontfamily{cmd}{{{path.name}}}[Path={path.parent}/]")
        for style in book.styles:
            if style.font_id == font.id:
                by_style[style.id] = cmd
    return preamble, by_style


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


def _line(page: Page, line: Line, font_cmds: dict[str, str], styles: dict[str, TextStyle]) -> str:
    dpi = page.dpi
    if not line.words:
        return ""
    # Each piece of text with its switches (font, size, language, direction); joined by "" inside a word.
    pieces: list[tuple[tuple[str, float | None, str, Direction], str, str]] = []
    for i, word in enumerate(line.words):
        lang = _language(word)
        direction = script_info(word.script).direction if word.script else line.direction
        for j, run in enumerate(style_runs(word)):
            style = styles.get(run.style_id or "")
            key = (font_cmds.get(run.style_id or "", ""), style.size_pt if style else None, lang, direction)
            pieces.append((key, tex_escape(run.text), " " if i and not j else ""))
    groups: list[tuple[tuple, str, str]] = []  # (key, text, joiner before the group)
    for key, text, joiner in pieces:
        if groups and groups[-1][0] == key:
            groups[-1] = (key, groups[-1][1] + joiner + text, groups[-1][2])
        else:
            groups.append((key, text, joiner))
    body = "".join(joiner + _run_tex(key, text, line.direction) for key, text, joiner in groups)
    base_y = line.baseline.y_at(line.box.x) if line.baseline else line.box.bottom
    x, y = _bp(line.box.x, dpi), _bp(page.height - base_y, dpi)
    width = _bp(line.box.w, dpi)
    size = max(_bp(line.box.h, dpi) * 0.72, 4.0)  # line default until the typography loop measures sizes
    direction = r"\textdir TRT" if line.direction == Direction.RTL else ""
    return (f"\\put({x:.2f},{y:.2f}){{\\hbox to {width:.2f}bp{{{direction}\\fontsize{{{size:.2f}bp}}"
            f"{{{size * 1.2:.2f}bp}}\\selectfont\\spaceskip=0pt plus 1fill\\relax {body}}}}}")


def _image(page: Page, region: Region, path: str | None, root: Path) -> str:
    dpi = page.dpi
    x, y = _bp(region.box.x, dpi), _bp(page.height - region.box.bottom, dpi)
    w, h = _bp(region.box.w, dpi), _bp(region.box.h, dpi)
    if path:
        return f"\\put({x:.2f},{y:.2f}){{\\includegraphics[width={w:.2f}bp,height={h:.2f}bp]{{{(root / path).resolve()}}}}}"
    return f"\\put({x:.2f},{y:.2f}){{\\framebox({w:.2f},{h:.2f}){{}}}}"  # crop not produced yet


def _page(page: Page, font_cmds: dict[str, str], styles: dict[str, TextStyle], root: Path) -> list[str]:
    w, h = _bp(page.width, page.dpi), _bp(page.height, page.dpi)
    out = [f"% page {page.index + 1}" + (f" (printed {page.label})" if page.label else ""),
           f"\\pagewidth={w:.2f}bp \\pageheight={h:.2f}bp",
           # a box of no height holds the page's picture: TeX's page builder never sees it overflow, so
           # one scanned page is exactly one output page
           f"\\vbox to 0pt{{\\hbox{{\\begin{{picture}}({w:.2f},{h:.2f})(0,0)"]
    for region in sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0)):
        if region.fallback_image is not None or region.type not in TEXT_REGIONS:
            out.append(_image(page, region, region.fallback_image, root))
        else:
            out.extend(s for s in (_line(page, line, font_cmds, styles) for line in region.lines) if s)
    out += ["\\end{picture}}\\vss}", "\\newpage"]
    return out


def book_to_latex(book: Book, workspace_root: Path) -> str:
    """One LuaLaTeX document, one output page per scanned page."""
    fonts, font_cmds = _font_commands(book, workspace_root)
    styles = {s.id: s for s in book.styles}
    default = POLYGLOSSIA.get(book.languages[0], "english") if book.languages else "english"
    others = sorted(_languages(book) - {default})
    lines = [
        f"% Cassiodorus page-for-page edition of {book.title or book.id}",
        "\\documentclass{article}",
        "\\usepackage{fontspec}",
        "\\usepackage{graphicx}",
        "\\usepackage{polyglossia}",
        f"\\setmainfont{{{PLACEHOLDER_FONT}}}",
        f"\\setdefaultlanguage{{{default}}}",
        *([f"\\setotherlanguages{{{','.join(others)}}}"] if others else []),
        *fonts,
        "\\setlength{\\unitlength}{1bp}",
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
    return "\n".join(lines) + "\n"
