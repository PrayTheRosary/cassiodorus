"""Stage 9, emit: ALTO XML per page, the LaTeX book with its printed rules and margins made even, its plain text, the
tables as data and the run report, with a last check that no ink is missing."""

from __future__ import annotations

import json

from cassiodorus.shared.core.stage_runner import RunEnvironment, stage
from cassiodorus.shared.model import Book
from .alto_xml import convert_page_to_alto
from .correction_summary import summarize_corrections
from .rule_corrections import correct_rules
from .table_csv import write_tables
from .ink_check import check_ink
from .latex_page import convert_book_to_latex
from .page_margins import plan_sheets
from .font_check import check_font
from .plain_text import convert_book_to_text
from .quality_report import build_report


@stage(9, "emit", "3")
def write_outputs(book: Book, environment: RunEnvironment) -> Book:
    workspace = environment.workspace
    alto_dir = workspace.make_output_folder("alto")
    for page in book.pages:
        convert_page_to_alto(book, page).write(alto_dir / f"{page.index:04d}.xml", encoding="utf-8",
                                               xml_declaration=True)
    latex_dir = workspace.make_output_folder("latex")
    corrected_book = correct_rules(book, workspace, environment.workers)
    sheets = plan_sheets(corrected_book)
    book_tex = convert_book_to_latex(corrected_book, workspace.root, latex_dir / "fonts", sheets)
    (latex_dir / "book.tex").write_text(book_tex)
    write_tables(book, workspace.make_output_folder("tables"))
    font_faults = {font.id: check_font(workspace.to_absolute(font.path), "Latf" in font.scripts)
                   for font in book.fonts if font.path}
    text_path = workspace.make_output_folder("text") / "book.txt"
    text_path.write_text(convert_book_to_text(book), encoding="utf-8")
    report = build_report(book, check_ink(book, workspace, environment.workers),
                          summarize_corrections(book, corrected_book, sheets), font_faults)
    (workspace.make_output_folder("report") / "report.json").write_text(json.dumps(report, ensure_ascii=False,
                                                                                   indent=1))
    return book
