"""Stage 7, emit: ALTO XML per page, the LaTeX book with its printed rules and margins made even, the tables as data
and the run report, with a last check that no ink is missing."""

from __future__ import annotations

import json

from cassiodorus.shared.core.stage_runner import RunEnv, stage
from cassiodorus.shared.model import Book
from .alto_xml import page_to_alto
from .rule_corrections import corrected
from .table_csv import write_tables
from .ink_check import check_ink
from .latex_page import book_to_latex
from .page_margins import sheets
from .quality_report import build_report


@stage(7, "emit", "3")
def write_outputs(book: Book, env: RunEnv) -> Book:
    ws = env.workspace
    alto_dir = ws.out_dir("alto")
    for page in book.pages:
        page_to_alto(book, page).write(alto_dir / f"{page.index:04d}.xml", encoding="utf-8", xml_declaration=True)
    latex = ws.out_dir("latex")
    meant = corrected(book, ws, env.workers)
    (latex / "book.tex").write_text(book_to_latex(meant, ws.root, latex / "fonts", sheets(meant)))
    write_tables(book, ws.out_dir("tables"))
    report = build_report(book, check_ink(book, ws, env.workers))
    (ws.out_dir("report") / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return book
