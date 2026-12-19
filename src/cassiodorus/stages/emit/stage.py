"""Stage 7, emit: ALTO XML per page, the LaTeX book, its plain text and the run report, with a last check that no
ink is missing."""

from __future__ import annotations

import json

from cassiodorus.shared.core.run import RunEnv, stage
from cassiodorus.shared.model import Book
from .alto import page_to_alto
from .inkcheck import check_ink
from .latex_page import book_to_latex
from .report import build_report
from .text import book_to_text


@stage(7, "emit", "3")
def write_outputs(book: Book, env: RunEnv) -> Book:
    ws = env.workspace
    alto_dir = ws.out_dir("alto")
    for page in book.pages:
        page_to_alto(book, page).write(alto_dir / f"{page.index:04d}.xml", encoding="utf-8", xml_declaration=True)
    (ws.out_dir("latex") / "book.tex").write_text(book_to_latex(book, ws.root))
    (ws.out_dir("text") / "book.txt").write_text(book_to_text(book), encoding="utf-8")
    report = build_report(book, check_ink(book, ws, env.workers))
    (ws.out_dir("report") / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return book
