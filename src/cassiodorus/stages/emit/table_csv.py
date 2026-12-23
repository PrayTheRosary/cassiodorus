"""The contents of the book's tables as data: a CSV file for each, named after its page and place (p0012-table0.csv).

A row for each row of the table, the head's first, as printed: nothing is worked out or put right, and a ditto mark is
a ditto mark. An entry over several rows or columns stands in the first of them. Leaders are left out.
"""

from __future__ import annotations

import csv
from pathlib import Path

from cassiodorus.shared.model import Book, Line, Region


def _said(lines: list[Line]) -> str:
    return " ".join(w.text for ln in lines for w in ln.words if w.text.strip(".·"))


def table_rows(region: Region) -> list[list[str]]:
    """What the entries of a table region say, row by row."""
    table, lines = region.table, {ln.id: ln for ln in region.lines}
    out = [[""] * (len(table.columns) - 1) for _ in table.rows[1:]]
    for cell in table.cells:
        out[cell.row][cell.column] = _said([lines[i] for i in cell.line_ids if i in lines])
    return out


def write_tables(book: Book, folder: Path) -> int:
    """Writes the files, in place of those of an earlier run; how many there are."""
    for old in folder.glob("p*-table*.csv"):
        old.unlink()
    tables = [r for page in book.pages for r in page.regions if r.table is not None and r.fallback_image is None]
    for region in tables:
        with (folder / f"{region.id}.csv").open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(table_rows(region))
    return len(tables)
