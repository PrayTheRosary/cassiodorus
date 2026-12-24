"""The contents of the book's tables as data: a CSV file for each, named after its page and place (p0012-table0.csv).

A row for each row of the table, the head's first, as printed: nothing is worked out or put right, and a ditto mark is
a ditto mark. An entry over several rows or columns stands in the first of them. Leaders are left out.
"""

from __future__ import annotations

import csv
from pathlib import Path

from cassiodorus.shared.model import Book, Line, Region


def write_tables(book: Book, folder: Path) -> int:
    """Writes the files, in place of those of an earlier run; how many there are."""
    for old_file in folder.glob("p*-table*.csv"):
        old_file.unlink()
    tables = [r for page in book.pages for r in page.regions if r.table is not None and r.fallback_image is None]
    for region in tables:
        with (folder / f"{region.id}.csv").open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(read_table_rows(region))
    return len(tables)


def read_table_rows(region: Region) -> list[list[str]]:
    """What the entries of a table region say, row by row."""
    table, lines = region.table, {ln.id: ln for ln in region.lines}
    rows = [[""] * (len(table.columns) - 1) for _ in table.rows[1:]]
    for cell in table.cells:
        rows[cell.row][cell.column] = _join_words([lines[i] for i in cell.line_ids if i in lines])
    return rows


def _join_words(lines: list[Line]) -> str:
    return " ".join(w.text for ln in lines for w in ln.words if w.text.strip(".·"))
