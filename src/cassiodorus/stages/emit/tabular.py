"""A printed table as a LaTeX table of the same size.

The table is a tabular whose columns have the measured widths and whose rows have the measured heights, so an entry can
be corrected, added or taken out without moving the rest. What makes it stand as printed:

- `E{width}` is a column of that width without space beside it; `\\cerow{height}{depth}` at the beginning of a row gives
  the space above and below its baseline;
- `\\ceat{right}{up}{text}` sets an entry's line that far from its column's left edge and its row's baseline, and takes
  no room of its own;
- `U{right}{thickness}` is an upright rule that far from the edge between two columns, and
  `\\celevel{from}{length}{thickness}{down}` a level one that far from the edge between two rows. Neither takes room.
  `V` and `\\celevelin` are the same with a color first.

A heading over several columns, and an entry without the rule its column has elsewhere, is a \\multicolumn. A printed
rule that does not run along the table's rows and columns is left to the page, which draws it as a line.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from cassiodorus.shared.model import Cell, Line, Page, Region, Rule, Table

NEAR = 0.45  # row heights between a rule and the edge it runs along
COVERS = 0.5  # share of a row or a column beside which a rule runs, for it to be that one's
ENDS = 0.6  # row heights by which a rule may end short of the last row beside it, or go on
FOOT = 0.75  # where the baseline of a row without a known one stands in it

PREAMBLE = [
    "\\usepackage{array}",
    "\\newcolumntype{E}[1]{w{l}{#1}}",
    "\\newcolumntype{V}[3]{!{\\kern#2{#1\\vrule width#3}\\kern-#2\\kern-#3}}",
    "\\newcolumntype{U}{V{}}",
    "\\newcommand\\cerow[2]{\\vrule width0pt height#1 depth#2}",
    "\\newcommand\\ceat[3]{\\setbox0\\hbox to0pt{\\kern#1\\raise#2\\hbox{#3}\\hss}\\ht0=0pt\\dp0=0pt\\box0}",
    "\\newcommand\\celevelin[5]"
    "{\\noalign{\\vbox to0pt{\\kern#5\\hbox to0pt{\\kern#2{#1\\vrule width#3 height#4}\\hss}\\vss}}}",
    "\\newcommand\\celevel{\\celevelin{}}",
    # the table's upper left corner where the pen is, whatever its height
    "\\newcommand\\cetable[1]"
    "{\\tabcolsep=0pt\\doublerulesep=0pt\\def\\arraystretch{0}\\setbox0\\hbox{#1}\\lower\\ht0\\box0}",
]

SetLine = Callable[[Line], tuple[float, float, str] | None]  # a line: page x and y (pixels) of its first letter's
# place on the baseline, and its TeX; None when there is nothing to set


@dataclass(frozen=True)
class _Upright:
    """An upright rule beside a row: how far right of its edge its left side is, and its thickness, in bp."""

    right: float
    thickness: float
    ink: str | None = None

    def spec(self) -> str:
        kind = f"V{{\\color{{{self.ink}}}}}" if self.ink else "U"
        return f"{kind}{{{self.right:.2f}bp}}{{{self.thickness:.2f}bp}}"


def _row_height(table: Table) -> float:
    return float(np.median(np.diff(table.rows)))


def _along_rows(table: Table, rule: Rule, near: float) -> int | None:
    """The edge between rows that a level rule runs along."""
    y = (rule.y0 + rule.y1) / 2
    edge = int(np.argmin([abs(e - y) for e in table.rows]))
    over = [min(rule.x1, b) - max(rule.x0, a) >= COVERS * (b - a) for a, b in zip(table.columns, table.columns[1:])]
    outside = max(table.columns[0] - rule.x0, rule.x1 - table.columns[-1])
    return edge if abs(table.rows[edge] - y) <= near and any(over) and outside <= 2 * near else None


def _along_columns(table: Table, rule: Rule, near: float, ends: float) -> tuple[int, list[int]] | None:
    """The edge between columns that an upright rule runs along, and the rows beside it."""
    x = (rule.x0 + rule.x1) / 2
    edge = int(np.argmin([abs(e - x) for e in table.columns]))
    rows = [r for r, (a, b) in enumerate(zip(table.rows, table.rows[1:]))
            if min(rule.y1, b) - max(rule.y0, a) >= COVERS * (b - a)]
    if not rows or abs(table.columns[edge] - x) > near:
        return None
    if abs(table.rows[rows[0]] - rule.y0) > ends or abs(table.rows[rows[-1] + 1] - rule.y1) > ends:
        return None
    return edge, rows


def _baselines(table: Table, lines: dict[str, Line], placed: dict[str, tuple[float, float, str]]) -> list[float]:
    """Page y of each row's baseline: its first level entry's of one line."""
    out = [a + FOOT * (b - a) for a, b in zip(table.rows, table.rows[1:])]
    seen: set[int] = set()
    for cell in table.cells:
        own = [i for i in cell.line_ids if i in placed and not lines[i].turned]
        if cell.rows == 1 and cell.row not in seen and own:
            y = placed[own[-1]][1]
            if table.rows[cell.row] < y < table.rows[cell.row + 1]:
                out[cell.row] = y
                seen.add(cell.row)
    return out


def table_tex(page: Page, region: Region, set_line: SetLine) -> tuple[str, list[int]]:
    """The table of a region, to be set where the page's origin is, and which of the page's rules it draws."""
    table = region.table
    bp = 72.0 / page.dpi
    height = _row_height(table)
    columns, rows = len(table.columns) - 1, len(table.rows) - 1
    level: dict[int, list[Rule]] = {}
    upright: dict[tuple[int, int], list[_Upright]] = {}  # row, edge between columns
    drawn = []
    for n, rule in enumerate(page.rules):
        if rule.upright:
            if (found := _along_columns(table, rule, NEAR * height, ENDS * height)) is None:
                continue
            edge, beside = found
            left = ((rule.x0 + rule.x1 - rule.thickness) / 2 - table.columns[edge]) * bp
            for r in beside:
                upright.setdefault((r, edge), []).append(_Upright(left, rule.thickness * bp, rule.ink))
        elif (at := _along_rows(table, rule, NEAR * height)) is not None:
            level.setdefault(at, []).append(rule)
        else:
            continue
        drawn.append(n)

    def beside(row: int, edge: int) -> str:
        return "".join(u.spec() for u in sorted(upright.get((row, edge), []), key=lambda u: u.right))

    usual = [Counter(beside(r, e) for r in range(rows)).most_common(1)[0][0] for e in range(columns + 1)]
    widths = [(b - a) * bp for a, b in zip(table.columns, table.columns[1:])]
    lines = {ln.id: ln for ln in region.lines}
    placed = {i: p for i, ln in lines.items() if (p := set_line(ln)) is not None}
    baselines = _baselines(table, lines, placed)
    covered = {(r, c): cell for cell in table.cells for r in range(cell.row, cell.row + cell.rows)
               for c in range(cell.column, cell.column + cell.columns)}

    def entry(cell: Cell) -> str:
        left, base = table.columns[cell.column], baselines[cell.row]
        set_ = [placed[i] for i in cell.line_ids if i in placed]
        return "".join(f"\\ceat{{{(x - left) * bp:.2f}bp}}{{{(base - y) * bp:.2f}bp}}{{{tex}}}" for x, y, tex in set_)

    def across(at: int) -> list[str]:
        out = []
        for rule in sorted(level.get(at, []), key=lambda r: (r.y0, r.x0)):
            down = ((rule.y0 + rule.y1 - rule.thickness) / 2 - table.rows[at]) * bp
            macro = f"\\celevelin{{\\color{{{rule.ink}}}}}" if rule.ink else "\\celevel"
            out.append(f"{macro}{{{(rule.x0 - table.columns[0]) * bp:.2f}bp}}{{{(rule.x1 - rule.x0) * bp:.2f}bp}}"
                       f"{{{rule.thickness * bp:.2f}bp}}{{{down:.2f}bp}}")
        return out

    spec = usual[0] + "".join(f"E{{{w:.2f}bp}}{u}" for w, u in zip(widths, usual[1:]))
    out = [f"\\put({table.columns[0] * bp:.2f},{(page.height - table.rows[0]) * bp:.2f}){{\\cetable{{%",
           f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}"]
    for r in range(rows):
        out += across(r)
        cells, c = [], 0
        while c < columns:
            cell = covered.get((r, c))
            span = cell.columns if cell is not None and cell.column == c else 1
            text = entry(cell) if cell is not None and (cell.row, cell.column) == (r, c) else ""
            if c == 0:
                above, below = baselines[r] - table.rows[r], table.rows[r + 1] - baselines[r]
                text = f"\\cerow{{{above * bp:.2f}bp}}{{{below * bp:.2f}bp}}{text}"
            first = beside(r, 0) if c == 0 else ""
            after = beside(r, c + span)
            if span > 1 or after != usual[c + span] or (c == 0 and first != usual[0]):
                text = f"\\multicolumn{{{span}}}{{{first}E{{{sum(widths[c:c + span]):.2f}bp}}{after}}}{{{text}}}"
            cells.append(text)
            c += span
        out.append(" & ".join(cells) + " \\\\")
    out += [*across(rows), "\\end{tabular}}}"]
    return "\n".join(out), drawn
