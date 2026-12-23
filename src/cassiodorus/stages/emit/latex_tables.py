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

MAX_RULE_EDGE_DISTANCE_ROW_HEIGHTS = 0.45  # row heights between a rule and the edge it runs along
MIN_RULE_COVER_SHARE = 0.5  # share of a row or a column beside which a rule runs, for it to be that one's
MAX_RULE_END_OFFSET_ROW_HEIGHTS = 0.6  # row heights by which a rule may end short of the last row beside it, or go on
DEFAULT_BASELINE_SHARE = 0.75  # where the baseline of a row without a known one stands in it

TABLE_PREAMBLE = [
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


def build_table_tex(page: Page, region: Region, set_line: SetLine) -> tuple[str, list[int]]:
    """The table of a region, to be set where the page's origin is, and which of the page's rules it draws."""
    table = region.table
    scale = 72.0 / page.dpi
    row_height = _measure_row_height(table)
    column_count, row_count = len(table.columns) - 1, len(table.rows) - 1
    level_rules: dict[int, list[Rule]] = {}
    upright_rules: dict[tuple[int, int], list[_UprightRule]] = {}  # row, edge between columns
    drawn_rules = []
    for rule_idx, rule in enumerate(page.rules):
        if rule.upright:
            if (found := _find_column_edge(table, rule, MAX_RULE_EDGE_DISTANCE_ROW_HEIGHTS * row_height,
                                           MAX_RULE_END_OFFSET_ROW_HEIGHTS * row_height)) is None:
                continue
            edge, beside = found
            offset = ((rule.x0 + rule.x1 - rule.thickness) / 2 - table.columns[edge]) * scale
            for row in beside:
                upright_rules.setdefault((row, edge), []).append(_UprightRule(offset, rule.thickness * scale, rule.ink))
        elif (row_edge := _find_row_edge(table, rule, MAX_RULE_EDGE_DISTANCE_ROW_HEIGHTS * row_height)) is not None:
            level_rules.setdefault(row_edge, []).append(rule)
        else:
            continue
        drawn_rules.append(rule_idx)

    def beside(row: int, edge: int) -> str:
        return "".join(u.to_column_spec() for u in sorted(upright_rules.get((row, edge), []), key=lambda u: u.right))

    usual_specs = [Counter(beside(r, e) for r in range(row_count)).most_common(1)[0][0]
                   for e in range(column_count + 1)]
    widths = [(b - a) * scale for a, b in zip(table.columns, table.columns[1:])]
    lines = {ln.id: ln for ln in region.lines}
    placed_lines = {i: p for i, ln in lines.items() if (p := set_line(ln)) is not None}
    baselines = _find_baselines(table, lines, placed_lines)
    cells_by_place = {(r, c): cell for cell in table.cells for r in range(cell.row, cell.row + cell.rows)
                      for c in range(cell.column, cell.column + cell.columns)}

    def build_entry(cell: Cell) -> str:
        left, baseline = table.columns[cell.column], baselines[cell.row]
        entry_lines = [placed_lines[i] for i in cell.line_ids if i in placed_lines]
        return "".join(f"\\ceat{{{(x - left) * scale:.2f}bp}}{{{(baseline - y) * scale:.2f}bp}}{{{tex}}}"
                       for x, y, tex in entry_lines)

    def build_level_rules(edge: int) -> list[str]:
        rule_tex = []
        for rule in sorted(level_rules.get(edge, []), key=lambda r: (r.y0, r.x0)):
            down = ((rule.y0 + rule.y1 - rule.thickness) / 2 - table.rows[edge]) * scale
            macro = f"\\celevelin{{\\color{{{rule.ink}}}}}" if rule.ink else "\\celevel"
            rule_tex.append(
                f"{macro}{{{(rule.x0 - table.columns[0]) * scale:.2f}bp}}{{{(rule.x1 - rule.x0) * scale:.2f}bp}}"
                f"{{{rule.thickness * scale:.2f}bp}}{{{down:.2f}bp}}"
            )
        return rule_tex

    column_specs = usual_specs[0] + "".join(f"E{{{w:.2f}bp}}{u}" for w, u in zip(widths, usual_specs[1:]))
    table_lines = [f"\\put({table.columns[0] * scale:.2f},{(page.height - table.rows[0]) * scale:.2f}){{\\cetable{{%",
                   f"\\begin{{tabular}}{{@{{}}{column_specs}@{{}}}}"]
    for row in range(row_count):
        table_lines += build_level_rules(row)
        entries, column = [], 0
        while column < column_count:
            cell = cells_by_place.get((row, column))
            span = cell.columns if cell is not None and cell.column == column else 1
            text = build_entry(cell) if cell is not None and (cell.row, cell.column) == (row, column) else ""
            if column == 0:
                above, below = baselines[row] - table.rows[row], table.rows[row + 1] - baselines[row]
                text = f"\\cerow{{{above * scale:.2f}bp}}{{{below * scale:.2f}bp}}{text}"
            first = beside(row, 0) if column == 0 else ""
            after = beside(row, column + span)
            if span > 1 or after != usual_specs[column + span] or (column == 0 and first != usual_specs[0]):
                text = (
                    f"\\multicolumn{{{span}}}{{{first}E{{{sum(widths[column:column + span]):.2f}bp}}{after}}}{{{text}}}"
                )
            entries.append(text)
            column += span
        table_lines.append(" & ".join(entries) + " \\\\")
    table_lines += [*build_level_rules(row_count), "\\end{tabular}}}"]
    return "\n".join(table_lines), drawn_rules


@dataclass(frozen=True)
class _UprightRule:
    """An upright rule beside a row: how far right of its edge its left side is, and its thickness, in bp."""

    right: float
    thickness: float
    ink: str | None = None

    def to_column_spec(self) -> str:
        kind = f"V{{\\color{{{self.ink}}}}}" if self.ink else "U"
        return f"{kind}{{{self.right:.2f}bp}}{{{self.thickness:.2f}bp}}"


def _find_column_edge(table: Table, rule: Rule, max_distance: float,
                      max_end_offset: float) -> tuple[int, list[int]] | None:
    """The edge between columns that an upright rule runs along, and the rows beside it."""
    x = (rule.x0 + rule.x1) / 2
    edge = int(np.argmin([abs(e - x) for e in table.columns]))
    rows_beside = [r for r, (a, b) in enumerate(zip(table.rows, table.rows[1:]))
                   if min(rule.y1, b) - max(rule.y0, a) >= MIN_RULE_COVER_SHARE * (b - a)]
    if not rows_beside or abs(table.columns[edge] - x) > max_distance:
        return None
    if (abs(table.rows[rows_beside[0]] - rule.y0) > max_end_offset
        or abs(table.rows[rows_beside[-1] + 1] - rule.y1) > max_end_offset):
        return None
    return edge, rows_beside


def _find_row_edge(table: Table, rule: Rule, max_distance: float) -> int | None:
    """The edge between rows that a level rule runs along."""
    y = (rule.y0 + rule.y1) / 2
    edge = int(np.argmin([abs(e - y) for e in table.rows]))
    is_covered = [min(rule.x1, b) - max(rule.x0, a) >= MIN_RULE_COVER_SHARE * (b - a)
                  for a, b in zip(table.columns, table.columns[1:])]
    overhang = max(table.columns[0] - rule.x0, rule.x1 - table.columns[-1])
    return (edge if abs(table.rows[edge] - y) <= max_distance and any(is_covered)
            and overhang <= 2 * max_distance else None)


def _find_baselines(table: Table, lines: dict[str, Line], placed: dict[str, tuple[float, float, str]]) -> list[float]:
    """Page y of each row's baseline: its first level entry's of one line."""
    baselines = [a + DEFAULT_BASELINE_SHARE * (b - a) for a, b in zip(table.rows, table.rows[1:])]
    known_rows: set[int] = set()
    for cell in table.cells:
        level_line_ids = [i for i in cell.line_ids if i in placed and not lines[i].turned]
        if cell.rows == 1 and cell.row not in known_rows and level_line_ids:
            y = placed[level_line_ids[-1]][1]
            if table.rows[cell.row] < y < table.rows[cell.row + 1]:
                baselines[cell.row] = y
                known_rows.add(cell.row)
    return baselines


def _measure_row_height(table: Table) -> float:
    return float(np.median(np.diff(table.rows)))
