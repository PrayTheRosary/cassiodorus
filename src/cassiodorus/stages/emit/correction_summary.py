"""What was straightened and moved for the LaTeX, for the report: where a correction went wrong, it shows here first.

The finished page is meant to differ from the scan (docs/pipeline.md, Scope): printed rules are made level and pages
moved to even margins. The section lists the largest of these steps, and where each page's print went, so that the
finished PDF can be laid on the scan again (finished_pages.py)."""

from __future__ import annotations

import numpy as np

from cassiodorus.shared.model import Book, Page, Rule
from .page_margins import Sheet

MAX_REPORTED_CORRECTIONS = 30  # the largest of each kind that are listed
MIN_REPORTED_LEAN_PT = 0.25  # points out of level from which a rule counts as straightened


def summarize_corrections(book: Book, corrected_book: Book, sheets: dict[int, Sheet]) -> dict:
    """The report's "corrections" section. corrected_book: `book` with its rules as they are drawn."""
    page_moves = [_describe_page_move(page, sheets[page.index]) for page in book.pages]
    moved = np.abs([m["moved_pt"] for m in page_moves]) if page_moves else np.zeros((1, 2))
    leaning_rules = [_describe_rule(page, rule) for page in book.pages for rule in page.rules]
    straightened_rules = [r for r in leaning_rules if r["out_of_level_pt"] > MIN_REPORTED_LEAN_PT]
    return {
        "pages": {
            "moved_pt": {"median": np.round(np.median(moved, axis=0), 2).tolist(),
                         "most": round(float(moved.max()), 2)},
            "largest": sorted((m for m in page_moves if any(m["moved_pt"])),
                              key=lambda m: -max(map(abs, m["moved_pt"])))[:MAX_REPORTED_CORRECTIONS],
        },
        "rules": {
            "scanned": len(leaning_rules),
            "drawn": sum(len(p.rules) for p in corrected_book.pages),
            "straightened": len(straightened_rules),
            "thickness_pt": {"scanned": _measure_usual_thickness(book),
                             "drawn": _measure_usual_thickness(corrected_book)},
            "largest": sorted(straightened_rules, key=lambda r: -r["out_of_level_pt"])[:MAX_REPORTED_CORRECTIONS],
        },
        "sheets": page_moves,
    }


def _describe_page_move(page: Page, sheet: Sheet) -> dict:
    return {"page": page.index, "size_pt": [round(sheet.width, 2), round(sheet.height, 2)],
            "moved_pt": [round(sheet.right, 2), round(sheet.down, 2)]}


def _describe_rule(page: Page, rule: Rule) -> dict:
    lean = abs(rule.x1 - rule.x0) if rule.upright else abs(rule.y1 - rule.y0)
    return {"page": page.index, "from": [round(rule.x0), round(rule.y0)], "to": [round(rule.x1), round(rule.y1)],
            "out_of_level_pt": round(lean * 72 / page.dpi, 2)}


def _measure_usual_thickness(book: Book) -> float:
    thicknesses = [rule.thickness * 72 / page.dpi for page in book.pages for rule in page.rules]
    return round(float(np.median(thicknesses)), 2) if thicknesses else 0.0
