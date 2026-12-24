"""Quality report: what was read, what fell back to images, and why."""

from __future__ import annotations

from collections import Counter

from cassiodorus.shared.model import TEXT_REGIONS, Book


def build_report(book: Book, ink: dict | None = None, corrections: dict | None = None,
                 font_faults: dict[str, dict[str, list[str]]] | None = None) -> dict:
    """ink: the last check's account of the pages' ink (ink_check.py); corrections: what was made even for the LaTeX
    (correction_summary.py); font_faults: what breaks the rules for fonts, by font (font_check.py)."""
    regions = [(p.index, r) for p in book.pages for r in p.regions]
    return {
        "book": book.id,
        "pages": len(book.pages),
        "regions": len(regions),
        "regions_by_type": dict(Counter(r.type.value for _, r in regions)),
        "fallback_regions": [{"page": i, "region": r.id, "type": r.type.value, "reason": r.fallback_reason}
                             for i, r in regions if r.fallback_image is not None or r.fallback_reason],
        "text_area_read": round(_measure_text_area_share(book, is_fallback=False), 4),
        "text_area_fallback": round(_measure_text_area_share(book, is_fallback=True), 4),
        "ink": ink,
        "corrections": corrections,
        "fonts": [{"id": f.id, "family": f.family, "glyphs": f.glyph_count, "pass": f.iteration,
                   "faults": (font_faults or {}).get(f.id, {})} for f in book.fonts],
        "flags": [{"page": f.page, "region": f.region_id, "reason": f.reason} for f in book.flags],
    }


def _measure_text_area_share(book: Book, is_fallback: bool) -> float:
    total_area = sum(p.width * p.height for p in book.pages) or 1
    covered_area = sum(r.box.w * r.box.h for p in book.pages for r in p.regions
                       if (r.fallback_image is not None) == is_fallback and r.type in TEXT_REGIONS)
    return covered_area / total_area
