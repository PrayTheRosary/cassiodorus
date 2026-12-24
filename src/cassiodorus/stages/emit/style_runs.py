"""Split a word where its style or ink changes, for writers that switch fonts and colors."""

from __future__ import annotations

from dataclasses import dataclass, field

from cassiodorus.shared.model import Box, Glyph, Word, find_enclosing_box


@dataclass
class StyleRun:
    style_id: str | None
    text: str
    box: Box
    glyphs: list[Glyph] = field(default_factory=list)
    ink: str | None = None


def split_style_runs(word: Word) -> list[StyleRun]:
    """One run per stretch of the word in one style and ink; a single run unless a glyph overrides the word's."""
    if not any(g.style_id or g.ink for g in word.glyphs):
        return [StyleRun(word.style_id, word.text, word.box, list(word.glyphs), word.ink)]
    runs: list[StyleRun] = []
    for glyph in word.glyphs:
        style_id, ink = glyph.style_id or word.style_id, glyph.ink or word.ink
        if runs and (runs[-1].style_id, runs[-1].ink) == (style_id, ink):
            runs[-1].glyphs.append(glyph)
        else:
            runs.append(StyleRun(style_id, "", glyph.box, [glyph], ink))
    for run in runs:
        run.text = "".join(g.text for g in run.glyphs)
        run.box = find_enclosing_box([g.box for g in run.glyphs])
    return runs
