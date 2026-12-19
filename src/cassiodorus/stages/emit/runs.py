"""Split a word where its style changes, for writers that switch fonts."""

from __future__ import annotations

from dataclasses import dataclass, field

from cassiodorus.shared.model import Box, Glyph, Word, enclosing


@dataclass
class StyleRun:
    style_id: str | None
    text: str
    box: Box
    glyphs: list[Glyph] = field(default_factory=list)


def style_runs(word: Word) -> list[StyleRun]:
    """One run per stretch of the word in one style; a single run unless a glyph overrides the word's style."""
    if not any(g.style_id for g in word.glyphs):
        return [StyleRun(word.style_id, word.text, word.box, list(word.glyphs))]
    runs: list[StyleRun] = []
    for g in word.glyphs:
        style = g.style_id or word.style_id
        if runs and runs[-1].style_id == style:
            runs[-1].glyphs.append(g)
        else:
            runs.append(StyleRun(style, "", g.box, [g]))
    for run in runs:
        run.text = "".join(g.text for g in run.glyphs)
        run.box = enclosing([g.box for g in run.glyphs])
    return runs
