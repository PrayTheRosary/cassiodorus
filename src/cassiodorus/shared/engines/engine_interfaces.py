"""What engines and stages pass each other.

A local tool, our own model on a rented GPU and an external API all return the same RegionRead, so the router can try
them in turn and compare them. What a stage asks of its tools stands beside the stage: LayoutAnalyzer in
layout/layout_stage.py, Recognizer in first_read/reader_routing.py, PageReader in complete_read/second_reading.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar

from cassiodorus.shared.model import Decisions, Line, Notation, Provenance

T = TypeVar("T")


@dataclass
class RegionRead:
    region_id: str
    confidence: float  # 0..1, the backend's own estimate
    provenance: Provenance
    lines: list[Line] = field(default_factory=list)  # text regions: with word and glyph boxes
    notation: Notation | None = None  # math, music, chant regions


def bind_to_book(tool: T, decisions: Decisions | None) -> T:
    """The tool bound to the book probe's decisions (script, languages, models); tools that do not read
    with them are returned as they are."""
    bind = getattr(tool, "bind_to_book", None)
    return bind(decisions) if bind is not None else tool
