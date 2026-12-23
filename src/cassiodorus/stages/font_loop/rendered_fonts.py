"""The book's rebuilt fonts, opened to draw its words in them and hold those against the scan."""

from __future__ import annotations

from fontTools.ttLib import TTFont
from PIL import ImageFont

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Font


class RenderedFaces:
    """The fonts of the book's styles, each opened once per process and size."""

    def __init__(self, paths: dict[str, str]) -> None:
        self._paths = paths
        self._code_points: dict[str, frozenset[int]] = {}
        self._fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def font(self, style: str, size: int) -> ImageFont.FreeTypeFont:
        if (style, size) not in self._fonts:
            self._fonts[style, size] = ImageFont.truetype(self._paths[style], size)
        return self._fonts[style, size]

    def has(self, style: str, text: str) -> bool:
        """Whether the style has a font, with every character of the text."""
        if style not in self._paths:
            return False
        if style not in self._code_points:
            with TTFont(self._paths[style]) as font:
                self._code_points[style] = frozenset(font.getBestCmap())
        return all(ord(c) in self._code_points[style] for c in text)


def find_font_paths(book: Book, fonts: list[Font], workspace: Workspace) -> dict[str, str]:
    """The file of each style's font, for the styles that have one."""
    files = {f.id: str(workspace.to_absolute(f.path)) for f in fonts if f.path}
    return {s.id: files[s.font_id] for s in book.styles if s.font_id in files}
