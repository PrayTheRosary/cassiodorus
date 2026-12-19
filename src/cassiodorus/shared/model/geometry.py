"""Page geometry. All coordinates are pixels of the page's master image, origin top-left."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def union(self, other: Box) -> Box:
        x, y = min(self.x, other.x), min(self.y, other.y)
        return Box(x, y, max(self.right, other.right) - x, max(self.bottom, other.bottom) - y)


@dataclass(frozen=True, slots=True)
class Baseline:
    """Polyline from the line's start to its end, in reading order's visual left-to-right."""

    points: tuple[tuple[int, int], ...]

    def y_at(self, x: int) -> float:
        pts = self.points
        if len(pts) == 1 or x <= pts[0][0]:
            return float(pts[0][1])
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1)
        return float(pts[-1][1])


def enclosing(boxes: list[Box]) -> Box:
    if not boxes:
        raise ValueError("no boxes")
    out = boxes[0]
    for b in boxes[1:]:
        out = out.union(b)
    return out
