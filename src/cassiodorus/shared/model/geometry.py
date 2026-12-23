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

    def interpolate_y(self, x: int) -> float:
        points = self.points
        if len(points) == 1 or x <= points[0][0]:
            return float(points[0][1])
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1)
        return float(points[-1][1])


def find_enclosing_box(boxes: list[Box]) -> Box:
    if not boxes:
        raise ValueError("no boxes")
    enclosing_box = boxes[0]
    for box in boxes[1:]:
        enclosing_box = enclosing_box.union(box)
    return enclosing_box
