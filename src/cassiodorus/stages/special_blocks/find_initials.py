"""The drop caps found on a book's pages, and the file that keeps them for the stage that finds their letters.

The letters come later (complete_read/initial_letters.py), once both readers have read the words beside them. Kept per
initial is a small picture (PICTURE_HEIGHT_PX x PICTURE_WIDTH_PX bytes), so a missal's thousands of them stay small.
"""

from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from cassiodorus.shared.core.stage_sidecar import Sidecar
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box

DROP_CAPS = Sidecar(4, "special_blocks", "drop_caps.json")
PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX = 32, 64  # of an initial's picture, its height scaled to PICTURE_HEIGHT_PX


@dataclass(frozen=True)
class Cap:
    """A drop cap found on a page, and the line it stands beside."""

    page: int
    box: Box
    line_id: str | None  # the line of its first row; None when no line was read there
    hints: tuple[str, ...]  # Tesseract's reads of it as one capital letter: on the page, and alone
    height: float  # in lines of text
    picture: np.ndarray
    line_id_above: str | None = None  # the line a little higher, a heading's or its first after all


def write_drop_caps(workspace: Workspace, caps: list[Cap] | None, dropped_word_count: int) -> None:
    """The book's drop caps, None when they were not looked for, and how many words read out of decoration went."""
    cap_records = None if caps is None else [_to_record(cap) for cap in caps]
    content = {"dropped_word_count": dropped_word_count, "caps": cap_records}
    DROP_CAPS.write(workspace, json.dumps(content, ensure_ascii=False, separators=(",", ":")))


def read_drop_caps(workspace: Workspace) -> tuple[list[Cap] | None, int]:
    content = json.loads(DROP_CAPS.read(workspace))
    caps = None if content["caps"] is None else [_to_cap(record) for record in content["caps"]]
    return caps, content["dropped_word_count"]


def make_cap_picture(ink: np.ndarray) -> np.ndarray:
    """An initial's ink (true where there is some) as a small picture, 0 to 255, at the left of its canvas."""
    width = min(max(round(ink.shape[1] * PICTURE_HEIGHT_PX / ink.shape[0]), 1), PICTURE_WIDTH_PX)
    picture = np.zeros((PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX), np.uint8)
    picture[:, :width] = cv2.resize(ink.astype(np.uint8) * 255, (width, PICTURE_HEIGHT_PX),
                                    interpolation=cv2.INTER_AREA)
    return picture


def _to_record(cap: Cap) -> dict:
    return {**asdict(cap), "picture": base64.b64encode(cap.picture.tobytes()).decode()}


def _to_cap(record: dict) -> Cap:
    pixels = np.frombuffer(base64.b64decode(record["picture"]), np.uint8)
    return Cap(**{**record, "box": Box(**record["box"]), "hints": tuple(record["hints"]),
                  "picture": pixels.reshape(PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX)})
