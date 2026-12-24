"""Kraken line reading in worker processes: a worker loads one recognition model once and reads the
lines it is sent, so a page's lines can be read again without reloading the model (seconds).

The worker (kraken_worker.py) runs in Kraken's own environment (.venv-kraken). Kept apart from
kraken_reader.py so that opening a run's resources does not import OpenCV.
"""

from __future__ import annotations

import os
import threading
import unicodedata
from pathlib import Path

from cassiodorus.shared.core.gpu import build_gpu_environment
from cassiodorus.shared.core.repository_paths import MODELS_FOLDER as REPO_MODELS, REPOSITORY_ROOT
from cassiodorus.shared.model import Box, Glyph, Line, Word
from .helper_process import JsonWorker

KRAKEN_PROGRAM = REPOSITORY_ROOT / ".venv-kraken" / "bin" / "kraken"
KRAKEN_MODELS_DIR = REPO_MODELS / "kraken"


WORKER_PATH = Path(__file__).resolve().parent / "kraken_worker.py"


class KrakenLineReader:
    """A Kraken worker process for one model: reads given lines of a page image."""

    def __init__(self, model: str, device: str):
        self.model, self.device = model, device
        device, environment = build_gpu_environment(device, {**os.environ, "OMP_NUM_THREADS": "2"})
        self._worker = JsonWorker("kraken", [str(KRAKEN_PROGRAM.with_name("python")), "-I", str(WORKER_PATH),
                                             str(KRAKEN_MODELS_DIR / model), device], environment)

    def close(self) -> None:
        self._worker.close()

    def read(self, image: Path, lines: list[Line]) -> dict[str, Line]:
        reply = self._worker.ask({"image": str(image), "lines": [_to_kraken_line(ln) for ln in lines]})
        lines_by_id = {ln.id: ln for ln in lines}
        return {i: _build_line(lines_by_id[i], r) for i, r in reply["lines"].items() if i in lines_by_id}


class KrakenPool:
    """The Kraken line readers of one run, one worker process per model and device, started on first use.
    Opened and closed by toolkit.open_resources, so worker processes never outlive their run (each holds
    GPU queues; too many hung the GPU)."""

    def __init__(self) -> None:
        self._readers: dict[tuple[str, str], KrakenLineReader] = {}
        self._lock = threading.Lock()

    def get_reader(self, model: str, device: str) -> KrakenLineReader:
        with self._lock:
            if (model, device) not in self._readers:
                self._readers[model, device] = KrakenLineReader(model, device)
            return self._readers[model, device]

    def close(self) -> None:
        with self._lock:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()


def _to_kraken_line(line: Line) -> dict:
    box = line.box
    if line.baseline and len(line.baseline.points) >= 2:
        baseline = [list(p) for p in line.baseline.points]
    else:
        y = box.bottom - box.h // 5
        baseline = [[box.x, y], [box.right, y]]
    return {"id": line.id, "baseline": baseline, "boundary": [[box.x, box.y], [box.right, box.y],
                                                              [box.right, box.bottom], [box.x, box.bottom]]}


def _build_line(original: Line, line_read: dict) -> Line:
    """The line with Kraken's words: split at spaces, glyph boxes from Kraken's character cuts."""
    words, characters = [], list(zip(line_read["text"], line_read["confidences"], line_read["boxes"]))
    word_characters: list = []
    for character in characters + [(" ", 1.0, None)]:
        if character[0] != " ":
            word_characters.append(character)
            continue
        if word_characters:
            glyphs = [Glyph(c, Box(x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)), conf)
                      for c, conf, (x0, y0, x1, y1) in word_characters]
            x0, y0 = min(g.box.x for g in glyphs), min(g.box.y for g in glyphs)
            x1, y1 = max(g.box.right for g in glyphs), max(g.box.bottom for g in glyphs)
            words.append(Word(_normalize_nfc("".join(c for c, _, _ in word_characters)), Box(x0, y0, x1 - x0, y1 - y0),
                              sum(g.confidence for g in glyphs) / len(glyphs), glyphs=glyphs))
            word_characters = []
    return Line(original.id, original.box, words, original.baseline, original.direction, original.script,
                original.line_end)


def _normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)
