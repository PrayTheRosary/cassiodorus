"""Kraken line reading in worker processes: a worker loads one recognition model once and reads the
lines it is sent, so a page's lines can be read again without reloading the model (seconds).

The worker (kraken_worker.py) runs in Kraken's own environment (.venv-kraken). Kept apart from
kraken.py so that opening a run's resources does not import OpenCV.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import unicodedata
from pathlib import Path

from cassiodorus.shared.core.gpu import gpu_env
from cassiodorus.shared.core.paths import MODELS as REPO_MODELS, ROOT
from cassiodorus.shared.model import Box, Glyph, Line, Word

log = logging.getLogger(__name__)

KRAKEN = ROOT / ".venv-kraken" / "bin" / "kraken"
MODELS = REPO_MODELS / "kraken"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


WORKER = Path(__file__).resolve().parent / "kraken_worker.py"


class KrakenLineReader:
    """A Kraken worker process for one model: reads given lines of a page image."""

    def __init__(self, model: str, device: str):
        self.model, self.device = model, device
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()  # one request at a time over the pipe, whichever page thread asks

    def _start(self) -> subprocess.Popen:
        device, env = gpu_env(self.device, {**os.environ, "OMP_NUM_THREADS": "2"})
        proc = subprocess.Popen([str(KRAKEN.with_name("python")), "-I", str(WORKER), str(MODELS / self.model), device],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                env=env)
        if not json.loads(proc.stdout.readline() or "{}").get("ready"):
            raise RuntimeError(f"kraken worker for {self.model} did not start")
        return proc

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait()
            self._proc = None

    def read(self, image: Path, lines: list[Line]) -> dict[str, Line]:
        job = {"image": str(image), "lines": [_kraken_line(ln) for ln in lines]}
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                log.info("kraken: starting a worker for %s on %s", self.model, self.device)
                self._proc = self._start()
            self._proc.stdin.write(json.dumps(job) + "\n")
            self._proc.stdin.flush()
            reply = json.loads(self._proc.stdout.readline() or '{"error": "worker ended"}')
        if "error" in reply:
            raise RuntimeError(f"kraken worker: {reply['error']}")
        by_id = {ln.id: ln for ln in lines}
        return {i: _from_kraken(by_id[i], r) for i, r in reply["lines"].items() if i in by_id}


class KrakenPool:
    """The Kraken line readers of one run, one worker process per model and device, started on first use.
    Opened and closed by tools.open_resources, so worker processes never outlive their run (each holds
    GPU queues; too many hung the GPU)."""

    def __init__(self) -> None:
        self._readers: dict[tuple[str, str], KrakenLineReader] = {}
        self._lock = threading.Lock()

    def reader(self, model: str, device: str) -> KrakenLineReader:
        with self._lock:
            if (model, device) not in self._readers:
                self._readers[model, device] = KrakenLineReader(model, device)
            return self._readers[model, device]

    def close(self) -> None:
        with self._lock:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()


def _kraken_line(ln: Line) -> dict:
    b = ln.box
    if ln.baseline and len(ln.baseline.points) >= 2:
        base = [list(p) for p in ln.baseline.points]
    else:
        y = b.bottom - b.h // 5
        base = [[b.x, y], [b.right, y]]
    return {"id": ln.id, "baseline": base, "boundary": [[b.x, b.y], [b.right, b.y], [b.right, b.bottom], [b.x, b.bottom]]}


def _from_kraken(original: Line, r: dict) -> Line:
    """The line with Kraken's words: split at spaces, glyph boxes from Kraken's character cuts."""
    words, chars = [], list(zip(r["text"], r["confidences"], r["boxes"]))
    run: list = []
    for item in chars + [(" ", 1.0, None)]:
        if item[0] != " ":
            run.append(item)
            continue
        if run:
            glyphs = [Glyph(c, Box(x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)), conf) for c, conf, (x0, y0, x1, y1) in run]
            x0, y0 = min(g.box.x for g in glyphs), min(g.box.y for g in glyphs)
            x1, y1 = max(g.box.right for g in glyphs), max(g.box.bottom for g in glyphs)
            words.append(Word(_nfc("".join(c for c, _, _ in run)), Box(x0, y0, x1 - x0, y1 - y0),
                              sum(g.confidence for g in glyphs) / len(glyphs), glyphs=glyphs))
            run = []
    return Line(original.id, original.box, words, original.baseline, original.direction, original.script, original.line_end)


