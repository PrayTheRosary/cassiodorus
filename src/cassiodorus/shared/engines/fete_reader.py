"""Fête as the second reader of a page's lines (Kiessling, Zenodo 24602222, Apache-2.0): a transformer that sees the
whole page and is asked for one line after another by their boxes. It reads far better than Tesseract in most
languages, but gives no letter's place, so its text is fitted into Tesseract's boxes (stages/first_read/second_reading.py).

It runs in Kraken's environment (.venv-kraken, fete_worker.py), on a discrete graphics card or an Apple chip's
graphics when there is one, else on the processor. It reads each line by itself, whichever others it is asked for, so
every line's text is kept in the page's work folder by its box: a run that was stopped goes on where it was, and after a
change of layout only the lines that changed are read again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from cassiodorus.shared.core.run_profiles import BackendKind
from cassiodorus.shared.core.gpu import best_device, gpu_env, take_turn
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Line, Page
from .kraken_lines import KRAKEN, MODELS
from .helper_process import JsonWorker

log = logging.getLogger(__name__)
WORKER = Path(__file__).with_name("fete_worker.py")
MODEL = "fete.safetensors"
# BCP 47 -> the name the model has for a language; others are read as "und"
LANGUAGES = {"ca": "cat", "cs": "ces", "cy": "cym", "da": "dan", "de": "deu", "el": "ell", "en": "eng", "es": "spa",
             "et": "est", "fi": "fin", "fr": "fra", "hu": "hun", "it": "ita", "la": "lat", "nl": "nld", "no": "nor",
             "pl": "pol", "pt": "por", "ro": "ron", "ru": "rus", "sv": "swe", "uk": "ukr"}
# Languages it is not asked to read: on dev it made four times Tesseract's errors in Vietnamese (3.9% -> 17.1%).
SKIPPED = frozenset({"vi"})


class FetePool:
    """The run's fête process, started on first use. It is closed after a book's second reading, which frees the
    graphics card for others, and at the latest by toolkit.open_resources."""

    def __init__(self) -> None:
        self._worker: JsonWorker | None = None
        self._turn: IO[str] | None = None

    def worker(self, device: str, threads: int) -> JsonWorker:
        if self._worker is None:
            where, env = gpu_env(best_device() if device == "auto" else device, dict(os.environ))
            log.info("fête: starting on %s", where if where != "cpu" else f"the processor, {threads} threads")
            if where != "cpu":
                self._turn = take_turn()
            env["OMP_NUM_THREADS"] = str(threads)
            env["HF_HUB_OFFLINE"] = "1"
            self._worker = JsonWorker("fête", [str(KRAKEN.with_name("python")), "-I", str(WORKER), str(MODELS / MODEL),
                                               where, str(threads)], env)
        return self._worker

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        if self._turn is not None:
            self._turn.close()
            self._turn = None


@dataclass(frozen=True)
class FeteReader:
    device: str = "auto"  # auto: a graphics card or Apple chip, else the processor; or cpu, cuda:0, mps
    pool: FetePool | None = field(default=None, repr=False)
    kind = BackendKind.LOCAL
    name = "fete"

    def available(self) -> bool:
        return (self.pool is not None and (MODELS / MODEL).exists()
                and any(KRAKEN.parent.parent.glob("lib/python3*/site-packages/party")))

    def model_files(self) -> list[Path]:
        return [MODELS / MODEL]

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    def reads(self, languages: list[str]) -> bool:
        """Whether it is of use for a book in these languages, the most frequent first."""
        return not SKIPPED & set(languages)

    def read_lines(self, page: Page, lines: list[Line], languages: list[str], workspace: Workspace,
                   threads: int = 1) -> dict[str, tuple[str, list[float]]]:
        """Line id -> its text and a confidence for each character of it."""
        image, model = workspace.to_absolute(page.images.gray), (MODELS / MODEL).stat()
        language = LANGUAGES.get(languages[0], "und") if languages else "und"
        boxes = {ln.id: [ln.box.x, ln.box.y, ln.box.right, ln.box.bottom] for ln in lines if ln.box.w > 0 and ln.box.h > 0}
        key = hashlib.sha256(image.read_bytes())
        key.update(json.dumps([language, model.st_size, model.st_mtime_ns]).encode())
        path = workspace.page_dir(page.index) / "fete.json"
        kept = json.loads(path.read_text()) if path.exists() else {}
        read = kept["boxes"] if kept.get("page") == key.hexdigest() else {}
        new = {i: box for i, box in boxes.items() if json.dumps(box) not in read}
        if new:
            job = {"image": str(image), "language": language, "lines": [{"id": i, "box": box} for i, box in new.items()]}
            found = self.pool.worker(self.device, threads).ask(job)["lines"]
            read |= {json.dumps(new[i]): line for i, line in found.items()}
            part = path.with_suffix(".part")
            part.write_text(json.dumps({"page": key.hexdigest(), "boxes": read}, ensure_ascii=False))
            part.replace(path)
        answers = {i: read.get(json.dumps(box)) for i, box in boxes.items()}
        return {i: (line["text"], line["confidences"]) for i, line in answers.items() if line}
