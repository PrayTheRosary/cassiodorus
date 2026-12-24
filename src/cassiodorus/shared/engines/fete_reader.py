"""Fête as the second reader of a page's lines (Kiessling, Zenodo 24602222, Apache-2.0): a transformer that sees the
whole page and is asked for one line after another by their boxes. It reads far better than Tesseract in most
languages, but gives no letter's place, so its text is fitted into Tesseract's boxes
(stages/complete_read/second_reading.py).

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
from cassiodorus.shared.core.gpu import choose_default_device, build_gpu_environment, take_gpu_turn
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Line, Page
from .kraken_lines import KRAKEN_PROGRAM, KRAKEN_MODELS_DIR
from .helper_process import JsonWorker

log = logging.getLogger(__name__)
WORKER_PATH = Path(__file__).with_name("fete_worker.py")
FETE_MODEL_FILE = "fete.safetensors"
# BCP 47 -> the name the model has for a language; others are read as "und"
FETE_LANGUAGE_CODES = {"ca": "cat", "cs": "ces", "cy": "cym", "da": "dan", "de": "deu", "el": "ell", "en": "eng",
                       "es": "spa", "et": "est", "fi": "fin", "fr": "fra", "hu": "hun", "it": "ita", "la": "lat",
                       "nl": "nld", "no": "nor", "pl": "pol", "pt": "por", "ro": "ron", "ru": "rus", "sv": "swe",
                       "uk": "ukr"}
# Languages it is not asked to read: on dev it made four times Tesseract's errors in Vietnamese (3.9% -> 17.1%).
SKIPPED_LANGUAGES = frozenset({"vi"})


class FetePool:
    """The run's fête process, started on first use. It is closed after a book's second reading, which frees the
    graphics card for others, and at the latest by toolkit.open_resources."""

    def __init__(self) -> None:
        self._worker: JsonWorker | None = None
        self._gpu_turn: IO[str] | None = None

    def get_worker(self, device: str, threads: int) -> JsonWorker:
        if self._worker is None:
            chosen_device, environment = build_gpu_environment(choose_default_device() if device == "auto" else device,
                                                               dict(os.environ))
            log.info("fête: starting on %s",
                     chosen_device if chosen_device != "cpu" else f"the processor, {threads} threads")
            if chosen_device != "cpu":
                self._gpu_turn = take_gpu_turn()
            environment["OMP_NUM_THREADS"] = str(threads)
            environment["HF_HUB_OFFLINE"] = "1"
            self._worker = JsonWorker("fête", [str(KRAKEN_PROGRAM.with_name("python")), "-I", str(WORKER_PATH),
                                               str(KRAKEN_MODELS_DIR / FETE_MODEL_FILE),
                                               chosen_device, str(threads)], environment)
        return self._worker

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        if self._gpu_turn is not None:
            self._gpu_turn.close()
            self._gpu_turn = None


@dataclass(frozen=True)
class FeteReader:
    device: str = "auto"  # auto: a graphics card or Apple chip, else the processor; or cpu, cuda:0, mps
    pool: FetePool | None = field(default=None, repr=False)
    kind = BackendKind.LOCAL
    name = "fete"

    def is_available(self) -> bool:
        return (self.pool is not None and (KRAKEN_MODELS_DIR / FETE_MODEL_FILE).exists()
                and any(KRAKEN_PROGRAM.parent.parent.glob("lib/python3*/site-packages/party")))

    def model_files(self) -> list[Path]:
        return [KRAKEN_MODELS_DIR / FETE_MODEL_FILE]

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    def reads(self, languages: list[str]) -> bool:
        """Whether it is of use for a book in these languages, the most frequent first."""
        return not SKIPPED_LANGUAGES & set(languages)

    def read_lines(self, page: Page, lines: list[Line], languages: list[str], workspace: Workspace,
                   threads: int = 1) -> dict[str, tuple[str, list[float]]]:
        """Line id -> its text and a confidence for each character of it."""
        image_path, model_stat = workspace.to_absolute(page.images.gray), (KRAKEN_MODELS_DIR / FETE_MODEL_FILE).stat()
        language = FETE_LANGUAGE_CODES.get(languages[0], "und") if languages else "und"
        boxes = {ln.id: [ln.box.x, ln.box.y, ln.box.right, ln.box.bottom] for ln in lines if ln.box.w > 0
                 and ln.box.h > 0}
        page_hash = hashlib.sha256(image_path.read_bytes())
        page_hash.update(json.dumps([language, model_stat.st_size, model_stat.st_mtime_ns]).encode())
        cache_path = workspace.make_page_folder(page.index) / "fete.json"
        cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        reads_by_box = cached["boxes"] if cached.get("page") == page_hash.hexdigest() else {}
        new_boxes = {i: box for i, box in boxes.items() if json.dumps(box) not in reads_by_box}
        if new_boxes:
            job = {"image": str(image_path), "language": language,
                   "lines": [{"id": i, "box": box} for i, box in new_boxes.items()]}
            new_reads = self.pool.get_worker(self.device, threads).ask(job)["lines"]
            reads_by_box |= {json.dumps(new_boxes[i]): line for i, line in new_reads.items()}
            partial_path = cache_path.with_suffix(".part")
            partial_path.write_text(json.dumps({"page": page_hash.hexdigest(), "boxes": reads_by_box},
                                               ensure_ascii=False))
            partial_path.replace(cache_path)
        answers = {i: reads_by_box.get(json.dumps(box)) for i, box in boxes.items()}
        return {i: (line["text"], line["confidences"]) for i, line in answers.items() if line}
