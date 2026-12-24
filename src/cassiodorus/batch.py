"""Many books, one after another: `cassiodorus batch FOLDER --out DIR`.

Each book runs in a process of its own (`cassiodorus run`), so a book that crashes a tool, runs out
of memory or never finishes costs that book only; it is stopped after `timeout` seconds. One line per
book goes to DIR/results.jsonl as soon as it ends, and a book with a line there is not run again, so
an interrupted batch is resumed by giving the same command; `retry` also runs those again that did not
finish. A book's last line counts. Books run one at a time; `workers` is the pages read at once within a book.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from cassiodorus.shared.core.memory_guard import LOW_MEMORY_EXIT_CODE
from cassiodorus.stages.ingest.page_sources import IMAGE_SUFFIXES

log = logging.getLogger(__name__)

BOOK_SUFFIXES = (".pdf", ".djvu")
RESULTS_FILE = "results.jsonl"
WORK_FOLDERS = "books"  # the folder in DIR that holds a work folder for each book
OUTPUT_FILE = "output.log"  # what the book's process printed; run.log beside it is the run's own
FINISHED_STATUSES = ("ok", "incomplete")
STATUS_BY_EXIT_CODE = {0: "ok", 3: "incomplete", LOW_MEMORY_EXIT_CODE: "memory"}  # 3: the ink check found print missing
MAX_ERROR_CHARACTERS = 2000  # of a failed run's output kept in its result
BLOCKED_STAGE_LINE = re.compile(r"^\d+ \S+ +blocked", re.M)  # what `cassiodorus run` prints for a blocked stage


def run_batch(folder: Path, out: Path, workers: int, timeout: float, keep: str = "outputs",
              options: list[str] | None = None, limit: int = 0, retry: bool = False) -> str:
    """Run every book under `folder` not yet in out/results.jsonl (at most `limit`, 0 = all), with `retry` also
    those that did not finish; the summary."""
    out.mkdir(parents=True, exist_ok=True)
    settled = {r["source"] for r in load_results(out) if r["status"] in FINISHED_STATUSES or not retry}
    todo = [s for s in find_sources(folder, out) if str(s) not in settled]
    for source in todo[:limit] if limit else todo:
        work = out / WORK_FOLDERS / build_book_id(source, folder)
        result = run_book(source, work, workers, timeout, keep, options or [])
        _add_result(out, result)
        print(f"{result['status']:8} {result['seconds']:7.1f} s  {result.get('pages', '?'):>5} pages  {source.name}",
              flush=True)
    return summarize(load_results(out))


def find_sources(folder: Path, out: Path | None = None) -> list[Path]:
    """The books under a folder, in path order: PDF and DjVu files, and folders holding page images directly.
    Images beside PDF or DjVu files (a cover) are no book. The batch's own work folders in `out` are passed over,
    a folder that links lead to again is searched once, and what is left out for another reason is logged."""
    found: list[Path] = []
    searched = {(out / WORK_FOLDERS).resolve()} if out else set()

    def search(directory: Path) -> None:
        if directory.resolve() in searched:
            return
        searched.add(directory.resolve())
        try:
            if not os.access(directory, os.R_OK | os.X_OK):  # is_file() would call its files no files
                raise PermissionError(f"no permission: {directory}")
            entries = sorted(directory.iterdir())
            folders = {e for e in entries if e.is_dir()}
            books = {e for e in entries if e.suffix.lower() in BOOK_SUFFIXES and e.is_file()}
            images = [e for e in entries if e.suffix.lower() in IMAGE_SUFFIXES and e.is_file()]
        except OSError as error:
            log.warning("batch: folder left out, it cannot be read: %s", error)
            return
        if images and not books:
            found.append(directory)
        elif images:
            log.warning("batch: %d images left out beside PDF or DjVu files in %s", len(images), directory)
        for entry in entries:
            if entry in folders:
                search(entry)
            elif entry in books:
                found.append(entry)

    search(folder)
    return found


def build_book_id(source: Path, folder: Path) -> str:
    """A name for the book's work folder: its file name, made unique by a hash of its path in the folder."""
    path_hash = hashlib.sha256(str(source.relative_to(folder)).encode()).hexdigest()
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in source.name)[:60]
    return f"{stem}-{path_hash[:8]}"


def run_book(source: Path, work: Path, workers: int, timeout: float, keep: str, options: list[str]) -> dict:
    """Run one book in its own process group; its result line (status ok | incomplete | blocked | memory | failed |
    timeout)."""
    work.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "cassiodorus.cli", "run", str(source), "--work", str(work),
               "--workers", str(workers), "--keep", keep, *(arg for o in options for arg in ("--set", o))]
    start = time.monotonic()
    with open(work / OUTPUT_FILE, "wb") as output_file:
        process = subprocess.Popen(command, stdout=output_file, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = threading.Event()

        def stop() -> None:
            timed_out.set()
            try:
                os.killpg(process.pid, signal.SIGKILL)  # the tools it started too
            except ProcessLookupError:
                pass

        timer = threading.Timer(timeout, stop)
        timer.start()
        try:
            _, status, usage = os.wait4(process.pid, 0)
        except BaseException:  # Ctrl-C and SIGTERM reach this process only: the book has a session of its own
            stop()
            process.wait()
            raise
        finally:
            timer.cancel()
    exit_code = os.waitstatus_to_exitcode(status)
    process.returncode = exit_code
    result = {"source": str(source), "bytes": _measure_size(source), "seconds": round(time.monotonic() - start, 1),
              "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 1), "peak_memory": _read_peak_memory(usage),
              "exit": exit_code}
    output = (work / OUTPUT_FILE).read_text(errors="replace")
    if timed_out.is_set():
        result["status"] = "timeout"
    elif exit_code in STATUS_BY_EXIT_CODE:
        result["status"] = STATUS_BY_EXIT_CODE[exit_code]
    elif BLOCKED_STAGE_LINE.search(output):
        result["status"] = "blocked"  # a stage could not run (a tool is missing); its line says why
    else:
        result["status"] = "failed"  # an error (Python ends with 1 too), or killed by a signal (negative)
    if result["status"] not in FINISHED_STATUSES:
        result["error"] = output[-MAX_ERROR_CHARACTERS:]
    result.update(_measure_outputs(work))
    return result


def load_results(out: Path) -> list[dict]:
    """Each book's last result. A line that a crash left half written is passed over, so its book runs again."""
    path = out / RESULTS_FILE
    results: dict[str, dict] = {}
    for line in path.read_text(errors="replace").split("\n") if path.exists() else []:
        try:
            result = json.loads(line)
            results[result["source"]] = result
        except (ValueError, KeyError, TypeError):
            if line.strip():
                log.warning("batch: unreadable line passed over in %s: %.60s", path, line)
    return list(results.values())


def summarize(results: list[dict]) -> str:
    """Counts by status, speed and sizes over the books that finished, and the failures grouped by their
    last line of error output."""
    if not results:
        return "no books"
    statuses = Counter(r["status"] for r in results)
    finished = [r for r in results if r["status"] in FINISHED_STATUSES and r.get("pages")]
    lines = [f"{len(results)} books: " + ", ".join(f"{n} {s}" for s, n in statuses.most_common())]
    if finished:
        pages = sum(r["pages"] for r in finished)
        seconds, cpu_seconds = sum(r["seconds"] for r in finished), sum(r["cpu_seconds"] for r in finished)
        lines.append(f"finished: {pages} pages in {seconds:.0f} s ({seconds / pages:.2f} s/page, "
                     f"{cpu_seconds / pages:.2f} CPU-s/page); source {sum(r['bytes'] for r in finished) / 1e6:.0f} MB, "
                     f"text {sum(r['text_bytes'] for r in finished) / 1e6:.2f} MB, "
                     f"LaTeX {sum(r['tex_bytes'] for r in finished) / 1e6:.1f} MB, "
                     f"kept {sum(r['work_bytes'] for r in finished) / 1e6:.0f} MB; "
                     f"peak memory {max(r['peak_memory'] for r in finished) / 1e9:.1f} GB")
    reasons = Counter((r["status"], _find_last_line(r.get("error", ""))) for r in results
                      if r["status"] not in FINISHED_STATUSES)
    for (status, reason), n in reasons.most_common():
        lines.append(f"{n:4d} {status}: {reason}")
    if reasons:
        lines.append("--retry runs the books that did not finish again")
    return "\n".join(lines)


def _add_result(out: Path, result: dict) -> None:
    with open(out / RESULTS_FILE, "ab+") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # a crash cut the last line short
                f.write(b"\n")
        f.write(json.dumps(result, ensure_ascii=False).encode() + b"\n")


def _measure_outputs(work: Path) -> dict:
    """What a finished book left: pages, flags and regions kept as images (from its report), output sizes."""
    measures: dict = {"tex_bytes": _measure_size(work / "out/latex/book.tex"),
                      "text_bytes": _measure_size(work / "out/text/book.txt"),
                      "work_bytes": _measure_size(work)}
    report = work / "out/report/report.json"
    if report.exists():
        data = json.loads(report.read_text())
        measures.update(pages=data["pages"], flags=len(data["flags"]), fallback_regions=len(data["fallback_regions"]),
                        text_area_read=data["text_area_read"])
    return measures


def _measure_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink()) if path.exists() else 0


def _read_peak_memory(usage) -> int:
    """Bytes: ru_maxrss is in bytes on macOS and in kilobytes on Linux."""
    return usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024


def _find_last_line(error: str) -> str:
    lines = [line.strip() for line in error.splitlines() if line.strip()]
    return lines[-1][:160] if lines else ""
