"""Many books, one after another: `cassiodorus batch FOLDER --out DIR`.

Each book runs in a process of its own (`cassiodorus run`), so a book that crashes a tool, runs out
of memory or never finishes costs that book only; it is stopped after `timeout` seconds. One line per
book goes to DIR/results.jsonl as soon as it ends, and a book with a line there is not run again, so
an interrupted batch is resumed by giving the same command. Books run one at a time; `workers` is
the pages read at once within a book.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from cassiodorus.shared.core.memguard import MEMORY_EXIT
from cassiodorus.shared.core.workspace import sha256_bytes
from cassiodorus.stages.ingest.sources import IMAGE_SUFFIXES

SUFFIXES = (".pdf", ".djvu")
OUTPUT = "output.log"  # what the book's process printed; run.log beside it is the run's own
FINISHED = ("ok", "incomplete")
STATUS = {0: "ok", 3: "incomplete", MEMORY_EXIT: "memory"}  # by exit code; 3: the ink check found print missing
ERROR_TAIL = 2000  # characters of a failed run's error output kept in its result
BLOCKED = re.compile(r"^\d+ \S+ +blocked", re.M)  # the line `cassiodorus run` prints for a blocked stage


def find_sources(folder: Path) -> list[Path]:
    """The books under a folder, in path order: PDF and DjVu files, and folders holding page images
    directly (such a folder is one book and is not searched further)."""
    found: list[Path] = []

    def walk(directory: Path) -> None:
        entries = sorted(directory.iterdir())
        if any(e.is_file() and e.suffix.lower() in IMAGE_SUFFIXES for e in entries):
            found.append(directory)
            return
        for entry in entries:
            if entry.is_dir():
                walk(entry)
            elif entry.suffix.lower() in SUFFIXES:
                found.append(entry)

    walk(folder)
    return found


def book_id(source: Path, folder: Path) -> str:
    """A name for the book's work folder: its file name, made unique by a hash of its path in the folder."""
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in source.name)[:60]
    return f"{stem}-{sha256_bytes(str(source.relative_to(folder)).encode())[:8]}"


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink()) if path.exists() else 0


def _peak_memory(usage) -> int:
    """Bytes: ru_maxrss is in bytes on macOS and in kilobytes on Linux."""
    return usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024


def _outputs(work: Path) -> dict:
    """What a finished book left: pages, flags and regions kept as images (from its report), output sizes."""
    out: dict = {"tex_bytes": _size(work / "out/latex/book.tex"), "text_bytes": _size(work / "out/text/book.txt"),
                 "work_bytes": _size(work)}
    report = work / "out/report/report.json"
    if report.exists():
        data = json.loads(report.read_text())
        out.update(pages=data["pages"], flags=len(data["flags"]), fallback_regions=len(data["fallback_regions"]),
                   text_area_read=data["text_area_read"])
    return out


def run_book(source: Path, work: Path, workers: int, timeout: float, keep: str, options: list[str]) -> dict:
    """Run one book in its own process group; its result line (status ok | incomplete | blocked | memory | failed | timeout)."""
    work.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "cassiodorus.cli", "run", str(source), "--work", str(work),
           "--workers", str(workers), "--keep", keep, *(arg for o in options for arg in ("--set", o))]
    start = time.monotonic()
    with open(work / OUTPUT, "wb") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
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
        except BaseException:  # Ctrl-C reaches this process only: the book has a session of its own
            stop()
            process.wait()
            raise
        finally:
            timer.cancel()
    code = os.waitstatus_to_exitcode(status)
    process.returncode = code
    result = {"source": str(source), "bytes": _size(source), "seconds": round(time.monotonic() - start, 1),
              "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 1), "peak_memory": _peak_memory(usage),
              "exit": code}
    output = (work / OUTPUT).read_text(errors="replace")
    if timed_out.is_set():
        result["status"] = "timeout"
    elif code in STATUS:
        result["status"] = STATUS[code]
    elif BLOCKED.search(output):
        result["status"] = "blocked"  # a stage could not run (a tool is missing); its line says why
    else:
        result["status"] = "failed"  # an error (Python ends with 1 too), or killed by a signal (negative)
    if result["status"] not in FINISHED:
        result["error"] = output[-ERROR_TAIL:]
    result.update(_outputs(work))
    return result


def _last_line(error: str) -> str:
    lines = [ln.strip() for ln in error.splitlines() if ln.strip()]
    return lines[-1][:160] if lines else ""


def load_results(out: Path) -> list[dict]:
    path = out / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def summarize(results: list[dict]) -> str:
    """Counts by status, speed and sizes over the books that finished, and the failures grouped by their
    last line of error output."""
    if not results:
        return "no books"
    status = Counter(r["status"] for r in results)
    done = [r for r in results if r["status"] in FINISHED and r.get("pages")]
    lines = [f"{len(results)} books: " + ", ".join(f"{n} {s}" for s, n in status.most_common())]
    if done:
        pages = sum(r["pages"] for r in done)
        seconds, cpu = sum(r["seconds"] for r in done), sum(r["cpu_seconds"] for r in done)
        lines.append(f"finished: {pages} pages in {seconds:.0f} s ({seconds / pages:.2f} s/page, "
                     f"{cpu / pages:.2f} CPU-s/page); source {sum(r['bytes'] for r in done) / 1e6:.0f} MB, "
                     f"text {sum(r['text_bytes'] for r in done) / 1e6:.2f} MB, "
                     f"LaTeX {sum(r['tex_bytes'] for r in done) / 1e6:.1f} MB, "
                     f"kept {sum(r['work_bytes'] for r in done) / 1e6:.0f} MB; "
                     f"peak memory {max(r['peak_memory'] for r in done) / 1e9:.1f} GB")
    reasons = Counter((r["status"], _last_line(r.get("error", ""))) for r in results if r["status"] not in FINISHED)
    for (kind, reason), n in reasons.most_common():
        lines.append(f"{n:4d} {kind}: {reason}")
    return "\n".join(lines)


def run_batch(folder: Path, out: Path, workers: int, timeout: float, keep: str = "outputs",
              options: list[str] | None = None, limit: int = 0) -> str:
    """Run every book under `folder` not yet in out/results.jsonl (at most `limit`, 0 = all); the summary."""
    out.mkdir(parents=True, exist_ok=True)
    seen = {r["source"] for r in load_results(out)}
    todo = [s for s in find_sources(folder) if str(s) not in seen]
    for source in todo[:limit] if limit else todo:
        result = run_book(source, out / "books" / book_id(source, folder), workers, timeout, keep, options or [])
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"{result['status']:8} {result['seconds']:7.1f} s  {result.get('pages', '?'):>5} pages  {source.name}",
              flush=True)
    return summarize(load_results(out))
