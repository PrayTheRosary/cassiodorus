"""Stop a run before it exhausts the machine's memory.

A stage on a large book can ask for more memory than the machine has. Linux then swaps rather than
killing anything, and the desktop freezes long before the kernel's out-of-memory killer acts (an
825-page book froze the user's PC this way on 2026-12-19). A watcher thread reads /proc/meminfo every
second; when available memory falls under the floor it kills the run's own child processes (Tesseract,
Kraken workers, worker pools) and exits with MEMORY_EXIT. Stage results already written stay cached, so
only the stage that was running is lost.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

MEMORY_EXIT = 75
FLOOR_SHARE = 0.10  # of total memory: stop when less than this is available
FLOOR_MIN_GIB = 2.0  # and never let it fall below this, whatever the share
INTERVAL = 1.0  # seconds between checks


def _meminfo() -> dict[str, int]:
    """/proc/meminfo in bytes."""
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            out[key] = int(parts[0]) * 1024
    return out


def reset_peak() -> None:
    """Start measuring this process's peak memory anew (Linux; elsewhere the peak is since it started)."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass


def peak_bytes() -> int:
    """This process's peak memory since reset_peak(), its child processes left out; 0 when not known."""
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return 0
    return next((int(ln.split()[1]) * 1024 for ln in status.splitlines() if ln.startswith("VmHWM")), 0)


def floor_bytes(total: int) -> int:
    return int(max(total * FLOOR_SHARE, FLOOR_MIN_GIB * 2**30))


def _descendants(root: int) -> list[int]:
    """Every process below `root`, children first found by walking /proc's parent links."""
    parents: dict[int, list[int]] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            stat = Path(entry.path, "stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        parents.setdefault(ppid, []).append(int(entry.name))
    out, todo = [], [root]
    while todo:
        for child in parents.get(todo.pop(), []):
            out.append(child)
            todo.append(child)
    return out


def _stop(available: int, floor: int) -> None:
    message = (f"cassiodorus: stopped: only {available / 2**30:.1f} GiB of memory left (floor "
               f"{floor / 2**30:.1f} GiB). The running stage needs more memory than this machine has free; "
               f"finished stages are kept. Close other programs or run fewer workers, then run again.")
    log.critical(message)  # stderr: the command line logs there at every verbosity
    for pid in _descendants(os.getpid()):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    os._exit(MEMORY_EXIT)


def _watch(floor: int) -> None:
    while True:
        available = _meminfo().get("MemAvailable")
        if available is not None and available < floor:
            _stop(available, floor)
        time.sleep(INTERVAL)


def guard_memory() -> None:
    """Start the watcher (once per process; a no-op where /proc/meminfo is missing)."""
    if getattr(guard_memory, "started", False) or not Path("/proc/meminfo").exists():
        return
    info = _meminfo()
    if "MemTotal" not in info or "MemAvailable" not in info:
        return
    guard_memory.started = True
    threading.Thread(target=_watch, args=(floor_bytes(info["MemTotal"]),), name="memguard", daemon=True).start()
