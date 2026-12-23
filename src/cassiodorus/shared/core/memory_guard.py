"""Stop a run before it exhausts the machine's memory.

A stage on a large book can ask for more memory than the machine has. Linux then swaps rather than
killing anything, and the desktop freezes long before the kernel's out-of-memory killer acts (an
825-page book froze the user's PC this way on 2026-12-19). A watcher thread reads /proc/meminfo every
second; when available memory falls under the floor it kills the run's own child processes (Tesseract,
Kraken workers, worker pools) and exits with LOW_MEMORY_EXIT_CODE. Stage results already written stay cached, so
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

LOW_MEMORY_EXIT_CODE = 75
MIN_AVAILABLE_MEMORY_SHARE = 0.10  # of total memory: stop when less than this is available
MIN_AVAILABLE_MEMORY_GIB = 2.0  # and never let it fall below this, whatever the share
CHECK_INTERVAL_SECONDS = 1.0  # seconds between checks


def guard_memory() -> None:
    """Start the watcher (once per process; a no-op where /proc/meminfo is missing)."""
    if getattr(guard_memory, "started", False) or not Path("/proc/meminfo").exists():
        return
    memory_info = _read_memory_info()
    if "MemTotal" not in memory_info or "MemAvailable" not in memory_info:
        return
    guard_memory.started = True
    threading.Thread(target=_watch_memory, args=(compute_floor_bytes(memory_info["MemTotal"]),), name="memguard",
                     daemon=True).start()


def compute_floor_bytes(total_bytes: int) -> int:
    return int(max(total_bytes * MIN_AVAILABLE_MEMORY_SHARE, MIN_AVAILABLE_MEMORY_GIB * 2**30))


def reset_peak_memory() -> None:
    """Start measuring this process's peak memory anew (Linux; elsewhere the peak is since it started)."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass


def read_peak_memory_bytes() -> int:
    """This process's peak memory since reset_peak_memory(), its child processes left out; 0 when not known."""
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return 0
    return next((int(ln.split()[1]) * 1024 for ln in status.splitlines() if ln.startswith("VmHWM")), 0)


def _watch_memory(floor_bytes: int) -> None:
    while True:
        available_bytes = _read_memory_info().get("MemAvailable")
        if available_bytes is not None and available_bytes < floor_bytes:
            _stop_run(available_bytes, floor_bytes)
        time.sleep(CHECK_INTERVAL_SECONDS)


def _read_memory_info() -> dict[str, int]:
    """/proc/meminfo in bytes."""
    sizes = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            sizes[key] = int(parts[0]) * 1024
    return sizes


def _stop_run(available_bytes: int, floor_bytes: int) -> None:
    message = (f"cassiodorus: stopped: only {available_bytes / 2**30:.1f} GiB of memory left (floor "
               f"{floor_bytes / 2**30:.1f} GiB). The running stage needs more memory than this machine has free; "
               f"finished stages are kept. Close other programs or run fewer workers, then run again.")
    log.critical(message)  # stderr: the command line logs there at every verbosity
    for pid in _find_descendants(os.getpid()):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    os._exit(LOW_MEMORY_EXIT_CODE)


def _find_descendants(root_pid: int) -> list[int]:
    """Every process below `root_pid`, children first found by walking /proc's parent links."""
    children_by_parent: dict[int, list[int]] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            stat = Path(entry.path, "stat").read_text()
        except OSError:
            continue
        parent_pid = int(stat[stat.rindex(")") + 2:].split()[1])
        children_by_parent.setdefault(parent_pid, []).append(int(entry.name))
    descendants, pending = [], [root_pid]
    while pending:
        for child in children_by_parent.get(pending.pop(), []):
            descendants.append(child)
            pending.append(child)
    return descendants
