"""Which GPUs Cassiodorus may use: discrete ones, and the graphics part of an Apple chip.

ROCm opens every AMD GPU it can see, so a Kraken process also takes memory on an integrated GPU,
which the desktop needs. Every GPU process is started with ROCR_VISIBLE_DEVICES naming only the
discrete GPUs. An integrated GPU has a small carve-out of video memory (512 MB here), a discrete one
gigabytes, so a GPU counts as discrete when it has at least MIN_VRAM of its own.
"""

from __future__ import annotations

import fcntl
import logging
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import IO

log = logging.getLogger(__name__)

TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
PCI = Path("/sys/bus/pci/devices")
MIN_VRAM = 2 << 30  # bytes


def _properties(node: Path) -> dict[str, int]:
    out = {}
    for line in (node / "properties").read_text().splitlines():
        key, _, value = line.partition(" ")
        if value.strip().lstrip("-").isdigit():
            out[key] = int(value)
    return out


def _vram(props: dict[str, int]) -> int:
    """Own video memory of a GPU node, from its PCI device (location_id = bus << 8 | device << 3 | function)."""
    loc = props.get("location_id", 0)
    address = f"{props.get('domain', 0):04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7}"
    try:
        return int((PCI / address / "mem_info_vram_total").read_text())
    except (OSError, ValueError):
        return 0


def discrete_gpus() -> list[int]:
    """ROCm indices (the order ROCR_VISIBLE_DEVICES uses) of the GPUs with their own video memory."""
    if not TOPOLOGY.is_dir():
        return []
    nodes = sorted((p for p in TOPOLOGY.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    gpus = [props for props in map(_properties, nodes) if props.get("simd_count", 0) > 0]
    return [i for i, props in enumerate(gpus) if _vram(props) >= MIN_VRAM]


def best_device() -> str:
    """The device to ask for when none is named: an Apple chip's own graphics ("mps", PyTorch's name for it, which shares
    the machine's memory), else the first discrete card."""
    return "mps" if sys.platform == "darwin" and platform.machine() == "arm64" else "cuda:0"


def take_turn() -> IO[str]:
    """Waits until no other run of Cassiodorus reads on the graphics card: two at once run out of its memory. The turn
    ends when the file this returns is closed."""
    lock = open(Path(tempfile.gettempdir()) / f"cassiodorus-gpu-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("waiting for another run to finish with the graphics card")
        fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def gpu_env(device: str, base: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """The device to ask for and the environment for a GPU process: only discrete GPUs visible.
    Without a discrete GPU, a GPU device falls back to the CPU."""
    env = dict(os.environ if base is None else base)
    if not device.startswith("cuda"):
        return device, env
    found = discrete_gpus()
    if not found:
        return "cpu", env
    env["ROCR_VISIBLE_DEVICES"] = ",".join(map(str, found))
    return device, env
