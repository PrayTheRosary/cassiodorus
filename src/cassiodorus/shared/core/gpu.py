"""Which GPUs Cassiodorus may use: discrete ones, and the graphics part of an Apple chip.

ROCm opens every AMD GPU it can see, so a Kraken process also takes memory on an integrated GPU,
which the desktop needs. Every GPU process is started with ROCR_VISIBLE_DEVICES naming only the
discrete GPUs. An integrated GPU has a small carve-out of video memory (512 MB here), a discrete one
gigabytes, so a GPU counts as discrete when it has at least MIN_DISCRETE_VRAM_BYTES of its own.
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

KFD_TOPOLOGY_FOLDER = Path("/sys/class/kfd/kfd/topology/nodes")
PCI_DEVICES_FOLDER = Path("/sys/bus/pci/devices")
MIN_DISCRETE_VRAM_BYTES = 2 << 30  # bytes


def build_gpu_environment(device: str, base_environment: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """The device to ask for and the environment for a GPU process: only discrete GPUs visible.
    Without a discrete GPU, a GPU device falls back to the CPU."""
    environment = dict(os.environ if base_environment is None else base_environment)
    if not device.startswith("cuda"):
        return device, environment
    gpu_indices = find_discrete_gpus()
    if not gpu_indices:
        return "cpu", environment
    environment["ROCR_VISIBLE_DEVICES"] = ",".join(map(str, gpu_indices))
    return device, environment


def find_discrete_gpus() -> list[int]:
    """ROCm indices (the order ROCR_VISIBLE_DEVICES uses) of the GPUs with their own video memory."""
    if not KFD_TOPOLOGY_FOLDER.is_dir():
        return []
    nodes = sorted((p for p in KFD_TOPOLOGY_FOLDER.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    gpus = [props for props in map(_read_node_properties, nodes) if props.get("simd_count", 0) > 0]
    return [i for i, props in enumerate(gpus) if _read_vram_bytes(props) >= MIN_DISCRETE_VRAM_BYTES]


def choose_default_device() -> str:
    """The device to ask for when none is named: an Apple chip's own graphics ("mps", PyTorch's name for it, which shares
    the machine's memory), else the first discrete card."""
    return "mps" if sys.platform == "darwin" and platform.machine() == "arm64" else "cuda:0"


def take_gpu_turn() -> IO[str]:
    """Waits until no other run of Cassiodorus reads on the graphics card: two at once run out of its memory. The turn
    ends when the file this returns is closed."""
    lock = open(Path(tempfile.gettempdir()) / f"cassiodorus-gpu-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("waiting for another run to finish with the graphics card")
        fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def _read_node_properties(node_folder: Path) -> dict[str, int]:
    properties = {}
    for line in (node_folder / "properties").read_text().splitlines():
        key, _, value = line.partition(" ")
        if value.strip().lstrip("-").isdigit():
            properties[key] = int(value)
    return properties


def _read_vram_bytes(properties: dict[str, int]) -> int:
    """Own video memory of a GPU node, from its PCI device (location_id = bus << 8 | device << 3 |
    function)."""
    location_id = properties.get("location_id", 0)
    address = (
        f"{properties.get('domain', 0):04x}:{location_id >> 8:02x}:{(location_id >> 3) & 0x1f:02x}.{location_id & 7}"
    )
    try:
        return int((PCI_DEVICES_FOLDER / address / "mem_info_vram_total").read_text())
    except (OSError, ValueError):
        return 0
