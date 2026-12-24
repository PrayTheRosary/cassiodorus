"""What a stage's tools are, for its cache key: their names, settings and model files' contents.

A tool is usually a frozen dataclass, sometimes holding other tools (a second reader wraps a first one);
its fields say how it is set up, so a changed default in tools.py changes the key of the stages that use
it. A tool that reads model files lists them in `model_files()`: they are hashed, so a model trained again
under the same name counts as a new one. A tool that runs an outside program whose results depend on its
version names both in `program_version()`.
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


@functools.lru_cache(maxsize=None)
def _file_hash(path: Path, size: int, changed: int) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:12]


def _held(tool: Any) -> list[Any]:
    """The tool and the tools and settings it holds."""
    if isinstance(tool, (list, tuple)):
        return [x for item in tool for x in _held(item)]
    if isinstance(tool, functools.partial):
        return [tool.func]
    if is_dataclass(tool) and not isinstance(tool, type):
        return [tool, *(x for f in fields(tool) for x in _held(getattr(tool, f.name)))]
    return [tool]


def describe(tool: Any) -> str:
    """The tool's name and settings; plain values as they are."""
    if tool is None:
        return "-"
    if isinstance(tool, Enum):
        return str(tool.value)
    if isinstance(tool, (str, int, float, Path)):
        return repr(tool)
    if isinstance(tool, (frozenset, set)):
        return "{" + ",".join(sorted(map(describe, tool))) + "}"
    if isinstance(tool, (list, tuple)):
        return "[" + ",".join(map(describe, tool)) + "]"
    if isinstance(tool, dict):
        return "{" + ",".join(f"{k}:{describe(v)}" for k, v in sorted(tool.items())) + "}"
    if isinstance(tool, functools.partial):
        return f"{describe(tool.func)}({','.join(f'{k}={describe(v)}' for k, v in sorted(tool.keywords.items()))})"
    name = getattr(tool, "name", None) or getattr(tool, "__name__", None) or type(tool).__name__
    if is_dataclass(tool):
        return f"{name}({','.join(f'{f.name}={describe(getattr(tool, f.name))}' for f in fields(tool))})"
    return name


def tool_modules(tool: Any) -> set[str]:
    """The cassiodorus modules the tool and the tools it holds are written in."""
    names = {getattr(x, "__module__", None) or type(x).__module__ for x in _held(tool) if x is not None}
    return {n for n in names if n.startswith("cassiodorus.")}


def model_hashes(tool: Any) -> str:
    """Contents of the model files the tool may read."""
    paths = {p.resolve() for x in _held(tool) if hasattr(x, "model_files") for p in x.model_files() if p.exists()}
    out = []
    for path in sorted(paths):
        stat = path.stat()
        out.append(f"{path.name}={_file_hash(path, stat.st_size, stat.st_mtime_ns)}")
    return hashlib.sha256(",".join(out).encode()).hexdigest()[:12] if out else "-"


def program_versions(tool: Any) -> str:
    """The outside programs the tool reads with, and their versions."""
    return ",".join(sorted({x.program_version() for x in _held(tool) if hasattr(x, "program_version")})) or "-"
