"""Which code a stage's result can depend on, for its cache key.

Packages are grouped by folder: shared/ (any stage may use them), stages/ (one per stage) and
offline/ (benchmarks and training, which the pipeline never runs). A stage package may import the
shared packages and the packages of earlier stages, never later ones (tests/test_imports.py checks it). So a stage's result depends on its own package, the shared ones, the
earlier stage packages it imports, and the modules that wire the tools (tools.py, pipeline.py): a change
to the LaTeX writer reruns stage 7 only.
"""

from __future__ import annotations

import ast
import functools
import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]  # src/cassiodorus
STAGE_PACKAGES = ("ingest", "preprocess", "layout", "recognize", "typography", "structure", "assets", "emit")
WIRING = ("__init__.py", "tools.py", "pipeline.py")  # top-level modules every stage's tools come through


def _packages(group: str) -> tuple[str, ...]:
    return tuple(sorted(d.name for d in (PACKAGE / group).iterdir() if (d / "__init__.py").exists()))


SHARED = _packages("shared")
OFFLINE = _packages("offline")
GROUP = {**{p: "shared" for p in SHARED}, **{p: "stages" for p in STAGE_PACKAGES}, **{p: "offline" for p in OFFLINE}}


def package_dir(package: str) -> Path:
    """The folder of a package named by its own name ("typography" -> src/cassiodorus/stages/typography)."""
    return PACKAGE / GROUP[package] / package


def _owner(parts: list[str]) -> str:
    """The package or top-level module a module path inside cassiodorus belongs to: "typography" for
    stages.typography.fonts, "tools" for tools, "__init__" for the package root."""
    if parts and parts[0] in ("shared", "stages", "offline"):
        return parts[1] if len(parts) > 1 else "__init__"
    return parts[0] if parts else "__init__"


def _type_checking_only(tree: ast.Module) -> set[int]:
    """Line numbers of imports inside `if TYPE_CHECKING:` blocks: they never run."""
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            lines |= {n.lineno for child in node.body for n in ast.walk(child) if isinstance(n, ast.ImportFrom)}
    return lines


def imported_packages(package: str) -> set[str]:
    """Packages and top-level modules of cassiodorus that `package`'s modules import at run time."""
    found = set()
    for path in sorted(package_dir(package).rglob("*.py")):
        tree = ast.parse(path.read_text())
        skip = _type_checking_only(tree)
        depth = len(path.relative_to(PACKAGE).parts) - 1  # 2 for a module directly in the package
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.lineno in skip:
                continue
            if node.level:
                here = list(path.relative_to(PACKAGE).parts[:-1])
                base = here[:len(here) - (node.level - 1)] if node.level <= depth else []
                target = base + (node.module.split(".") if node.module else [])
            elif node.module and node.module.startswith("cassiodorus."):
                target = node.module.split(".")[1:]
            elif node.module == "cassiodorus":  # from cassiodorus import __version__: the package root
                target = []
            else:
                continue
            found.add(_owner(target))
    return found - {package}


@functools.lru_cache(maxsize=None)
def stage_code(package: str) -> str:
    """Hash of the code `package` (a stage package) can run: it, the shared packages, the earlier stage
    packages it imports (and theirs), and the wiring modules."""
    packages, todo = set(SHARED), [package]
    while todo:
        name = todo.pop()
        if name in packages:
            continue
        packages.add(name)
        todo += [p for p in imported_packages(name) if p in STAGE_PACKAGES]
    h = hashlib.sha256()
    files = [f for p in sorted(packages) for f in sorted(package_dir(p).rglob("*.py"))]
    for f in files + [PACKAGE / w for w in WIRING]:
        h.update(str(f.relative_to(PACKAGE)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]
