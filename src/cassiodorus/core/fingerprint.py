"""Which code a stage's result can depend on, for its cache key.

A stage package may import the shared packages and the packages of earlier stages, never later ones
(tests/test_imports.py checks it). So a stage's result depends on its own package, the shared ones, the
earlier stage packages it imports, and the modules that wire the tools (tools.py, pipeline.py): a change
to the LaTeX writer reruns stage 7 only.
"""

from __future__ import annotations

import ast
import functools
import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]  # src/cassiodorus
SHARED = ("model", "core", "text", "engines")
STAGE_PACKAGES = ("ingest", "preprocess", "layout", "recognize", "typography", "structure", "assets", "emit")
WIRING = ("__init__.py", "tools.py", "pipeline.py")  # top-level modules every stage's tools come through


def _type_checking_only(tree: ast.Module) -> set[int]:
    """Line numbers of imports inside `if TYPE_CHECKING:` blocks: they never run."""
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            lines |= {n.lineno for child in node.body for n in ast.walk(child) if isinstance(n, ast.ImportFrom)}
    return lines


def imported_packages(package: str) -> set[str]:
    """Top-level names (sub-packages or modules of cassiodorus) that `package`'s modules import at run time."""
    found = set()
    for path in sorted((PACKAGE / package).rglob("*.py")):
        tree = ast.parse(path.read_text())
        skip = _type_checking_only(tree)
        depth = len(path.relative_to(PACKAGE).parts) - 1  # 1 for a module directly in the package
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.lineno in skip:
                continue
            if node.level:
                here = list(path.relative_to(PACKAGE).parts[:-1])
                base = here[:len(here) - (node.level - 1)] if node.level <= depth else []
                target = base + (node.module.split(".") if node.module else [])
            elif node.module and node.module.startswith("cassiodorus."):
                target = node.module.split(".")[1:]
            else:
                continue
            found.add(target[0] if target else "__init__")  # from .. import __version__: the package root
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
    files = [f for p in sorted(packages) for f in sorted((PACKAGE / p).rglob("*.py"))]
    for f in files + [PACKAGE / w for w in WIRING]:
        h.update(str(f.relative_to(PACKAGE)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]
