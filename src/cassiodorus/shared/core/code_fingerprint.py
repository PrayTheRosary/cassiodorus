"""Which code a stage's result can depend on, for its cache key.

Packages are grouped by folder: shared/ (any stage may use them), stages/ (one per stage) and
offline/ (benchmarks and training, which the pipeline never runs). A stage package may import the
shared packages and the packages of earlier stages, never later ones (tests/test_imports.py checks it).

A stage's result depends on the modules of its own package, the modules its tools come from, and whatever
those import: a change to the LaTeX writer reruns stage 7 only, one to a Tesseract helper the stages that
read. Comments and docstrings do not count. How the tools are set up (toolkit.py) and the profile's values
are in the key themselves (core/tool_identity.py), so the modules that hold them are left out.
"""

from __future__ import annotations

import ast
import functools
import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]  # src/cassiodorus
STAGE_PACKAGES = ("ingest", "preprocess", "layout", "first_read", "font_loop", "structure", "assets", "emit")
# modules that run stages, or whose values are in the key already, and change no stage's result
HARNESS = ("", "toolkit", "pipeline", "shared.core.stage_runner", "shared.core.code_fingerprint", "shared.core.tool_identity",
           "shared.core.run_profiles", "shared.core.network_guard", "shared.core.memory_guard")


def _packages(group: str) -> tuple[str, ...]:
    return tuple(sorted(d.name for d in (PACKAGE / group).iterdir() if (d / "__init__.py").exists()))


SHARED = _packages("shared")
OFFLINE = _packages("offline")
GROUP = {**{p: "shared" for p in SHARED}, **{p: "stages" for p in STAGE_PACKAGES}, **{p: "offline" for p in OFFLINE}}


def package_dir(package: str) -> Path:
    """The folder of a package named by its own name ("font_loop" -> src/cassiodorus/stages/font_loop)."""
    return PACKAGE / GROUP[package] / package


def _owner(parts: list[str]) -> str:
    """The package or top-level module a module path inside cassiodorus belongs to: "font_loop" for
    stages.font_loop.font_builder, "tools" for tools, "__init__" for the package root."""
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


def _module_file(name: str) -> Path | None:
    """The file of a cassiodorus module or package named from the package root ("shared.model")."""
    path = PACKAGE.joinpath(*name.split(".")) if name else PACKAGE
    if (path / "__init__.py").exists():
        return path / "__init__.py"
    return path.with_suffix(".py") if name and path.with_suffix(".py").exists() else None


def _targets(node: ast.AST, here: list[str]) -> list[str]:
    """The cassiodorus modules an import statement in package `here` names; for `from a import b`, both a
    and a.b (b may be a module)."""
    if isinstance(node, ast.Import):
        return [a.name.partition(".")[2] for a in node.names if a.name.split(".")[0] == "cassiodorus"]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        base = here[:len(here) - (node.level - 1)] + (node.module.split(".") if node.module else [])
    elif node.module and node.module.split(".")[0] == "cassiodorus":
        base = node.module.split(".")[1:]
    else:
        return []
    return [".".join(base), *(".".join([*base, a.name]) for a in node.names)]


def _without_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:]
    return tree


@functools.lru_cache(maxsize=None)
def _read_module(path: Path) -> tuple[str, frozenset[Path]]:
    """A module's code, without comments, docstrings and layout, hashed; and the files of the package it
    runs: its imports, and scripts beside it that it names (Kraken's worker runs as a program)."""
    tree = ast.parse(path.read_text())
    skip = _type_checking_only(tree)
    here = list(path.relative_to(PACKAGE).parts[:-1])
    used = set()
    for node in ast.walk(tree):
        if getattr(node, "lineno", None) not in skip:
            used |= {_module_file(name) for name in _targets(node, here)}
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
            script = path.parent / node.value
            if "\n" not in node.value and script.is_file():
                used.add(script)
    code = hashlib.sha256(ast.dump(_without_docstrings(tree)).encode()).hexdigest()
    return code, frozenset(used - {None, path})


@functools.lru_cache(maxsize=None)
def stage_code(package: str, tools: tuple[str, ...] = ()) -> str:
    """Hash of the code a stage can run: the modules of its package, those its tools come from (`tools`:
    module names), and every module these import, except the ones that only run stages (HARNESS)."""
    harness = {_module_file(name) for name in HARNESS}
    roots = [f for f in package_dir(package).rglob("*.py")]
    todo = roots + [f for t in tools if (f := _module_file(t.partition(".")[2])) is not None]
    found: dict[Path, str] = {}
    while todo:
        path = todo.pop()
        if path in found or path in harness:
            continue
        found[path], used = _read_module(path)
        todo += used
    h = hashlib.sha256()
    for path in sorted(found):
        h.update(str(path.relative_to(PACKAGE)).encode() + b"\0" + found[path].encode())
    return h.hexdigest()[:16]
