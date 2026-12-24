"""Which code a stage's result can depend on, for its cache key.

Packages are grouped by folder: shared/ (any stage may use them), stages/ (one per stage) and
offline/ (benchmarks and training, which the pipeline never runs). A stage package may import the
shared packages and the packages of earlier stages, never later ones (tests/test_imports.py checks it).

A stage's result depends on the modules of its own package, the modules its tools come from, and whatever
those import: a change to the LaTeX writer reruns stage 9 only, one to a Tesseract helper the stages that
read. Comments and docstrings do not count. How the tools are set up (toolkit.py) and the profile's values
are in the key themselves (core/tool_identity.py), so the modules that hold them are left out.
"""

from __future__ import annotations

import ast
import functools
import hashlib
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # src/cassiodorus
STAGE_PACKAGES = ("ingest", "preprocess", "layout", "first_read", "special_blocks", "complete_read",
                  "font_loop", "structure", "assets", "emit")
# modules that run stages, or whose values are in the key already, and change no stage's result
HARNESS_MODULES = ("", "toolkit", "pipeline", "shared.core.stage_runner", "shared.core.code_fingerprint",
                   "shared.core.tool_identity", "shared.core.run_profiles", "shared.core.network_guard",
                   "shared.core.memory_guard")


def _list_packages(group: str) -> tuple[str, ...]:
    return tuple(sorted(d.name for d in (PACKAGE_ROOT / group).iterdir() if (d / "__init__.py").exists()))


SHARED_PACKAGES = _list_packages("shared")
OFFLINE_PACKAGES = _list_packages("offline")
GROUP_BY_PACKAGE = {**{p: "shared" for p in SHARED_PACKAGES}, **{p: "stages" for p in STAGE_PACKAGES},
                    **{p: "offline" for p in OFFLINE_PACKAGES}}


@functools.lru_cache(maxsize=None)
def hash_stage_code(package: str, tool_modules: tuple[str, ...] = ()) -> str:
    """Hash of the code a stage can run: the modules of its package, those its tools come from (`tool_modules`:
    module names), and every module these import, except the ones that only run stages (HARNESS_MODULES)."""
    harness_files = {_find_module_file(name) for name in HARNESS_MODULES}
    package_files = [f for f in find_package_folder(package).rglob("*.py")]
    pending_files = package_files + [tool_file for t in tool_modules
                                     if (tool_file := _find_module_file(t.partition(".")[2])) is not None]
    code_by_file: dict[Path, str] = {}
    while pending_files:
        path = pending_files.pop()
        if path in code_by_file or path in harness_files:
            continue
        code_by_file[path], used_files = _read_module(path)
        pending_files += used_files
    digest = hashlib.sha256()
    for path in sorted(code_by_file):
        digest.update(str(path.relative_to(PACKAGE_ROOT)).encode() + b"\0" + code_by_file[path].encode())
    return digest.hexdigest()[:16]


def hash_module_code(*modules: str) -> str:
    """Hash of these modules' own code (`stages.ingest.page_sources`), without what they import."""
    digest = hashlib.sha256()
    for module in sorted(modules):
        digest.update(module.encode() + b"\0" + _read_module(_find_module_file(module))[0].encode())
    return digest.hexdigest()[:16]


def find_imported_packages(package: str) -> set[str]:
    """Packages and top-level modules of cassiodorus that `package`'s modules import at run time."""
    packages = set()
    for path in sorted(find_package_folder(package).rglob("*.py")):
        tree = ast.parse(path.read_text())
        skipped_lines = _find_type_checking_lines(tree)
        depth = len(path.relative_to(PACKAGE_ROOT).parts) - 1  # 2 for a module directly in the package
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.lineno in skipped_lines:
                continue
            if node.level:
                package_parts = list(path.relative_to(PACKAGE_ROOT).parts[:-1])
                base_parts = package_parts[:len(package_parts) - (node.level - 1)] if node.level <= depth else []
                target_parts = base_parts + (node.module.split(".") if node.module else [])
            elif node.module and node.module.startswith("cassiodorus."):
                target_parts = node.module.split(".")[1:]
            elif node.module == "cassiodorus":  # from cassiodorus import __version__: the package root
                target_parts = []
            else:
                continue
            packages.add(_find_owning_package(target_parts))
    return packages - {package}


def find_package_folder(package: str) -> Path:
    """The folder of a package named by its own name ("font_loop" -> src/cassiodorus/stages/font_loop)."""
    return PACKAGE_ROOT / GROUP_BY_PACKAGE[package] / package


@functools.lru_cache(maxsize=None)
def _read_module(path: Path) -> tuple[str, frozenset[Path]]:
    """A module's code, without comments, docstrings and layout, hashed; and the files of the package it
    runs: its imports, and scripts beside it that it names (Kraken's worker runs as a program)."""
    tree = ast.parse(path.read_text())
    skipped_lines = _find_type_checking_lines(tree)
    package_parts = list(path.relative_to(PACKAGE_ROOT).parts[:-1])
    used_files = set()
    for node in ast.walk(tree):
        if getattr(node, "lineno", None) not in skipped_lines:
            used_files |= {_find_module_file(name) for name in _list_imported_modules(node, package_parts)}
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
            script = path.parent / node.value
            if "\n" not in node.value and script.is_file():
                used_files.add(script)
    code_hash = hashlib.sha256(ast.dump(_strip_docstrings(tree)).encode()).hexdigest()
    return code_hash, frozenset(used_files - {None, path})


def _list_imported_modules(node: ast.AST, package_parts: list[str]) -> list[str]:
    """The cassiodorus modules an import statement in package `package_parts` names; for `from a import b`, both a
    and a.b (b may be a module)."""
    if isinstance(node, ast.Import):
        return [a.name.partition(".")[2] for a in node.names if a.name.split(".")[0] == "cassiodorus"]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        base_parts = package_parts[:len(package_parts) - (node.level - 1)] + (node.module.split(".")
                                                                              if node.module else [])
    elif node.module and node.module.split(".")[0] == "cassiodorus":
        base_parts = node.module.split(".")[1:]
    else:
        return []
    return [".".join(base_parts), *(".".join([*base_parts, a.name]) for a in node.names)]


def _strip_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:]
    return tree


def _find_type_checking_lines(tree: ast.Module) -> set[int]:
    """Line numbers of imports inside `if TYPE_CHECKING:` blocks: they never run."""
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            lines |= {n.lineno for child in node.body for n in ast.walk(child) if isinstance(n, ast.ImportFrom)}
    return lines


def _find_module_file(name: str) -> Path | None:
    """The file of a cassiodorus module or package named from the package root ("shared.model")."""
    path = PACKAGE_ROOT.joinpath(*name.split(".")) if name else PACKAGE_ROOT
    if (path / "__init__.py").exists():
        return path / "__init__.py"
    return path.with_suffix(".py") if name and path.with_suffix(".py").exists() else None


def _find_owning_package(module_parts: list[str]) -> str:
    """The package or top-level module a module path inside cassiodorus belongs to: "font_loop" for
    stages.font_loop.font_builder, "toolkit" for toolkit.py, "__init__" for the package root."""
    if module_parts and module_parts[0] in ("shared", "stages", "offline"):
        return module_parts[1] if len(module_parts) > 1 else "__init__"
    return module_parts[0] if module_parts else "__init__"
