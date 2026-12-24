"""Per-book working directory: every stage writes its own folder, so a run resumes from any stage.

<root>/
  source.pdf | source.djvu   the input file (a hard link or copy, never modified), or
  source/                    a link to a folder of page images (one image per page, in name order)
  pages/0000/...             page images written by ingest and preprocess
  stages/NN-name/book.json   the document model after stage NN
  stages/NN-name/manifest.json  what the stage ran on: input hash, stage version, profile
  run.log                    what every run did and how it ended
  out/alto, out/latex, out/text, out/images, out/fonts, out/report
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_source(path: Path) -> str:
    """Hash of a source file, or of a folder's file names and contents in name order."""
    if not path.is_dir():
        return sha256_file(path)
    h = hashlib.sha256()
    for f in sorted(p for p in path.iterdir() if p.is_file()):
        h.update(f.name.encode() + b"\0" + sha256_file(f).encode())
    return h.hexdigest()


def _changed(path: Path) -> float:
    """When the file came to be as it is: written, or put in place under this name."""
    stat = path.stat()
    return max(stat.st_mtime, stat.st_ctime)


def is_current(cached: Path, image: Path, models: list[Path]) -> bool:
    """Whether a cached read of `image` with these model files still holds: it exists and is newer than all
    of them, so a model trained again under the same name is read with."""
    if not cached.exists():
        return False
    made = cached.stat().st_mtime
    return made >= image.stat().st_mtime and all(made >= _changed(m) for m in models if m.exists())


@dataclass(frozen=True)
class StageManifest:
    stage: str
    stage_version: str
    input_sha256: str
    profile: str
    output_sha256: str

    def matches(self, other: StageManifest) -> bool:
        return (self.stage, self.stage_version, self.input_sha256, self.profile) == (
            other.stage, other.stage_version, other.input_sha256, other.profile)


class Workspace:
    def __init__(self, root: Path):
        self.root = root

    @property
    def source(self) -> Path:
        """The input: source/ (a folder of page images) or source.<ext> (a PDF or DjVu file)."""
        folder = self.root / "source"
        if folder.exists():
            return folder
        found = sorted(self.root.glob("source.*"))
        return found[0] if found else self.root / "source.pdf"

    def page_dir(self, index: int) -> Path:
        d = self.root / "pages" / f"{index:04d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage_dir(self, number: int, name: str) -> Path:
        d = self.root / "stages" / f"{number:02d}-{name}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def out_dir(self, kind: str) -> Path:
        d = self.root / "out" / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    def abs(self, rel: str) -> Path:
        return self.root / rel

    def keep_refusal(self, source: Path) -> str:
        """Why keep_outputs() could delete files that no run made here; "" when it can't. Asked before the run."""
        if source.resolve().is_relative_to(self.root.resolve()):
            return f"the source {source} lies inside the work folder {self.root}"
        if not (self.root / "run.log").exists():
            for name in ("pages", "stages"):
                if (self.root / name).exists():
                    return f"{self.root / name} was there before the first run"
        return ""

    def keep_outputs(self, source: Path) -> None:
        """Delete what the run made here and the finished book does not need: page images, the stages' books,
        cached reads and its own link or copy of `source`. out/ stays, and so do the files elsewhere that the LaTeX
        and ALTO files name (pictures, fonts, the page images ALTO's positions refer to), in their places.
        The book cannot be resumed."""
        named = self._named_by_outputs()
        for parent, pattern in (("pages", "[0-9]*"), ("stages", "[0-9][0-9]-*")):
            for folder in list((self.root / parent).glob(pattern)):
                if folder.is_dir() and not folder.is_symlink():
                    _delete_except(folder, named)
            _remove_if_empty(self.root / parent)
        link = self.root / "source"
        if link.is_symlink():
            link.unlink()  # the link, not the folder of images it points to
        copy = self.root / f"source{source.suffix.lower()}"
        if source.is_file() and copy.is_file() and (copy.samefile(source) or sha256_file(copy) == sha256_file(source)):
            copy.unlink()

    def _named_by_outputs(self) -> set[Path]:
        """The files of the work folder that the LaTeX file (by absolute path) and the ALTO files (by paths from
        the work folder) name."""
        root, named = self.root.resolve(), set()
        tex = self.root / "out/latex/book.tex"
        for name in re.findall(re.escape(f"{root}/") + r"([^{}\n,\]]+)", tex.read_text() if tex.exists() else ""):
            path = root / name
            named.update(path.rglob("*") if path.is_dir() else [path])
        for alto in (self.root / "out/alto").glob("*.xml"):
            names = re.findall(r"<(?:\w+:)?fileName>([^<]+)<", alto.read_text(encoding="utf-8"))
            named.update(root / name for name in names)
        return named

    def read_manifest(self, number: int, name: str) -> StageManifest | None:
        p = self.stage_dir(number, name) / "manifest.json"
        return StageManifest(**json.loads(p.read_text())) if p.exists() else None

    def write_manifest(self, number: int, name: str, manifest: StageManifest) -> None:
        (self.stage_dir(number, name) / "manifest.json").write_text(json.dumps(manifest.__dict__, indent=1))


def create_workspace(root: Path, source: Path) -> Workspace:
    ws = Workspace(root)
    root.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        link = root / "source"
        if not link.exists():
            link.symlink_to(source.resolve(), target_is_directory=True)
        return ws
    dest = root / ("source" + source.suffix.lower())
    if not dest.exists():
        try:
            os.link(source, dest)
        except OSError:  # different filesystem
            shutil.copy2(source, dest)
    return ws


def _delete_except(folder: Path, kept: set[Path]) -> None:
    """Delete the folder's files but the `kept` ones (resolved paths), and the folders this leaves empty."""
    for path in folder.iterdir():
        if path.is_dir() and not path.is_symlink():
            _delete_except(path, kept)
        elif path.parent.resolve() / path.name not in kept:
            path.unlink()
    _remove_if_empty(folder)


def _remove_if_empty(folder: Path) -> None:
    if folder.is_dir() and not folder.is_symlink() and not any(folder.iterdir()):
        folder.rmdir()
