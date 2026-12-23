"""Per-book working directory: every stage writes its own folder, so a run resumes from any stage.

<root>/
  source.pdf | source.djvu   the input file (a hard link or copy, never modified), or
  source/                    a link to a folder of page images (one image per page, in name order)
  pages/0000/...             page images written by ingest and preprocess
  stages/NN-name/book.json   the document model after stage NN
  stages/NN-name/manifest.json  what the stage ran on: input hash, stage version, profile
  run.log                    what every run did and how it ended
  out/alto, out/latex, out/images, out/fonts, out/report
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path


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
        source_files = sorted(self.root.glob("source.*"))
        return source_files[0] if source_files else self.root / "source.pdf"

    def make_page_folder(self, index: int) -> Path:
        folder = self.root / "pages" / f"{index:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def make_stage_folder(self, number: int, name: str) -> Path:
        folder = self.root / "stages" / f"{number:02d}-{name}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def make_output_folder(self, kind: str) -> Path:
        folder = self.root / "out" / kind
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def to_relative(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    def to_absolute(self, relative_path: str) -> Path:
        return self.root / relative_path

    def read_manifest(self, number: int, name: str) -> StageManifest | None:
        manifest_path = self.make_stage_folder(number, name) / "manifest.json"
        return StageManifest(**json.loads(manifest_path.read_text())) if manifest_path.exists() else None

    def write_manifest(self, number: int, name: str, manifest: StageManifest) -> None:
        (self.make_stage_folder(number, name) / "manifest.json").write_text(json.dumps(manifest.__dict__, indent=1))


def create_workspace(root: Path, source: Path) -> Workspace:
    workspace = Workspace(root)
    root.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        link = root / "source"
        if not link.exists():
            link.symlink_to(source.resolve(), target_is_directory=True)
        return workspace
    destination = root / ("source" + source.suffix.lower())
    if not destination.exists():
        try:
            os.link(source, destination)
        except OSError:  # different filesystem
            shutil.copy2(source, destination)
    return workspace


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_source(path: Path) -> str:
    """Hash of a source file, or of a folder's file names and contents in name order."""
    if not path.is_dir():
        return hash_file(path)
    digest = hashlib.sha256()
    for file_path in sorted(p for p in path.iterdir() if p.is_file()):
        digest.update(file_path.name.encode() + b"\0" + hash_file(file_path).encode())
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_current(cached: Path, image: Path, models: list[Path]) -> bool:
    """Whether a cached read of `image` with these model files still holds: it exists and is newer than all
    of them, so a model trained again under the same name is read with."""
    if not cached.exists():
        return False
    cached_time = cached.stat().st_mtime
    return (cached_time >= image.stat().st_mtime and all(cached_time >= _read_change_time(m)
                                                         for m in models if m.exists()))


def _read_change_time(path: Path) -> float:
    """When the file came to be as it is: written, or put in place under this name."""
    stat = path.stat()
    return max(stat.st_mtime, stat.st_ctime)
