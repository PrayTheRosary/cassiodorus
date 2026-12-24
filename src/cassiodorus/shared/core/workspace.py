"""Per-book working directory: every stage writes its own folder, so a run resumes from any stage.

<root>/
  source.pdf | source.djvu   the input file (a hard link or copy, never modified), or
  source/                    a link to a folder of page images (one image per page, in name order)
  pages/0000/...             page images written by ingest and preprocess
  stages/NN-name/book.json   the document model after stage NN
  stages/NN-name/manifest.json  what the stage ran on: input hash, stage version, profile
  run.log                    what every run did and how it ended
  out/alto, out/latex, out/text, out/images, out/tables, out/report
"""

from __future__ import annotations

import hashlib
import json
import os
import re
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

    def explain_source_refusal(self, source: Path) -> str:
        """Why `source` cannot be run here: the work folder holds another one, whose cached stages would be taken for
        this one's; "" when it can."""
        link = self.root / "source"
        held = link if link.is_symlink() else self.source  # a link whose folder is gone still names its source
        if not (held.is_symlink() or held.exists()) or _is_same_source(held, source):
            return ""
        held_name = f"{held} (a link to {held.resolve()})" if held.is_symlink() else str(held)
        return f"the work folder already holds another source, {held_name}: use another work folder for {source}"

    def explain_keep_refusal(self, source: Path) -> str:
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
        The book can then be neither resumed nor typeset with `cassiodorus typeset`."""
        named_files = self._find_files_named_by_outputs()
        for parent, pattern in (("pages", "[0-9]*"), ("stages", "[0-9][0-9]-*")):
            for folder in list((self.root / parent).glob(pattern)):
                if folder.is_dir() and not folder.is_symlink():
                    _delete_except(folder, named_files)
            _remove_if_empty(self.root / parent)
        link = self.root / "source"
        if link.is_symlink():
            link.unlink()  # the link, not the folder of images it points to
        copy = self.root / f"source{source.suffix.lower()}"
        if source.is_file() and copy.is_file() and (copy.samefile(source) or hash_file(copy) == hash_file(source)):
            copy.unlink()

    def read_manifest(self, number: int, name: str) -> StageManifest | None:
        manifest_path = self.make_stage_folder(number, name) / "manifest.json"
        return StageManifest(**json.loads(manifest_path.read_text())) if manifest_path.exists() else None

    def write_manifest(self, number: int, name: str, manifest: StageManifest) -> None:
        (self.make_stage_folder(number, name) / "manifest.json").write_text(json.dumps(manifest.__dict__, indent=1))

    def _find_files_named_by_outputs(self) -> set[Path]:
        """The files of the work folder that the LaTeX file (by absolute paths, or by paths from its own folder) and
        the ALTO files (by paths from the work folder) name."""
        root, named_files = self.root.resolve(), set()
        tex_path = self.root / "out/latex/book.tex"
        book_tex = tex_path.read_text() if tex_path.exists() else ""
        for name in re.findall(r"(?:" + re.escape(f"{root}/") + r"|\.\./)[^{}\n,\]]+", book_tex):
            path = Path(os.path.normpath(root / "out" / "latex" / name))
            named_files.update(path.rglob("*") if path.is_dir() else [path])
        for alto_path in (self.root / "out/alto").glob("*.xml"):
            names = re.findall(r"<(?:\w+:)?fileName>([^<]+)<", alto_path.read_text(encoding="utf-8"))
            named_files.update(root / name for name in names)
        return named_files


def create_workspace(root: Path, source: Path) -> Workspace:
    """The work folder for `source`, made on first use; a RuntimeError when it holds another source."""
    workspace = Workspace(root)
    if refusal := workspace.explain_source_refusal(source):
        raise RuntimeError(refusal)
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
            partial_copy = root / f"partial-{destination.name}"  # a copy stopped halfway must not pass for the source
            shutil.copy2(source, partial_copy)
            os.replace(partial_copy, destination)
    return workspace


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


def _is_same_source(held: Path, source: Path) -> bool:
    """The same file or folder, whatever the folder now holds, or an identical copy. A file must also keep its suffix,
    which decides how it is read."""
    if not held.exists() or held.is_dir() != source.is_dir():
        return False
    if source.is_file() and held.suffix != source.suffix.lower():
        return False
    return held.samefile(source) or hash_source(held) == hash_source(source)


def _read_change_time(path: Path) -> float:
    """When the file came to be as it is: written, or put in place under this name."""
    stat = path.stat()
    return max(stat.st_mtime, stat.st_ctime)


def _delete_except(folder: Path, kept_files: set[Path]) -> None:
    """Delete the folder's files but `kept_files` (resolved paths), and the folders this leaves empty."""
    for path in folder.iterdir():
        if path.is_dir() and not path.is_symlink():
            _delete_except(path, kept_files)
        elif path.parent.resolve() / path.name not in kept_files:
            path.unlink()
    _remove_if_empty(folder)


def _remove_if_empty(folder: Path) -> None:
    if folder.is_dir() and not folder.is_symlink() and not any(folder.iterdir()):
        folder.rmdir()
