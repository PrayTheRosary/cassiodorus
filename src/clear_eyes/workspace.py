"""Per-book working directory: every stage writes its own folder, so a run resumes from any stage.

<root>/
  source.pdf                 the input (a hard link or copy, never modified)
  pages/0000/...             page images written by ingest and preprocess
  stages/NN-name/book.json   the document model after stage NN
  stages/NN-name/manifest.json  what the stage ran on: input hash, stage version, profile
  cache/remote/              stored results of remote backends, keyed by content
  out/alto, out/latex, out/images, out/fonts, out/report
"""

from __future__ import annotations

import hashlib
import json
import os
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
    def source_pdf(self) -> Path:
        return self.root / "source.pdf"

    @property
    def remote_cache(self) -> Path:
        return self.root / "cache" / "remote"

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

    def read_manifest(self, number: int, name: str) -> StageManifest | None:
        p = self.stage_dir(number, name) / "manifest.json"
        return StageManifest(**json.loads(p.read_text())) if p.exists() else None

    def write_manifest(self, number: int, name: str, manifest: StageManifest) -> None:
        (self.stage_dir(number, name) / "manifest.json").write_text(json.dumps(manifest.__dict__, indent=1))


def create_workspace(root: Path, source_pdf: Path) -> Workspace:
    ws = Workspace(root)
    root.mkdir(parents=True, exist_ok=True)
    if not ws.source_pdf.exists():
        try:
            os.link(source_pdf, ws.source_pdf)
        except OSError:  # different filesystem
            shutil.copy2(source_pdf, ws.source_pdf)
    return ws
