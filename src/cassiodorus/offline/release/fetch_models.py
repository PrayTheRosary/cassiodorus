"""Set up models/ from the manifest (manifest.json): download our fine-tuned models from the GitHub
release, the tessdata_best models beside them and fête from Zenodo, check every checksum, and fill models/tessdata_mixed/
with links to the system's Tesseract models, so the pipeline finds everything where it looks.

Files already present with the right checksum are not downloaded again; a file with another checksum
is reported and left alone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from pathlib import Path

from cassiodorus.shared.core.repository_paths import MODELS, SYSTEM_TESSDATA as DEFAULT_TESSDATA

log = logging.getLogger(__name__)
MANIFEST = Path(__file__).with_name("manifest.json")
USER_AGENT = "cassiodorus-fetch-models/0.1 (python-urllib)"
SYSTEM_TESSDATA = Path(os.environ.get("TESSDATA_PREFIX", DEFAULT_TESSDATA))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, sha256: str) -> str:
    """dest from url, checked against sha256. Returns what was done."""
    if dest.exists():
        if _sha256(dest) == sha256:
            return f"{dest.name}: present"
        return f"{dest.name}: present with another checksum, left alone (remove it to download)"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, part.open("wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if _sha256(part) != sha256:
        part.unlink()
        raise RuntimeError(f"{url}: checksum does not match the manifest")
    part.rename(dest)
    return f"{dest.name}: downloaded"


def _link(link: Path, target: Path) -> str | None:
    if link.is_symlink() and link.resolve() == target.resolve():
        return None
    if link.exists() or link.is_symlink():
        return f"{link.name}: already there, not linked to {target}"
    link.symlink_to(target)
    return f"{link.name} -> {target}"


def _links(mixed: Path, best: Path, best_names: list[str]) -> list[str]:
    """tessdata_mixed holds our models, the tessdata_best ones and links to everything else the system
    tessdata has (language packs, configs)."""
    done = [_link(mixed / name, best / name) for name in best_names]
    if SYSTEM_TESSDATA.is_dir():
        done += [_link(mixed / entry.name, entry) for entry in sorted(SYSTEM_TESSDATA.iterdir())
                 if entry.name not in best_names]
    else:
        done.append(f"no system tessdata at {SYSTEM_TESSDATA}: install tesseract-ocr and its language packs, "
                    "or set TESSDATA_PREFIX, then run this again")
    return [d for d in done if d]


def fetch_models(models: Path = MODELS) -> list[str]:
    """Download and link everything the manifest lists; returns a line per file or link."""
    manifest = json.loads(MANIFEST.read_text())
    best, mixed = models / "tessdata_best", models / "tessdata_mixed"
    mixed.mkdir(parents=True, exist_ok=True)
    report = []
    for f in manifest["tessdata_best"]["files"]:
        report.append(_download(manifest["tessdata_best"]["url"] + f["path"], best / f["name"], f["sha256"]))
    for f in manifest["files"]:
        report.append(_download(manifest["url"] + f["name"], mixed / f["name"], f["sha256"]))
    for f in manifest.get("kraken", []):
        report.append(_download(f["url"], models / "kraken" / f["name"], f["sha256"]))
    report += _links(mixed, best, [f["name"] for f in manifest["tessdata_best"]["files"]])
    return report
