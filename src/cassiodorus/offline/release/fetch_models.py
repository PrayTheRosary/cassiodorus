"""Set up models/ from the manifest (manifest.json): download our fine-tuned models from the GitHub
release, the tessdata_best models beside them and fête from Zenodo, check every checksum, and fill
models/tessdata_mixed/ with links to the system's Tesseract models, so the pipeline finds everything where it looks.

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

from cassiodorus.shared.core.repository_paths import MODELS_FOLDER, SYSTEM_TESSDATA_FOLDER as DEFAULT_TESSDATA

log = logging.getLogger(__name__)
MANIFEST_FILE = Path(__file__).with_name("manifest.json")
USER_AGENT = "cassiodorus-fetch-models/0.1 (python-urllib)"
SYSTEM_TESSDATA_DIR = Path(os.environ.get("TESSDATA_PREFIX", DEFAULT_TESSDATA))


def fetch_models(models: Path = MODELS_FOLDER) -> list[str]:
    """Download and link everything the manifest lists; returns a line per file or link."""
    manifest = json.loads(MANIFEST_FILE.read_text())
    best_dir, mixed_dir = models / "tessdata_best", models / "tessdata_mixed"
    mixed_dir.mkdir(parents=True, exist_ok=True)
    messages = []
    for entry in manifest["tessdata_best"]["files"]:
        messages.append(_download(manifest["tessdata_best"]["url"] + entry["path"], best_dir / entry["name"],
                                  entry["sha256"]))
    for entry in manifest["files"]:
        messages.append(_download(manifest["url"] + entry["name"], mixed_dir / entry["name"], entry["sha256"]))
    for entry in manifest.get("kraken", []):
        messages.append(_download(entry["url"], models / "kraken" / entry["name"], entry["sha256"]))
    messages += _link_models(mixed_dir, best_dir, [f["name"] for f in manifest["tessdata_best"]["files"]])
    return messages


def _download(url: str, model_file: Path, sha256: str) -> str:
    """dest from url, checked against sha256. Returns what was done."""
    if model_file.exists():
        if _compute_sha256(model_file) == sha256:
            return f"{model_file.name}: present"
        return f"{model_file.name}: present with another checksum, left alone (remove it to download)"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file = model_file.with_name(model_file.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, partial_file.open("wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    if _compute_sha256(partial_file) != sha256:
        partial_file.unlink()
        raise RuntimeError(f"{url}: checksum does not match the manifest")
    partial_file.rename(model_file)
    return f"{model_file.name}: downloaded"


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _link_models(mixed_dir: Path, best_dir: Path, best_names: list[str]) -> list[str]:
    """tessdata_mixed holds our models, the tessdata_best ones and links to everything else the system
    tessdata has (language packs, configs)."""
    messages = [_link(mixed_dir / name, best_dir / name) for name in best_names]
    if SYSTEM_TESSDATA_DIR.is_dir():
        messages += [_link(mixed_dir / entry.name, entry) for entry in sorted(SYSTEM_TESSDATA_DIR.iterdir())
                     if entry.name not in best_names]
    else:
        messages.append(f"no system tessdata at {SYSTEM_TESSDATA_DIR}: install tesseract-ocr and its language packs, "
                        "or set TESSDATA_PREFIX, then run this again")
    return [d for d in messages if d]


def _link(link: Path, target: Path) -> str | None:
    if link.is_symlink() and link.resolve() == target.resolve():
        return None
    if link.exists() or link.is_symlink():
        return f"{link.name}: already there, not linked to {target}"
    link.symlink_to(target)
    return f"{link.name} -> {target}"
