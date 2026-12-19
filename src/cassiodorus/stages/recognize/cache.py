"""Content-keyed store for remote backend results: re-runs are free and give the same answer."""

from __future__ import annotations

import json
from pathlib import Path

from cassiodorus.shared.core.workspace import sha256_bytes


def cache_key(backend: str, model: str, version: str, prompt_sha256: str, crop_sha256: str) -> str:
    material = json.dumps([backend, model, version, prompt_sha256, crop_sha256])
    return sha256_bytes(material.encode())


class RemoteCache:
    def __init__(self, root: Path):
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, value: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(p)
