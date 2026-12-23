"""Build a models release folder: our fine-tuned Tesseract models, their checksums, the Apache-2.0
license they inherit from tessdata_best, a NOTICE of the changes, and release notes. Also rewrites the
tracked manifest (manifest.json) that `fetch-models` reads.

Upload the folder's files to a GitHub release named by the tag; the manifest's URLs point there.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from cassiodorus.shared.core.repository_paths import MODELS, ROOT

REPOSITORY = "mkbertrand/cassiodorus"
MANIFEST = Path(__file__).with_name("manifest.json")
APACHE = Path("/usr/share/common-licenses/Apache-2.0")
TESSDATA_BEST_REF = "4.1.0"  # the tessdata_best tag our base models and the language models come from
# tessdata_best files the pipeline uses beside ours: base models (Latin, Fraktur) and the German and
# English language models, which read better than the system's fast ones. (path in the repository, name here)
TESSDATA_BEST = (("script/Latin.traineddata", "Latin.traineddata"), ("script/Fraktur.traineddata", "Fraktur.traineddata"),
                 ("deu.traineddata", "deu.traineddata"), ("eng.traineddata", "eng.traineddata"))
# (file, base model, training, use, dev effect): what the release notes say about each model
RELEASED = (
    ("Fraktur_ce4.traineddata", "tessdata_best Fraktur, plus §",
     "54k lines from 37 Deutsches Textarchiv Fraktur books, 40k iterations",
     "Fraktur books (with frk for German)", "Fraktur CER 2.66% → 2.50%; § read as 8: 173 → 25"),
    ("Latin_ce.traineddata", "tessdata_best Latin",
     "13.5k lines from Deutsches Textarchiv German Antiqua books",
     "German Antiqua books", "better for German and English; slightly worse for French, Danish, Polish, Catalan"),
    ("Latin_vi.traineddata", "Latin_ml (tessdata_best Latin plus 41 letters, trained on Wikisource lines), plus 10 letters",
     "7.9k lines from 13 Vietnamese Wikisource books",
     "Vietnamese books, alone (without vie)", "Vietnamese CER 22.2% → 17.8%"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _notice(tag: str) -> str:
    names = ", ".join(name.removesuffix(".traineddata") for name, *_ in RELEASED)
    return (f"Cassiodorus models {tag}\n\n"
            f"{names} are modified versions of Tesseract models from the tessdata_best repository\n"
            f"(https://github.com/tesseract-ocr/tessdata_best, tag {TESSDATA_BEST_REF}), licensed under the\n"
            "Apache License, Version 2.0 (LICENSE). They were changed by fine-tuning on line images of\n"
            "public-domain books with Tesseract's lstmtraining, and some had characters added to their\n"
            "character sets. See the release notes for each model's base and training data.\n\n"
            f"Fine-tuned by the Cassiodorus project, https://github.com/{REPOSITORY}\n")


def _notes(tag: str, files: list[dict]) -> str:
    rows = "\n".join(f"| `{name}` | {base} | {training} | {use} | {effect} |"
                     for name, base, training, use, effect in RELEASED)
    sums = "\n".join(f"| `{f['name']}` | {f['size'] / 1e6:.1f} MB | `{f['sha256']}` |" for f in files)
    return f"""Fine-tuned Tesseract models used by the Cassiodorus pipeline.

| Model | Base | Training lines | Used for | Effect on the dev set |
| --- | --- | --- | --- | --- |
{rows}

The pipeline picks these automatically when they are in `models/tessdata_mixed/` (`tools.FINE_TUNED`).
To set up a machine, from a clone of the repository:

```
uv run cassiodorus fetch-models
```

It downloads these files and the tessdata_best models they sit beside (tag {TESSDATA_BEST_REF}), checks
every checksum, and links the system's Tesseract language models (Tesseract 5.3.4 with its language
packs, from apt) into `models/tessdata_mixed/`.

| File | Size | SHA-256 |
| --- | --- | --- |
{sums}

License: Apache-2.0, as the tessdata_best models they are fine-tuned from (LICENSE, NOTICE).
Release tag: `{tag}`.
"""


def pack_release(tag: str, out: Path) -> Path:
    """Write the release files to out, and the manifest for them. Returns the folder."""
    source = MODELS / "tessdata_mixed"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = []
    for name, *_ in RELEASED:
        shutil.copyfile(source / name, out / name)
        files.append({"name": name, "size": (out / name).stat().st_size, "sha256": _sha256(out / name)})
    best = [{"path": path, "name": name, "sha256": _sha256(MODELS / "tessdata_best" / name)}
            for path, name in TESSDATA_BEST]
    shutil.copyfile(APACHE, out / "LICENSE")
    (out / "NOTICE").write_text(_notice(tag))
    (out / "SHA256SUMS").write_text("".join(f"{f['sha256']}  {f['name']}\n" for f in files))
    (out / "release-notes.md").write_text(_notes(tag, files))
    manifest = {
        "tag": tag,
        "url": f"https://github.com/{REPOSITORY}/releases/download/{tag}/",
        "files": files,
        "tessdata_best": {"url": f"https://github.com/tesseract-ocr/tessdata_best/raw/{TESSDATA_BEST_REF}/",
                          "files": best},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
