"""Fine-tune a Tesseract LSTM model on our line pairs, with Tesseract's own training programs.

Steps (as tesstrain does them, without its Makefile):
1. for each line image + gold text the base model can write (dashes it lacks are mapped; lines with
   other missing characters are left out): a WordStr box file, then `tesseract ... lstm.train` -> .lstmf,
   in the run's own folder (the text depends on the base model);
2. lines split by book into train and eval lists (eval books never train);
3. `lstmtraining --continue_from` the float ("best") base model, keeping its character set;
4. `lstmtraining --stop_training` writes <name>.traineddata into the model folder.

Base models must be float models (tessdata_best); the system's integer models cannot continue training.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

EVAL_SHARE = 0.1  # share of books held out to watch training error
SUBSTITUTES = {"–": ("—", "-"), "‒": ("—", "-"), "─": ("—", "-"), "―": ("—", "-"), "′": ("'",), "″": ('"',)}


def _box_file(png: Path, text: str) -> None:
    """One WordStr box covering the whole line, as tesstrain's generate_line_box.py writes it."""
    with Image.open(png) as im:
        w, h = im.size
    png.with_suffix(".box").write_text(f"WordStr 0 0 {w} {h} 0 #{text}\n\t {w} 0 {w + 1} 1 0\n")


def unicharset(traineddata: Path, work: Path) -> set[str]:
    """The characters a model can output (its LSTM unicharset)."""
    prefix = work / "base."
    subprocess.run(["combine_tessdata", "-u", str(traineddata), str(prefix)], capture_output=True, check=True)
    rows = (work / "base.lstm-unicharset").read_text().split("\n")[1:]
    return {row.split(" ")[0] for row in rows if row}


def fit_text(text: str, chars: set[str]) -> str | None:
    """Gold text in the model's characters: dashes it lacks become the nearest one it has; None if any
    other character is missing (such lines would only be dropped by lstmtraining)."""
    out = []
    for c in unicodedata.normalize("NFC", text):
        if c not in chars and c != " ":
            c = next((s for s in SUBSTITUTES.get(c, ()) if s in chars), None)
            if c is None:
                return None
        out.append(c)
    return "".join(out)


def _lstmf(src: Path, text: str, dest: Path) -> Path | None:
    """Line image + text -> .lstmf in dest (the image is linked there: tesseract wants the box beside it)."""
    out = dest.with_suffix(".lstmf")
    if out.exists():
        return out
    dest.parent.mkdir(parents=True, exist_ok=True)
    png = dest.with_suffix(".png")
    if not png.exists():
        png.symlink_to(src.resolve())
    _box_file(png, text)
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    done = subprocess.run(["tesseract", str(png), str(dest), "--psm", "13", "lstm.train"],
                          capture_output=True, text=True, env=env)
    return out if done.returncode == 0 and out.exists() else None


def make_lstmf(lines_dir: Path, chars: set[str], work: Path, workers: int, typeface: str = "") -> list[tuple[str, Path]]:
    """(book, .lstmf path) for the line pairs in lines_dir/lines.jsonl that the model's characters can
    write, optionally only those from books of one typeface."""
    records = [json.loads(ln) for ln in (lines_dir / "lines.jsonl").open()]
    records = [r for r in records if "file" in r and "\n" not in r["gold"] and (not typeface or r["typeface"] == typeface)]
    jobs = [(r, fit_text(r["gold"], chars)) for r in records]
    jobs = [(r, t) for r, t in jobs if t]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        made = list(pool.map(lambda job: _lstmf(lines_dir / job[0]["file"], job[1],
                                                work / "lstmf" / Path(job[0]["file"]).with_suffix("")), jobs))
    return [(r["book"], m) for (r, _), m in zip(jobs, made) if m is not None]


def split_lists(items: list[tuple[str, Path]], out: Path, seed: int = 0) -> tuple[Path, Path]:
    books = sorted({b for b, _ in items})
    random.Random(seed).shuffle(books)
    held = set(books[:max(1, round(len(books) * EVAL_SHARE))]) if len(books) > 1 else set()
    train = [str(p.resolve()) for b, p in items if b not in held]
    evals = [str(p.resolve()) for b, p in items if b in held] or train[: max(1, len(train) // 20)]
    random.Random(seed).shuffle(train)
    (out / "train.txt").write_text("\n".join(train) + "\n")
    (out / "eval.txt").write_text("\n".join(evals) + "\n")
    return out / "train.txt", out / "eval.txt"


def _run(cmd: list[str], log: Path) -> None:
    with log.open("a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if done.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed; see {log}")


def train(lines_dir: Path, base: Path, name: str, out_dir: Path, iterations: int, workers: int,
          learning_rate: float = 0.0001, typeface: str = "") -> Path:
    """Fine-tune `base` (a float .traineddata) on the lines; returns the new <name>.traineddata."""
    work = out_dir / f"{name}.work"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "train.log"
    items = make_lstmf(lines_dir, unicharset(base, work), work, workers, typeface)
    if not items:
        raise RuntimeError(f"no usable lines in {lines_dir}")
    train_list, eval_list = split_lists(items, work)
    base_lstm = work / "base.lstm"
    _run(["combine_tessdata", "-e", str(base), str(base_lstm)], log)
    _run(["lstmtraining", "--continue_from", str(base_lstm), "--traineddata", str(base),
          "--train_listfile", str(train_list), "--eval_listfile", str(eval_list),
          "--model_output", str(work / name), "--max_iterations", str(iterations),
          "--learning_rate", str(learning_rate), "--target_error_rate", "0.001"], log)
    checkpoint = work / f"{name}_checkpoint"
    result = out_dir / f"{name}.traineddata"
    _run(["lstmtraining", "--stop_training", "--continue_from", str(checkpoint), "--traineddata", str(base),
          "--model_output", str(result)], log)
    return result
