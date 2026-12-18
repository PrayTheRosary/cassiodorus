"""Fine-tune a Tesseract LSTM model on our line pairs, with Tesseract's own training programs.

Steps (as tesstrain does them, without its Makefile):
1. for each line image + gold text: a WordStr box file, then `tesseract ... lstm.train` -> .lstmf;
2. lines split by book into train and eval lists (eval books never train);
3. `lstmtraining --continue_from` the float ("best") base model, keeping its character set: lines with
   characters the base cannot encode are dropped by lstmtraining and counted in the log;
4. `lstmtraining --stop_training` writes <name>.traineddata into the model folder.

Base models must be float models (tessdata_best); the system's integer models cannot continue training.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

EVAL_SHARE = 0.1  # share of books held out to watch training error


def _box_file(png: Path, text: str) -> None:
    """One WordStr box covering the whole line, as tesstrain's generate_line_box.py writes it."""
    with Image.open(png) as im:
        w, h = im.size
    png.with_suffix(".box").write_text(f"WordStr 0 0 {w} {h} 0 #{text}\n\t {w} 0 {w + 1} 1 0\n")


def _lstmf(png: Path) -> Path | None:
    out = png.with_suffix(".lstmf")
    if out.exists():
        return out
    text = png.with_name(png.name.removesuffix(".png") + ".gt.txt").read_text().strip()
    _box_file(png, text)
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    done = subprocess.run(["tesseract", str(png), str(png.with_suffix("")), "--psm", "13", "lstm.train"],
                          capture_output=True, text=True, env=env)
    return out if done.returncode == 0 and out.exists() else None


def make_lstmf(lines_dir: Path, workers: int) -> list[tuple[str, Path]]:
    """(book, .lstmf path) for every line pair in lines_dir/lines.jsonl."""
    records = [json.loads(ln) for ln in (lines_dir / "lines.jsonl").open()]
    records = [r for r in records if "file" in r]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        made = list(pool.map(lambda r: _lstmf(lines_dir / r["file"]), records))
    return [(r["book"], m) for r, m in zip(records, made) if m is not None]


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
          learning_rate: float = 0.0001) -> Path:
    """Fine-tune `base` (a float .traineddata) on the lines; returns the new <name>.traineddata."""
    work = out_dir / f"{name}.work"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "train.log"
    items = make_lstmf(lines_dir, workers)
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
