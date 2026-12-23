"""Fine-tune a Tesseract LSTM model on our line pairs, with Tesseract's own training programs.

Steps (as tesstrain does them, without its Makefile):
1. for each line image + gold text the base model can write (dashes it lacks are mapped; lines with
   other missing characters are left out): a WordStr box file, then `tesseract ... lstm.train` -> .lstmf,
   in the run's own folder (the text depends on the base model);
2. lines split by book into train and eval lists (eval books never train);
3. `lstmtraining --continue_from` the float ("best") base model, keeping its character set, or with
   extend, adding the characters the gold uses often that the base lacks (Vietnamese letters, Romanian
   ĭ, long s in Antiqua): a starter model with the merged character set and the base's word lists
   (combine_lang_model), trained with --old_traineddata so the base's weights carry over;
4. `lstmtraining --stop_training` writes <name>.traineddata into the model folder.

Base models must be float models (tessdata_best); the system's integer models cannot continue training.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from cassiodorus.shared.core.repository_paths import REPOSITORY_ROOT

HELD_OUT_BOOKS_SHARE = 0.1  # share of books held out to watch training error
RARE_LINE_REPEATS = 10  # training lines with a newly added character are listed this many times
RADICAL_STROKE_FILE = REPOSITORY_ROOT / "models" / "langdata" / "radical-stroke.txt"  # from
# tesseract-ocr/langdata_lstm; combine_lang_model insists on reading it, even for Latin script
CHARACTER_SUBSTITUTES = {"‑": ("-",), "‐": ("-",), "–": ("—", "-"), "‒": ("—", "-"), "─": ("—", "-"), "―": ("—", "-"),
                         "′": ("'",), "″": ('"',)}


def train(sources: list[Path], base: Path, name: str, out_dir: Path, iterations: int, workers: int,
          learning_rate: float = 0.0001, typeface: str = "", max_cer: float = 1.0, per_book: int = 0,
          extend: int = 0) -> Path:
    """Fine-tune `base` (a float .traineddata) on the lines of `sources` (folders written by
    `cassiodorus lines`); returns the new <name>.traineddata. extend: add the characters the base lacks
    that occur at least this often in the gold (0 = keep the base's characters)."""
    work = out_dir / f"{name}.work"
    work.mkdir(parents=True, exist_ok=True)
    log_file = work / "train.log"
    chars = read_unicharset(base, work)
    traineddata, new_chars = base, []
    if extend:
        texts = [r["gold"] for _, r in _select_records(sources, typeface, max_cer, per_book)]
        new_chars = _find_new_characters(texts, chars, extend)
        if new_chars:
            with log_file.open("a") as f:
                f.write(f"adding {len(new_chars)} characters: {''.join(new_chars)}\n")
            traineddata = build_starter_model(base, new_chars, work, name, log_file)
            chars |= set(new_chars)
    book_lines, lacking_count = make_lstmf(sources, chars, work, workers, typeface, max_cer, per_book)
    with log_file.open("a") as f:
        f.write(
            f"{len(book_lines)} lines from {len({b for b, _ in book_lines})} books; "
            f"{lacking_count} left out for characters "
            f"{base.name} lacks\n"
        )
    if not book_lines:
        raise RuntimeError(f"no usable lines in {', '.join(map(str, sources))}")
    train_list, eval_list = write_split_lists(book_lines, work, rare=frozenset(new_chars if extend else ()))
    base_lstm = work / "base.lstm"
    _run(["combine_tessdata", "-e", str(base), str(base_lstm)], log_file)
    base_option = ["--old_traineddata", str(base)] if traineddata != base else []
    _run(["lstmtraining", "--continue_from", str(base_lstm), *base_option, "--traineddata", str(traineddata),
          "--train_listfile", str(train_list), "--eval_listfile", str(eval_list),
          "--model_output", str(work / name), "--max_iterations", str(iterations),
          "--learning_rate", str(learning_rate), "--target_error_rate", "0.001"], log_file, done_when="Finished!")
    checkpoint = work / f"{name}_checkpoint"
    result = out_dir / f"{name}.traineddata"
    _run(["lstmtraining", "--stop_training", "--continue_from", str(checkpoint), "--traineddata", str(traineddata),
          "--model_output", str(result)], log_file)
    return result


def read_unicharset(traineddata: Path, work: Path) -> set[str]:
    """The characters a model can output (its LSTM unicharset)."""
    prefix = work / "base."
    subprocess.run(["combine_tessdata", "-u", str(traineddata), str(prefix)], capture_output=True, check=True)
    rows = (work / "base.lstm-unicharset").read_text().split("\n")[1:]
    return {row.split(" ")[0] for row in rows if row}


def build_starter_model(base: Path, new_chars: list[str], work: Path, name: str, log_file: Path) -> Path:
    """A traineddata with the base model's characters plus new_chars, for lstmtraining --old_traineddata
    base --traineddata <this>. The merged character set keeps the base's character numbers (new ones are
    appended), so the base's compiled word, number and punctuation lists are copied in as they are;
    recompiling the Latin model's 8.6 million words would take hours."""
    extra_file = work / "extra.txt"
    extra_file.write_text(" ".join(new_chars) + "\n")
    _run(["unicharset_extractor", "--output_unicharset", str(work / "extra.unicharset"), "--norm_mode", "1",
          str(extra_file)], log_file)
    _run(["merge_unicharsets", str(work / "base.lstm-unicharset"), str(work / "extra.unicharset"),
          str(work / "combined.unicharset")], log_file)
    script_dir = work / "script"
    script_dir.mkdir(exist_ok=True)
    (work / "starter").mkdir(exist_ok=True)
    (script_dir / "radical-stroke.txt").write_bytes(RADICAL_STROKE_FILE.read_bytes())
    _run(["combine_lang_model", "--input_unicharset", str(work / "combined.unicharset"), "--script_dir",
          str(script_dir), "--output_dir", str(work / "starter"), "--lang", name], log_file)
    starter = work / "starter" / name / f"{name}.traineddata"
    _run(["combine_tessdata", "-o", str(starter)] + [str(work / f"base.lstm-{kind}-dawg") for kind in
                                                     ("word", "number", "punc")], log_file)
    return starter


def make_lstmf(sources: list[Path], chars: set[str], work: Path, workers: int, typeface: str = "",
               max_cer: float = 1.0, per_book: int = 0) -> tuple[list[tuple[str, Path]], int]:
    """(book, .lstmf path) for the usable line pairs whose gold the model's characters can write, and the
    number left out for characters the model lacks."""
    records = _select_records(sources, typeface, max_cer, per_book)
    jobs = [(src, r, fit_text(r["gold"], chars)) for src, r in records]
    lacking_count = sum(1 for _, _, t in jobs if not t)
    jobs = [(src, r, t) for src, r, t in jobs if t]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        lstmf_files = list(pool.map(lambda job: _make_line_lstmf(job[0] / job[1]["file"], job[2],
                                                                 work / "lstmf" / job[0].name
                                                                 / Path(job[1]["file"]).with_suffix("")),
                                    jobs))
    return [(r["book"], m) for (_, r, _), m in zip(jobs, lstmf_files) if m is not None], lacking_count


def fit_text(text: str, chars: set[str]) -> str | None:
    """Gold text in the model's characters: dashes it lacks become the nearest one it has; None if any
    other character is missing (such lines would only be dropped by lstmtraining)."""
    fitted = []
    for char in unicodedata.normalize("NFC", text):
        if char not in chars and char != " ":
            char = next((s for s in CHARACTER_SUBSTITUTES.get(char, ()) if s in chars), None)
            if char is None:
                return None
        fitted.append(char)
    return "".join(fitted)


def write_split_lists(book_lines: list[tuple[str, Path]], output_dir: Path, seed: int = 0,
                      rare: frozenset[str] = frozenset()) -> tuple[Path, Path]:
    """Train and eval lists, books held out for evaluation. Training lines holding a character of rare
    (characters added to the model) are listed RARE_LINE_REPEATS times, so the model sees them often enough."""
    books = sorted({b for b, _ in book_lines})
    random.Random(seed).shuffle(books)
    held_out_books = set(books[:max(1, round(len(books) * HELD_OUT_BOOKS_SHARE))]) if len(books) > 1 else set()
    train_files = [str(p.resolve()) for b, p in book_lines if b not in held_out_books
                   for _ in range(RARE_LINE_REPEATS if rare and rare & set(_read_box_text(p)) else 1)]
    eval_files = ([str(p.resolve()) for b, p in book_lines if b in held_out_books]
                  or train_files[: max(1, len(train_files) // 20)])
    random.Random(seed).shuffle(train_files)
    (output_dir / "train.txt").write_text("\n".join(train_files) + "\n")
    (output_dir / "eval.txt").write_text("\n".join(eval_files) + "\n")
    return output_dir / "train.txt", output_dir / "eval.txt"


def _find_new_characters(texts: list[str], chars: set[str], min_count: int) -> list[str]:
    """Characters the gold uses at least min_count times that the model lacks and may learn (`_is_addable`)."""
    counts = Counter(c for t in texts for c in unicodedata.normalize("NFC", t) if c not in chars and not c.isspace())
    return sorted(c for c, n in counts.items() if n >= min_count and _is_addable(c)
                  and not any(s in chars for s in CHARACTER_SUBSTITUTES.get(c, ())))


def _is_addable(char: str) -> bool:
    """Latin letters, and the signs printed alongside them (§, ½, ·): punctuation, symbols and number
    forms from Latin-1 and the general punctuation, currency and number-form blocks. Not combining marks
    (a model reads ä whole) and not letters of other scripts (Greek in a German text belongs to its own
    model)."""
    if unicodedata.category(char).startswith("M"):
        return False
    if unicodedata.name(char, "").startswith("LATIN "):
        return True
    is_in_sign_block = 0xA0 <= ord(char) <= 0xFF or 0x2000 <= ord(char) <= 0x20CF or 0x2150 <= ord(char) <= 0x218F
    return is_in_sign_block and unicodedata.category(char)[0] in "PSN"


def _run(command: list[str], log_file: Path, done_when: str = "") -> None:
    """Run a training program, its output appended to log. done_when: text whose appearance in the log
    means success whatever the exit code (lstmtraining can exit non-zero after finishing)."""
    log_start = log_file.stat().st_size if log_file.exists() else 0
    with log_file.open("a") as f:
        f.write("$ " + " ".join(command) + "\n")
        f.flush()
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    is_finished = done_when and done_when.encode() in log_file.read_bytes()[log_start:]
    if result.returncode != 0 and not is_finished:
        raise RuntimeError(f"{command[0]} failed; see {log_file}")


def _select_records(sources: list[Path], typeface: str, max_cer: float, per_book: int,
                    seed: int = 0) -> list[tuple[Path, dict]]:
    """(lines folder, record) for the usable line pairs: one gold line, agreement within max_cer, of the
    typeface if given ("!Fraktur": any but Fraktur), and at most per_book lines from any one book (0 = all), so a few
    long books (dictionaries) do not make up most of the training."""
    by_book: dict[str, list[tuple[Path, dict]]] = {}
    for source in sources:
        for line in (source / "lines.jsonl").open():
            record = json.loads(line)
            if "file" not in record:
                continue
            is_wanted = (not typeface or record["typeface"] == typeface
                         or (typeface.startswith("!") and record["typeface"] != typeface[1:]))
            if "\n" not in record["gold"] and record["cer"] <= max_cer and is_wanted:
                by_book.setdefault(record["book"], []).append((source, record))
    rng = random.Random(seed)
    selected = []
    for book in sorted(by_book):
        book_records = by_book[book]
        selected.extend(rng.sample(book_records, per_book) if per_book
                        and len(book_records) > per_book else book_records)
    return selected


def _make_line_lstmf(source_image: Path, text: str, output_base: Path) -> Path | None:
    """Line image + text -> .lstmf in dest (the image is linked there: tesseract wants the box beside it)."""
    lstmf_file = output_base.with_suffix(".lstmf")
    if lstmf_file.exists():
        return lstmf_file
    output_base.parent.mkdir(parents=True, exist_ok=True)
    png = output_base.with_suffix(".png")
    if not png.exists():
        png.symlink_to(source_image.resolve())
    _write_box_file(png, text)
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    result = subprocess.run(["tesseract", str(png), str(output_base), "--psm", "13", "lstm.train"],
                            capture_output=True, text=True, env=env)
    return lstmf_file if result.returncode == 0 and lstmf_file.exists() else None


def _write_box_file(png: Path, text: str) -> None:
    """One WordStr box covering the whole line, as tesstrain's generate_line_box.py writes it."""
    with Image.open(png) as image:
        w, h = image.size
    png.with_suffix(".box").write_text(f"WordStr 0 0 {w} {h} 0 #{text}\n\t {w} 0 {w + 1} 1 0\n")


def _read_box_text(lstmf: Path) -> str:
    """A line's text from the WordStr .box file beside its .lstmf ("WordStr x y x y 0 #<text>")."""
    box_file = lstmf.with_suffix(".box")
    if not box_file.exists():
        return ""
    return "".join(row.split("#", 1)[1] for row in box_file.read_text().splitlines() if row.startswith("WordStr")
                   and "#" in row)
