"""Line-level ground truth for training recognizers: line images cut from scans, with their gold text.

Gold transcriptions are per page; recognizers train on lines. For each training page the pipeline
reads the page (stages 0-5), its OCR lines are aligned to the page's gold text, and the gold is cut at
the aligned line boundaries. A line is kept only when the alignment is trustworthy: its gold segment
and OCR text agree closely (MAX_LINE_CER) and the gold records line breaks near both ends, so a
misaligned cut never becomes training text (nor a cut spanning two gold lines); boxes much taller than the page's lines (two lines merged
by layout) are skipped.

Gold text keeps the printed forms (long s, Fraktur umlauts); DTA's "¬" line-end mark becomes "-", the
hyphen the recognizers already know.

Output, in the tesstrain layout: <out>/<book key>/<page>-<line>.png and .gt.txt, plus lines.jsonl
listing every kept line with its book, page, box and OCR/gold agreement.
"""

from __future__ import annotations

import difflib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2

from cassiodorus.offline.evaluation.benchmark import BenchBook, find_books, run_sample
from cassiodorus.offline.evaluation.scoring import levenshtein
from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Line, Page

MAX_LINE_CER = 0.35  # catches misaligned cuts (far higher); lines OCR misreads are the ones worth training on
MAX_HEIGHT = 1.6  # a line box this many times the page's median height holds two merged lines: skipped
MIN_GOLD_CHARS = 3
SNAP = 4  # characters: a gold line break this close to an aligned boundary is taken as the boundary
PAD = 6  # pixels around a line crop


@dataclass
class LinePair:
    line: Line
    gold: str
    cer: float


def _body_lines(page: Page) -> list[Line]:
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    return [ln for r in ordered if r.type in TEXT_REGIONS and r.type not in FURNITURE for ln in r.lines]


def _position_map(a: str, b: str) -> list[int]:
    """For every position 0..len(a) in a, the corresponding position in b (monotone, interpolated in gaps)."""
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    out = [0] * (len(a) + 1)
    prev_a, prev_b = 0, 0
    for blk in blocks:
        gap_a, gap_b = blk.a - prev_a, blk.b - prev_b
        for i in range(gap_a):
            out[prev_a + i] = prev_b + (gap_b * i) // max(gap_a, 1)
        for k in range(blk.size):
            out[blk.a + k] = blk.b + k
        prev_a, prev_b = blk.a + blk.size, blk.b + blk.size
    out[len(a)] = len(b)
    return out


def _snap(gold: str, pos: int) -> int | None:
    """The gold line break nearest pos (within SNAP), as the position just after it; None if there is none."""
    best = None
    for d in range(SNAP + 1):
        for q in (pos - d, pos + d):
            if 0 < q <= len(gold) and gold[q - 1] == "\n":
                return q
            if q == 0 or q == len(gold):
                best = q if best is None else best
    return best


def _snap_word(gold: str, pos: int) -> int | None:
    """The word boundary nearest pos (within SNAP), as the position of the next word's first letter."""
    for d in range(SNAP + 1):
        for q in (pos - d, pos + d):
            if q == 0 or q == len(gold) or (0 < q < len(gold) and gold[q - 1].isspace() and not gold[q].isspace()):
                return q
    return None


def _ends_agree(segment: str, text: str, k: int = 3) -> bool:
    return segment[:k] == text[:k] and segment[-k:] == text[-k:]


def align_lines(lines: list[Line], gold: str, by_lines: bool = True) -> list[LinePair]:
    """Cut page gold at the OCR line boundaries and keep the pairs that agree.

    by_lines: the gold records printed line breaks, and a cut must land on one. Otherwise (gold in
    paragraphs) a cut must land between words and both ends of the line must read the same in OCR and
    gold, which drops lines ending in a hyphenated word (the gold joins it) and any shifted cut."""
    texts = [ln.text for ln in lines]
    ocr = "\n".join(texts)
    mapping = _position_map(ocr, gold)
    snap = _snap if by_lines else _snap_word
    pairs, start = [], 0
    for ln, text in zip(lines, texts):
        end = start + len(text)
        g0, g1 = snap(gold, mapping[start]), snap(gold, mapping[min(end + 1, len(ocr))])
        start = end + 1
        if g0 is None or g1 is None or g1 <= g0:
            continue
        segment = gold[g0:g1].strip().replace("¬", "-")
        if len(segment) < MIN_GOLD_CHARS or "\n" in segment or (not by_lines and not _ends_agree(segment, text.strip())):
            continue
        cer = levenshtein(segment, text) / len(segment)
        if cer <= MAX_LINE_CER:
            pairs.append(LinePair(ln, segment, cer))
    return pairs


def has_line_breaks(gold: str) -> bool:
    """Gold that records the printed line breaks: lines of print length, not whole paragraphs."""
    lines = [ln for ln in gold.split("\n") if ln.strip()]
    return len(lines) >= 5 and sorted(len(ln) for ln in lines)[len(lines) // 2] <= 90


def book_lines(book: BenchBook, out_dir: Path, options: dict[str, str]) -> list[dict]:
    """Line pairs for one book; writes the crops and texts, returns one record per kept line."""
    work = out_dir / "_work" / book.key
    final, numbers, problems = run_sample(book, work, options)
    if final is None:
        return [{"book": book.key, "error": "; ".join(problems)}]
    dest = out_dir / book.key
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for page, n in zip(final.pages, numbers):
        gold = book.gold[n].body
        by_lines = has_line_breaks(gold)
        image = cv2.imread(str(work / "work" / page.images.gray), cv2.IMREAD_GRAYSCALE)
        h, w = image.shape
        body = _body_lines(page)
        if not body:
            continue
        tall = MAX_HEIGHT * median(ln.box.h for ln in body)
        for pair in align_lines(body, gold, by_lines):
            b = pair.line.box
            if b.h > tall:
                continue
            crop = image[max(b.y - PAD, 0):min(b.bottom + PAD, h), max(b.x - PAD, 0):min(b.right + PAD, w)]
            name = f"{n:04d}-{pair.line.id}"
            cv2.imwrite(str(dest / f"{name}.png"), crop)
            (dest / f"{name}.gt.txt").write_text(pair.gold + "\n")
            records.append({"book": book.key, "page": n, "line": pair.line.id, "file": f"{book.key}/{name}.png",
                            "gold": pair.gold, "ocr": pair.line.text, "cer": round(pair.cer, 4),
                            "stratum": book.row["stratum"], "typeface": book.row["typeface"],
                            "script": pair.line.words[0].script if pair.line.words else None})
    return records


def build_lines(corpus: Path, out_dir: Path, split: str, strata: set[str] | None, pages: int, workers: int,
                options: dict[str, str]) -> str:
    if split != "train":
        raise ValueError("training lines come from the train split only; dev and test stay unseen")
    books = find_books(corpus, split, strata, pages, downloaded_only=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(book_lines, b, out_dir, options): b for b in books}
        for fut in as_completed(futures):
            try:
                records.extend(fut.result())
            except Exception as e:  # report and continue
                records.append({"book": futures[fut].key, "error": f"{type(e).__name__}: {e}"})
    kept = [r for r in records if "error" not in r]
    with (out_dir / "lines.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = [r for r in records if "error" in r]
    return (f"{len(kept)} lines from {len({r['book'] for r in kept})} of {len(books)} books -> {out_dir}"
            + "".join(f"\n  {r['book']}: {r['error']}" for r in errors))
