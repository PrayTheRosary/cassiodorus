"""Line-level ground truth for training recognizers: line images cut from scans, with their gold text.

Gold transcriptions are per page; recognizers train on lines. For each training page the pipeline
reads the page (stages 0-5), its OCR lines are aligned to the page's gold text, and the gold is cut at
the aligned line boundaries. A line is kept only when the alignment is trustworthy: its gold segment
and OCR text agree closely (MAX_LINE_CER) and the gold records line breaks near both ends, so a
misaligned cut never becomes training text (nor a cut spanning two gold lines); boxes much taller than the page's lines
(two lines merged by layout) are skipped.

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

from cassiodorus.offline.evaluation.benchmark import BenchmarkBook, find_books, run_sample
from cassiodorus.offline.evaluation.scoring import measure_edit_distance
from cassiodorus.shared.model import FURNITURE_REGIONS, TEXT_REGIONS, Line, Page

MAX_LINE_CER = 0.35  # catches misaligned cuts (far higher); lines OCR misreads are the ones worth training on
MAX_LINE_HEIGHT_RATIO = 1.6  # a line box this many times the page's median height holds two merged lines: skipped
MIN_GOLD_CHARS = 3
MAX_SNAP_CHARS = 4  # characters: a gold line break this close to an aligned boundary is taken as the boundary
CROP_PADDING_PX = 6  # pixels around a line crop


@dataclass
class LinePair:
    line: Line
    gold: str
    cer: float


def build_lines(corpus: Path, out_dir: Path, split: str, strata: set[str] | None, pages: int, workers: int,
                options: dict[str, str]) -> str:
    if split != "train":
        raise ValueError("training lines come from the train split only; dev and test stay unseen")
    books = find_books(corpus, split, strata, pages, downloaded_only=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(cut_book_lines, b, out_dir, options): b for b in books}
        for future in as_completed(futures):
            try:
                records.extend(future.result())
            except Exception as error:  # report and continue
                records.append({"book": futures[future].key, "error": f"{type(error).__name__}: {error}"})
    kept = [r for r in records if "error" not in r]
    with (out_dir / "lines.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = [r for r in records if "error" in r]
    return (f"{len(kept)} lines from {len({r['book'] for r in kept})} of {len(books)} books -> {out_dir}"
            + "".join(f"\n  {r['book']}: {r['error']}" for r in errors))


def cut_book_lines(book: BenchmarkBook, out_dir: Path, options: dict[str, str]) -> list[dict]:
    """Line pairs for one book; writes the crops and texts, returns one record per kept line."""
    work = out_dir / "_work" / book.key
    book_model, page_numbers, problems = run_sample(book, work, options)
    if book_model is None:
        return [{"book": book.key, "error": "; ".join(problems)}]
    book_dir = out_dir / book.key
    book_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for page, page_number in zip(book_model.pages, page_numbers):
        gold = book.gold[page_number].body
        by_lines = has_line_breaks(gold)
        image = cv2.imread(str(work / "work" / page.images.gray), cv2.IMREAD_GRAYSCALE)
        h, w = image.shape
        body_lines = _collect_body_lines(page)
        if not body_lines:
            continue
        max_height = MAX_LINE_HEIGHT_RATIO * median(ln.box.h for ln in body_lines)
        for pair in align_lines(body_lines, gold, by_lines):
            line_box = pair.line.box
            if line_box.h > max_height:
                continue
            crop = image[max(line_box.y - CROP_PADDING_PX, 0):min(line_box.bottom + CROP_PADDING_PX,
                                                                  h), max(line_box.x - CROP_PADDING_PX,
                                                                          0):min(line_box.right + CROP_PADDING_PX, w)]
            name = f"{page_number:04d}-{pair.line.id}"
            cv2.imwrite(str(book_dir / f"{name}.png"), crop)
            (book_dir / f"{name}.gt.txt").write_text(pair.gold + "\n")
            records.append({"book": book.key, "page": page_number, "line": pair.line.id,
                            "file": f"{book.key}/{name}.png",
                            "gold": pair.gold, "ocr": pair.line.text, "cer": round(pair.cer, 4),
                            "stratum": book.row["stratum"], "typeface": book.row["typeface"],
                            "script": pair.line.words[0].script if pair.line.words else None})
    return records


def has_line_breaks(gold: str) -> bool:
    """Gold that records the printed line breaks: lines of print length, not whole paragraphs."""
    lines = [ln for ln in gold.split("\n") if ln.strip()]
    return len(lines) >= 5 and sorted(len(ln) for ln in lines)[len(lines) // 2] <= 90


def align_lines(lines: list[Line], gold: str, by_lines: bool = True) -> list[LinePair]:
    """Cut page gold at the OCR line boundaries and keep the pairs that agree.

    by_lines: the gold records printed line breaks, and a cut must land on one. Otherwise (gold in
    paragraphs) a cut must land between words and both ends of the line must read the same in OCR and
    gold, which drops lines ending in a hyphenated word (the gold joins it) and any shifted cut."""
    texts = [ln.text for ln in lines]
    ocr_text = "\n".join(texts)
    gold_positions = _map_positions(ocr_text, gold)
    snap = _snap_to_line_break if by_lines else _snap_to_word
    pairs, start = [], 0
    for line, text in zip(lines, texts):
        end = start + len(text)
        gold_start, gold_end = snap(gold, gold_positions[start]), snap(gold,
                                                                       gold_positions[min(end + 1, len(ocr_text))])
        start = end + 1
        if gold_start is None or gold_end is None or gold_end <= gold_start:
            continue
        segment = gold[gold_start:gold_end].strip().replace("¬", "-")
        if (len(segment) < MIN_GOLD_CHARS or "\n" in segment
            or (not by_lines and not _has_same_ends(segment, text.strip()))):
            continue
        cer = measure_edit_distance(segment, text) / len(segment)
        if cer <= MAX_LINE_CER:
            pairs.append(LinePair(line, segment, cer))
    return pairs


def _map_positions(source: str, target: str) -> list[int]:
    """For every position 0..len(a) in a, the corresponding position in b (monotone, interpolated in gaps)."""
    blocks = difflib.SequenceMatcher(None, source, target, autojunk=False).get_matching_blocks()
    positions = [0] * (len(source) + 1)
    source_end, target_end = 0, 0
    for block in blocks:
        source_gap, target_gap = block.a - source_end, block.b - target_end
        for i in range(source_gap):
            positions[source_end + i] = target_end + (target_gap * i) // max(source_gap, 1)
        for offset in range(block.size):
            positions[block.a + offset] = block.b + offset
        source_end, target_end = block.a + block.size, block.b + block.size
    positions[len(source)] = len(target)
    return positions


def _snap_to_line_break(gold: str, position: int) -> int | None:
    """The gold line break nearest pos (within MAX_SNAP_CHARS), as the position just after it; None if there is none."""
    best = None
    for distance in range(MAX_SNAP_CHARS + 1):
        for candidate in (position - distance, position + distance):
            if 0 < candidate <= len(gold) and gold[candidate - 1] == "\n":
                return candidate
            if candidate == 0 or candidate == len(gold):
                best = candidate if best is None else best
    return best


def _snap_to_word(gold: str, position: int) -> int | None:
    """The word boundary nearest pos (within MAX_SNAP_CHARS), as the position of the next word's first letter."""
    for distance in range(MAX_SNAP_CHARS + 1):
        for candidate in (position - distance, position + distance):
            if (candidate == 0 or candidate == len(gold) or (0 < candidate < len(gold) and gold[candidate - 1].isspace()
                                                             and not gold[candidate].isspace())):
                return candidate
    return None


def _collect_body_lines(page: Page) -> list[Line]:
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    return [ln for r in ordered if r.type in TEXT_REGIONS and r.type not in FURNITURE_REGIONS for ln in r.lines]


def _has_same_ends(segment: str, text: str, k: int = 3) -> bool:
    return segment[:k] == text[:k] and segment[-k:] == text[-k:]
