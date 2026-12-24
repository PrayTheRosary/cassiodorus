"""Benchmark: run the pipeline on gold pages of corpus books and score the text.

For each book of the chosen split, a sample of pages with gold transcriptions is copied out as page
images, the pipeline runs on them (stages 0-7), and each page's text is scored against gold:
- body: running text and footnotes, in reading order, without page furniture;
- furniture: running headers, page numbers, catchwords, signature marks (only where gold records them).
The adjusted body CER (evaluation.adjust) is the number "perfect" is judged on.

Layout of a run, under runs/bench/<name>/:
  results.jsonl                one line per page: scores, routes taken, timings
  summary.md                   totals per stratum, per typeface, and over all pages
  books/<key>/pages/<n>.txt    gold, hypothesis and a diff of the adjusted texts, for reading errors
  books/<key>/work/            the pipeline workspace (kept for inspection; delete freely)
"""

from __future__ import annotations

import csv
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from cassiodorus.shared.core.code_fingerprint import hash_module_code
from cassiodorus.shared.core.run_profiles import get_profile
from cassiodorus.stages.ingest.page_sources import extract_djvu_page, extract_pdf_page
from cassiodorus.shared.model import FURNITURE_REGIONS, TEXT_REGIONS, Page, load_book
from cassiodorus.pipeline import STAGES, run_pipeline
from cassiodorus.toolkit import build_default_toolkit, open_resources
from .gold_text import PageGold, read_tei_pages, build_wikisource_gold, convert_wikitext_to_text
from .scoring import PageScore, adjust, score_page, sum_scores
from .typeset_check import score_typeset

GOLD_PAGES_PER_BOOK = 12
UNLIMITED_PAGES = 10**6  # a sample size no book reaches
MIN_BODY_CHARS = 300
MIN_MISMATCH_CER = 0.25  # pages scoring worse than this are checked against the other gold pages
# OCR text this many times the gold's length, holding nearly all gold words: partial gold
MIN_PARTIAL_GOLD_LENGTH_RATIO = 2.0
# share of the OCR words (4+ letters) another gold page must contain to count as the match
MIN_MISMATCH_WORDS_SHARE = 0.5
LAST_SCORED_STAGE = 7  # structure: furniture is marked there
INGEST_MODULES = "stages.ingest.page_sources", "stages.ingest.scan_layers"  # what decides how a page's image comes out
ARCHIVE_ITEM_URL = "https://archive.org/details/"


@dataclass(frozen=True)
class ArchiveScan:
    """A scan from the Internet Archive that takes the place of a book's own page images (corpus/scans.csv)."""

    directory: Path  # corpus/data/ia/<item>, which holds <item>_jp2.zip
    leaves: str  # "1:0 576:577": page 1 is leaf 0 and so on, from page 576 on it is leaf 577 and so on

    def find_leaf(self, page: int) -> int:
        leaf_starts = [tuple(int(v) for v in part.split(":")) for part in self.leaves.split()]
        first_page, first_leaf = max(s for s in leaf_starts if s[0] <= page)
        return first_leaf + page - first_page

    def image(self, page: int) -> Path:
        """The page's image, taken out of the archive once and kept beside it."""
        item, leaf = self.directory.name, self.find_leaf(page)
        image_file = self.directory / "leaves" / f"{leaf:04d}.jp2"
        if not image_file.exists():
            image_zip = self.directory / f"{item}_jp2.zip"
            if not image_zip.exists():
                raise RuntimeError("scan not downloaded yet")
            with zipfile.ZipFile(image_zip) as archive:
                data = archive.read(f"{item}_jp2/{item}_{leaf:04d}.jp2")
            image_file.parent.mkdir(exist_ok=True)
            partial_file = image_file.with_suffix(f".{os.getpid()}")
            partial_file.write_bytes(data)
            partial_file.replace(image_file)
        return image_file


@dataclass
class BenchmarkBook:
    key: str  # unique and filesystem-safe
    source: str  # "wikisource" | "dta"
    directory: Path
    row: dict
    gold: dict[int, PageGold] = field(default_factory=dict)  # scan page number (1-based) -> gold
    neighbors: dict[int, PageGold] = field(default_factory=dict)  # gold of pages next to sampled ones
    scan: ArchiveScan | None = None  # where the page images come from, if not from the source itself


def run_benchmark(corpus: Path, run_dir: Path, split: str, strata: set[str] | None, max_books: int, sample_size: int,
                  workers: int, options: dict[str, str], same_as: Path | None = None,
                  listing: str = "milestone1.csv", first_stage: int = 0, typeset: bool = False) -> str:
    """Score the split's downloaded books. With same_as (another run's folder), exactly that run's books,
    so two variants are compared on the same pages while downloads are still adding books. With first > 0,
    stages before it are taken from same_as as they are: only later ones run, on that run's pages."""
    if first_stage and same_as is None:
        raise ValueError("starting at a later stage needs an earlier run to take the first stages from")
    books = find_books(corpus, split, strata, UNLIMITED_PAGES if first_stage else sample_size, listing=listing)
    books = (_select_sampled_books(same_as, books) if first_stage else books)[:max_books or None]
    if same_as is not None:
        kept_keys = set((same_as / "books.txt").read_text().split())
        books = [b for b in books if b.key in kept_keys]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "books.txt").write_text("".join(b.key + "\n" for b in books))
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(benchmark_book, b, run_dir, options, first_stage, same_as if first_stage else None,
                               typeset): b
                   for b in books}
        for future in as_completed(futures):
            try:
                results.extend(future.result())
            except Exception as error:  # report the book and keep going
                book = futures[future]
                results.append({"book": book.key, "stratum": book.row["stratum"],
                                "error": f"{type(error).__name__}: {error}"})
    results.sort(key=lambda r: (r["book"], r.get("page", 0)))
    with (run_dir / "results.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(results)
    header = (f"# Bench {run_dir.name}: {listing}, split {split}, {len(books)} books, "
              f"options {options or 'default'}"
              + (f", stages 0-{first_stage - 1} from {same_as.name}" if first_stage else "")
              + _describe_outdated_stages(run_dir.name, results) + "\n\n")
    (run_dir / "summary.md").write_text(header + summary)
    return header + summary


def find_books(corpus: Path, split: str, strata: set[str] | None = None, sample_size: int = GOLD_PAGES_PER_BOOK,
               downloaded_only: bool = False, listing: str = "milestone1.csv") -> list[BenchmarkBook]:
    """Downloaded books of `split` that have gold pages, in list order, leaving out corpus/excluded.csv
    (books whose gold cannot measure the pipeline, with the reason). downloaded_only: sample DTA pages
    among those whose image is already here (for training lines) instead of from the whole transcription.
    listing: the book list in corpus/ (milestone1.csv, or a sample list such as samples-latin.csv)."""
    books = []
    excluded_file = corpus / "excluded.csv"
    excluded_urls = {r["url"] for r in csv.DictReader(excluded_file.open())} if excluded_file.exists() else set()
    for row in csv.DictReader((corpus / listing).open()):
        if row["split"] != split or (strata and row["stratum"] not in strata) or row["url"] in excluded_urls:
            continue
        if row["source"] == "dta":
            book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
            directory = corpus / "data" / "dta" / book_id
            if not (directory / "tei.xml").exists():  # images may still be arriving: sample what is there
                continue
            scan = _find_archive_scan(corpus, row)
            gold, neighbors = _load_dta_gold(directory, sample_size, downloaded_only and scan is None)
            # a name of its own, so that runs on different scans are never compared
            key = f"dta-{book_id}" + (f"-{scan.directory.name}" if scan else "")
            books.append(BenchmarkBook(key, "dta", directory, row, gold, neighbors, scan))
        elif row["source"] == "wikisource":
            meta_file = next((m for m in (corpus / "data" / "wikisource").glob("*/*/meta.json")
                              if json.loads(m.read_text())["url"] == row["url"]), None)
            if meta_file is None:
                continue
            directory = meta_file.parent
            gold = _load_wikitext_gold(directory, sample_size) if split == "train" else _load_wikisource_gold(directory)
            key = f"ws-{directory.parent.name}-{directory.name}"[:100]
            books.append(BenchmarkBook(key, "wikisource", directory, row, gold))
    return [b for b in books if b.gold]


def benchmark_book(book: BenchmarkBook, run_dir: Path, options: dict[str, str], first_stage: int = 0,
                   base_run: Path | None = None, typeset: bool = False) -> list[dict]:
    """Run one book's gold pages through the pipeline (from stage `first_stage` on base_run's results, when
    given) and score them: one result dict per page, and one for the book's typeset words if `typeset`."""
    book_dir = run_dir / "books" / book.key
    started = time.monotonic()
    base_dir = base_run / "books" / book.key if base_run else None
    book_model, page_numbers, problems, outdated_stages = run_sample(
        book, book_dir, options, last_stage=len(STAGES) - 1 if typeset else LAST_SCORED_STAGE,
        first_stage=first_stage, base_dir=base_dir)
    if book_model is None:
        return [{"book": book.key, "stratum": book.row["stratum"], "error": "; ".join(problems)}]
    seconds = (time.monotonic() - started) / len(page_numbers)
    probe = next((f.reason for f in book_model.flags if f.reason.startswith("book probe")), "")
    scripts = sorted({r.script for p in book_model.pages for r in p.regions if r.script})
    results, all_gold = [], None
    (book_dir / "pages").mkdir(exist_ok=True)
    for page, page_number in zip(book_model.pages, page_numbers):
        gold = book.gold[page_number]
        if gold.left_out:  # decided by the transcription alone, whatever was read
            problems.append(f"page {page_number}: the gold leaves out {gold.left_out}")
            continue
        body, furniture = _extract_texts(page)
        previous_gold, next_gold = book.neighbors.get(page_number - 1), book.neighbors.get(page_number + 1)
        gold_body = adjust_split_word(gold.body, body, previous_gold.body if previous_gold else None,
                                      next_gold.body if next_gold else None)
        body_score = score_page(gold_body, body)
        if body_score.cer > MIN_MISMATCH_CER:
            if all_gold is None:
                all_gold = (read_tei_pages((book.directory / "tei.xml").read_bytes())
                            if book.source == "dta" else book.gold)
            matching_page = _find_matching_gold_page(book, page_number, body, all_gold)
            if matching_page is not None:
                problems.append(
                    f"page {page_number}: the scan matches gold page {matching_page}, not {page_number} "
                    f"(source page numbering)"
                )
                continue
            if _is_partial_gold(gold.body, body):
                problems.append(f"page {page_number}: the gold transcribes only part of the page (e.g. one article)")
                continue
        furniture_score = score_page(gold.furniture, furniture) if gold.furniture else None
        routes = sorted({r.provenance[-1].backend for r in page.regions if r.provenance})
        results.append({
            "book": book.key, "page": page_number, "role": book.row["role"], "stratum": book.row["stratum"],
            "language": book.row["language"],
            "typeface": book.row["typeface"], "tier": book.row["tier"], "year": book.row["year"],
            "body": _to_score_dict(body_score), "furniture": _to_score_dict(furniture_score)
            if furniture_score else None, "routes": routes,
            "fallback_regions": sum(1 for r in page.regions if r.fallback_image is not None),
            "probe": probe, "found_scripts": scripts, "found_languages": book_model.languages,
            "seconds": round(seconds, 2), "outdated_stages": outdated_stages})
        (book_dir / "pages" / f"{page_number:04d}.txt").write_text(
            f"# gold body\n{gold_body}\n\n# hypothesis body\n{body}\n\n# gold furniture\n{gold.furniture}\n\n"
            f"# hypothesis furniture\n{furniture}\n\n# adjusted body differences\n"
            f"{_format_differences(gold_body, body)}\n"
        )
    if typeset:
        results.append(_build_typeset_result(book, book_model, book_dir))
    for problem in problems:
        results.append({"book": book.key, "stratum": book.row["stratum"], "error": problem})
    return results


def run_sample(book: BenchmarkBook, book_dir: Path, options: dict[str, str], last_stage: int = LAST_SCORED_STAGE,
               first_stage: int = 0, base_dir: Path | None = None):
    """Run the pipeline on the book's gold pages, in out/work. Returns (book model, page numbers, problems, outdated
    stages); the model is None when a stage was blocked (the reason is the last problem). With base (the book's
    folder in another run), only stages first..last run, on a copy of that run's work folder; the stages kept from
    it that today's code would do otherwise are the outdated ones."""
    if base_dir is not None:
        _copy_base_run(base_dir, book_dir, first_stage)
    image_dir = book_dir / "src"
    if image_dir.exists():
        shutil.rmtree(image_dir)  # the sample may differ from the last run's
    image_dir.mkdir(parents=True)
    page_numbers, problems = [], []
    for page_number in sorted(book.gold):
        try:
            image = _extract_page_image(book, page_number)
        except Exception as error:  # a page we cannot extract is reported, not fatal
            problems.append(f"page {page_number}: {error}")
            continue
        (image_dir / f"{page_number:04d}{image.suffix}").symlink_to(image.resolve())
        page_numbers.append(page_number)
    if not page_numbers:
        return None, [], problems or ["no pages"], []
    with open_resources() as resources:
        outcomes = run_pipeline(image_dir, book_dir / "work", get_profile("local"),
                                build_default_toolkit(resources, **options),
                                first_stage=first_stage, last_stage=last_stage)
    blocked_outcomes = [o for o in outcomes if o.status == "blocked"]
    if blocked_outcomes:
        return None, page_numbers, problems + [blocked_outcomes[0].detail], []
    return load_book(book_dir / "work" / "stages" / f"{last_stage:02d}-{STAGES[last_stage].name}"
                     / "book.json"), page_numbers, problems, [o.name for o in outcomes if o.status == "outdated"]


def adjust_split_word(gold: str, hypothesis: str, previous_gold: str | None, next_gold: str | None) -> str:
    """Count a word split across a page break where each part is printed.

    Some transcriptions put the whole word on one page. If the hypothesis ends with a hyphenated
    fragment of the gold's last word, gold ends with that fragment instead; if it starts with the tail
    of the previous page's last word, gold starts with that tail.
    """
    gold_last, hypothesis_last = _get_last_word(gold), _get_last_word(hypothesis)
    if next_gold is not None and hypothesis_last.endswith(("-", "¬")) and len(hypothesis_last) > 2:
        stem = hypothesis_last[:-1]
        if (gold_last.startswith(stem) and len(gold_last) > len(stem)
            and not _get_first_word(next_gold).startswith(gold_last[len(stem):])):
            gold = gold.rstrip()[: len(gold.rstrip()) - len(gold_last)] + hypothesis_last
    gold_first, hypothesis_first = _get_first_word(gold), _get_first_word(hypothesis)
    if previous_gold is not None and hypothesis_first and hypothesis_first != gold_first:
        previous_last = _get_last_word(previous_gold)
        if len(previous_last) > len(hypothesis_first) and previous_last.endswith(hypothesis_first):
            gold = hypothesis_first + " " + gold
    return gold


def summarize(results: list[dict]) -> str:
    pages = [r for r in results if "body" in r]
    errors = [r for r in results if "error" in r]
    lines = ["| group | pages | perfect | adjusted CER | strict CER | adjusted WER |", "|---|---|---|---|---|---|"]

    def add_row(name: str, group: list[dict]) -> None:
        score = sum_scores([PageScore(**r["body"]) for r in group])
        perfect_pages = sum(1 for r in group if r["body"]["errors"] == 0)
        lines.append(
            f"| {name} | {len(group)} | {perfect_pages} | {_format_rate(score.errors, score.chars)} | "
            f"{_format_rate(score.strict_errors, score.strict_chars)} | "
            f"{_format_rate(score.word_errors, score.words)} |"
        )

    core_pages = [r for r in pages if r.get("role", "core") == "core"]
    add_row("core (milestone 1)", core_pages)
    checks = [r for r in pages if r.get("role") == "design-check"]
    if checks:
        add_row("design checks (image fallback expected)", checks)
    for key in ("typeface", "stratum"):
        groups: dict[str, list[dict]] = defaultdict(list)
        for result in core_pages if key == "typeface" else pages:
            groups[result[key] or "untagged"].append(result)
        for name in sorted(groups):
            add_row(f"{key}: {name}", groups[name])
    worst = sorted(core_pages, key=lambda r: r["body"]["errors"] / max(r["body"]["chars"], 1), reverse=True)[:10]
    lines += ["",
              "Worst pages:"] + [f"- {r['book']} p{r['page']}: {_format_rate(r['body']['errors'], r['body']['chars'])}"
                                     f" ({', '.join(r['routes'])})" for r in worst]
    book_results = {r["book"]: r for r in pages}.values()
    tagged_books = [r for r in book_results if r["typeface"] in ("Fraktur", "Antiqua")]
    typeface_right = [r for r in tagged_books
                      if ("Latf" if r["typeface"] == "Fraktur" else "Latn") in r["found_scripts"]]
    language_right = [r for r in book_results if r["found_languages"][:1] == [r["language"]]]
    lines += ["", f"Book probe: typeface right in {len(typeface_right)} of {len(tagged_books)} tagged books; "
                  f"language right in {len(language_right)} of {len(book_results)} books"]
    lines += [f"- {r['book']}: listed {r['language']} {r['typeface'] or 'untagged'}; found "
              f"{','.join(r['found_languages']) or '?'} {','.join(r['found_scripts'])}"
              for r in book_results if r not in language_right or (r in tagged_books and r not in typeface_right)]
    furniture_pages = [r for r in pages if r["furniture"]]
    if furniture_pages:
        furniture_score = sum_scores([PageScore(**r["furniture"]) for r in furniture_pages])
        lines += [
            "",
            f"Furniture (pages whose gold records it: {len(furniture_pages)}): adjusted CER "
            f"{_format_rate(furniture_score.errors, furniture_score.chars)}",
        ]
    typeset_results = [r for r in results if r.get("typeset", {}).get("words")]
    if typeset_results:
        measures = ("iou", "iou_gray", "weight", "aside", "above", "lost")
        lines += ["", "Typeset words laid on the scan's ink (medians per book; gray: against the gray page's ink; "
                  "weight: our ink over that), how far they stand from it in points, and the share not found near it:",
                  "", "| book | words | IoU | IoU gray | weight | aside | above | lost |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['book']} | {r['typeset']['words']} | "
                  + " | ".join(f"{r['typeset'].get(k, 0):.3f}" for k in measures) + " |" for r in typeset_results]
        lines.append("| **mean of books** | | "
                     + " | ".join(f"{np.mean([r['typeset'].get(k, 0) for r in typeset_results]):.3f}"
                                  for k in measures) + " |")
    if errors:
        lines += ["", f"Not scored ({len(errors)}):"] + [f"- {r['book']}: {r['error']}" for r in errors]
    return "\n".join(lines) + "\n"


def compare_runs(before_dir: Path, after_dir: Path) -> str:
    """Adjusted CER of two runs, per book and in total, on the pages both scored; and which books failed in only
    one of them, since the totals leave them out."""
    before, after = _read_page_scores(before_dir), _read_page_scores(after_dir)
    common_pages = sorted(before.keys() & after.keys())
    books: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for page_key in common_pages:
        books[page_key[0]].append(page_key)
    lines = [f"| book | pages | {before_dir.name} | {after_dir.name} |", "| --- | --- | --- | --- |"]

    def add_row(name: str, keys: list[tuple[str, int]]) -> None:
        chars = sum(before[k]["body"]["chars"] for k in keys)
        before_errors = sum(before[k]["body"]["errors"] for k in keys)
        after_errors = sum(after[k]["body"]["errors"] for k in keys)
        lines.append(
            f"| {name} | {len(keys)} | {_format_rate(before_errors, chars)} | {_format_rate(after_errors, chars)} |"
        )

    for book in sorted(books):
        add_row(book[:60], books[book])
    core_pages = [k for k in common_pages if before[k]["role"] == "core"]
    add_row("**core**", core_pages)
    lines += [_describe_outdated_stages(run_dir.name, list(scores.values()))
              for run_dir, scores in ((before_dir, before), (after_dir, after))]
    for run_dir, other_scores in ((before_dir, after), (after_dir, before)):
        scored_books = {book for book, _ in other_scores}
        lines += [f"\n**Left out:** {book} failed in {run_dir.name}: {why}"
                  for book, why in sorted(_read_failures(run_dir).items()) if book in scored_books]
    return "\n".join(line for line in lines if line)


def _describe_outdated_stages(run_name: str, results: list[dict]) -> str:
    """A warning when a run kept stages of an earlier one (--from) that its own code would have done otherwise: their
    faults, and what has changed in them, do not show in its figures."""
    stage_names = sorted({name for r in results for name in r.get("outdated_stages", [])})
    if not stage_names:
        return ""
    return (f"\n\n**Not what the code does now:** {run_name} kept {', '.join(stage_names)} from an earlier run, made by "
            f"other code, tools or settings. Run it without --from before relying on its figures.")


def _find_archive_scan(corpus: Path, row: dict) -> ArchiveScan | None:
    """The archive.org scan that a DTA book's row names in scan_url."""
    if not row["scan_url"].startswith(ARCHIVE_ITEM_URL):
        return None
    with (corpus / "scans.csv").open() as f:
        leaves = next((r["leaves"] for r in csv.DictReader(f)
                       if (r["url"], r["scan_url"]) == (row["url"], row["scan_url"])), None)
    if leaves is None:
        raise ValueError(f"{row['scan_url']}: scans.csv does not say which leaf each page is")
    return ArchiveScan(corpus / "data" / "ia" / row["scan_url"].removeprefix(ARCHIVE_ITEM_URL).strip("/"), leaves)


def _load_dta_gold(directory: Path, sample_size: int,
                   downloaded_only: bool = False) -> tuple[dict[int, PageGold], dict[int, PageGold]]:
    pages = read_tei_pages((directory / "tei.xml").read_bytes())
    usable = [n for n, g in pages.items() if len(g.body) >= MIN_BODY_CHARS]
    if downloaded_only:  # training: any downloaded pages will do; scoring keeps the fixed sample below
        downloaded = _find_downloaded_pages(directory)
        usable = [n for n in usable if n in downloaded]
    chosen = _sample_evenly(usable,
                            sample_size)  # from the transcription, so the sample does not depend on download progress
    neighbors = {n: pages[n] for c in chosen for n in (c - 1, c + 1) if n in pages}
    return {n: pages[n] for n in chosen}, neighbors


def _load_wikitext_gold(directory: Path, sample_size: int) -> dict[int, PageGold]:
    """Gold for train books from the proofread pages' wikitext (no rendered gold is fetched for them)."""
    rows = [json.loads(line) for line in (directory / "pages.jsonl").open()]
    texts = {r["n"]: convert_wikitext_to_text(r["wikitext"]) for r in rows if r.get("quality") in (3, 4)}
    usable = sorted(n for n, t in texts.items() if len(t) >= MIN_BODY_CHARS)
    if (directory / "images").is_dir():  # separate page images, fetched for a sample of pages only
        downloaded = {int(f.stem) for f in (directory / "images").iterdir() if f.stem.isdigit()}
        usable = [n for n in usable if n in downloaded]
    return {n: PageGold(texts[n], "") for n in _sample_evenly(usable, sample_size)}


def _load_wikisource_gold(directory: Path) -> dict[int, PageGold]:
    gold = {}
    for page_file in sorted((directory / "gold").glob("[0-9][0-9][0-9][0-9].html")):
        body_file = page_file.with_name(page_file.stem + ".body.html")
        gold[int(page_file.stem)] = build_wikisource_gold(page_file.read_text(), body_file.read_text()
                                                          if body_file.exists() else None)
    return gold


def _select_sampled_books(base_run: Path, books: list[BenchmarkBook]) -> list[BenchmarkBook]:
    """The books base_run has work folders for, each with exactly the gold pages sampled there."""
    sampled = []
    for book in books:
        folder = base_run / "books" / book.key
        if not (folder / "src").is_dir() or not (folder / "work").is_dir():
            continue
        pages = {int(f.stem) for f in (folder / "src").iterdir()}
        gold = {n: g for n, g in book.gold.items() if n in pages}
        if len(gold) == len(pages):
            book.gold = gold
            sampled.append(book)
    return sampled


def _copy_base_run(base_dir: Path, book_dir: Path, first_stage: int) -> None:
    """Another run's sample and work folder of a book, without its results from stage `first_stage` on. Real
    copies (cloned where the filesystem can): stages rewrite page images in place."""
    if book_dir.exists():
        shutil.rmtree(book_dir)
    book_dir.mkdir(parents=True)
    clone = "-c" if sys.platform == "darwin" else "--reflink=auto"  # macOS cp spells it differently
    subprocess.run(["cp", "-a", clone, str(base_dir / "src"), str(base_dir / "work"), str(book_dir)], check=True)
    (book_dir / "work" / "source").unlink(missing_ok=True)  # it leads to the other run's sample, not to this copy
    for stage_dir in (book_dir / "work" / "stages").iterdir():
        if int(stage_dir.name.split("-", 1)[0]) >= first_stage:
            shutil.rmtree(stage_dir)


def _extract_page_image(book: BenchmarkBook, page_number: int) -> Path:
    """The scan of page n (1-based) as an image file, extracted once by each version of ingest and kept with the book.
    Earlier versions' images stay, for the runs that link to them."""
    if book.scan is not None:
        return book.scan.image(page_number)
    if book.source == "dta":
        image_files = sorted((book.directory / "images").glob(f"*_{page_number:04d}_1600px.jpg"))
        if not image_files:
            raise RuntimeError("image not downloaded yet")
        return image_files[0]
    metadata = json.loads((book.directory / "meta.json").read_text())
    scan = book.directory / metadata["scan_file"]
    if scan.is_dir():  # an index of separate page images
        image_files = sorted(scan.glob(f"{page_number:04d}.*"))
        if not image_files:
            raise RuntimeError("no image for this page")
        return image_files[0]
    if scan.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):  # a one-page book: the scan is its page
        return scan
    page_dir = book.directory / "pages" / f"ingest-{hash_module_code(*INGEST_MODULES)}" / f"{page_number:04d}"
    image_files = sorted(page_dir.glob("master.*")) if page_dir.exists() else []
    if image_files:
        return image_files[0]
    if scan.suffix == ".pdf":
        return extract_pdf_page(scan, page_number, page_dir).image
    if scan.suffix == ".djvu":
        if shutil.which("ddjvu") is None:
            raise RuntimeError("needs DjVuLibre (ddjvu), not installed")
        return extract_djvu_page(scan, page_number, page_dir).image
    raise RuntimeError(f"unsupported scan {scan.name}")


def _find_matching_gold_page(book: BenchmarkBook, page_number: int, body: str,
                             all_gold: dict[int, PageGold]) -> int | None:
    """The gold page the OCR text actually matches, when that is clearly not page page_number: the scan and the
    transcription disagree on page numbering, and scoring the page would measure nothing."""
    read_words = _extract_words(body)
    if len(read_words) < 20:
        return None
    word_shares = {m: len(read_words & _extract_words(g.body)) / len(read_words) for m, g in all_gold.items()}
    best_page = max(word_shares, key=word_shares.get)
    if (best_page != page_number and word_shares[best_page] >= MIN_MISMATCH_WORDS_SHARE
        and word_shares[best_page] >= 2 * word_shares.get(page_number, 0.0)):
        return best_page
    return None


def _format_differences(gold: str, hypothesis: str) -> str:
    gold_text, hypothesis_text = adjust(gold), adjust(hypothesis)
    differences = []
    for operation, i0, i1, j0, j1 in difflib.SequenceMatcher(None, gold_text, hypothesis_text,
                                                             autojunk=False).get_opcodes():
        if operation != "equal":
            differences.append(
                f"{operation:7} {gold_text[max(i0 - 20, 0):i0]}[{gold_text[i0:i1]}]{gold_text[i1:i1 + 20]}  "
                f"->  [{hypothesis_text[j0:j1]}]"
            )
    return "\n".join(differences)


def _build_typeset_result(book: BenchmarkBook, book_model, book_dir: Path) -> dict:
    row = {"book": book.key, "stratum": book.row["stratum"], "role": book.row["role"]}
    try:
        return {**row, "typeset": asdict(score_typeset(book_model, book_dir / "work"))}
    except Exception as error:  # the text scores still count
        return {**row, "error": f"not typeset: {type(error).__name__}: {error}"}


def _find_downloaded_pages(directory: Path) -> set[int]:
    return {int(p.name.rsplit("_", 2)[1]) for p in (directory / "images").glob("*_1600px.jpg")}


def _sample_evenly(items: list[int], sample_size: int) -> list[int]:
    if len(items) <= sample_size:
        return items
    step = len(items) / sample_size
    return [items[int(step * i + step / 2)] for i in range(sample_size)]


def _extract_texts(page: Page) -> tuple[str, str]:
    """(body, furniture) of a pipeline page, each in reading order."""
    ordered_regions = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    body = [ln.text for r in ordered_regions if r.type in TEXT_REGIONS and r.type not in FURNITURE_REGIONS
            for ln in r.lines]
    furniture = [ln.text for r in ordered_regions if r.type in FURNITURE_REGIONS for ln in r.lines]
    return "\n".join(body), "\n".join(furniture)


def _get_last_word(text: str) -> str:
    words = adjust(text).split()
    return words[-1] if words else ""


def _get_first_word(text: str) -> str:
    words = adjust(text).split()
    return words[0] if words else ""


def _is_partial_gold(gold: str, body: str) -> bool:
    """The page holds much more text than its gold, and the gold is nearly all in it."""
    gold_words = _extract_words(gold)
    return (len(adjust(body)) > MIN_PARTIAL_GOLD_LENGTH_RATIO * len(adjust(gold)) and len(gold_words) >= 10
            and len(gold_words & _extract_words(body)) >= 0.8 * len(gold_words))


def _extract_words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w{4,}", adjust(text).lower())}


def _to_score_dict(score: PageScore) -> dict:
    return {"chars": score.chars, "errors": score.errors, "strict_chars": score.strict_chars,
            "strict_errors": score.strict_errors, "words": score.words, "word_errors": score.word_errors}


def _read_page_scores(run_dir: Path) -> dict[tuple[str, int], dict]:
    rows = (json.loads(line) for line in (run_dir / "results.jsonl").open())
    return {(r["book"], r["page"]): r for r in rows if "body" in r}


def _format_rate(errors: int, chars: int) -> str:
    return f"{errors / max(chars, 1):.3%}"


def _read_failures(run_dir: Path) -> dict[str, str]:
    """The books of a run of which no page was scored, and why."""
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").open()]
    scored = {r["book"] for r in rows if "body" in r}
    return {r["book"]: r["error"] for r in rows if "error" in r and r["book"] not in scored}
