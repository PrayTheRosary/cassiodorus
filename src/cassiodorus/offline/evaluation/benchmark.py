"""Benchmark: run the pipeline on gold pages of corpus books and score the text.

For each book of the chosen split, a sample of pages with gold transcriptions is copied out as page
images, the pipeline runs on them (stages 0-5), and each page's text is scored against gold:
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

from cassiodorus.shared.core.run_profiles import get_profile
from cassiodorus.stages.ingest.page_sources import extract_djvu_page, extract_pdf_page
from cassiodorus.shared.model import FURNITURE, TEXT_REGIONS, Page, load_book
from cassiodorus.pipeline import STAGES, run_pipeline
from cassiodorus.toolkit import default_toolkit, open_resources
from .gold_text import PageGold, tei_pages, wikisource_gold, wikitext_to_text
from .scoring import PageScore, adjust, score_page, total
from .typeset_check import score_typeset

GOLD_SAMPLE = 12
ALL_PAGES = 10**6  # a sample size no book reaches
MIN_BODY_CHARS = 300
MISMATCH_CER = 0.25  # pages scoring worse than this are checked against the other gold pages
PARTIAL = 2.0  # OCR text this many times the gold's length, holding nearly all gold words: partial gold
MISMATCH_FIT = 0.5  # share of the OCR words (4+ letters) another gold page must contain to count as the match
LAST_STAGE = 5  # structure: furniture is marked there
ARCHIVE = "https://archive.org/details/"


@dataclass(frozen=True)
class ArchiveScan:
    """A scan from the Internet Archive that takes the place of a book's own page images (corpus/scans.csv)."""

    directory: Path  # corpus/data/ia/<item>, which holds <item>_jp2.zip
    leaves: str  # "1:0 576:577": page 1 is leaf 0 and so on, from page 576 on it is leaf 577 and so on

    def leaf(self, page: int) -> int:
        starts = [tuple(int(v) for v in part.split(":")) for part in self.leaves.split()]
        first, leaf = max(s for s in starts if s[0] <= page)
        return leaf + page - first

    def image(self, page: int) -> Path:
        """The page's image, taken out of the archive once and kept beside it."""
        item, leaf = self.directory.name, self.leaf(page)
        dest = self.directory / "leaves" / f"{leaf:04d}.jp2"
        if not dest.exists():
            packed = self.directory / f"{item}_jp2.zip"
            if not packed.exists():
                raise RuntimeError("scan not downloaded yet")
            with zipfile.ZipFile(packed) as z:
                data = z.read(f"{item}_jp2/{item}_{leaf:04d}.jp2")
            dest.parent.mkdir(exist_ok=True)
            tmp = dest.with_suffix(f".{os.getpid()}")
            tmp.write_bytes(data)
            tmp.replace(dest)
        return dest


@dataclass
class BenchBook:
    key: str  # unique and filesystem-safe
    source: str  # "wikisource" | "dta"
    directory: Path
    row: dict
    gold: dict[int, PageGold] = field(default_factory=dict)  # scan page number (1-based) -> gold
    neighbours: dict[int, PageGold] = field(default_factory=dict)  # gold of pages next to sampled ones
    scan: ArchiveScan | None = None  # where the page images come from, if not from the source itself


def _even_sample(items: list[int], k: int) -> list[int]:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(step * i + step / 2)] for i in range(k)]


def _load_wikisource(directory: Path) -> dict[int, PageGold]:
    gold = {}
    for full in sorted((directory / "gold").glob("[0-9][0-9][0-9][0-9].html")):
        body = full.with_name(full.stem + ".body.html")
        gold[int(full.stem)] = wikisource_gold(full.read_text(), body.read_text() if body.exists() else None)
    return gold


def _downloaded(directory: Path) -> set[int]:
    return {int(p.name.rsplit("_", 2)[1]) for p in (directory / "images").glob("*_1600px.jpg")}


def _load_wikitext(directory: Path, k: int) -> dict[int, PageGold]:
    """Gold for train books from the proofread pages' wikitext (no rendered gold is fetched for them)."""
    rows = [json.loads(line) for line in (directory / "pages.jsonl").open()]
    texts = {r["n"]: wikitext_to_text(r["wikitext"]) for r in rows if r.get("quality") in (3, 4)}
    usable = sorted(n for n, t in texts.items() if len(t) >= MIN_BODY_CHARS)
    if (directory / "images").is_dir():  # separate page images, fetched for a sample of pages only
        have = {int(f.stem) for f in (directory / "images").iterdir() if f.stem.isdigit()}
        usable = [n for n in usable if n in have]
    return {n: PageGold(texts[n], "") for n in _even_sample(usable, k)}


def _load_dta(directory: Path, k: int, downloaded_only: bool = False) -> tuple[dict[int, PageGold], dict[int, PageGold]]:
    pages = tei_pages((directory / "tei.xml").read_bytes())
    usable = [n for n, g in pages.items() if len(g.body) >= MIN_BODY_CHARS]
    if downloaded_only:  # training: any downloaded pages will do; scoring keeps the fixed sample below
        have = _downloaded(directory)
        usable = [n for n in usable if n in have]
    chosen = _even_sample(usable, k)  # from the transcription, so the sample does not depend on download progress
    neighbours = {n: pages[n] for c in chosen for n in (c - 1, c + 1) if n in pages}
    return {n: pages[n] for n in chosen}, neighbours


def _archive_scan(corpus: Path, row: dict) -> ArchiveScan | None:
    """The archive.org scan that a DTA book's row names in scan_url."""
    if not row["scan_url"].startswith(ARCHIVE):
        return None
    with (corpus / "scans.csv").open() as f:
        leaves = next((r["leaves"] for r in csv.DictReader(f)
                       if (r["url"], r["scan_url"]) == (row["url"], row["scan_url"])), None)
    if leaves is None:
        raise ValueError(f"{row['scan_url']}: scans.csv does not say which leaf each page is")
    return ArchiveScan(corpus / "data" / "ia" / row["scan_url"].removeprefix(ARCHIVE).strip("/"), leaves)


def find_books(corpus: Path, split: str, strata: set[str] | None = None, k: int = GOLD_SAMPLE,
               downloaded_only: bool = False, listing: str = "milestone1.csv") -> list[BenchBook]:
    """Downloaded books of `split` that have gold pages, in list order, leaving out corpus/excluded.csv
    (books whose gold cannot measure the pipeline, with the reason). downloaded_only: sample DTA pages
    among those whose image is already here (for training lines) instead of from the whole transcription.
    listing: the book list in corpus/ (milestone1.csv, or a sample list such as samples-latin.csv)."""
    books = []
    excluded_file = corpus / "excluded.csv"
    excluded = {r["url"] for r in csv.DictReader(excluded_file.open())} if excluded_file.exists() else set()
    for row in csv.DictReader((corpus / listing).open()):
        if row["split"] != split or (strata and row["stratum"] not in strata) or row["url"] in excluded:
            continue
        if row["source"] == "dta":
            book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
            directory = corpus / "data" / "dta" / book_id
            if not (directory / "tei.xml").exists():  # images may still be arriving: sample what is there
                continue
            scan = _archive_scan(corpus, row)
            gold, neighbours = _load_dta(directory, k, downloaded_only and scan is None)
            # a name of its own, so that runs on different scans are never compared
            key = f"dta-{book_id}" + (f"-{scan.directory.name}" if scan else "")
            books.append(BenchBook(key, "dta", directory, row, gold, neighbours, scan))
        elif row["source"] == "wikisource":
            meta = next((m for m in (corpus / "data" / "wikisource").glob("*/*/meta.json")
                         if json.loads(m.read_text())["url"] == row["url"]), None)
            if meta is None:
                continue
            directory = meta.parent
            gold = _load_wikitext(directory, k) if split == "train" else _load_wikisource(directory)
            key = f"ws-{directory.parent.name}-{directory.name}"[:100]
            books.append(BenchBook(key, "wikisource", directory, row, gold))
    return [b for b in books if b.gold]


def _page_image(book: BenchBook, n: int) -> Path:
    """The scan of page n (1-based) as an image file, extracted once and kept with the book."""
    if book.scan is not None:
        return book.scan.image(n)
    if book.source == "dta":
        found = sorted((book.directory / "images").glob(f"*_{n:04d}_1600px.jpg"))
        if not found:
            raise RuntimeError("image not downloaded yet")
        return found[0]
    meta = json.loads((book.directory / "meta.json").read_text())
    scan = book.directory / meta["scan_file"]
    if scan.is_dir():  # an index of separate page images
        found = sorted(scan.glob(f"{n:04d}.*"))
        if not found:
            raise RuntimeError("no image for this page")
        return found[0]
    if scan.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):  # a one-page book: the scan is its page
        return scan
    dest = book.directory / "pages" / f"{n:04d}"
    found = sorted(dest.glob("master.*")) if dest.exists() else []
    if found:
        return found[0]
    if scan.suffix == ".pdf":
        return extract_pdf_page(scan, n, dest).image
    if scan.suffix == ".djvu":
        if shutil.which("ddjvu") is None:
            raise RuntimeError("needs DjVuLibre (ddjvu), not installed")
        return extract_djvu_page(scan, n, dest).image
    raise RuntimeError(f"unsupported scan {scan.name}")


def _texts(page: Page) -> tuple[str, str]:
    """(body, furniture) of a pipeline page, each in reading order."""
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    body = [ln.text for r in ordered if r.type in TEXT_REGIONS and r.type not in FURNITURE for ln in r.lines]
    furniture = [ln.text for r in ordered if r.type in FURNITURE for ln in r.lines]
    return "\n".join(body), "\n".join(furniture)


def _first_word(text: str) -> str:
    words = adjust(text).split()
    return words[0] if words else ""


def _last_word(text: str) -> str:
    words = adjust(text).split()
    return words[-1] if words else ""


def split_word_adjust(gold: str, hyp: str, prev_gold: str | None, next_gold: str | None) -> str:
    """Count a word split across a page break where each part is printed.

    Some transcriptions put the whole word on one page. If the hypothesis ends with a hyphenated
    fragment of the gold's last word, gold ends with that fragment instead; if it starts with the tail
    of the previous page's last word, gold starts with that tail.
    """
    last, hyp_last = _last_word(gold), _last_word(hyp)
    if next_gold is not None and hyp_last.endswith(("-", "¬")) and len(hyp_last) > 2:
        stem = hyp_last[:-1]
        if last.startswith(stem) and len(last) > len(stem) and not _first_word(next_gold).startswith(last[len(stem):]):
            gold = gold.rstrip()[: len(gold.rstrip()) - len(last)] + hyp_last
    first, hyp_first = _first_word(gold), _first_word(hyp)
    if prev_gold is not None and hyp_first and hyp_first != first:
        prev_last = _last_word(prev_gold)
        if len(prev_last) > len(hyp_first) and prev_last.endswith(hyp_first):
            gold = hyp_first + " " + gold
    return gold


def _diff(gold: str, hyp: str) -> str:
    a, b = adjust(gold), adjust(hyp)
    out = []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append(f"{op:7} {a[max(i0 - 20, 0):i0]}[{a[i0:i1]}]{a[i1:i1 + 20]}  ->  [{b[j0:j1]}]")
    return "\n".join(out)


def _score_dict(s: PageScore) -> dict:
    return {"chars": s.chars, "errors": s.errors, "strict_chars": s.strict_chars, "strict_errors": s.strict_errors,
            "words": s.words, "word_errors": s.word_errors}


def _copy_base(base: Path, out: Path, first: int) -> None:
    """Another run's sample and work folder of a book, without its results from stage `first` on. Real
    copies (cloned where the filesystem can): stages rewrite page images in place."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    clone = "-c" if sys.platform == "darwin" else "--reflink=auto"  # macOS cp spells it differently
    subprocess.run(["cp", "-a", clone, str(base / "src"), str(base / "work"), str(out)], check=True)
    for folder in (out / "work" / "stages").iterdir():
        if int(folder.name.split("-", 1)[0]) >= first:
            shutil.rmtree(folder)


def run_sample(book: BenchBook, out: Path, options: dict[str, str], last: int = LAST_STAGE, first: int = 0,
               base: Path | None = None):
    """Run the pipeline on the book's gold pages, in out/work. Returns (book model, page numbers, problems);
    the model is None when a stage was blocked (the reason is the last problem). With base (the book's
    folder in another run), only stages first..last run, on a copy of that run's work folder."""
    if base is not None:
        _copy_base(base, out, first)
    src = out / "src"
    if src.exists():
        shutil.rmtree(src)  # the sample may differ from the last run's
    src.mkdir(parents=True)
    numbers, problems = [], []
    for n in sorted(book.gold):
        try:
            image = _page_image(book, n)
        except Exception as e:  # a page we cannot extract is reported, not fatal
            problems.append(f"page {n}: {e}")
            continue
        (src / f"{n:04d}{image.suffix}").symlink_to(image.resolve())
        numbers.append(n)
    if not numbers:
        return None, [], problems or ["no pages"]
    with open_resources() as resources:
        outcomes = run_pipeline(src, out / "work", get_profile("local"), default_toolkit(resources, **options),
                                first=first, last=last)
    blocked = [o for o in outcomes if o.status == "blocked"]
    if blocked:
        return None, numbers, problems + [blocked[0].detail]
    return load_book(out / "work" / "stages" / f"{last:02d}-{STAGES[last].name}" / "book.json"), numbers, problems


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w{4,}", adjust(text).lower())}


def _gold_mismatch(book: BenchBook, n: int, body: str, all_gold: dict[int, PageGold]) -> int | None:
    """The gold page the OCR text actually matches, when that is clearly not page n: the scan and the
    transcription disagree on page numbering, and scoring the page would measure nothing."""
    hyp = _words(body)
    if len(hyp) < 20:
        return None
    fits = {m: len(hyp & _words(g.body)) / len(hyp) for m, g in all_gold.items()}
    best = max(fits, key=fits.get)
    if best != n and fits[best] >= MISMATCH_FIT and fits[best] >= 2 * fits.get(n, 0.0):
        return best
    return None


def _partial_gold(gold: str, body: str) -> bool:
    """The page holds much more text than its gold, and the gold is nearly all in it."""
    words = _words(gold)
    return (len(adjust(body)) > PARTIAL * len(adjust(gold)) and len(words) >= 10
            and len(words & _words(body)) >= 0.8 * len(words))


def _typeset_result(book: BenchBook, final, out: Path) -> dict:
    row = {"book": book.key, "stratum": book.row["stratum"], "role": book.row["role"]}
    try:
        return {**row, "typeset": asdict(score_typeset(final, out / "work"))}
    except Exception as e:  # the text scores still count
        return {**row, "error": f"not typeset: {type(e).__name__}: {e}"}


def bench_book(book: BenchBook, run_dir: Path, options: dict[str, str], first: int = 0,
               base_run: Path | None = None, typeset: bool = False) -> list[dict]:
    """Run one book's gold pages through the pipeline (from stage `first` on base_run's results, when
    given) and score them: one result dict per page, and one for the book's typeset words if `typeset`."""
    out = run_dir / "books" / book.key
    started = time.monotonic()
    base = base_run / "books" / book.key if base_run else None
    final, numbers, problems = run_sample(book, out, options, last=len(STAGES) - 1 if typeset else LAST_STAGE,
                                          first=first, base=base)
    if final is None:
        return [{"book": book.key, "stratum": book.row["stratum"], "error": "; ".join(problems)}]
    seconds = (time.monotonic() - started) / len(numbers)
    probe = next((f.reason for f in final.flags if f.reason.startswith("book probe")), "")
    scripts = sorted({r.script for p in final.pages for r in p.regions if r.script})
    results, all_gold = [], None
    (out / "pages").mkdir(exist_ok=True)
    for page, n in zip(final.pages, numbers):
        gold = book.gold[n]
        if gold.left_out:  # decided by the transcription alone, whatever was read
            problems.append(f"page {n}: the gold leaves out {gold.left_out}")
            continue
        body, furniture = _texts(page)
        prev_g, next_g = book.neighbours.get(n - 1), book.neighbours.get(n + 1)
        gold_body = split_word_adjust(gold.body, body, prev_g.body if prev_g else None,
                                      next_g.body if next_g else None)
        s = score_page(gold_body, body)
        if s.cer > MISMATCH_CER:
            if all_gold is None:
                all_gold = tei_pages((book.directory / "tei.xml").read_bytes()) if book.source == "dta" else book.gold
            other = _gold_mismatch(book, n, body, all_gold)
            if other is not None:
                problems.append(f"page {n}: the scan matches gold page {other}, not {n} (source page numbering)")
                continue
            if _partial_gold(gold.body, body):
                problems.append(f"page {n}: the gold transcribes only part of the page (e.g. one article)")
                continue
        f = score_page(gold.furniture, furniture) if gold.furniture else None
        routes = sorted({r.provenance[-1].backend for r in page.regions if r.provenance})
        results.append({
            "book": book.key, "page": n, "role": book.row["role"], "stratum": book.row["stratum"],
            "language": book.row["language"],
            "typeface": book.row["typeface"], "tier": book.row["tier"], "year": book.row["year"],
            "body": _score_dict(s), "furniture": _score_dict(f) if f else None, "routes": routes,
            "fallback_regions": sum(1 for r in page.regions if r.fallback_image is not None),
            "probe": probe, "found_scripts": scripts, "found_languages": final.languages,
            "seconds": round(seconds, 2)})
        (out / "pages" / f"{n:04d}.txt").write_text(
            f"# gold body\n{gold_body}\n\n# hypothesis body\n{body}\n\n# gold furniture\n{gold.furniture}\n\n"
            f"# hypothesis furniture\n{furniture}\n\n# adjusted body differences\n{_diff(gold_body, body)}\n")
    if typeset:
        results.append(_typeset_result(book, final, out))
    for p in problems:
        results.append({"book": book.key, "stratum": book.row["stratum"], "error": p})
    return results


def _rate(errors: int, chars: int) -> str:
    return f"{errors / max(chars, 1):.3%}"


def summarize(results: list[dict]) -> str:
    pages = [r for r in results if "body" in r]
    errors = [r for r in results if "error" in r]
    lines = ["| group | pages | perfect | adjusted CER | strict CER | adjusted WER |", "|---|---|---|---|---|---|"]

    def row(name: str, group: list[dict]) -> None:
        s = total([PageScore(**r["body"]) for r in group])
        perfect = sum(1 for r in group if r["body"]["errors"] == 0)
        lines.append(f"| {name} | {len(group)} | {perfect} | {_rate(s.errors, s.chars)} | "
                     f"{_rate(s.strict_errors, s.strict_chars)} | {_rate(s.word_errors, s.words)} |")

    core = [r for r in pages if r.get("role", "core") == "core"]
    row("core (milestone 1)", core)
    checks = [r for r in pages if r.get("role") == "design-check"]
    if checks:
        row("design checks (image fallback expected)", checks)
    for key in ("typeface", "stratum"):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in core if key == "typeface" else pages:
            groups[r[key] or "untagged"].append(r)
        for name in sorted(groups):
            row(f"{key}: {name}", groups[name])
    worst = sorted(core, key=lambda r: r["body"]["errors"] / max(r["body"]["chars"], 1), reverse=True)[:10]
    lines += ["", "Worst pages:"] + [f"- {r['book']} p{r['page']}: {_rate(r['body']['errors'], r['body']['chars'])}"
                                     f" ({', '.join(r['routes'])})" for r in worst]
    by_book = {r["book"]: r for r in pages}.values()
    tagged = [r for r in by_book if r["typeface"] in ("Fraktur", "Antiqua")]
    right = [r for r in tagged if ("Latf" if r["typeface"] == "Fraktur" else "Latn") in r["found_scripts"]]
    lang_right = [r for r in by_book if r["found_languages"][:1] == [r["language"]]]
    lines += ["", f"Book probe: typeface right in {len(right)} of {len(tagged)} tagged books; "
                  f"language right in {len(lang_right)} of {len(by_book)} books"]
    lines += [f"- {r['book']}: listed {r['language']} {r['typeface'] or 'untagged'}; found "
              f"{','.join(r['found_languages']) or '?'} {','.join(r['found_scripts'])}"
              for r in by_book if r not in lang_right or (r in tagged and r not in right)]
    furn = [r for r in pages if r["furniture"]]
    if furn:
        s = total([PageScore(**r["furniture"]) for r in furn])
        lines += ["", f"Furniture (pages whose gold records it: {len(furn)}): adjusted CER {_rate(s.errors, s.chars)}"]
    typeset = [r for r in results if r.get("typeset", {}).get("words")]
    if typeset:
        kinds = ("iou", "iou_gray", "weight", "aside", "above", "lost")
        lines += ["", "Typeset words laid on the scan's ink (medians per book; gray: against the gray page's ink; "
                  "weight: our ink over that), how far they stand from it in points, and the share not found near it:", "",
                  "| book | words | IoU | IoU gray | weight | aside | above | lost |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['book']} | {r['typeset']['words']} | "
                  + " | ".join(f"{r['typeset'].get(k, 0):.3f}" for k in kinds) + " |" for r in typeset]
        lines.append("| **mean of books** | | "
                     + " | ".join(f"{np.mean([r['typeset'].get(k, 0) for r in typeset]):.3f}" for k in kinds) + " |")
    if errors:
        lines += ["", f"Not scored ({len(errors)}):"] + [f"- {r['book']}: {r['error']}" for r in errors]
    return "\n".join(lines) + "\n"


def _sampled_in(base_run: Path, books: list[BenchBook]) -> list[BenchBook]:
    """The books base_run has work folders for, each with exactly the gold pages sampled there."""
    out = []
    for b in books:
        folder = base_run / "books" / b.key
        if not (folder / "src").is_dir() or not (folder / "work").is_dir():
            continue
        pages = {int(f.stem) for f in (folder / "src").iterdir()}
        gold = {n: g for n, g in b.gold.items() if n in pages}
        if len(gold) == len(pages):
            b.gold = gold
            out.append(b)
    return out


def run_bench(corpus: Path, run_dir: Path, split: str, strata: set[str] | None, max_books: int, sample: int,
              workers: int, options: dict[str, str], same_as: Path | None = None,
              listing: str = "milestone1.csv", first: int = 0, typeset: bool = False) -> str:
    """Score the split's downloaded books. With same_as (another run's folder), exactly that run's books,
    so two variants are compared on the same pages while downloads are still adding books. With first > 0,
    stages before it are taken from same_as as they are: only later ones run, on that run's pages."""
    if first and same_as is None:
        raise ValueError("starting at a later stage needs an earlier run to take the first stages from")
    books = find_books(corpus, split, strata, ALL_PAGES if first else sample, listing=listing)
    books = (_sampled_in(same_as, books) if first else books)[:max_books or None]
    if same_as is not None:
        keep = set((same_as / "books.txt").read_text().split())
        books = [b for b in books if b.key in keep]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "books.txt").write_text("".join(b.key + "\n" for b in books))
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(bench_book, b, run_dir, options, first, same_as if first else None, typeset): b
                   for b in books}
        for fut in as_completed(futures):
            try:
                results.extend(fut.result())
            except Exception as e:  # report the book and keep going
                b = futures[fut]
                results.append({"book": b.key, "stratum": b.row["stratum"], "error": f"{type(e).__name__}: {e}"})
    results.sort(key=lambda r: (r["book"], r.get("page", 0)))
    with (run_dir / "results.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(results)
    header = (f"# Bench {run_dir.name}: {listing}, split {split}, {len(books)} books, "
              f"options {options or 'default'}"
              + (f", stages 0-{first - 1} from {same_as.name}" if first else "") + "\n\n")
    (run_dir / "summary.md").write_text(header + summary)
    return header + summary


def _page_scores(run_dir: Path) -> dict[tuple[str, int], dict]:
    rows = (json.loads(line) for line in (run_dir / "results.jsonl").open())
    return {(r["book"], r["page"]): r for r in rows if "body" in r}


def _failures(run_dir: Path) -> dict[str, str]:
    """The books of a run of which no page was scored, and why."""
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").open()]
    scored = {r["book"] for r in rows if "body" in r}
    return {r["book"]: r["error"] for r in rows if "error" in r and r["book"] not in scored}


def compare_runs(a_dir: Path, b_dir: Path) -> str:
    """Adjusted CER of two runs, per book and in total, on the pages both scored; and which books failed in only
    one of them, since the totals leave them out."""
    a, b = _page_scores(a_dir), _page_scores(b_dir)
    common = sorted(a.keys() & b.keys())
    books: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key in common:
        books[key[0]].append(key)
    lines = [f"| book | pages | {a_dir.name} | {b_dir.name} |", "| --- | --- | --- | --- |"]

    def row(name: str, keys: list[tuple[str, int]]) -> None:
        chars = sum(a[k]["body"]["chars"] for k in keys)
        ea, eb = sum(a[k]["body"]["errors"] for k in keys), sum(b[k]["body"]["errors"] for k in keys)
        lines.append(f"| {name} | {len(keys)} | {_rate(ea, chars)} | {_rate(eb, chars)} |")

    for book in sorted(books):
        row(book[:60], books[book])
    core = [k for k in common if a[k]["role"] == "core"]
    row("**core**", core)
    for run, other in ((a_dir, b), (b_dir, a)):
        scored = {book for book, _ in other}
        lines += [f"\n**Left out:** {book} failed in {run.name}: {why}"
                  for book, why in sorted(_failures(run).items()) if book in scored]
    return "\n".join(lines)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 2)
