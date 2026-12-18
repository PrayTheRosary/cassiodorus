"""Download the approved milestone-1 books: scans plus their gold transcriptions.

Layout under corpus/data/ (git-ignored):
  wikisource/<lang>/<slug>/scan.<ext>     the scan file as Commons holds it (PDF or DjVu)
  wikisource/<lang>/<slug>/pages.jsonl    one line per transcribed page: number, label, quality, raw wikitext
  dta/<id>/tei.xml                        DTA TEI transcription (from the public bulk download)
  dta/<id>/images/<id>_NNNN_1600px.jpg    DTA page facsimiles (1600 px is the largest DTA serves)
  heocr/<id>/scan.pdf                     Internet Archive scan (aligned gold lines come from the HeOCR dataset)
  <book dir>/meta.json                    the milestone1.csv row, written last: a book with meta.json is complete

Notation design-check books (IMSLP, GregoBase) are left for their later milestone.
Order: dev split first (used for the first tests), then test, then train; strata interleaved within each split.
Resumable: finished books are skipped, partial files are re-fetched. Stdlib only.
Run with: python3 -I corpus/download.py [--split dev] [--limit N] [--source wikisource]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LIST = HERE / "milestone1.csv"
USER_AGENT = "clear-eyes-corpus/0.1 (OCR research corpus of public-domain books; python-urllib)"
DTA_BULK = "https://www.deutschestextarchiv.de/media/download/dta_komplett_2026-02-10.zip"
DTA_ZIP = HERE / "sources" / "dta" / "dta_komplett_2026-02-10.zip"
DTA_IMAGE = "https://www.deutschestextarchiv.de/media/images/{id}/{id}_{n:04d}_1600px.jpg"
MIN_INTERVAL = {"api": 1.0, "file": 0.5}  # seconds between requests of each kind
SPLIT_ORDER = {"dev": 0, "test": 1, "train": 2}
_last: dict[str, float] = defaultdict(float)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, file=sys.stderr, flush=True)


def fetch(url: str, kind: str = "file") -> bytes:
    for attempt in range(8):
        wait = _last[kind] + MIN_INTERVAL[kind] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[kind] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise
            delay = int(e.headers.get("Retry-After") or 0) or 15 * (attempt + 1)
            log(f"  HTTP {e.code}; sleeping {delay}s")
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log(f"  network error {e}; retrying")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def stream_to(path: Path, url: str) -> None:
    """Large single files (the DTA bulk zip): stream to disk instead of holding them in memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(path)


def api(wiki: str, **params) -> dict:
    params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
    url = f"https://{wiki}.wikisource.org/w/api.php?" + urllib.parse.urlencode(params)
    for _ in range(6):
        data = json.loads(fetch(url, "api"))
        if data.get("error", {}).get("code") == "maxlag":
            time.sleep(10)
            continue
        if "error" in data:
            raise RuntimeError(f"{wiki}: {data['error']}")
        return data
    raise RuntimeError(f"{wiki}: still lagged after retries")


def slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE).strip("_")[:120]


def wikisource_index(row: dict) -> tuple[str, str]:
    parts = urllib.parse.urlsplit(row["url"])
    wiki = parts.netloc.split(".")[0]
    title = urllib.parse.unquote(parts.path.split("/wiki/", 1)[1]).replace("_", " ")
    return wiki, title


def wikisource_scan_url(wiki: str, index_title: str, row: dict) -> str:
    if row["scan_url"]:
        return row["scan_url"].split("?", 1)[0]
    file_title = "File:" + index_title.split(":", 1)[1]
    pages = api(wiki, action="query", titles=file_title, prop="imageinfo", iiprop="url")["query"]["pages"]
    info = pages[0].get("imageinfo") if pages else None
    if not info:
        raise RuntimeError(f"no scan file found for {index_title}")
    return info[0]["url"]


QUALITY = re.compile(r'<pagequality\s+level="(\d)"')


def wikisource_pages(wiki: str, index_title: str) -> list[dict]:
    listing = api(wiki, action="query", list="proofreadpagesinindex", prppiititle=index_title,
                  prppiiprop="ids|title|formattedpagenumber")["query"]["proofreadpagesinindex"]
    pages = []
    for start in range(0, len(listing), 50):
        batch = listing[start:start + 50]
        ids = "|".join(str(p["pageid"]) for p in batch if p.get("pageid"))
        if not ids:
            continue
        got = api(wiki, action="query", pageids=ids, prop="revisions", rvprop="content|ids", rvslots="main")
        content = {p["pageid"]: p for p in got["query"]["pages"]}
        for p in batch:
            rev = content.get(p.get("pageid"), {}).get("revisions")
            if not rev:
                continue
            text = rev[0]["slots"]["main"]["content"]
            m = QUALITY.search(text)
            pages.append({"n": p["pageoffset"], "label": p.get("formattedPageNumber", ""), "title": p["title"],
                          "revid": rev[0]["revid"], "quality": int(m.group(1)) if m else None, "wikitext": text})
    return pages


def get_wikisource(row: dict) -> Path:
    wiki, index_title = wikisource_index(row)
    book = DATA / "wikisource" / wiki / slug(index_title.split(":", 1)[1])
    if (book / "meta.json").exists():
        return book
    url = wikisource_scan_url(wiki, index_title, row)
    ext = Path(urllib.parse.urlsplit(url).path).suffix.lower() or ".bin"
    scan = book / f"scan{ext}"
    if not scan.exists():
        save(scan, fetch(url))
    pages = wikisource_pages(wiki, index_title)
    save(book / "pages.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages).encode())
    save(book / "meta.json", json.dumps({**row, "scan_file": scan.name, "transcribed_pages": len(pages)},
                                        ensure_ascii=False, indent=1).encode())
    return book


def dta_tei(book_id: str) -> bytes:
    if not DTA_ZIP.exists():
        log(f"downloading the DTA bulk transcriptions ({DTA_BULK.rsplit('/', 1)[1]}, about 600 MB)")
        stream_to(DTA_ZIP, DTA_BULK)
    with zipfile.ZipFile(DTA_ZIP) as z:
        names = [n for n in z.namelist() if Path(n).name.startswith(book_id + ".") and n.endswith(".xml")]
        if not names:
            raise RuntimeError(f"{book_id} not in the DTA bulk download")
        return z.read(sorted(names, key=len)[0])


FACS = re.compile(rb'<pb\b[^>]*\bfacs="#f(\d+)"')


def get_dta(row: dict) -> Path:
    book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
    book = DATA / "dta" / book_id
    if (book / "meta.json").exists():
        return book
    tei = book / "tei.xml"
    if not tei.exists():
        save(tei, dta_tei(book_id))
    numbers = sorted({int(n) for n in FACS.findall(tei.read_bytes())})
    for n in numbers:
        image = book / "images" / f"{book_id}_{n:04d}_1600px.jpg"
        if not image.exists():
            save(image, fetch(DTA_IMAGE.format(id=book_id, n=n)))
    save(book / "meta.json", json.dumps({**row, "images": len(numbers)}, ensure_ascii=False, indent=1).encode())
    return book


def get_heocr(row: dict) -> Path:
    book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
    book = DATA / "heocr" / book_id
    if (book / "meta.json").exists():
        return book
    if not (book / "scan.pdf").exists():
        save(book / "scan.pdf", fetch(row["scan_url"]))
    save(book / "meta.json", json.dumps(row, ensure_ascii=False, indent=1).encode())
    return book


GETTERS = {"wikisource": get_wikisource, "dta": get_dta, "heocr": get_heocr}


def ordered(rows: list[dict]) -> list[dict]:
    """Dev, then test, then train; within a split, take one book per stratum in turn."""
    out = []
    for split in sorted({r["split"] for r in rows}, key=lambda s: SPLIT_ORDER.get(s, 9)):
        by_stratum: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if r["split"] == split:
                by_stratum[r["stratum"]].append(r)
        queues = [by_stratum[k] for k in sorted(by_stratum)]
        while any(queues):
            for q in queues:
                if q:
                    out.append(q.pop(0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--split", choices=sorted(SPLIT_ORDER))
    ap.add_argument("--source", choices=sorted(GETTERS))
    ap.add_argument("--limit", type=int, default=0, help="stop after this many books (0 = all)")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(LIST.open()) if r["source"] in GETTERS]
    rows = [r for r in rows if (not args.split or r["split"] == args.split)
            and (not args.source or r["source"] == args.source)]
    rows = ordered(rows)[:args.limit or None]
    failed = 0
    for i, row in enumerate(rows, 1):
        log(f"[{i}/{len(rows)}] {row['split']} {row['stratum']} {row['title'][:60]}")
        try:
            book = GETTERS[row["source"]](row)
            log(f"  ok -> {book.relative_to(HERE)}")
        except Exception as e:  # one bad book must not stop the run; failures are listed at the end
            failed += 1
            log(f"  FAILED: {e}")
    log(f"done: {len(rows) - failed} ok, {failed} failed")


if __name__ == "__main__":
    main()
