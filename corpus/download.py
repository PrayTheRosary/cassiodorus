"""Download the approved milestone-1 books: scans plus their gold transcriptions.

Layout under corpus/data/ (git-ignored):
  wikisource/<lang>/<slug>/scan.<ext>     the scan file as Commons holds it (PDF or DjVu)
  wikisource/<lang>/<slug>/pages.jsonl    one line per transcribed page: number, label, quality, raw wikitext
  dta/<id>/tei.xml                        DTA TEI transcription (from the public bulk download)
  dta/<id>/images/<id>_NNNN_1600px.jpg    DTA page facsimiles (1600 px is the largest DTA serves)
  ia/<item>/<item>_jp2.zip                Internet Archive scan that takes the place of a DTA book's images, where the
                                          list names one in scan_url (scans.csv says why, and which leaf is which page)
  heocr/<id>/scan.pdf                     Internet Archive scan (aligned gold lines come from the HeOCR dataset)
  <book dir>/meta.json                    the milestone1.csv row, written last: a book with meta.json is complete
  wikisource/.../gold/NNNN.html           dev and test books only: a sample of proofread pages as the wiki
                                          renders them (header, body, footer), for scoring

Notation design-check books (IMSLP, GregoBase) are left for their later milestone.
Order: dev split first (used for the first tests), then test, then train; strata interleaved within each split.
Resumable: finished books are skipped, partial files are re-fetched. Stdlib only.
Run with: python3 -I corpus/download.py [--split dev] [--limit N] [--source wikisource] [--gold-only]
          [--list samples-latin.csv]   (another book list in corpus/, same columns as milestone1.csv)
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
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LIST = HERE / "milestone1.csv"
USER_AGENT = "cassiodorus-corpus/0.1 (OCR research corpus of public-domain books; python-urllib)"
DTA_BULK = "https://www.deutschestextarchiv.de/media/download/dta_komplett_2026-02-10.zip"
DTA_ZIP = HERE / "sources" / "dta" / "dta_komplett_2026-02-10.zip"
ARCHIVE = "https://archive.org/details/"
DTA_IMAGE = "https://www.deutschestextarchiv.de/media/images/{id}/{id}_{n:04d}_1600px.jpg"
MIN_INTERVAL = {"api": 2.0, "file": 0.5, "image": 3.0}  # seconds between requests of each kind
# ("image": Wikisource page images, many small files from Wikimedia's upload server)
SPLIT_ORDER = {"dev": 0, "test": 1, "train": 2}
_last: dict[str, float] = defaultdict(float)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, file=sys.stderr, flush=True)


def fetch(url: str, kind: str = "file", data: bytes | None = None) -> bytes:
    for attempt in range(8):
        wait = _last[kind] + MIN_INTERVAL[kind] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[kind] = time.monotonic()
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise
            delay = max(int(e.headers.get("Retry-After") or 0), 30 * 2 ** attempt if e.code == 429 else 15 * (attempt + 1))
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


def api(wiki: str, post: dict | None = None, **params) -> dict:
    """GET with `params`; fields in `post` (long ones, like wikitext to render) go in a POST body."""
    params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
    url = f"https://{wiki}.wikisource.org/w/api.php?" + urllib.parse.urlencode(params)
    body = urllib.parse.urlencode(post).encode() if post else None
    for _ in range(6):
        data = json.loads(fetch(url, "api", body))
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


def wikisource_file_url(wiki: str, name: str) -> str:
    pages = api(wiki, action="query", titles="File:" + name, prop="imageinfo", iiprop="url")["query"]["pages"]
    info = pages[0].get("imageinfo") if pages else None
    if not info:
        raise RuntimeError(f"no scan file found for {name}")
    return info[0]["url"]


def wikisource_scan_url(wiki: str, index_title: str, row: dict) -> str:
    if row["scan_url"]:
        return row["scan_url"].split("?", 1)[0]
    return wikisource_file_url(wiki, index_title.split(":", 1)[1])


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


PAGE_IN_SCAN = re.compile(r"[^:]+:(.+\.(?:pdf|djvu))/0*([1-9]\d*)", re.I)


def pages_in_scan(pages: list[dict]) -> tuple[str, list[dict]]:
    """For an index not named after its scan: the PDF or DjVu that its pages' titles name ("Page:<file>/<number>")
    and the pages, numbered as in that file. Of several volumes, the one with the most pages. ("", []) when the
    pages are separate images."""
    found = [(m.group(1), {**p, "n": int(m.group(2))}) for p in pages if (m := PAGE_IN_SCAN.fullmatch(p["title"]))]
    if not found:
        return "", []
    name = Counter(name for name, _ in found).most_common(1)[0][0]
    return name, [p for of, p in found if of == name]


GOLD_SAMPLE = 12  # pages per dev/test book
TRAIN_IMAGES = 60  # pages fetched per train book when its scan is separate page images (they come slowly)
MIN_GOLD_CHARS = 300  # skip near-empty pages (blank, plates, half-titles)


def sample_pages(pages: list[dict], k: int = GOLD_SAMPLE) -> list[dict]:
    """Up to k proofread or validated pages with real text, evenly spread through the book."""
    usable = [p for p in pages if p["quality"] in (3, 4) and len(re.sub(r"<[^>]+>|\{\{[^}]*\}\}", "", p["wikitext"])) >= MIN_GOLD_CHARS]
    if len(usable) <= k:
        return usable
    step = len(usable) / k
    return [usable[int(step * i + step / 2)] for i in range(k)]


PAGE_PARTS = re.compile(r"^\s*<noinclude>(.*?)</noinclude>(.*)<noinclude>((?:(?!<noinclude>).)*?)</noinclude>\s*$", re.S)


def page_body(wikitext: str) -> str:
    """The body section of a Page: wikitext (between the header and footer <noinclude> sections)."""
    m = PAGE_PARTS.match(wikitext)
    if m:
        return m.group(2)
    return wikitext.split("</noinclude>", 1)[-1]


def get_wikisource_gold(book: Path, wiki: str) -> int:
    """Rendered gold for the sampled pages: the whole page, and its body section rendered alone."""
    pages = [json.loads(line) for line in (book / "pages.jsonl").open()]
    fetched = 0
    for p in sample_pages(pages):
        out = book / "gold" / f"{p['n']:04d}.html"
        if not out.exists():
            got = api(wiki, action="parse", page=p["title"], prop="text", disablelimitreport="1",
                      disableeditsection="1")
            save(out, got["parse"]["text"].encode())
            fetched += 1
        body = book / "gold" / f"{p['n']:04d}.body.html"
        if not body.exists():
            got = api(wiki, post={"text": page_body(p["wikitext"]), "title": p["title"]}, action="parse",
                      prop="text", contentmodel="wikitext", disablelimitreport="1", disableeditsection="1")
            save(body, got["parse"]["text"].encode())
            fetched += 1
    return fetched


def get_page_images(wiki: str, pages: list[dict], dest: Path) -> None:
    """For an index made of separate images: each Page:<name> shows File:<name>; saved as NNNN<ext>."""
    if not pages:
        raise RuntimeError("index has no pages")
    for start in range(0, len(pages), 50):
        batch = pages[start:start + 50]
        files = {"File:" + p["title"].split(":", 1)[1]: p["n"] for p in batch}
        got = api(wiki, action="query", titles="|".join(files), prop="imageinfo", iiprop="url")["query"]
        renamed = {r["to"]: r["from"] for r in got.get("normalized", [])}
        for info in got["pages"]:
            n = files.get(renamed.get(info["title"], info["title"]))
            if n is None or not info.get("imageinfo"):
                continue
            url = info["imageinfo"][0]["url"]
            image = dest / f"{n:04d}{Path(urllib.parse.urlsplit(url).path).suffix.lower()}"
            if not image.exists():
                save(image, fetch(url, "image"))
    if not dest.exists():
        raise RuntimeError("no page images found")


def get_wikisource(row: dict) -> Path:
    wiki, index_title = wikisource_index(row)
    book = DATA / "wikisource" / wiki / slug(index_title.split(":", 1)[1])
    if (book / "meta.json").exists():
        if row["split"] in ("dev", "test"):  # books fetched before gold was: fill it in (existing files are kept)
            get_wikisource_gold(book, wiki)
        return book
    pages = wikisource_pages(wiki, index_title)
    try:
        url = wikisource_scan_url(wiki, index_title, row)
    except RuntimeError:  # the index is not named after a scan file
        name, in_scan = pages_in_scan(pages)
        url = wikisource_file_url(wiki, name) if name else ""
        pages = in_scan or pages
    if not url:  # an index of separate page images, one file per Page: only the pages used
        scan = book / "images"
        wanted = sample_pages(pages) if row["split"] in ("dev", "test") else sample_pages(pages, TRAIN_IMAGES)
        get_page_images(wiki, wanted, scan)
    else:
        ext = Path(urllib.parse.urlsplit(url).path).suffix.lower() or ".bin"
        scan = book / f"scan{ext}"
        if not scan.exists():
            save(scan, fetch(url))
    save(book / "pages.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages).encode())
    if row["split"] in ("dev", "test"):
        get_wikisource_gold(book, wiki)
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


def even_sample(items: list[int], k: int) -> list[int]:
    if not k or len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(step * i + step / 2)] for i in range(k)]


def get_archive_scan(item: str) -> Path:
    """The page images of an Internet Archive item, in one file, and its record (which states the rights)."""
    scan = DATA / "ia" / item
    if not (scan / "metadata.json").exists():
        save(scan / "metadata.json", fetch(f"https://archive.org/metadata/{item}"))
    packed = scan / f"{item}_jp2.zip"
    if not packed.exists():
        log(f"  downloading {packed.name} from the Internet Archive")
        stream_to(packed, f"https://archive.org/download/{item}/{packed.name}")
    return scan


def get_dta(row: dict, sample: int = 0) -> Path:
    """The TEI and page images; with sample, only that many evenly spread pages and no meta.json, so a
    later full run completes the book."""
    book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
    book = DATA / "dta" / book_id
    if row["scan_url"].startswith(ARCHIVE):  # the transcription only; the images come from another scan
        if not (book / "tei.xml").exists():
            save(book / "tei.xml", dta_tei(book_id))
        return get_archive_scan(row["scan_url"].removeprefix(ARCHIVE).strip("/"))
    if (book / "meta.json").exists():
        return book
    tei = book / "tei.xml"
    if not tei.exists():
        save(tei, dta_tei(book_id))
    numbers = sorted({int(n) for n in FACS.findall(tei.read_bytes())})
    for n in even_sample(numbers, sample):
        image = book / "images" / f"{book_id}_{n:04d}_1600px.jpg"
        if not image.exists():
            save(image, fetch(DTA_IMAGE.format(id=book_id, n=n)))
    if sample:
        return book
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
    ap.add_argument("--sample", type=int, default=0,
                    help="DTA: fetch only this many evenly spread pages per book (training lines need no more)")
    ap.add_argument("--gold-only", action="store_true",
                    help="only fetch rendered gold pages for downloaded dev/test Wikisource books")
    ap.add_argument("--list", default=LIST.name, help="book list in corpus/ (default: milestone1.csv)")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader((HERE / args.list).open()) if r["source"] in GETTERS]
    rows = [r for r in rows if (not args.split or r["split"] == args.split)
            and (not args.source or r["source"] == args.source)]
    rows = ordered(rows)[:args.limit or None]
    if args.gold_only:
        for row in rows:
            if row["source"] != "wikisource" or row["split"] not in ("dev", "test"):
                continue
            wiki, index_title = wikisource_index(row)
            book = DATA / "wikisource" / wiki / slug(index_title.split(":", 1)[1])
            if (book / "meta.json").exists():
                try:
                    n = get_wikisource_gold(book, wiki)
                    log(f"gold {wiki} {book.name[:50]}: {n} new pages")
                except Exception as e:  # keep going; a rerun retries
                    log(f"gold FAILED {book.name[:50]}: {e}")
        return
    failed = 0
    for i, row in enumerate(rows, 1):
        log(f"[{i}/{len(rows)}] {row['split']} {row['stratum']} {row['title'][:60]}")
        try:
            book = get_dta(row, args.sample) if row["source"] == "dta" else GETTERS[row["source"]](row)
            log(f"  ok -> {book.relative_to(HERE)}")
        except Exception as e:  # one bad book must not stop the run; failures are listed at the end
            failed += 1
            log(f"  FAILED: {e}")
    log(f"done: {len(rows) - failed} ok, {failed} failed")


if __name__ == "__main__":
    main()
