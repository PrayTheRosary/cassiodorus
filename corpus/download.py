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

CORPUS_DIR = Path(__file__).resolve().parent
DATA_DIR = CORPUS_DIR / "data"
DEFAULT_BOOK_LIST = CORPUS_DIR / "milestone1.csv"
USER_AGENT = "cassiodorus-corpus/0.1 (OCR research corpus of public-domain books; python-urllib)"
DTA_BULK_URL = "https://www.deutschestextarchiv.de/media/download/dta_komplett_2026-02-10.zip"
DTA_BULK_ZIP = CORPUS_DIR / "sources" / "dta" / "dta_komplett_2026-02-10.zip"
ARCHIVE_ITEM_URL = "https://archive.org/details/"
DTA_IMAGE_URL = "https://www.deutschestextarchiv.de/media/images/{id}/{id}_{n:04d}_1600px.jpg"
MIN_REQUEST_INTERVAL_SECONDS = {"api": 2.0, "file": 0.5, "image": 3.0}  # seconds between requests of each kind
# ("image": Wikisource page images, many small files from Wikimedia's upload server)
SPLIT_ORDER = {"dev": 0, "test": 1, "train": 2}
_last_request_times: dict[str, float] = defaultdict(float)


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S ") + message, file=sys.stderr, flush=True)


def fetch(url: str, kind: str = "file", data: bytes | None = None) -> bytes:
    for attempt in range(8):
        wait = _last_request_times[kind] + MIN_REQUEST_INTERVAL_SECONDS[kind] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request_times[kind] = time.monotonic()
        try:
            request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404, 410):
                raise
            delay = max(int(error.headers.get("Retry-After") or 0),
                        30 * 2 ** attempt if error.code == 429 else 15 * (attempt + 1))
            log(f"  HTTP {error.code}; sleeping {delay}s")
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            log(f"  network error {error}; retrying")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_file = path.with_name(path.name + ".part")
    partial_file.write_bytes(data)
    partial_file.replace(path)


def stream_to(path: Path, url: str) -> None:
    """Large single files (the DTA bulk zip): stream to disk instead of holding them in memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_file = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, partial_file.open("wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    partial_file.replace(path)


def call_api(wiki: str, post_fields: dict | None = None, **params) -> dict:
    """GET with `params`; fields in `post_fields` (long ones, like wikitext to render) go in a POST body."""
    params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
    url = f"https://{wiki}.wikisource.org/w/api.php?" + urllib.parse.urlencode(params)
    body = urllib.parse.urlencode(post_fields).encode() if post_fields else None
    for _ in range(6):
        data = json.loads(fetch(url, "api", body))
        if data.get("error", {}).get("code") == "maxlag":
            time.sleep(10)
            continue
        if "error" in data:
            raise RuntimeError(f"{wiki}: {data['error']}")
        return data
    raise RuntimeError(f"{wiki}: still lagged after retries")


def to_slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE).strip("_")[:120]


def parse_index_url(row: dict) -> tuple[str, str]:
    parts = urllib.parse.urlsplit(row["url"])
    wiki = parts.netloc.split(".")[0]
    title = urllib.parse.unquote(parts.path.split("/wiki/", 1)[1]).replace("_", " ")
    return wiki, title


def find_file_url(wiki: str, name: str) -> str:
    pages = call_api(wiki, action="query", titles="File:" + name, prop="imageinfo", iiprop="url")["query"]["pages"]
    info = pages[0].get("imageinfo") if pages else None
    if not info:
        raise RuntimeError(f"no scan file found for {name}")
    return info[0]["url"]


def find_scan_url(wiki: str, index_title: str, row: dict) -> str:
    if row["scan_url"]:
        return row["scan_url"].split("?", 1)[0]
    return find_file_url(wiki, index_title.split(":", 1)[1])


PAGE_QUALITY_PATTERN = re.compile(r'<pagequality\s+level="(\d)"')


def fetch_wikisource_pages(wiki: str, index_title: str) -> list[dict]:
    listing = call_api(wiki, action="query", list="proofreadpagesinindex", prppiititle=index_title,
                       prppiiprop="ids|title|formattedpagenumber")["query"]["proofreadpagesinindex"]
    pages = []
    for start in range(0, len(listing), 50):
        batch = listing[start:start + 50]
        ids = "|".join(str(p["pageid"]) for p in batch if p.get("pageid"))
        if not ids:
            continue
        response = call_api(wiki, action="query", pageids=ids, prop="revisions", rvprop="content|ids", rvslots="main")
        pages_by_id = {p["pageid"]: p for p in response["query"]["pages"]}
        for page in batch:
            revisions = pages_by_id.get(page.get("pageid"), {}).get("revisions")
            if not revisions:
                continue
            text = revisions[0]["slots"]["main"]["content"]
            quality_match = PAGE_QUALITY_PATTERN.search(text)
            pages.append({"n": page["pageoffset"], "label": page.get("formattedPageNumber", ""), "title": page["title"],
                          "revid": revisions[0]["revid"], "quality": int(quality_match.group(1))
                          if quality_match else None, "wikitext": text})
    return pages


SCAN_PAGE_TITLE_PATTERN = re.compile(r"[^:]+:(.+\.(?:pdf|djvu))/0*([1-9]\d*)", re.I)


def match_pages_to_scan(pages: list[dict]) -> tuple[str, list[dict]]:
    """For an index not named after its scan: the PDF or DjVu that its pages' titles name ("Page:<file>/<number>")
    and the pages, numbered as in that file. Of several volumes, the one with the most pages. ("", []) when the
    pages are separate images."""
    named_pages = [(m.group(1), {**p, "n": int(m.group(2))})
                   for p in pages if (m := SCAN_PAGE_TITLE_PATTERN.fullmatch(p["title"]))]
    if not named_pages:
        return "", []
    scan_name = Counter(name for name, _ in named_pages).most_common(1)[0][0]
    return scan_name, [p for of, p in named_pages if of == scan_name]


GOLD_PAGES_PER_BOOK = 12  # pages per dev/test book
TRAIN_IMAGES_PER_BOOK = 60  # pages fetched per train book when its scan is separate page images (they come slowly)
MIN_GOLD_CHARS = 300  # skip near-empty pages (blank, plates, half-titles)


def sample_pages(pages: list[dict], sample_size: int = GOLD_PAGES_PER_BOOK) -> list[dict]:
    """Up to k proofread or validated pages with real text, evenly spread through the book."""
    usable = [p for p in pages if p["quality"] in (3, 4) and len(re.sub(r"<[^>]+>|\{\{[^}]*\}\}", "", p["wikitext"])) >= MIN_GOLD_CHARS]
    if len(usable) <= sample_size:
        return usable
    step = len(usable) / sample_size
    return [usable[int(step * i + step / 2)] for i in range(sample_size)]


PAGE_SECTIONS_PATTERN = re.compile(
    r"^\s*<noinclude>(.*?)</noinclude>(.*)<noinclude>((?:(?!<noinclude>).)*?)</noinclude>\s*$", re.S
)


def extract_page_body(wikitext: str) -> str:
    """The body section of a Page: wikitext (between the header and footer <noinclude> sections)."""
    sections = PAGE_SECTIONS_PATTERN.match(wikitext)
    if sections:
        return sections.group(2)
    return wikitext.split("</noinclude>", 1)[-1]


def get_wikisource_gold(book_dir: Path, wiki: str) -> int:
    """Rendered gold for the sampled pages: the whole page, and its body section rendered alone."""
    pages = [json.loads(line) for line in (book_dir / "pages.jsonl").open()]
    fetched = 0
    for page in sample_pages(pages):
        page_file = book_dir / "gold" / f"{page['n']:04d}.html"
        if not page_file.exists():
            response = call_api(wiki, action="parse", page=page["title"], prop="text", disablelimitreport="1",
                                disableeditsection="1")
            save(page_file, response["parse"]["text"].encode())
            fetched += 1
        body_file = book_dir / "gold" / f"{page['n']:04d}.body.html"
        if not body_file.exists():
            response = call_api(wiki, post_fields={"text": extract_page_body(page["wikitext"]), "title": page["title"]},
                                action="parse", prop="text", contentmodel="wikitext", disablelimitreport="1",
                                disableeditsection="1")
            save(body_file, response["parse"]["text"].encode())
            fetched += 1
    return fetched


def get_page_images(wiki: str, pages: list[dict], image_dir: Path) -> None:
    """For an index made of separate images: each Page:<name> shows File:<name>; saved as NNNN<ext>."""
    if not pages:
        raise RuntimeError("index has no pages")
    for start in range(0, len(pages), 50):
        batch = pages[start:start + 50]
        page_numbers = {"File:" + p["title"].split(":", 1)[1]: p["n"] for p in batch}
        response = call_api(wiki, action="query", titles="|".join(page_numbers), prop="imageinfo",
                            iiprop="url")["query"]
        original_titles = {r["to"]: r["from"] for r in response.get("normalized", [])}
        for info in response["pages"]:
            page_number = page_numbers.get(original_titles.get(info["title"], info["title"]))
            if page_number is None or not info.get("imageinfo"):
                continue
            url = info["imageinfo"][0]["url"]
            image_file = image_dir / f"{page_number:04d}{Path(urllib.parse.urlsplit(url).path).suffix.lower()}"
            if not image_file.exists():
                save(image_file, fetch(url, "image"))
    if not image_dir.exists():
        raise RuntimeError("no page images found")


def get_wikisource_book(row: dict) -> Path:
    wiki, index_title = parse_index_url(row)
    book_dir = DATA_DIR / "wikisource" / wiki / to_slug(index_title.split(":", 1)[1])
    if (book_dir / "meta.json").exists():
        if row["split"] in ("dev", "test"):  # books fetched before gold was: fill it in (existing files are kept)
            get_wikisource_gold(book_dir, wiki)
        return book_dir
    pages = fetch_wikisource_pages(wiki, index_title)
    try:
        url = find_scan_url(wiki, index_title, row)
    except RuntimeError:  # the index is not named after a scan file
        scan_name, scan_pages = match_pages_to_scan(pages)
        url = find_file_url(wiki, scan_name) if scan_name else ""
        pages = scan_pages or pages
    if not url:  # an index of separate page images, one file per Page: only the pages used
        scan = book_dir / "images"
        sampled_pages = (sample_pages(pages) if row["split"] in ("dev",
                                                                 "test") else sample_pages(pages,
                                                                                           TRAIN_IMAGES_PER_BOOK))
        get_page_images(wiki, sampled_pages, scan)
    else:
        suffix = Path(urllib.parse.urlsplit(url).path).suffix.lower() or ".bin"
        scan = book_dir / f"scan{suffix}"
        if not scan.exists():
            save(scan, fetch(url))
    save(book_dir / "pages.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages).encode())
    if row["split"] in ("dev", "test"):
        get_wikisource_gold(book_dir, wiki)
    save(book_dir / "meta.json", json.dumps({**row, "scan_file": scan.name, "transcribed_pages": len(pages)},
                                            ensure_ascii=False, indent=1).encode())
    return book_dir


def read_dta_tei(book_id: str) -> bytes:
    if not DTA_BULK_ZIP.exists():
        log(f"downloading the DTA bulk transcriptions ({DTA_BULK_URL.rsplit('/', 1)[1]}, about 600 MB)")
        stream_to(DTA_BULK_ZIP, DTA_BULK_URL)
    with zipfile.ZipFile(DTA_BULK_ZIP) as archive:
        names = [n for n in archive.namelist() if Path(n).name.startswith(book_id + ".") and n.endswith(".xml")]
        if not names:
            raise RuntimeError(f"{book_id} not in the DTA bulk download")
        return archive.read(sorted(names, key=len)[0])


FACSIMILE_NUMBER_PATTERN = re.compile(rb'<pb\b[^>]*\bfacs="#f(\d+)"')


def sample_evenly(items: list[int], sample_size: int) -> list[int]:
    if not sample_size or len(items) <= sample_size:
        return items
    step = len(items) / sample_size
    return [items[int(step * i + step / 2)] for i in range(sample_size)]


def get_archive_scan(item: str) -> Path:
    """The page images of an Internet Archive item, in one file, and its record (which states the rights)."""
    scan_dir = DATA_DIR / "ia" / item
    if not (scan_dir / "metadata.json").exists():
        save(scan_dir / "metadata.json", fetch(f"https://archive.org/metadata/{item}"))
    image_zip = scan_dir / f"{item}_jp2.zip"
    if not image_zip.exists():
        log(f"  downloading {image_zip.name} from the Internet Archive")
        stream_to(image_zip, f"https://archive.org/download/{item}/{image_zip.name}")
    return scan_dir


def get_dta_book(row: dict, sample_size: int = 0) -> Path:
    """The TEI and page images; with sample, only that many evenly spread pages and no meta.json, so a
    later full run completes the book."""
    book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
    book_dir = DATA_DIR / "dta" / book_id
    if row["scan_url"].startswith(ARCHIVE_ITEM_URL):  # the transcription only; the images come from another scan
        if not (book_dir / "tei.xml").exists():
            save(book_dir / "tei.xml", read_dta_tei(book_id))
        return get_archive_scan(row["scan_url"].removeprefix(ARCHIVE_ITEM_URL).strip("/"))
    if (book_dir / "meta.json").exists():
        return book_dir
    tei_file = book_dir / "tei.xml"
    if not tei_file.exists():
        save(tei_file, read_dta_tei(book_id))
    page_numbers = sorted({int(n) for n in FACSIMILE_NUMBER_PATTERN.findall(tei_file.read_bytes())})
    for page_number in sample_evenly(page_numbers, sample_size):
        image_file = book_dir / "images" / f"{book_id}_{page_number:04d}_1600px.jpg"
        if not image_file.exists():
            save(image_file, fetch(DTA_IMAGE_URL.format(id=book_id, n=page_number)))
    if sample_size:
        return book_dir
    save(book_dir / "meta.json", json.dumps({**row, "images": len(page_numbers)}, ensure_ascii=False,
                                            indent=1).encode())
    return book_dir


def get_heocr_book(row: dict) -> Path:
    book_id = row["url"].rstrip("/").rsplit("/", 1)[1]
    book_dir = DATA_DIR / "heocr" / book_id
    if (book_dir / "meta.json").exists():
        return book_dir
    if not (book_dir / "scan.pdf").exists():
        save(book_dir / "scan.pdf", fetch(row["scan_url"]))
    save(book_dir / "meta.json", json.dumps(row, ensure_ascii=False, indent=1).encode())
    return book_dir


BOOK_GETTERS = {"wikisource": get_wikisource_book, "dta": get_dta_book, "heocr": get_heocr_book}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--split", choices=sorted(SPLIT_ORDER))
    parser.add_argument("--source", choices=sorted(BOOK_GETTERS))
    parser.add_argument("--limit", type=int, default=0, help="stop after this many books (0 = all)")
    parser.add_argument("--sample", type=int, default=0,
                        help="DTA: fetch only this many evenly spread pages per book (training lines need no more)")
    parser.add_argument("--gold-only", action="store_true",
                        help="only fetch rendered gold pages for downloaded dev/test Wikisource books")
    parser.add_argument("--list", default=DEFAULT_BOOK_LIST.name, help="book list in corpus/ (default: milestone1.csv)")
    args = parser.parse_args()
    rows = [r for r in csv.DictReader((CORPUS_DIR / args.list).open()) if r["source"] in BOOK_GETTERS]
    rows = [r for r in rows if (not args.split or r["split"] == args.split)
            and (not args.source or r["source"] == args.source)]
    rows = order_books(rows)[:args.limit or None]
    if args.gold_only:
        for row in rows:
            if row["source"] != "wikisource" or row["split"] not in ("dev", "test"):
                continue
            wiki, index_title = parse_index_url(row)
            book_dir = DATA_DIR / "wikisource" / wiki / to_slug(index_title.split(":", 1)[1])
            if (book_dir / "meta.json").exists():
                try:
                    new_pages = get_wikisource_gold(book_dir, wiki)
                    log(f"gold {wiki} {book_dir.name[:50]}: {new_pages} new pages")
                except Exception as error:  # keep going; a rerun retries
                    log(f"gold FAILED {book_dir.name[:50]}: {error}")
        return
    failed = 0
    for book_number, row in enumerate(rows, 1):
        log(f"[{book_number}/{len(rows)}] {row['split']} {row['stratum']} {row['title'][:60]}")
        try:
            book_dir = get_dta_book(row, args.sample) if row["source"] == "dta" else BOOK_GETTERS[row["source"]](row)
            log(f"  ok -> {book_dir.relative_to(CORPUS_DIR)}")
        except Exception as error:  # one bad book must not stop the run; failures are listed at the end
            failed += 1
            log(f"  FAILED: {error}")
    log(f"done: {len(rows) - failed} ok, {failed} failed")


def order_books(rows: list[dict]) -> list[dict]:
    """Dev, then test, then train; within a split, take one book per stratum in turn."""
    ordered_rows = []
    for split in sorted({r["split"] for r in rows}, key=lambda s: SPLIT_ORDER.get(s, 9)):
        by_stratum: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row["split"] == split:
                by_stratum[row["stratum"]].append(row)
        queues = [by_stratum[k] for k in sorted(by_stratum)]
        while any(queues):
            for queue in queues:
                if queue:
                    ordered_rows.append(queue.pop(0))
    return ordered_rows


if __name__ == "__main__":
    main()
