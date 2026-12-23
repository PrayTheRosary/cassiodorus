"""Build a catalog of gold-standard candidate books from Wikisource.

Wikisource "Index" pages pair a scanned book (DjVu/PDF on Commons) with
page-by-page transcriptions that volunteers proofread (quality 3) and then
validate (quality 4, checked by a second person). Those books are our gold
standard: page images aligned with verified text.

This script only reads catalog metadata; it downloads no scans.

Usage:  python3 corpus/wikisource_catalog.py [--wikis en,fr,...] [--out corpus/catalog]
Stdlib only. Responses are cached on disk, so an interrupted run resumes cheaply.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "cassiodorus-catalog/0.1 (research corpus builder; python-urllib)"
MIN_REQUEST_INTERVAL_SECONDS = 2.0  # seconds between live requests, shared across all wikis
MIN_PRINT_YEAR, MAX_PRINT_YEAR = 1850, 1930  # 1930 = latest US public-domain publication year in 2026

# Per wiki: (script, status categories). "V" = validated (gold), "P" = proofread once (gold-B).
# Wikis with no status categories are handled by counting page quality levels directly.
WIKI_SETTINGS: dict[str, dict] = {
    "en": {"script": "Latn", "V": ["Category:Index Validated"], "P": ["Category:Index Proofread"]},
    "fr": {"script": "Latn", "V": ["Catégorie:Livres terminés"], "P": ["Catégorie:Livres à valider"]},
    "de": {"script": "Latn", "V": ["Kategorie:Fertig"], "P": ["Kategorie:Korrigiert"]},
    "it": {"script": "Latn", "V": ["Categoria:Pagine indice SAL 100%"], "P": ["Categoria:Pagine indice SAL 75%"]},
    "es": {"script": "Latn", "V": ["Categoría:Índices validados"], "P": ["Categoría:Índices corregidos"]},
    "pt": {"script": "Latn", "V": ["Categoria:Originais validados"], "P": ["Categoria:Originais revistos"]},
    "ca": {"script": "Latn", "V": ["Categoria:Llibres validats"], "P": ["Categoria:Llibres revisats"]},
    "pl": {"script": "Latn", "V": ["Kategoria:Ukończone projekty proofread (indeksy)"], "P": ["Kategoria:Projekty proofread do uwierzytelnienia"]},
    "cs": {"script": "Latn", "V": ["Kategorie:Index:Zkontrolováno"], "P": []},
    "sv": {"script": "Latn", "V": ["Kategori:Validerade index"], "P": ["Kategori:Korrekturlästa index"]},
    "da": {"script": "Latn", "V": ["Kategori:Indeks valideret"], "P": ["Kategori:Indeks korrekturlæst"]},
    "nl": {"script": "Latn", "V": ["Categorie:Wikisource:Gecontroleerd"], "P": ["Categorie:Wikisource:Proefgelezen"]},
    "hu": {"script": "Latn", "V": [], "P": []},
    "ro": {"script": "Latn", "V": ["Categorie:Index validat"], "P": ["Categorie:Index verificat"]},
    "vi": {"script": "Latn", "V": ["Thể loại:Sách đã được phê chuẩn"], "P": ["Thể loại:Sách đã được hiệu đính"]},
    "la": {"script": "Latn", "V": [], "P": []},
    "el": {"script": "Grek", "V": ["Κατηγορία:Μεταγραφές που έχουν εγκριθεί"], "P": ["Κατηγορία:Μεταγραφές που έχουν ελεγχθεί"]},
    "ru": {"script": "Cyrl", "V": ["Категория:Индекс - Закончено"], "P": ["Категория:Индекс - Нужно проверить"]},
    "uk": {"script": "Cyrl", "V": ["Категорія:Індекс - Перевірено"], "P": ["Категорія:Індекс - Вичитано"]},
    "he": {"script": "Hebr", "V": [], "P": []},
}

# Wikis without status categories get every Index page enumerated, which is slow
# on large wikis; cap how many we inspect there.
MAX_INSPECTED_INDEXES = 6000

YEAR_FIELD_PATTERN = re.compile(
    r"^(year|année|annee|jahr|anno|año|ano|any|rok|år|aar|jaar|év|annus|anul|an|năm|năm xuất bản|έτος|год|рік|שנה|date|datum|data|fecha|dátum)$",
    re.I,
)
TITLE_FIELD_PATTERN = re.compile(
    r"^(title|titre|titel|titolo|título|titol|tytuł|název|cím|titulus|titlu|tựa đề|tên|τίτλος|название|назва|כותרת|שם)$",
    re.I,
)
AUTHOR_FIELD_PATTERN = re.compile(
    r"^(author|auteur|autor|autore|autorka|författare|forfatter|auteur|szerző|auctor|tác giả|συγγραφέας|автор|מחבר)$",
    re.I,
)


CATALOG_COLUMNS = ["source", "wiki", "script", "tier", "year", "title", "author", "pages", "bytes", "mime",
                   "index", "url", "scan_url", "categories"]


class WikiApi:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0

    def get(self, wiki: str, **params) -> dict:
        # maxlag is etiquette for bots that write; Wikidata's lag often exceeds it, and we only read there
        params = {"format": "json", "formatversion": "2", **({} if wiki == "wikidata" else {"maxlag": "5"}), **params}
        host = "www.wikidata.org" if wiki == "wikidata" else f"{wiki}.wikisource.org"
        url = f"https://{host}/w/api.php?" + urllib.parse.urlencode(params)
        url_hash = hashlib.sha256(url.encode()).hexdigest()
        cache_file = self.cache_dir / url_hash[:2] / f"{url_hash}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text())
        for attempt in range(8):
            wait = self._last + MIN_REQUEST_INTERVAL_SECONDS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = json.loads(response.read())
            except urllib.error.HTTPError as error:
                if error.code == 414:
                    raise RuntimeError(f"URL too long ({len(url)} chars)") from error
                delay = int(error.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
                log(f"  HTTP {error.code} on {wiki}; sleeping {delay}s")
                time.sleep(delay)
                continue
            except (urllib.error.URLError, TimeoutError) as error:
                log(f"  network error {error}; retrying")
                time.sleep(10 * (attempt + 1))
                continue
            if data.get("error", {}).get("code") == "maxlag":
                time.sleep(10)
                continue
            if "error" in data:
                raise RuntimeError(f"{wiki}: {data['error']}")
            cache_file.parent.mkdir(exist_ok=True)
            cache_file.write_text(json.dumps(data))
            return data
        raise RuntimeError(f"giving up on {url}")

    def iterate(self, wiki: str, **params):
        """Follow API continuation."""
        continuation: dict = {}
        while True:
            data = self.get(wiki, **params, **continuation)
            yield data
            if "continue" not in data:
                return
            continuation = data["continue"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikis", default=",".join(WIKI_SETTINGS))
    parser.add_argument("--out", default=str(Path(__file__).parent / "catalog"))
    args = parser.parse_args()
    catalog_dir = Path(args.out)
    catalog_dir.mkdir(parents=True, exist_ok=True)
    api = WikiApi(Path(__file__).parent / ".cache" / "wikisource")
    for wiki in args.wikis.split(","):
        path = catalog_dir / f"wikisource-{wiki}.csv"
        try:
            rows = catalog_wiki(api, wiki, WIKI_SETTINGS[wiki])
        except Exception as error:  # keep going with the other wikis
            log(f"{wiki}: FAILED: {error}")
            continue
        rows.sort(key=lambda r: (r["tier"] != "gold", r["year"]))
        with path.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CATALOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def catalog_wiki(api: WikiApi, wiki: str, settings: dict) -> list[dict]:
    namespace = find_index_namespace(api, wiki)
    tier_by_index: dict[str, str] = {}
    for tier, key in (("gold-B", "P"), ("gold", "V")):  # V overwrites P
        for category in settings[key]:
            members = list_category_members(api, wiki, category, namespace)
            log(f"{wiki}: {category} -> {len(members)}")
            for index_title in members:
                tier_by_index[index_title] = tier
    is_uncategorized = not tier_by_index
    titles = (list(tier_by_index) if not is_uncategorized else list_all_indexes(api, wiki, namespace,
                                                                                MAX_INSPECTED_INDEXES))
    if is_uncategorized:
        log(f"{wiki}: no status categories; inspecting {len(titles)} index pages directly")

    index_pages = fetch_index_pages(api, wiki, titles)
    qid_by_index = {}
    for index_title, index_page in index_pages.items():
        q = next((v for k, v in index_page["fields"].items() if k.lower() in ("wikidata_item", "wikidata")
                  and re.fullmatch(r"Q\d+", v)), "")
        if q and find_year(index_page["fields"]) is None:
            qid_by_index[index_title] = q
    wikidata_entries = fetch_wikidata_metadata(api, sorted(set(qid_by_index.values()))) if qid_by_index else {}
    rows = []
    for index_title, index_page in index_pages.items():
        year = find_year(index_page["fields"])
        wikidata_entry = wikidata_entries.get(qid_by_index.get(index_title, ""), {})
        if year is None:
            year = wikidata_entry.get("year")
        if year is None or not (MIN_PRINT_YEAR <= year <= MAX_PRINT_YEAR):
            continue
        tier = tier_by_index.get(index_title, "")
        if is_uncategorized:
            q = count_page_qualities(api, wiki, index_title)
            text_page_count = sum(n for lvl, n in q.items() if lvl != 0)  # 0 = page without text
            if not text_page_count:
                continue
            if q.get(4, 0) == text_page_count:
                tier = "gold"
            elif q.get(4, 0) + q.get(3, 0) == text_page_count:
                tier = "gold-B"
            else:
                continue
        rows.append({
            "source": "wikisource", "wiki": wiki, "script": settings["script"], "tier": tier, "year": year,
            "title": clean_text(find_field(index_page["fields"], TITLE_FIELD_PATTERN)) or wikidata_entry.get("label")
            or index_title.split(":", 1)[1],
            "author": clean_text(find_field(index_page["fields"], AUTHOR_FIELD_PATTERN)),
            "index": index_title,
            "url": f"https://{wiki}.wikisource.org/wiki/" + urllib.parse.quote(index_title.replace(" ", "_")),
            "categories": "; ".join(index_page["categories"])[:300],
        })
    scan_info = fetch_file_info(api, wiki, [r["index"] for r in rows])
    for row in rows:
        row.update(scan_info.get(row["index"], {"mime": "", "pages": "", "bytes": "", "scan_url": ""}))
    log(f"{wiki}: {len(rows)} books {MIN_PRINT_YEAR}-{MAX_PRINT_YEAR} "
        f"({sum(r['tier'] == 'gold' for r in rows)} gold, {sum(r['tier'] == 'gold-B' for r in rows)} gold-B)")
    return rows


def find_index_namespace(api: WikiApi, wiki: str) -> int:
    response = api.get(wiki, action="query", meta="proofreadinfo", piprop="namespaces")
    return response["query"]["proofreadnamespaces"]["index"]["id"]


def list_category_members(api: WikiApi, wiki: str, category: str, namespace: int) -> list[str]:
    titles = []
    for response in api.iterate(wiki, action="query", list="categorymembers", cmtitle=category, cmnamespace=namespace,
                                cmlimit="max"):
        titles += [m["title"] for m in response["query"]["categorymembers"]]
    return titles


def list_all_indexes(api: WikiApi, wiki: str, namespace: int, limit: int) -> list[str]:
    titles = []
    for response in api.iterate(wiki, action="query", list="allpages", apnamespace=namespace, aplimit="max"):
        titles += [p["title"] for p in response["query"]["allpages"]]
        if len(titles) >= limit:
            break
    return titles[:limit]


def fetch_index_pages(api: WikiApi, wiki: str, titles: list[str]) -> dict[str, dict]:
    index_pages = {}
    for batch in split_into_batches(titles):
        response = api.get(wiki, action="query", prop="revisions|categories", rvprop="content", rvslots="main",
                           cllimit="max", clshow="!hidden", titles="|".join(batch))
        for page in response["query"].get("pages", []):
            if "revisions" not in page:
                continue
            text = page["revisions"][0]["slots"]["main"]["content"]
            index_pages[page["title"]] = {
                "fields": parse_fields(text),
                "categories": [c["title"].split(":", 1)[1] for c in page.get("categories", [])],
            }
    return index_pages


def parse_fields(wikitext: str) -> dict[str, str]:
    """Pull |key=value pairs out of the Index page template (good enough for metadata)."""
    fields: dict[str, str] = {}
    for m in re.finditer(r"^\s*\|\s*([^=|\n]+?)\s*=(.*?)(?=^\s*\||^\s*\}\}|\Z)", wikitext, re.M | re.S):
        fields[m.group(1).strip()] = m.group(2).strip()
    return fields


def find_year(fields: dict[str, str]) -> int | None:
    year_text = find_field(fields, YEAR_FIELD_PATTERN)
    m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", year_text)
    return int(m.group(1)) if m else None


def find_field(fields: dict[str, str], pattern: re.Pattern) -> str:
    for key, value in fields.items():
        if pattern.match(key) and value:
            return value
    return ""


def fetch_wikidata_metadata(api: WikiApi, qids: list[str]) -> dict[str, dict]:
    """Publication year (P577) and label for items, for wikis that keep metadata on Wikidata."""
    metadata = {}
    for start in range(0, len(qids), 50):
        try:
            response = api.get("wikidata", action="wbgetentities", ids="|".join(qids[start : start + 50]),
                               props="claims|labels")
        except RuntimeError as error:  # Wikidata throttles harder; missing years just drop those books
            log(f"  wikidata lookup skipped: {error}")
            continue
        for qid, entity in response.get("entities", {}).items():
            year = None
            for claim in entity.get("claims", {}).get("P577", []):
                published = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("time", "")
                if year_match := re.match(r"^\+(\d{4})", published):
                    year = int(year_match.group(1))
                    break
            labels = entity.get("labels", {})
            label = next(iter(labels.values()), {}).get("value", "") if labels else ""
            metadata[qid] = {"year": year, "label": label}
    return metadata


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def count_page_qualities(api: WikiApi, wiki: str, index_title: str) -> dict[int, int]:
    counts: dict[int, int] = {}
    for response in api.iterate(wiki, action="query", generator="proofreadpagesinindex", gprppiititle=index_title,
                                prop="proofread"):
        for page in response.get("query", {}).get("pages", []):
            quality = page.get("proofread", {}).get("quality")
            if quality is not None:
                counts[quality] = counts.get(quality, 0) + 1
    return counts


def clean_text(text: str) -> str:
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}|<[^>]+>|'''?", "", text)
    return " ".join(text.split())[:200]


def fetch_file_info(api: WikiApi, wiki: str, index_titles: list[str]) -> dict[str, dict]:
    file_titles = {t: "File:" + t.split(":", 1)[1] for t in index_titles}
    info_by_index = {}
    index_by_file = {}
    for index_title, file_title in file_titles.items():
        index_by_file[file_title] = index_title
    queried_files = list(index_by_file)
    for batch in split_into_batches(queried_files):
        response = api.get(wiki, action="query", prop="imageinfo", iiprop="size|mime|url", titles="|".join(batch))
        original_titles = {n["to"]: n["from"] for n in response["query"].get("normalized", [])}
        for page in response["query"].get("pages", []):
            image_info = (page.get("imageinfo") or [{}])[0]
            title = original_titles.get(page["title"], page["title"])
            if title in index_by_file:
                info_by_index[index_by_file[title]] = {"mime": image_info.get("mime", ""),
                                                       "pages": image_info.get("pagecount", ""),
                                                       "bytes": image_info.get("size", ""),
                                                       "scan_url": image_info.get("url", "")}
    return info_by_index


def split_into_batches(titles: list[str], max_items: int = 50, max_encoded_length: int = 6000):
    """Batch titles for the API, keeping URLs short enough (non-Latin titles encode long)."""
    batch, batch_length = [], 0
    for title in titles:
        encoded_length = len(urllib.parse.quote(title)) + 3
        if batch and (len(batch) >= max_items or batch_length + encoded_length > max_encoded_length):
            yield batch
            batch, batch_length = [], 0
        batch.append(title)
        batch_length += encoded_length
    if batch:
        yield batch


if __name__ == "__main__":
    main()
