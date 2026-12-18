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
MIN_INTERVAL = 2.0  # seconds between live requests, shared across all wikis
YEAR_MIN, YEAR_MAX = 1850, 1930  # 1930 = latest US public-domain publication year in 2026

# Per wiki: (script, status categories). "V" = validated (gold), "P" = proofread once (gold-B).
# Wikis with no status categories are handled by counting page quality levels directly.
WIKIS: dict[str, dict] = {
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
GENERIC_LIMIT = 6000

YEAR_KEYS = re.compile(r"^(year|année|annee|jahr|anno|año|ano|any|rok|år|aar|jaar|év|annus|anul|an|năm|năm xuất bản|έτος|год|рік|שנה|date|datum|data|fecha|dátum)$", re.I)
TITLE_KEYS = re.compile(r"^(title|titre|titel|titolo|título|titol|tytuł|název|cím|titulus|titlu|tựa đề|tên|τίτλος|название|назва|כותרת|שם)$", re.I)
AUTHOR_KEYS = re.compile(r"^(author|auteur|autor|autore|autorka|författare|forfatter|auteur|szerző|auctor|tác giả|συγγραφέας|автор|מחבר)$", re.I)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Api:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0

    def get(self, wiki: str, **params) -> dict:
        # maxlag is etiquette for bots that write; Wikidata's lag often exceeds it, and we only read there
        params = {"format": "json", "formatversion": "2", **({} if wiki == "wikidata" else {"maxlag": "5"}), **params}
        host = "www.wikidata.org" if wiki == "wikidata" else f"{wiki}.wikisource.org"
        url = f"https://{host}/w/api.php?" + urllib.parse.urlencode(params)
        key = hashlib.sha256(url.encode()).hexdigest()
        cached = self.cache_dir / key[:2] / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text())
        for attempt in range(8):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code == 414:
                    raise RuntimeError(f"URL too long ({len(url)} chars)") from e
                delay = int(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
                log(f"  HTTP {e.code} on {wiki}; sleeping {delay}s")
                time.sleep(delay)
                continue
            except (urllib.error.URLError, TimeoutError) as e:
                log(f"  network error {e}; retrying")
                time.sleep(10 * (attempt + 1))
                continue
            if data.get("error", {}).get("code") == "maxlag":
                time.sleep(10)
                continue
            if "error" in data:
                raise RuntimeError(f"{wiki}: {data['error']}")
            cached.parent.mkdir(exist_ok=True)
            cached.write_text(json.dumps(data))
            return data
        raise RuntimeError(f"giving up on {url}")

    def iterate(self, wiki: str, **params):
        """Follow API continuation."""
        cont: dict = {}
        while True:
            data = self.get(wiki, **params, **cont)
            yield data
            if "continue" not in data:
                return
            cont = data["continue"]


def index_ns(api: Api, wiki: str) -> int:
    d = api.get(wiki, action="query", meta="proofreadinfo", piprop="namespaces")
    return d["query"]["proofreadnamespaces"]["index"]["id"]


def category_members(api: Api, wiki: str, cat: str, ns: int) -> list[str]:
    out = []
    for d in api.iterate(wiki, action="query", list="categorymembers", cmtitle=cat, cmnamespace=ns, cmlimit="max"):
        out += [m["title"] for m in d["query"]["categorymembers"]]
    return out


def all_indexes(api: Api, wiki: str, ns: int, limit: int) -> list[str]:
    out = []
    for d in api.iterate(wiki, action="query", list="allpages", apnamespace=ns, aplimit="max"):
        out += [p["title"] for p in d["query"]["allpages"]]
        if len(out) >= limit:
            break
    return out[:limit]


def parse_fields(wikitext: str) -> dict[str, str]:
    """Pull |key=value pairs out of the Index page template (good enough for metadata)."""
    fields: dict[str, str] = {}
    for m in re.finditer(r"^\s*\|\s*([^=|\n]+?)\s*=(.*?)(?=^\s*\||^\s*\}\}|\Z)", wikitext, re.M | re.S):
        fields[m.group(1).strip()] = m.group(2).strip()
    return fields


def clean(text: str) -> str:
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}|<[^>]+>|'''?", "", text)
    return " ".join(text.split())[:200]


def pick(fields: dict[str, str], pattern: re.Pattern) -> str:
    for k, v in fields.items():
        if pattern.match(k) and v:
            return v
    return ""


def year_of(fields: dict[str, str]) -> int | None:
    raw = pick(fields, YEAR_KEYS)
    m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", raw)
    return int(m.group(1)) if m else None


def wikidata_meta(api: Api, qids: list[str]) -> dict[str, dict]:
    """Publication year (P577) and label for items, for wikis that keep metadata on Wikidata."""
    out = {}
    for i in range(0, len(qids), 50):
        try:
            d = api.get("wikidata", action="wbgetentities", ids="|".join(qids[i : i + 50]), props="claims|labels")
        except RuntimeError as e:  # Wikidata throttles harder; missing years just drop those books
            log(f"  wikidata lookup skipped: {e}")
            continue
        for qid, ent in d.get("entities", {}).items():
            year = None
            for claim in ent.get("claims", {}).get("P577", []):
                t = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("time", "")
                if m := re.match(r"^\+(\d{4})", t):
                    year = int(m.group(1))
                    break
            labels = ent.get("labels", {})
            label = next(iter(labels.values()), {}).get("value", "") if labels else ""
            out[qid] = {"year": year, "label": label}
    return out


def chunks(titles: list[str], max_items: int = 50, max_encoded: int = 6000):
    """Batch titles for the API, keeping URLs short enough (non-Latin titles encode long)."""
    batch, size = [], 0
    for t in titles:
        n = len(urllib.parse.quote(t)) + 3
        if batch and (len(batch) >= max_items or size + n > max_encoded):
            yield batch
            batch, size = [], 0
        batch.append(t)
        size += n
    if batch:
        yield batch


def fetch_index_pages(api: Api, wiki: str, titles: list[str]) -> dict[str, dict]:
    out = {}
    for batch in chunks(titles):
        d = api.get(wiki, action="query", prop="revisions|categories", rvprop="content", rvslots="main",
                    cllimit="max", clshow="!hidden", titles="|".join(batch))
        for p in d["query"].get("pages", []):
            if "revisions" not in p:
                continue
            text = p["revisions"][0]["slots"]["main"]["content"]
            out[p["title"]] = {
                "fields": parse_fields(text),
                "categories": [c["title"].split(":", 1)[1] for c in p.get("categories", [])],
            }
    return out


def page_quality(api: Api, wiki: str, index_title: str) -> dict[int, int]:
    counts: dict[int, int] = {}
    for d in api.iterate(wiki, action="query", generator="proofreadpagesinindex", gprppiititle=index_title, prop="proofread"):
        for p in d.get("query", {}).get("pages", []):
            q = p.get("proofread", {}).get("quality")
            if q is not None:
                counts[q] = counts.get(q, 0) + 1
    return counts


def file_info(api: Api, wiki: str, index_titles: list[str]) -> dict[str, dict]:
    files = {t: "File:" + t.split(":", 1)[1] for t in index_titles}
    out = {}
    inv = {}
    for t, f in files.items():
        inv[f] = t
    names = list(inv)
    for batch in chunks(names):
        d = api.get(wiki, action="query", prop="imageinfo", iiprop="size|mime|url", titles="|".join(batch))
        norm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
        for p in d["query"].get("pages", []):
            ii = (p.get("imageinfo") or [{}])[0]
            title = norm.get(p["title"], p["title"])
            if title in inv:
                out[inv[title]] = {"mime": ii.get("mime", ""), "pages": ii.get("pagecount", ""),
                                   "bytes": ii.get("size", ""), "scan_url": ii.get("url", "")}
    return out


def catalog_wiki(api: Api, wiki: str, conf: dict) -> list[dict]:
    ns = index_ns(api, wiki)
    status: dict[str, str] = {}
    for tier, key in (("gold-B", "P"), ("gold", "V")):  # V overwrites P
        for cat in conf[key]:
            members = category_members(api, wiki, cat, ns)
            log(f"{wiki}: {cat} -> {len(members)}")
            for t in members:
                status[t] = tier
    generic = not status
    titles = list(status) if not generic else all_indexes(api, wiki, ns, GENERIC_LIMIT)
    if generic:
        log(f"{wiki}: no status categories; inspecting {len(titles)} index pages directly")

    meta = fetch_index_pages(api, wiki, titles)
    qid_of = {}
    for t, m in meta.items():
        q = next((v for k, v in m["fields"].items() if k.lower() in ("wikidata_item", "wikidata") and re.fullmatch(r"Q\d+", v)), "")
        if q and year_of(m["fields"]) is None:
            qid_of[t] = q
    wd = wikidata_meta(api, sorted(set(qid_of.values()))) if qid_of else {}
    rows = []
    for t, m in meta.items():
        year = year_of(m["fields"])
        wdm = wd.get(qid_of.get(t, ""), {})
        if year is None:
            year = wdm.get("year")
        if year is None or not (YEAR_MIN <= year <= YEAR_MAX):
            continue
        tier = status.get(t, "")
        if generic:
            q = page_quality(api, wiki, t)
            text_pages = sum(n for lvl, n in q.items() if lvl != 0)  # 0 = page without text
            if not text_pages:
                continue
            if q.get(4, 0) == text_pages:
                tier = "gold"
            elif q.get(4, 0) + q.get(3, 0) == text_pages:
                tier = "gold-B"
            else:
                continue
        rows.append({
            "source": "wikisource", "wiki": wiki, "script": conf["script"], "tier": tier, "year": year,
            "title": clean(pick(m["fields"], TITLE_KEYS)) or wdm.get("label") or t.split(":", 1)[1],
            "author": clean(pick(m["fields"], AUTHOR_KEYS)),
            "index": t, "url": f"https://{wiki}.wikisource.org/wiki/" + urllib.parse.quote(t.replace(" ", "_")),
            "categories": "; ".join(m["categories"])[:300],
        })
    info = file_info(api, wiki, [r["index"] for r in rows])
    for r in rows:
        r.update(info.get(r["index"], {"mime": "", "pages": "", "bytes": "", "scan_url": ""}))
    log(f"{wiki}: {len(rows)} books {YEAR_MIN}-{YEAR_MAX} "
        f"({sum(r['tier'] == 'gold' for r in rows)} gold, {sum(r['tier'] == 'gold-B' for r in rows)} gold-B)")
    return rows


FIELDS = ["source", "wiki", "script", "tier", "year", "title", "author", "pages", "bytes", "mime",
          "index", "url", "scan_url", "categories"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikis", default=",".join(WIKIS))
    ap.add_argument("--out", default=str(Path(__file__).parent / "catalog"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    api = Api(Path(__file__).parent / ".cache" / "wikisource")
    for wiki in args.wikis.split(","):
        path = out / f"wikisource-{wiki}.csv"
        try:
            rows = catalog_wiki(api, wiki, WIKIS[wiki])
        except Exception as e:  # keep going with the other wikis
            log(f"{wiki}: FAILED: {e}")
            continue
        rows.sort(key=lambda r: (r["tier"] != "gold", r["year"]))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
