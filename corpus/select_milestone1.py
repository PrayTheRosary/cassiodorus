"""Select the milestone-1 book list from the source catalogs.

Milestone 1 = text-only Latin script (Antiqua, then Fraktur), with accented
languages deliberately represented and dictionaries/encyclopedias included, plus a small set of design-check books
(Greek, Cyrillic, Hebrew, math, music, chant) that the pipeline must not break
on even though it only handles them through the image fallback for now.

Selection is deterministic: within each stratum, validated ("gold") books come
before proofread-once ("gold-B") ones, and picks rotate across decades so each
stratum spans 1850-1930. Splits are assigned per book, never per page, so the
test set never shares a printed book (and so a font) with training.

Run with: python3 -I corpus/select_milestone1.py
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent
CATALOG_DIR = CORPUS_DIR / "catalog"
BOOK_LIST_FILE = CORPUS_DIR / "milestone1.csv"

MIN_BOOK_PAGES, MAX_BOOK_PAGES = 16, 1200
MAX_DICTIONARY_PAGES = 3000  # dictionaries and encyclopedia volumes run long

# (stratum, role, quota). Quotas are upper bounds: small sources contribute what they have.
STRATUM_QUOTAS = {
    # core: Latin script, Antiqua
    "en": ("core", 40), "fr": ("core", 25), "it": ("core", 20), "es": ("core", 20), "pt": ("core", 15),
    "ca": ("core", 10), "pl": ("core", 20), "cs": ("core", 12), "sv": ("core", 10), "da": ("core", 10),
    "nl": ("core", 15), "hu": ("core", 12), "la": ("core", 10), "ro": ("core", 15), "vi": ("core", 20),
    "de-antiqua": ("core", 25),
    # core: Latin script, Fraktur
    "de-fraktur": ("core", 60), "de-wikisource": ("core", 20),
    # core: dictionaries and encyclopedias (dense multi-column layout, many typefaces per page)
    "dictionaries": ("core", 25),
    # design checks
    "el": ("design-check", 10), "ru": ("design-check", 10), "uk": ("design-check", 5), "he": ("design-check", 6), "he-pointed": ("design-check", 6), "he-talmud": ("design-check", 1),
    "math": ("design-check", 8), "chant": ("design-check", 3), "music": ("design-check", 20),
}

MATH_KEYWORDS_PATTERN = re.compile(r"mathemat|mathémat|matemat|математ|geometr|géométr|algebr|algèbre|calcul|arithm|"
                                   r"mechanic|mécanique|mechanik|physic|physique|physik", re.I)

DICTIONARY_KEYWORDS_PATTERN = re.compile(
    r"dictionar|dictionnaire|dizionario|diccionario|dicionário|diccionari|wörterbuch|worterbuch|"
    r"lexikon|lexicon|lexique|glossar|vocabular|encyclop|enzyklop|enciclop|encyklop|"
    r"słownik|slownik|slovník|szótár|ordbog|ordbok|woordenboek|dicționar|dictionar|từ điển|"
    r"konversations|conversations-lexikon",
    re.I,
)

BOOK_LIST_COLUMNS = ["role", "stratum", "split", "source", "tier", "year", "language", "script", "typeface", "title",
                     "author", "pages", "bytes", "format", "url", "scan_url", "notes"]


def main() -> None:
    pools = collect_candidates()
    rows = []
    for stratum, (role, quota) in STRATUM_QUOTAS.items():
        chosen = pick_books(pools.get(stratum, []), quota, stratum)
        for row in chosen:
            rows.append(dict(row, role=role, stratum=stratum, split=assign_split(build_work_key(row))))
        print(f"{stratum:14} {role:12} {len(chosen):3}/{quota:<3} from {len(pools.get(stratum, [])):5} candidates "
              f"({Counter(r['tier'] for r in chosen)})", file=sys.stderr)
    with BOOK_LIST_FILE.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=BOOK_LIST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    total_bytes = sum(int(r["bytes"]) for r in rows if r["bytes"].isdigit())
    print(f"{len(rows)} books -> {BOOK_LIST_FILE}; known scan size {total_bytes / 1e9:.1f} GB; "
          f"splits {Counter(r['split'] for r in rows)}", file=sys.stderr)


def collect_candidates() -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = defaultdict(list)
    better_scan_urls = {r["url"]: r["scan_url"] for r in csv.DictReader((CORPUS_DIR / "scans.csv").open())}

    for path in sorted(CATALOG_DIR.glob("wikisource-*.csv")):
        for entry in csv.DictReader(path.open()):
            is_dictionary = (entry["script"] == "Latn"
                             and bool(DICTIONARY_KEYWORDS_PATTERN.search(entry["title"] + " " + entry["categories"]))
                             and (not entry["pages"].isdigit() or int(entry["pages"]) >= 100))
            if not has_allowed_page_count(entry["pages"], MAX_DICTIONARY_PAGES if is_dictionary else MAX_BOOK_PAGES):
                continue
            wiki = entry["wiki"]
            scan_format = "djvu" if "djvu" in entry["mime"] else "pdf" if "pdf" in entry["mime"] else entry["mime"]
            notes = []
            if wiki == "ro" and int(entry["year"]) <= 1862:
                notes.append("may use the Romanian transitional alphabet (mixed Cyrillic/Latin)")
            if scan_format == "djvu":
                notes.append("DjVu scan: convert to PDF; JB2 compression may merge look-alike glyphs")
            row = {"source": "wikisource", "tier": entry["tier"], "year": entry["year"], "language": wiki,
                   "script": entry["script"], "typeface": "", "title": entry["title"], "author": entry["author"],
                   "pages": entry["pages"], "bytes": entry["bytes"], "format": scan_format, "url": entry["url"],
                   "scan_url": entry["scan_url"], "notes": "; ".join(notes)}
            if is_dictionary:
                pools["dictionaries"].append(row)
                continue
            if MATH_KEYWORDS_PATTERN.search(entry["title"] + " " + entry["categories"]):
                pools["math"].append(dict(row, notes=(row["notes"] + "; " if row["notes"] else "") + "math keyword match: verify it contains formulas"))
                continue
            stratum = "de-wikisource" if wiki == "de" else wiki
            pools[stratum].append(row)

    for entry in read_catalog("dta.csv"):
        is_dictionary = bool(DICTIONARY_KEYWORDS_PATTERN.search(entry["title"])) and int(entry["images"] or 0) >= 100
        if (entry["typeface"].startswith("Handschrift") or not has_allowed_page_count(entry["images"],
                                                                                      MAX_DICTIONARY_PAGES
                                                                                      if is_dictionary
                                                                                      else MAX_BOOK_PAGES)):
            continue
        stratum = ("dictionaries" if is_dictionary else "de-fraktur"
                   if entry["typeface"].startswith("Fraktur") else "de-antiqua"
                   if entry["typeface"].startswith("Antiqua") else None)
        if stratum is None:
            continue
        pools[stratum].append({"source": "dta", "tier": "gold", "year": entry["year"], "language": "de",
                               "script": "Latn", "typeface": entry["typeface"], "title": entry["title"],
                               "author": entry["author"], "pages": entry["images"], "bytes": "",
                               "format": "page images", "url": entry["url"],
                               "scan_url": better_scan_urls.get(entry["url"], ""),
                               "notes": f"{entry['transcription']}; {entry['genre'] or 'genre n/a'}"})

    for entry in read_catalog("heocr.csv"):
        stratum = "he-talmud" if entry["id"] == "vilna-romm-talmud" else "he-pointed" if entry["pointed"] else "he"
        notes = entry["notes"] + (f"; vowel points: {entry['pointed']}" if entry["pointed"] else "")
        pools[stratum].append({"source": "heocr", "tier": entry["tier"], "year": entry["year"], "language": "he",
                               "script": "Hebr", "typeface": "", "title": entry["title"], "author": entry["author"],
                               "pages": entry["pages"], "bytes": "", "format": "pdf", "url": entry["url"],
                               "scan_url": entry["scan_url"], "notes": notes})

    for entry in read_catalog("gregobase.csv"):
        pools["chant"].append({"source": "gregobase", "tier": "gold", "year": entry["year"], "language": "la",
                               "script": "Latn", "typeface": "", "title": entry["title"], "author": entry["editor"],
                               "pages": "", "bytes": "", "format": "scan to locate", "url": entry["url"],
                               "scan_url": "", "notes": f"{entry['chants_transcribed']} chants transcribed in GABC"})

    for entry in read_catalog("openscore-lieder.csv"):
        title = entry["path"].replace("_", " ").replace("/", " / ")
        pools["music"].append({"source": "openscore-lieder", "tier": "gold", "year": "",
                               "language": entry["language"].lower(),
                               "script": "Latn", "typeface": "", "title": title,
                               "author": entry["path"].split("/")[0].replace("_", " "),
                               "pages": "", "bytes": "", "format": "IMSLP scan", "url": entry["imslp"],
                               "scan_url": "", "notes": "MusicXML/MuseScore transcription"})
    return pools


def has_allowed_page_count(page_count: str, max_pages: int = MAX_BOOK_PAGES) -> bool:
    try:
        return MIN_BOOK_PAGES <= int(page_count) <= max_pages
    except ValueError:
        return True  # unknown page count: keep


def read_catalog(name: str) -> list[dict]:
    path = CATALOG_DIR / name
    return list(csv.DictReader(path.open())) if path.exists() else []


def pick_books(pool: list[dict], quota: int, stratum: str) -> list[dict]:
    """Gold before gold-B; within a tier, rotate across decades; ties broken by a stable hash."""
    picked: list[dict] = []
    for tier in ("gold", "gold-B"):
        rows = [r for r in pool if r["tier"] == tier]
        if stratum == "chant":  # biggest transcription sets first
            rows.sort(key=lambda r: -int(r["notes"].split()[0]))
            picked += rows
            continue
        by_decade: dict[str, list[dict]] = defaultdict(list)  # dictionaries rotate by language instead
        for row in sorted(rows, key=lambda r: hash_text(stratum + r["url"])):
            key = row["language"] if stratum == "dictionaries" else (row["year"] or "????")[:3]
            by_decade[key].append(row)
        seen_works = {build_work_key(r) for r in picked}
        while any(by_decade.values()) and len(picked) < quota:
            for decade in sorted(by_decade):
                while by_decade[decade] and len(picked) < quota:
                    row = by_decade[decade].pop(0)
                    if build_work_key(row) not in seen_works:  # one volume per work
                        seen_works.add(build_work_key(row))
                        picked.append(row)
                        break
        if len(picked) >= quota:
            break
    return picked[:quota]


def build_work_key(row: dict) -> str:
    """Same work across volumes/editions: author + start of title. Keeps a series in one split."""
    title = re.sub(r"[^\w]+", " ", row["title"].lower()).strip()
    return f"{row['source']}|{row['author'].lower()[:20]}|{title[:30]}"


def assign_split(key: str) -> str:
    bucket = hash_text("split:" + key) % 100
    return "test" if bucket < 15 else "dev" if bucket < 30 else "train"


def hash_text(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


if __name__ == "__main__":
    main()
