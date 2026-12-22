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

HERE = Path(__file__).resolve().parent
CAT = HERE / "catalog"
OUT = HERE / "milestone1.csv"

MIN_PAGES, MAX_PAGES = 16, 1200
MAX_PAGES_DICT = 3000  # dictionaries and encyclopedia volumes run long

# (stratum, role, quota). Quotas are upper bounds: small sources contribute what they have.
QUOTAS = {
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

MATH = re.compile(r"mathemat|mathémat|matemat|математ|geometr|géométr|algebr|algèbre|calcul|arithm|"
                  r"mechanic|mécanique|mechanik|physic|physique|physik", re.I)

DICT = re.compile(r"dictionar|dictionnaire|dizionario|diccionario|dicionário|diccionari|wörterbuch|worterbuch|"
                  r"lexikon|lexicon|lexique|glossar|vocabular|encyclop|enzyklop|enciclop|encyklop|"
                  r"słownik|slownik|slovník|szótár|ordbog|ordbok|woordenboek|dicționar|dictionar|từ điển|"
                  r"konversations|conversations-lexikon", re.I)

FIELDS = ["role", "stratum", "split", "source", "tier", "year", "language", "script", "typeface", "title",
          "author", "pages", "bytes", "format", "url", "scan_url", "notes"]


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def work_key(r: dict) -> str:
    """Same work across volumes/editions: author + start of title. Keeps a series in one split."""
    title = re.sub(r"[^\w]+", " ", r["title"].lower()).strip()
    return f"{r['source']}|{r['author'].lower()[:20]}|{title[:30]}"


def split_of(key: str) -> str:
    x = h("split:" + key) % 100
    return "test" if x < 15 else "dev" if x < 30 else "train"


def read(name: str) -> list[dict]:
    p = CAT / name
    return list(csv.DictReader(p.open())) if p.exists() else []


def pages_ok(n: str, max_pages: int = MAX_PAGES) -> bool:
    try:
        return MIN_PAGES <= int(n) <= max_pages
    except ValueError:
        return True  # unknown page count: keep


def candidates() -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = defaultdict(list)
    better_scan = {r["url"]: r["scan_url"] for r in csv.DictReader((HERE / "scans.csv").open())}

    for path in sorted(CAT.glob("wikisource-*.csv")):
        for r in csv.DictReader(path.open()):
            is_dict = (r["script"] == "Latn" and bool(DICT.search(r["title"] + " " + r["categories"]))
                       and (not r["pages"].isdigit() or int(r["pages"]) >= 100))
            if not pages_ok(r["pages"], MAX_PAGES_DICT if is_dict else MAX_PAGES):
                continue
            wiki = r["wiki"]
            fmt = "djvu" if "djvu" in r["mime"] else "pdf" if "pdf" in r["mime"] else r["mime"]
            notes = []
            if wiki == "ro" and int(r["year"]) <= 1862:
                notes.append("may use the Romanian transitional alphabet (mixed Cyrillic/Latin)")
            if fmt == "djvu":
                notes.append("DjVu scan: convert to PDF; JB2 compression may merge look-alike glyphs")
            row = {"source": "wikisource", "tier": r["tier"], "year": r["year"], "language": wiki,
                   "script": r["script"], "typeface": "", "title": r["title"], "author": r["author"],
                   "pages": r["pages"], "bytes": r["bytes"], "format": fmt, "url": r["url"],
                   "scan_url": r["scan_url"], "notes": "; ".join(notes)}
            if is_dict:
                pools["dictionaries"].append(row)
                continue
            if MATH.search(r["title"] + " " + r["categories"]):
                pools["math"].append(dict(row, notes=(row["notes"] + "; " if row["notes"] else "") + "math keyword match: verify it contains formulas"))
                continue
            stratum = "de-wikisource" if wiki == "de" else wiki
            pools[stratum].append(row)

    for r in read("dta.csv"):
        is_dict = bool(DICT.search(r["title"])) and int(r["images"] or 0) >= 100
        if r["typeface"].startswith("Handschrift") or not pages_ok(r["images"], MAX_PAGES_DICT if is_dict else MAX_PAGES):
            continue
        stratum = "dictionaries" if is_dict else "de-fraktur" if r["typeface"].startswith("Fraktur") else "de-antiqua" if r["typeface"].startswith("Antiqua") else None
        if stratum is None:
            continue
        pools[stratum].append({"source": "dta", "tier": "gold", "year": r["year"], "language": "de", "script": "Latn",
                               "typeface": r["typeface"], "title": r["title"], "author": r["author"],
                               "pages": r["images"], "bytes": "", "format": "page images", "url": r["url"],
                               "scan_url": better_scan.get(r["url"], ""),
                               "notes": f"{r['transcription']}; {r['genre'] or 'genre n/a'}"})

    for r in read("heocr.csv"):
        stratum = "he-talmud" if r["id"] == "vilna-romm-talmud" else "he-pointed" if r["pointed"] else "he"
        notes = r["notes"] + (f"; vowel points: {r['pointed']}" if r["pointed"] else "")
        pools[stratum].append({"source": "heocr", "tier": r["tier"], "year": r["year"], "language": "he", "script": "Hebr",
                               "typeface": "", "title": r["title"], "author": r["author"], "pages": r["pages"],
                               "bytes": "", "format": "pdf", "url": r["url"], "scan_url": r["scan_url"], "notes": notes})

    for r in read("gregobase.csv"):
        pools["chant"].append({"source": "gregobase", "tier": "gold", "year": r["year"], "language": "la",
                               "script": "Latn", "typeface": "", "title": r["title"], "author": r["editor"],
                               "pages": "", "bytes": "", "format": "scan to locate", "url": r["url"],
                               "scan_url": "", "notes": f"{r['chants_transcribed']} chants transcribed in GABC"})

    for r in read("openscore-lieder.csv"):
        title = r["path"].replace("_", " ").replace("/", " / ")
        pools["music"].append({"source": "openscore-lieder", "tier": "gold", "year": "", "language": r["language"].lower(),
                               "script": "Latn", "typeface": "", "title": title, "author": r["path"].split("/")[0].replace("_", " "),
                               "pages": "", "bytes": "", "format": "IMSLP scan", "url": r["imslp"],
                               "scan_url": "", "notes": "MusicXML/MuseScore transcription"})
    return pools


def pick(pool: list[dict], quota: int, stratum: str) -> list[dict]:
    """Gold before gold-B; within a tier, rotate across decades; ties broken by a stable hash."""
    out: list[dict] = []
    for tier in ("gold", "gold-B"):
        rows = [r for r in pool if r["tier"] == tier]
        if stratum == "chant":  # biggest transcription sets first
            rows.sort(key=lambda r: -int(r["notes"].split()[0]))
            out += rows
            continue
        by_decade: dict[str, list[dict]] = defaultdict(list)  # dictionaries rotate by language instead
        for r in sorted(rows, key=lambda r: h(stratum + r["url"])):
            key = r["language"] if stratum == "dictionaries" else (r["year"] or "????")[:3]
            by_decade[key].append(r)
        seen = {work_key(r) for r in out}
        while any(by_decade.values()) and len(out) < quota:
            for d in sorted(by_decade):
                while by_decade[d] and len(out) < quota:
                    r = by_decade[d].pop(0)
                    if work_key(r) not in seen:  # one volume per work
                        seen.add(work_key(r))
                        out.append(r)
                        break
        if len(out) >= quota:
            break
    return out[:quota]


def main() -> None:
    pools = candidates()
    rows = []
    for stratum, (role, quota) in QUOTAS.items():
        chosen = pick(pools.get(stratum, []), quota, stratum)
        for r in chosen:
            rows.append(dict(r, role=role, stratum=stratum, split=split_of(work_key(r))))
        print(f"{stratum:14} {role:12} {len(chosen):3}/{quota:<3} from {len(pools.get(stratum, [])):5} candidates "
              f"({Counter(r['tier'] for r in chosen)})", file=sys.stderr)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    gb = sum(int(r["bytes"]) for r in rows if r["bytes"].isdigit())
    print(f"{len(rows)} books -> {OUT}; known scan size {gb / 1e9:.1f} GB; "
          f"splits {Counter(r['split'] for r in rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
