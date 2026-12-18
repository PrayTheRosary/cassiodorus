"""Catalog Deutsches Textarchiv (DTA) books printed 1850-1930.

DTA books are gold standard: page facsimiles plus TEI transcriptions that were
either double-keyed or OCR'd and then corrected by native speakers. The metadata
also records the typeface (Fraktur / Antiqua), which nothing else gives us.

Input: the DTA CMDI metadata dump (https://www.deutschestextarchiv.de/download#metadata),
unpacked under corpus/sources/dta/cmdi/. Reads local files only.
Run with: python3 -I corpus/dta_catalog.py
"""

from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources" / "dta" / "cmdi"
OUT = HERE / "catalog" / "dta.csv"
YEAR_MIN, YEAR_MAX = 1850, 1930
NS = "{http://www.clarin.eu/cmd/1/profiles/clarin.eu:cr1:p_1562754657370}"

FIELDS = ["source", "id", "script", "tier", "year", "typeface", "genre", "subgenre", "title", "author",
          "images", "transcription", "languages", "url", "tei_url"]


def text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def first(root, path: str):
    return root.find(path.replace("/", "/" + NS).replace(".//", ".//" + NS, 1) if path.startswith(".//") else path)


def parse(path: Path) -> dict | None:
    root = ET.parse(path).getroot()
    q = lambda tag: root.find(f".//{NS}{tag}")  # noqa: E731
    dirname = ""
    for idno in root.iter(f"{NS}idno"):
        if idno.get("type") == "DTADirName":
            dirname = (idno.text or "").strip()
    src = q("sourceDesc")
    year = None
    if src is not None:
        for d in src.iter(f"{NS}date"):
            m = re.search(r"\b(1[5-9]\d\d)\b", text(d))
            if m:
                year = int(m.group(1))
                break
    if year is None:
        m = re.search(r"_(1[5-9]\d\d)$", dirname)
        year = int(m.group(1)) if m else None
    if year is None or not (YEAR_MIN <= year <= YEAR_MAX):
        return None

    title = text(q("title"))
    author_el = q("author")
    author = ""
    if author_el is not None:
        sur, fore = author_el.find(f".//{NS}surname"), author_el.find(f".//{NS}forename")
        author = ", ".join(x for x in (text(sur), text(fore)) if x)
    images = ""
    for m in root.iter(f"{NS}measure"):
        if m.get("type") == "images":
            images = text(m)
    editorial = text(q("editorialDecl")).lower()
    if "double" in editorial or "doppel" in editorial:
        method = "double-keyed"
    elif "ocr" in editorial:
        method = "ocr+corrected"
    else:
        method = "transcribed"
    classes = {}
    for c in root.iter(f"{NS}classCode"):
        key = (c.get("scheme") or "").rsplit("#", 1)[-1]
        classes.setdefault(key, []).append(text(c))
    langs = sorted({l.get("ident") for l in root.iter(f"{NS}language") if l.get("ident")})
    return {
        "source": "dta", "id": dirname, "script": "Latn", "tier": "gold", "year": year,
        "typeface": text(q("typeDesc")) or "unknown",
        "genre": ", ".join(classes.get("dtamain", [])), "subgenre": ", ".join(classes.get("dtasub", [])),
        "title": title[:200], "author": author, "images": images, "transcription": method,
        "languages": " ".join(langs),
        "url": f"https://www.deutschestextarchiv.de/{dirname}",
        "tei_url": f"https://www.deutschestextarchiv.de/book/download_xml/{dirname}",
    }


def main() -> None:
    files = sorted(SRC.rglob("*.cmdi.xml"))
    if not files:
        sys.exit(f"no CMDI files under {SRC}")
    rows = [r for f in files if (r := parse(f))]
    rows.sort(key=lambda r: (r["typeface"], r["year"], r["id"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} DTA books {YEAR_MIN}-{YEAR_MAX} of {len(files)} -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
