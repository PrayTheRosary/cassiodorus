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

CORPUS_DIR = Path(__file__).resolve().parent
CMDI_DIR = CORPUS_DIR / "sources" / "dta" / "cmdi"
CATALOG_FILE = CORPUS_DIR / "catalog" / "dta.csv"
MIN_PRINT_YEAR, MAX_PRINT_YEAR = 1850, 1930
CMDI_NAMESPACE = "{http://www.clarin.eu/cmd/1/profiles/clarin.eu:cr1:p_1562754657370}"

CATALOG_COLUMNS = ["source", "id", "script", "tier", "year", "typeface", "genre", "subgenre", "title", "author",
                   "images", "transcription", "languages", "url", "tei_url"]


def main() -> None:
    files = sorted(CMDI_DIR.rglob("*.cmdi.xml"))
    if not files:
        sys.exit(f"no CMDI files under {CMDI_DIR}")
    rows = [r for f in files if (r := parse_book(f))]
    rows.sort(key=lambda r: (r["typeface"], r["year"], r["id"]))
    CATALOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CATALOG_FILE.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CATALOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} DTA books {MIN_PRINT_YEAR}-{MAX_PRINT_YEAR} of {len(files)} -> {CATALOG_FILE}", file=sys.stderr)


def parse_book(path: Path) -> dict | None:
    root = ET.parse(path).getroot()
    find_element = lambda tag: root.find(f".//{CMDI_NAMESPACE}{tag}")  # noqa: E731
    directory_name = ""
    for idno in root.iter(f"{CMDI_NAMESPACE}idno"):
        if idno.get("type") == "DTADirName":
            directory_name = (idno.text or "").strip()
    source_element = find_element("sourceDesc")
    year = None
    if source_element is not None:
        for date_element in source_element.iter(f"{CMDI_NAMESPACE}date"):
            m = re.search(r"\b(1[5-9]\d\d)\b", extract_text(date_element))
            if m:
                year = int(m.group(1))
                break
    if year is None:
        m = re.search(r"_(1[5-9]\d\d)$", directory_name)
        year = int(m.group(1)) if m else None
    if year is None or not (MIN_PRINT_YEAR <= year <= MAX_PRINT_YEAR):
        return None

    title = extract_text(find_element("title"))
    author_element = find_element("author")
    author = ""
    if author_element is not None:
        surname, forename = author_element.find(f".//{CMDI_NAMESPACE}surname"), author_element.find(
            f".//{CMDI_NAMESPACE}forename"
        )
        author = ", ".join(x for x in (extract_text(surname), extract_text(forename)) if x)
    images = ""
    for m in root.iter(f"{CMDI_NAMESPACE}measure"):
        if m.get("type") == "images":
            images = extract_text(m)
    editorial = extract_text(find_element("editorialDecl")).lower()
    if "double" in editorial or "doppel" in editorial:
        method = "double-keyed"
    elif "ocr" in editorial:
        method = "ocr+corrected"
    else:
        method = "transcribed"
    classes = {}
    for class_code in root.iter(f"{CMDI_NAMESPACE}classCode"):
        scheme = (class_code.get("scheme") or "").rsplit("#", 1)[-1]
        classes.setdefault(scheme, []).append(extract_text(class_code))
    languages = sorted({l.get("ident") for l in root.iter(f"{CMDI_NAMESPACE}language") if l.get("ident")})
    return {
        "source": "dta", "id": directory_name, "script": "Latn", "tier": "gold", "year": year,
        "typeface": extract_text(find_element("typeDesc")) or "unknown",
        "genre": ", ".join(classes.get("dtamain", [])), "subgenre": ", ".join(classes.get("dtasub", [])),
        "title": title[:200], "author": author, "images": images, "transcription": method,
        "languages": " ".join(languages),
        "url": f"https://www.deutschestextarchiv.de/{directory_name}",
        "tei_url": f"https://www.deutschestextarchiv.de/book/download_xml/{directory_name}",
    }


def extract_text(element) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def find_first(root, path: str):
    return root.find(path.replace("/", "/" + CMDI_NAMESPACE).replace(".//", ".//" + CMDI_NAMESPACE, 1)
                     if path.startswith(".//") else path)


if __name__ == "__main__":
    main()
