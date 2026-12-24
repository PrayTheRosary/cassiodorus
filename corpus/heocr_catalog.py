"""Catalog Hebrew printed books from HeOCR (second Hebrew gold source).

HeOCR ("Hebrew print line pairs", CC BY-SA 4.0; huggingface.co/datasets/HeOCR/hebrew-print-line-pairs,
zenodo.org/records/24981992) pairs Internet Archive scans of Hebrew books with the volunteer-proofread
Project Ben-Yehuda transcription of each work they contain, aligned line by line. That makes each book
a gold-B source: checked text, automatic alignment, and the transcription may follow a different
edition in small details (spelling, pointing), so only aligned lines count as ground truth.

Inputs (metadata only, under corpus/sources/heocr/): the per-part sources.tsv files, printing_dates.tsv,
and Internet Archive metadata for books that have no sources.tsv row. Also adds the Vilna Romm Talmud
(HeOCR part p6) as one design-check entry: Rashi script and the classic multi-region page.
Run with: python3 -I corpus/heocr_catalog.py
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent
HEOCR_DIR = CORPUS_DIR / "sources" / "heocr"
CATALOG_FILE = CORPUS_DIR / "catalog" / "heocr.csv"
MIN_PRINT_YEAR, MAX_PRINT_YEAR = 1850, 1930
CATALOG_COLUMNS = ["source", "id", "script", "tier", "year", "place", "pointed", "title", "author", "works",
                   "aligned_lines", "pages", "url", "scan_url", "notes"]


def main() -> None:
    dates = {r["ia_item"]: r for r in csv.DictReader((HEOCR_DIR / "printing_dates.tsv").open(), delimiter="\t")}
    books: dict[str, dict] = {}
    works: dict[str, list[dict]] = defaultdict(list)
    for name in ("p5-sources.tsv", "p7-sources.tsv"):
        for work_row in csv.DictReader((HEOCR_DIR / name).open(), delimiter="\t"):
            works[work_row["ia_item"]].append(work_row)

    for item, work_rows in works.items():
        year = find_first_year(work_rows[0]["printing_year"])
        titles = list(dict.fromkeys(r["title"].strip('"') for r in work_rows))
        authors = list(dict.fromkeys(r["authors"] for r in work_rows if r["authors"]))
        books[item] = {"year": year, "place": work_rows[0]["place_of_printing"]
                       or dates.get(item, {}).get("place_of_printing", ""),
                       "title": " / ".join(titles[:3]) + (f" (+{len(titles) - 3} more)" if len(titles) > 3 else ""),
                       "author": ", ".join(authors[:3]), "works": len(work_rows),
                       "aligned_lines": sum(int(r["rows"] or 0) for r in work_rows),
                       "scan_url": work_rows[0]["scan_url"],
                       "us_note": "; ".join(sorted({r["us_status"] for r in work_rows if r["us_status"]}))}

    for item, date_row in dates.items():  # books known only from printing_dates.tsv (parts p4/p4b)
        if item in books:
            continue
        metadata = json.loads((HEOCR_DIR / "ia-metadata" / f"{item}.json").read_text()).get("metadata", {})
        title = metadata.get("title", "")
        title = title if isinstance(title, str) else title[0]
        books[item] = {
            "year": find_first_year(date_row["printing_year"]),
            "place": date_row["place_of_printing"],
            "title": title,
            "author": (
                metadata.get("creator", "") if isinstance(metadata.get("creator", ""), str) else metadata["creator"][0]
            ),
            "works": "",
            "aligned_lines": sum(int(x.split(":")[1]) for x in date_row["parts_and_rows"].split(";") if ":" in x),
            "scan_url": f"https://archive.org/details/{item}",
            "us_note": date_row.get("us_status", ""),
        }

    rows = []
    for item, book in books.items():
        if book["year"] is None or not (MIN_PRINT_YEAR <= book["year"] <= MAX_PRINT_YEAR):
            continue
        parts = dates.get(item, {}).get("parts_and_rows", "")
        notes = ["Ben-Yehuda transcription aligned to the scan; use aligned lines only"]
        if book["us_note"]:
            notes.append(book["us_note"])
        rows.append({"source": "heocr", "id": item, "script": "Hebr", "tier": "gold-B", "year": book["year"],
                     "place": book["place"],
                     # p4b = HeOCR's pointed-text part; a pointed transcription title hints the book is pointed too
                     "pointed": "yes" if "p4b" in parts else "likely" if re.search("[\u05b0-\u05c7]",
                                                                                   book["title"]) else "",
                     "title": book["title"][:200], "author": book["author"], "works": book["works"],
                     "aligned_lines": book["aligned_lines"], "pages": "",
                     "url": f"https://archive.org/details/{item}", "scan_url": book["scan_url"],
                     "notes": "; ".join(notes)})

    rows.append({"source": "heocr", "id": "vilna-romm-talmud", "script": "Hebr", "tier": "gold-B", "year": 1880,
                 "place": "Vilna", "pointed": "", "title": "Talmud Bavli, Vilna Romm edition (15 tractates aligned)",
                 "author": "", "works": 15, "aligned_lines": 119939, "pages": "",
                 "url": "https://huggingface.co/datasets/HeOCR/hebrew-print-line-pairs", "scan_url": "",
                 "notes": "printed 1880-1886; Rashi script + multi-region page; Duke University scans on Internet Archive; "
                          "Gemara labels CC BY-SA (Hebrew Wikisource via Sefaria), commentary labels PD (Sefaria)"})
    rows.sort(key=lambda r: ({"yes": 0, "likely": 1}.get(r["pointed"], 2), r["year"]))
    with CATALOG_FILE.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CATALOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"heocr: {len(rows)} Hebrew books {MIN_PRINT_YEAR}-{MAX_PRINT_YEAR} "
          f"({sum(r['pointed'] == 'yes' for r in rows)} pointed, {sum(r['pointed'] == 'likely' for r in rows)} likely pointed), "
          f"{sum(int(r['aligned_lines'] or 0) for r in rows):,} aligned lines")


def find_first_year(s: str) -> int | None:
    m = re.search(r"\b(1[89]\d\d)\b", s or "")
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    main()
