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

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources" / "heocr"
OUT = HERE / "catalog" / "heocr.csv"
YEAR_MIN, YEAR_MAX = 1850, 1930
FIELDS = ["source", "id", "script", "tier", "year", "place", "pointed", "title", "author", "works", "aligned_lines",
          "pages", "url", "scan_url", "notes"]


def first_year(s: str) -> int | None:
    m = re.search(r"\b(1[89]\d\d)\b", s or "")
    return int(m.group(1)) if m else None


def main() -> None:
    dates = {r["ia_item"]: r for r in csv.DictReader((SRC / "printing_dates.tsv").open(), delimiter="\t")}
    books: dict[str, dict] = {}
    works: dict[str, list[dict]] = defaultdict(list)
    for name in ("p5-sources.tsv", "p7-sources.tsv"):
        for r in csv.DictReader((SRC / name).open(), delimiter="\t"):
            works[r["ia_item"]].append(r)

    for item, rs in works.items():
        year = first_year(rs[0]["printing_year"])
        titles = list(dict.fromkeys(r["title"].strip('"') for r in rs))
        authors = list(dict.fromkeys(r["authors"] for r in rs if r["authors"]))
        books[item] = {"year": year, "place": rs[0]["place_of_printing"] or dates.get(item, {}).get("place_of_printing", ""),
                       "title": " / ".join(titles[:3]) + (f" (+{len(titles) - 3} more)" if len(titles) > 3 else ""),
                       "author": ", ".join(authors[:3]), "works": len(rs),
                       "aligned_lines": sum(int(r["rows"] or 0) for r in rs), "scan_url": rs[0]["scan_url"],
                       "us_note": "; ".join(sorted({r["us_status"] for r in rs if r["us_status"]}))}

    for item, d in dates.items():  # books known only from printing_dates.tsv (parts p4/p4b)
        if item in books:
            continue
        meta = json.loads((SRC / "ia-metadata" / f"{item}.json").read_text()).get("metadata", {})
        title = meta.get("title", "")
        title = title if isinstance(title, str) else title[0]
        books[item] = {"year": first_year(d["printing_year"]), "place": d["place_of_printing"], "title": title,
                       "author": meta.get("creator", "") if isinstance(meta.get("creator", ""), str) else meta["creator"][0],
                       "works": "", "aligned_lines": sum(int(x.split(":")[1]) for x in d["parts_and_rows"].split(";") if ":" in x),
                       "scan_url": f"https://archive.org/details/{item}", "us_note": d.get("us_status", "")}

    rows = []
    for item, b in books.items():
        if b["year"] is None or not (YEAR_MIN <= b["year"] <= YEAR_MAX):
            continue
        parts = dates.get(item, {}).get("parts_and_rows", "")
        notes = ["Ben-Yehuda transcription aligned to the scan; use aligned lines only"]
        if b["us_note"]:
            notes.append(b["us_note"])
        rows.append({"source": "heocr", "id": item, "script": "Hebr", "tier": "gold-B", "year": b["year"],
                     "place": b["place"],
                     # p4b = HeOCR's pointed-text part; a pointed transcription title hints the book is pointed too
                     "pointed": "yes" if "p4b" in parts else "likely" if re.search("[\u05b0-\u05c7]", b["title"]) else "",
                     "title": b["title"][:200], "author": b["author"], "works": b["works"],
                     "aligned_lines": b["aligned_lines"], "pages": "",
                     "url": f"https://archive.org/details/{item}", "scan_url": b["scan_url"], "notes": "; ".join(notes)})

    rows.append({"source": "heocr", "id": "vilna-romm-talmud", "script": "Hebr", "tier": "gold-B", "year": 1880,
                 "place": "Vilna", "pointed": "", "title": "Talmud Bavli, Vilna Romm edition (15 tractates aligned)",
                 "author": "", "works": 15, "aligned_lines": 119939, "pages": "",
                 "url": "https://huggingface.co/datasets/HeOCR/hebrew-print-line-pairs", "scan_url": "",
                 "notes": "printed 1880-1886; Rashi script + multi-region page; Duke University scans on Internet Archive; "
                          "Gemara labels CC BY-SA (Hebrew Wikisource via Sefaria), commentary labels PD (Sefaria)"})
    rows.sort(key=lambda r: ({"yes": 0, "likely": 1}.get(r["pointed"], 2), r["year"]))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"heocr: {len(rows)} Hebrew books {YEAR_MIN}-{YEAR_MAX} "
          f"({sum(r['pointed'] == 'yes' for r in rows)} pointed, {sum(r['pointed'] == 'likely' for r in rows)} likely pointed), "
          f"{sum(int(r['aligned_lines'] or 0) for r in rows):,} aligned lines")


if __name__ == "__main__":
    main()
