"""Catalog gold-standard notation sources (design checks for milestone 1).

- GregoBase (CC0): GABC transcriptions of chant, grouped by the printed book they
  were transcribed from. Books printed 1850-1930 pair a scan with a transcription.
- OpenScore Lieder (CC0): MusicXML/MuseScore transcriptions of 19th-century songs,
  each tied to the IMSLP scan it was made from.

Reads local copies under corpus/sources/ (fetched from gregobase.net/api/sources and
github.com/OpenScore/Lieder data/*.yaml). Run with: python3 -I corpus/notation_catalog.py
"""

import csv
import json
import re
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent
CATALOG_DIR = CORPUS_DIR / "catalog"


def catalog_lieder() -> None:
    # Minimal parser for this file's flat "id:\n  key: value" layout (avoids a YAML dependency).
    rows, song = [], None
    for line in (CORPUS_DIR / "sources/openscore-lieder/scores.yaml").read_text().splitlines():
        if match := re.match(r"^(\d+):\s*$", line):
            song = {"source": "openscore-lieder", "id": match.group(1), "notation": "music", "tier": "gold"}
            rows.append(song)
        elif song is not None and (match := re.match(r"^\s+(\w+):\s*(.*)$", line)):
            song[match.group(1)] = match.group(2).strip().strip("'\"")
    columns = ["source", "id", "notation", "tier", "path", "language", "instruments", "imslp", "set_id"]
    for row in rows:
        imslp_number = row.get("imslp", "").lstrip("#")
        row["imslp"] = f"https://imslp.org/wiki/Special:ReverseLookup/{imslp_number}" if imslp_number else ""
    with (CATALOG_DIR / "openscore-lieder.csv").open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    language_counts = {}
    for row in rows:
        language_counts[row.get("language", "?")] = language_counts.get(row.get("language", "?"), 0) + 1
    print(f"openscore-lieder: {len(rows)} songs; languages {sorted(language_counts.items(), key=lambda x: -x[1])[:6]}")


def catalog_gregobase() -> None:
    items = json.loads((CORPUS_DIR / "sources/gregobase/sources.json").read_text())["items"]
    rows = [{"source": "gregobase", "id": s["id"], "notation": "chant", "tier": "gold", "year": s["year"],
             "editor": s["editor"], "title": s["title"], "chants_transcribed": s["chants"], "url": s["url"]}
            for s in items if 1850 <= s["year"] <= 1930]
    rows.sort(key=lambda r: -r["chants_transcribed"])
    with (CATALOG_DIR / "gregobase.csv").open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"gregobase: {len(rows)} source books, {sum(r['chants_transcribed'] for r in rows)} chants")


if __name__ == "__main__":
    CATALOG_DIR.mkdir(exist_ok=True)
    catalog_gregobase()
    catalog_lieder()
