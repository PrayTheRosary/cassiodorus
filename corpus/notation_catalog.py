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

HERE = Path(__file__).resolve().parent
OUT = HERE / "catalog"


def gregobase() -> None:
    items = json.loads((HERE / "sources/gregobase/sources.json").read_text())["items"]
    rows = [{"source": "gregobase", "id": s["id"], "notation": "chant", "tier": "gold", "year": s["year"],
             "editor": s["editor"], "title": s["title"], "chants_transcribed": s["chants"], "url": s["url"]}
            for s in items if 1850 <= s["year"] <= 1930]
    rows.sort(key=lambda r: -r["chants_transcribed"])
    with (OUT / "gregobase.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"gregobase: {len(rows)} source books, {sum(r['chants_transcribed'] for r in rows)} chants")


def lieder() -> None:
    # Minimal parser for this file's flat "id:\n  key: value" layout (avoids a YAML dependency).
    rows, cur = [], None
    for line in (HERE / "sources/openscore-lieder/scores.yaml").read_text().splitlines():
        if m := re.match(r"^(\d+):\s*$", line):
            cur = {"source": "openscore-lieder", "id": m.group(1), "notation": "music", "tier": "gold"}
            rows.append(cur)
        elif cur is not None and (m := re.match(r"^\s+(\w+):\s*(.*)$", line)):
            cur[m.group(1)] = m.group(2).strip().strip("'\"")
    keep = ["source", "id", "notation", "tier", "path", "language", "instruments", "imslp", "set_id"]
    for r in rows:
        num = r.get("imslp", "").lstrip("#")
        r["imslp"] = f"https://imslp.org/wiki/Special:ReverseLookup/{num}" if num else ""
    with (OUT / "openscore-lieder.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    langs = {}
    for r in rows:
        langs[r.get("language", "?")] = langs.get(r.get("language", "?"), 0) + 1
    print(f"openscore-lieder: {len(rows)} songs; languages {sorted(langs.items(), key=lambda x: -x[1])[:6]}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    gregobase()
    lieder()
