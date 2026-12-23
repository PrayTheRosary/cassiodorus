"""Which letters the recognizers read for which others, counted on train books: the word check's table.

`cassiodorus bench --split train` leaves each page's gold and recognized text. Their words are aligned, and a word
that differs in one place, by up to three characters, counts as one confusion ("ct" read for "et": c for e). A
letter lost or put in is counted with the letter before it ("cest" for "c'est": c for c'). Only confusions met in
several books are kept: a single book's are its own (a worn letter, a transcriber's habit).

The table is written as a Python module, because a stage's cache key covers the code it runs and no data files.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from cassiodorus.offline.evaluation.scoring import adjust

LONGEST = 3  # characters on either side of a confusion
MIN_BOOKS = 3
MIN_COUNT = 4
QUOTES = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'"})
BODY = re.compile(r"# gold body\n(.*?)\n\n# hypothesis body\n(.*?)\n\n# gold furniture\n", re.DOTALL)
HEADER = '''"""Letters the recognizers read for others: (as read, as printed), by script, the commonest first.

Written by `cassiodorus confusions` from {books} train books ({run}); don't edit it by hand. Kept as code so that the
stage's cache key covers it. A letter lost in reading stands with the letter before it: c for c'.
"""

from __future__ import annotations

TABLE = {{
'''
FOOTER = '''}


def confusions(script: str) -> list[tuple[str, str]]:
    """The confusions met in print of this script (ISO 15924); those of roman type for a script not listed."""
    return [tuple(pair.split(">")) for pair in TABLE.get(script, TABLE["Latn"]).split()]
'''


def confusion(read: str, printed: str) -> tuple[str, str] | None:
    """The one place where two words differ, as (read, printed), or None when it is no confusion of letters."""
    spans = [s for s in difflib.SequenceMatcher(None, read, printed, False).get_opcodes() if s[0] != "equal"]
    if len(spans) != 1:
        return None
    _, a, b, c, d = spans[0]
    if a == b or c == d:  # lost or put in: with the letter before, or after at the word's start
        if a and c:
            a, c = a - 1, c - 1
        else:
            b, d = b + 1, d + 1
    was, is_ = read[a:b], printed[c:d]
    if not (0 < len(was) <= LONGEST and 0 < len(is_) <= LONGEST) or ">" in was:
        return None
    if not all(ch.isalpha() or ch == "'" for ch in is_) or not any(ch.isalpha() for ch in is_):
        return None
    # the same letters but for case, punctuation beside them, or the ways of writing one letter (ſ and s, ş and ș)
    plain = ["".join(ch for ch in adjust(t).lower() if ch.isalnum() or ch == "'") for t in (was, is_)]
    return None if plain[0] == plain[1] else (was, is_)


def count_page(text: str, script: str = "Latn") -> Counter:
    """The confusions on one scored page of a bench run (its pages/NNNN.txt). A Fraktur page transcribed without
    long s is left out: it would teach round s for every ſ read as f."""
    found = BODY.search(text)
    if not found or (script == "Latf" and "ſ" not in found[1]):
        return Counter()
    gold, read = (unicodedata.normalize("NFC", t).translate(QUOTES).split() for t in found.groups())
    out: Counter = Counter()
    for op, a, b, c, d in difflib.SequenceMatcher(None, read, gold, False).get_opcodes():
        if op == "replace" and b - a == d - c:
            out.update(pair for r, g in zip(read[a:b], gold[c:d]) if (pair := confusion(r, g)))
    return out


def _require_train(run: Path, corpus: Path) -> None:
    """Refuses a run of anything but train books: a table learned from the others would spoil their scores."""
    from cassiodorus.offline.evaluation.benchmark import find_books

    train = {b.key for b in find_books(corpus, "train")}
    others = set((run / "books.txt").read_text().split()) - train
    if others:
        raise ValueError(f"{run} holds books that are not of the train split: {', '.join(sorted(others)[:3])}")


def _lines(pairs: list[str], width: int = 110) -> list[str]:
    out = [""]
    for pair in pairs:
        if len(out[-1]) + len(pair) + 1 > width:
            out.append("")
        out[-1] = f"{out[-1]} {pair}".strip()
    return out


def learn(run: Path, corpus: Path, dest: Path) -> str:
    """Counts the confusions of a bench run over train books and writes the table; returns a summary."""
    _require_train(run, corpus)
    scripts: dict[tuple[str, int], str] = {}
    for row in map(json.loads, (run / "results.jsonl").open()):
        if row.get("found_scripts") and "page" in row:
            scripts[row["book"], row["page"]] = row["found_scripts"][0] if len(row["found_scripts"]) == 1 else ""
    counts: dict[str, Counter] = defaultdict(Counter)
    books: dict[tuple[str, tuple[str, str]], set[str]] = defaultdict(set)
    for (book, page), script in scripts.items():
        file = run / "books" / book / "pages" / f"{page:04d}.txt"
        if not script or not file.exists():
            continue
        for pair, n in count_page(file.read_text(), script).items():
            counts[script][pair] += n
            books[script, pair].add(book)
    body, said = "", []
    for script in sorted(counts):
        kept = [f"{r}>{p}" for (r, p), n in counts[script].most_common()
                if n >= MIN_COUNT and len(books[script, (r, p)]) >= MIN_BOOKS]
        if kept:
            text = "\n".join(f"        {json.dumps(line + ' ', ensure_ascii=False)}" for line in _lines(kept))
            body += f'    "{script}": (\n{text}\n    ),\n'
        said.append(f"{script}: {len(kept)} of {len(counts[script])} confusions kept")
    n = len({book for book, _ in scripts})
    dest.write_text(HEADER.format(books=n, run=run.name) + body + FOOTER)
    return f"wrote {dest} from {n} books; " + "; ".join(said)
