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

MAX_CONFUSION_CHARS = 3  # characters on either side of a confusion
MIN_CONFUSION_BOOKS = 3
MIN_CONFUSION_COUNT = 4
APOSTROPHE_TRANSLATION = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'"})
BODY_TEXTS_PATTERN = re.compile(r"# gold body\n(.*?)\n\n# hypothesis body\n(.*?)\n\n# gold furniture\n", re.DOTALL)
MODULE_HEADER = '''"""Letters the recognizers read for others: (as read, as printed), by script, the commonest first.

Written by `cassiodorus confusions` from {books} train books ({run}); don't edit it by hand. Kept as code so that the
stage's cache key covers it. A letter lost in reading stands with the letter before it: c for c'.
"""

from __future__ import annotations

CONFUSIONS_BY_SCRIPT = {{
'''
MODULE_FOOTER = '''}


def list_confusions(script: str) -> list[tuple[str, str]]:
    """The confusions met in print of this script (ISO 15924); those of roman type for a script not listed."""
    return [tuple(pair.split(">")) for pair in CONFUSIONS_BY_SCRIPT.get(script, CONFUSIONS_BY_SCRIPT["Latn"]).split()]
'''


def learn_confusions(run_dir: Path, corpus: Path, table_file: Path) -> str:
    """Counts the confusions of a bench run over train books and writes the table; returns a summary."""
    _require_train(run_dir, corpus)
    scripts: dict[tuple[str, int], str] = {}
    for row in map(json.loads, (run_dir / "results.jsonl").open()):
        if row.get("found_scripts") and "page" in row:
            scripts[row["book"], row["page"]] = row["found_scripts"][0] if len(row["found_scripts"]) == 1 else ""
    counts: dict[str, Counter] = defaultdict(Counter)
    books: dict[tuple[str, tuple[str, str]], set[str]] = defaultdict(set)
    for (book, page), script in scripts.items():
        page_file = run_dir / "books" / book / "pages" / f"{page:04d}.txt"
        if not script or not page_file.exists():
            continue
        for pair, count in count_page_confusions(page_file.read_text(), script).items():
            counts[script][pair] += count
            books[script, pair].add(book)
    table_body, summaries = "", []
    for script in sorted(counts):
        kept = [f"{r}>{p}" for (r, p), n in counts[script].most_common()
                if n >= MIN_CONFUSION_COUNT and len(books[script, (r, p)]) >= MIN_CONFUSION_BOOKS]
        if kept:
            text = "\n".join(f"        {json.dumps(line + ' ', ensure_ascii=False)}" for line in _wrap_pairs(kept))
            table_body += f'    "{script}": (\n{text}\n    ),\n'
        summaries.append(f"{script}: {len(kept)} of {len(counts[script])} confusions kept")
    count = len({book for book, _ in scripts})
    table_file.write_text(MODULE_HEADER.format(books=count, run=run_dir.name) + table_body + MODULE_FOOTER)
    return f"wrote {table_file} from {count} books; " + "; ".join(summaries)


def count_page_confusions(text: str, script: str = "Latn") -> Counter:
    """The confusions on one scored page of a bench run (its pages/NNNN.txt). A Fraktur page transcribed without
    long s is left counts: it would teach round s for every ſ read as f."""
    body_texts = BODY_TEXTS_PATTERN.search(text)
    if not body_texts or (script == "Latf" and "ſ" not in body_texts[1]):
        return Counter()
    gold, read = (unicodedata.normalize("NFC", t).translate(APOSTROPHE_TRANSLATION).split()
                  for t in body_texts.groups())
    counts: Counter = Counter()
    for operation, read_start, read_end, gold_start, gold_end in difflib.SequenceMatcher(None, read, gold,
                                                                                         False).get_opcodes():
        if operation == "replace" and read_end - read_start == gold_end - gold_start:
            counts.update(pair for r, g in zip(read[read_start:read_end], gold[gold_start:gold_end])
                          if (pair := find_confusion(r, g)))
    return counts


def find_confusion(read: str, printed: str) -> tuple[str, str] | None:
    """The one place where two words differ, as (read, printed), or None when it is no confusion of letters."""
    spans = [s for s in difflib.SequenceMatcher(None, read, printed, False).get_opcodes() if s[0] != "equal"]
    if len(spans) != 1:
        return None
    _, read_start, read_end, printed_start, printed_end = spans[0]
    # lost or put in: with the letter before, or after at the word's start
    if read_start == read_end or printed_start == printed_end:
        if read_start and printed_start:
            read_start, printed_start = read_start - 1, printed_start - 1
        else:
            read_end, printed_end = read_end + 1, printed_end + 1
    read_letters, printed_letters = read[read_start:read_end], printed[printed_start:printed_end]
    if (not (0 < len(read_letters) <= MAX_CONFUSION_CHARS and 0 < len(printed_letters) <= MAX_CONFUSION_CHARS)
        or ">" in read_letters):
        return None
    if not all(ch.isalpha() or ch == "'" for ch in printed_letters) or not any(ch.isalpha() for ch in printed_letters):
        return None
    # the same letters but for case, punctuation beside them, or the ways of writing one letter (ſ and s, ş and ș)
    plain_forms = ["".join(ch for ch in adjust(t).lower() if ch.isalnum() or ch == "'")
                   for t in (read_letters, printed_letters)]
    return None if plain_forms[0] == plain_forms[1] else (read_letters, printed_letters)


def _require_train(run_dir: Path, corpus: Path) -> None:
    """Refuses a run of anything but train books: a table learned from the others would spoil their scores."""
    from cassiodorus.offline.evaluation.benchmark import find_books

    train_keys = {b.key for b in find_books(corpus, "train")}
    other_keys = set((run_dir / "books.txt").read_text().split()) - train_keys
    if other_keys:
        raise ValueError(f"{run_dir} holds books that are not of the train split: {', '.join(sorted(other_keys)[:3])}")


def _wrap_pairs(pairs: list[str], width: int = 110) -> list[str]:
    lines = [""]
    for pair in pairs:
        if len(lines[-1]) + len(pair) + 1 > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {pair}".strip()
    return lines
