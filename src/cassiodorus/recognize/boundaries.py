"""Script boundaries: which writing system, and which form of Latin, each word is in.

Stage 3 makes the first estimate, so each word reaches a recognizer for its script. The typography
loop re-decides every word on every pass with the rebuilt fonts as evidence (typography.py) and sends
the words whose script changed back here to be read again.

Without a script tagger, the first estimate comes from the recognized characters alone. That catches
words a multi-script recognizer read in their own script, but not a Cyrillic word that a Latin-only
model read as Latin letters; those are left for the loop, where they match no Latin font well.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .router import Router
from ..model import Book, Line, Page, Region, WordRef
from ..text.scripts import Support, mixed_scripts, script_info, text_script, to_script
from ..core.workspace import Workspace


def _compatible(a: str, b: str) -> bool:
    """Same script, counting Fraktur and Antiqua as one: the characters cannot tell them apart."""
    return a == b or {a, b} <= {"Latn", "Latf"}


def _majority(codes: Iterable[str | None]) -> str | None:
    counted = Counter(c for c in codes if c)
    return counted.most_common(1)[0][0] if counted else None


def _resolve_lookalikes(line: Line, index: int) -> bool:
    """Rewrite a word that mixes look-alike letters from two scripts into its own script."""
    word = line.words[index]
    if not word.script or not mixed_scripts(word.text):
        return False
    fixed = to_script(word.text, word.script)
    if fixed == word.text:
        return False
    word.text = fixed
    for glyph in word.glyphs:
        glyph.text = to_script(glyph.text, word.script)
    return True


def label_from_text(region: Region) -> list[str]:
    """Fill in scripts the tagger left empty, resolve look-alike letters, set line and region scripts.

    Returns notes for the quality report.
    """
    notes = []
    for line in region.lines:
        inherited = line.script or region.script
        for i, word in enumerate(line.words):
            if word.script is None:
                from_text = text_script(word.text)
                keep = from_text is None or (inherited is not None and _compatible(from_text, inherited))
                word.script = inherited if keep else from_text
            if _resolve_lookalikes(line, i):
                notes.append(f"{line.id} word {i}: look-alike letters set to {word.script}")
        line.script = _majority(w.script for w in line.words) or inherited
    region.script = region.script or _majority(line.script for line in region.lines)
    return notes


def misread_scripts(router: Router, backend: str, region: Region) -> list[tuple[Line, int]]:
    """Words labelled with a script the backend that read them does not read."""
    return [(line, i) for line in region.lines for i, w in enumerate(line.words)
            if w.script and not router.reads_script(backend, w.script)]


def reread_words(router: Router, page: Page, region: Region, targets: list[tuple[Line, int]],
                 workspace: Workspace) -> tuple[int, list[str]]:
    """Read the target words again with a recognizer for each one's script.

    Returns how many words' text changed, and notes for the quality report.
    """
    changed, notes = 0, []
    by_script: dict[str, list[tuple[Line, int]]] = {}
    for line, i in targets:
        by_script.setdefault(line.words[i].script or "", []).append((line, i))
    for script, group in by_script.items():
        support = script_info(script).support
        if support != Support.FULL:
            notes.append(f"{len(group)} word(s) in {script} ({support.value}) kept as first read")
            continue
        routed = router.reread(page, region, [line.words[i] for line, i in group], script, workspace)
        if routed is None:
            notes.append(f"{len(group)} word(s) in {script}: no recognizer read them well; kept as first read")
            continue
        for (line, i), new in zip(group, routed.words):
            old = line.words[i]
            new.script, new.language = script, new.language or old.language
            new.style_id = new.style_id or old.style_id
            changed += new.text != old.text
            line.words[i] = new
    return changed, notes


def reread_refs(router: Router, book: Book, refs: list[WordRef], workspace: Workspace) -> tuple[int, list[str]]:
    """reread_words for words named by reference, as the typography loop names them."""
    where = {(page.index, line.id): (page, region, line)
             for page in book.pages for region in page.regions for line in region.lines}
    grouped: dict[tuple[int, str], list[tuple[Line, int]]] = {}
    for ref in refs:
        page, region, line = where[(ref.page, ref.line_id)]
        grouped.setdefault((page.index, region.id), []).append((line, ref.index))
    changed, notes = 0, []
    regions = {(page.index, region.id): (page, region) for page in book.pages for region in page.regions}
    for key, targets in grouped.items():
        page, region = regions[key]
        n, more = reread_words(router, page, region, targets, workspace)
        changed += n
        notes += more
    return changed, notes
