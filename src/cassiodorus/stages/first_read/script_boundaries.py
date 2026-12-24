"""Script boundaries: which writing system, and which form of Latin, each word is in.

Stage 3 makes the first estimate, so each word reaches a recognizer for its script. The font
loop re-decides every word on every pass with the rebuilt fonts as evidence (font_loop/) and sends
the words whose script changed back here to be read again.

Without a script tagger, the first estimate comes from the recognized characters alone. That catches
words a multi-script recognizer read in their own script, but not a Cyrillic word that a Latin-only
model read as Latin letters; those are left for the loop, where they match no Latin font well.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import replace

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page, Region, Word
from cassiodorus.shared.text.writing_systems import (
    SupportLevel,
    has_mixed_scripts,
    get_script_info,
    find_text_script,
    to_script,
)
from .reader_routing import Router


def replace_words(region: Region, new_words: dict[tuple[int, int], Word]) -> Region:
    """The region with the words at these (line index, word index) positions replaced."""
    if not new_words:
        return region
    changed_lines = {li for li, _ in new_words}
    lines = [replace(line, words=[new_words.get((li, wi), w) for wi, w in enumerate(line.words)])
             if li in changed_lines else line for li, line in enumerate(region.lines)]
    return replace(region, lines=lines)


def label_from_text(region: Region) -> tuple[Region, list[str]]:
    """The region with scripts the tagger left empty filled in, look-alike letters resolved, and line and
    region scripts set; and notes for the quality report."""
    notes, lines = [], []
    for line in region.lines:
        inherited = line.script or region.script
        words = []
        for word_idx, word in enumerate(line.words):
            word, is_rewritten = _relabel_word(word, inherited)
            if is_rewritten:
                notes.append(f"{line.id} word {word_idx}: look-alike letters set to {word.script}")
            words.append(word)
        lines.append(replace(line, words=words, script=_find_majority(w.script for w in words) or inherited))
    return replace(region, lines=lines, script=region.script or _find_majority(ln.script for ln in lines)), notes


def find_misread_words(router: Router, backend: str, region: Region) -> list[tuple[int, int]]:
    """(line index, word index) of words labelled with a script the backend that read them does not read."""
    return [(li, wi) for li, line in enumerate(region.lines) for wi, w in enumerate(line.words)
            if w.script and not router.can_read_script(backend, w.script)]


def reread_words(router: Router, page: Page, region: Region, targets: list[tuple[int, int]],
                 workspace: Workspace) -> tuple[dict[tuple[int, int], Word], int, list[str]]:
    """Read the target words (line index, word index) again with a recognizer for each one's script.

    Returns the new words by position, how many words' text changed, and notes for the quality report.
    """
    changed_count, notes, new_words = 0, [], {}
    by_script: dict[str, list[tuple[int, int]]] = {}
    for line_idx, word_idx in targets:
        by_script.setdefault(region.lines[line_idx].words[word_idx].script or "", []).append((line_idx, word_idx))
    for script, group in by_script.items():
        support = get_script_info(script).support
        if support != SupportLevel.FULL:
            notes.append(f"{len(group)} word(s) in {script} ({support.value}) kept as first read")
            continue
        routed = router.reread(page, region, [region.lines[li].words[wi] for li, wi in group], script, workspace)
        if routed is None:
            notes.append(f"{len(group)} word(s) in {script}: no recognizer read them well; kept as first read")
            continue
        for (line_idx, word_idx), new_word in zip(group, routed.words):
            old_word = region.lines[line_idx].words[word_idx]
            new_word = replace(new_word, script=script, language=new_word.language or old_word.language,
                               style_id=new_word.style_id or old_word.style_id)
            changed_count += new_word.text != old_word.text
            new_words[line_idx, word_idx] = new_word
    return new_words, changed_count, notes


def _relabel_word(word: Word, inherited: str | None) -> tuple[Word, bool]:
    """The word with a script (from its letters where the tagger left none) and look-alike letters from
    another script rewritten into its own; and whether letters were rewritten."""
    script = word.script
    if script is None:
        from_text = find_text_script(word.text)
        is_inherited = from_text is None or (inherited is not None and _are_compatible(from_text, inherited))
        script = inherited if is_inherited else from_text
        word = replace(word, script=script)
    if not script or not has_mixed_scripts(word.text):
        return word, False
    fixed = to_script(word.text, script)
    if fixed == word.text:
        return word, False
    return replace(word, text=fixed, glyphs=[replace(g, text=to_script(g.text, script)) for g in word.glyphs]), True


def _are_compatible(a: str, b: str) -> bool:
    """Same script, counting Fraktur and Antiqua as one: the characters cannot tell them apart."""
    return a == b or {a, b} <= {"Latn", "Latf"}


def _find_majority(codes: Iterable[str | None]) -> str | None:
    counted = Counter(c for c in codes if c)
    return counted.most_common(1)[0][0] if counted else None
