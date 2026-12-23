"""Stage 4, font loop: styles, glyph clusters and letter corrections, pass after pass until they settle.

The loop refines its labels and clusters pass after pass on its own copy of the book; the stage's input
is left as it was, and every run starts from fresh loop parts.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections import Counter
from dataclasses import asdict

from cassiodorus.shared.core.stage_runner import MissingTool, RunEnv, stage, with_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Flag, WordRef
from cassiodorus.stages.first_read.script_boundaries import reread_words
from cassiodorus.stages.first_read.reader_routing import Router
from cassiodorus.stages.first_read.first_read_stage import readers
from .loop_control import LabelPolicy, Placement, run_font_loop

WORST_PAGES = 10  # pages named in the report for their doubtful words

def _reread_in_place(router: Router, book: Book, refs: list[WordRef], workspace: Workspace) -> tuple[int, list[str]]:
    """Read the named words again with a recognizer for their (new) script, replacing them in `book`, the
    loop's own copy. Returns how many words' text changed, and notes for the report."""
    where = {(page.index, line.id): (page, region, li)
             for page in book.pages for region in page.regions for li, line in enumerate(region.lines)}
    grouped: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for ref in refs:
        page, region, li = where[(ref.page, ref.line_id)]
        grouped.setdefault((page.index, region.id), []).append((li, ref.index))
    regions = {(page.index, region.id): (page, region) for page in book.pages for region in page.regions}
    changed, notes = 0, []
    for key, targets in grouped.items():
        page, region = regions[key]
        new_words, n, more = reread_words(router, page, region, targets, workspace)
        for (li, wi), word in new_words.items():
            region.lines[li].words[wi] = word
        changed += n
        notes += more
    return changed, notes


def _doubt_flags(placement: Placement) -> list[Flag]:
    """The pages with the most words that do not look like their print: the first to look at."""
    if not placement.doubted:
        return []
    pages = Counter(page for page, _, _ in placement.doubted).most_common(WORST_PAGES)
    return [Flag(-1, f"{len(placement.doubted)} of {placement.words} words hold a letter unlike the print it stands on "
                     "(font_loop/loop.json, words_doubted): misread, or set in the wrong place; most are on pages "
                     + ", ".join(f"{page} ({n})" for page, n in pages))]


@stage(4, "font_loop", "2", slots=("font_loop", "recognizers", "judge"),
       reads=("font_loop", "tesseract", "first_read", "kraken"))
def rebuild_fonts(book: Book, env: RunEnv) -> Book:
    make_parts = env.tools.font_loop
    if make_parts is None:
        return with_flags(book, Flag(-1, "font loop skipped: no parts chosen for it; original fonts not rebuilt"))
    parts, work, loop_flags = make_parts(workers=env.workers), copy.deepcopy(book), []
    if missing := [program for program in parts.programs if shutil.which(program) is None]:
        raise MissingTool(f"stage 4 rebuilds the typefaces with {', '.join(missing)}, which is not installed "
                          "(--set font_loop.fonts=0 --set font_loop.initials=0 does without)")
    router = readers(work, env)

    def reread(refs: list[WordRef]) -> int:
        changed, notes = _reread_in_place(router, work, refs, env.workspace)
        loop_flags.extend(Flag(-1, f"font loop: {note}") for note in notes)
        return changed

    profile = env.profile
    report = run_font_loop(work, env.workspace, parts, profile.max_font_iterations, profile.font_loop_min_gain,
                           LabelPolicy(profile.relabel_margin, profile.min_style_support), reread)
    if parts.initials is not None and work.styles and any(page.initials for page in work.pages):
        placed = parts.initials(work, env.workspace)
        known = sum(len(page.initials) for page in work.pages)
        loop_flags.append(Flag(-1, f"initials: {placed} of {known} drop caps of known letter set in their own fonts"))
    out = env.workspace.stage_dir(4, "font_loop") / "loop.json"
    out.write_text(json.dumps({"stopped_because": report.stopped_because,
                               "passes": [asdict(p) for p in report.passes],
                               "corrections": getattr(parts.corrector, "changes", []),
                               "letters_learned": report.letters_learned,
                               "words": getattr(parts.words, "changes", []),
                               "words_moved": report.placement.moved,
                               "words_doubted": report.placement.doubted},
                              indent=1, ensure_ascii=False))
    return with_flags(work, *loop_flags, *_doubt_flags(report.placement))
