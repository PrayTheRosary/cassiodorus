"""Stage 6, font loop: styles, glyph clusters and letter corrections, pass after pass until they settle.

The loop refines its labels and clusters pass after pass on its own copy of the book; the stage's input
is left as it was, and every run starts from fresh loop parts.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections import Counter
from dataclasses import asdict

from cassiodorus.shared.core.stage_runner import MissingTool, RunEnvironment, stage, add_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Flag, WordRef
from cassiodorus.stages.first_read.script_boundaries import reread_words
from cassiodorus.stages.first_read.reader_routing import Router
from cassiodorus.stages.first_read.first_read_stage import build_router
from .loop_control import LabelPolicy, Placement, run_font_loop
from .loop_files import FONT_LOOP_STAGE, find_loop_report_path

MAX_REPORTED_PAGES = 10  # pages named in the report for their doubtful words


@stage(*FONT_LOOP_STAGE, "2", slots=("font_loop", "recognizers"),
       reads=("font_loop", "tesseract", "first_read", "kraken"))
def rebuild_fonts(book: Book, environment: RunEnvironment) -> Book:
    make_parts = environment.tools.font_loop
    if make_parts is None:
        return add_flags(book, Flag(-1, "font loop skipped: no parts chosen for it; original fonts not rebuilt"))
    parts, book_copy, loop_flags = make_parts(workers=environment.workers), copy.deepcopy(book), []
    if missing := [program for program in parts.programs if shutil.which(program) is None]:
        raise MissingTool(f"stage 6 rebuilds the typefaces with {', '.join(missing)}, which is not installed "
                          "(--set font_loop.fonts=0 --set font_loop.initials=0 does without)")
    router = build_router(book_copy, environment)

    def reread(word_refs: list[WordRef]) -> int:
        changed_count, notes = _reread_in_place(router, book_copy, word_refs, environment.workspace)
        loop_flags.extend(Flag(-1, f"font loop: {note}") for note in notes)
        return changed_count

    profile = environment.profile
    report = run_font_loop(book_copy, environment.workspace, parts, profile.max_font_iterations,
                           profile.font_loop_min_gain, LabelPolicy(profile.relabel_margin, profile.min_style_support),
                           reread)
    if parts.initials is not None and book_copy.styles and any(page.initials for page in book_copy.pages):
        placed_count = parts.initials(book_copy, environment.workspace)
        known_count = sum(len(page.initials) for page in book_copy.pages)
        loop_flags.append(
            Flag(-1, f"initials: {placed_count} of {known_count} drop caps of known letter set in their own fonts")
        )
    report_path = find_loop_report_path(environment.workspace)
    report_path.write_text(json.dumps({"stopped_because": report.stopped_because,
                                       "passes": [asdict(p) for p in report.passes],
                                       "corrections": getattr(parts.corrector, "changes", []),
                                       "letters_learned": report.letters_learned,
                                       "words": getattr(parts.words, "changes", []),
                                       "words_moved": report.placement.moved,
                                       "words_doubted": report.placement.doubted},
                                      indent=1, ensure_ascii=False))
    return add_flags(book_copy, *loop_flags, *_flag_doubted_words(report.placement))


def _reread_in_place(router: Router, book: Book, word_refs: list[WordRef],
                     workspace: Workspace) -> tuple[int, list[str]]:
    """Read the named words again with a recognizer for their (new) script, replacing them in `book`, the
    loop's own copy. Returns how many words' text changed, and notes for the report."""
    line_places = {(page.index, line.id): (page, region, li)
                   for page in book.pages for region in page.regions for li, line in enumerate(region.lines)}
    targets_by_region: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for word_ref in word_refs:
        page, region, line_idx = line_places[(word_ref.page, word_ref.line_id)]
        targets_by_region.setdefault((page.index, region.id), []).append((line_idx, word_ref.index))
    regions = {(page.index, region.id): (page, region) for page in book.pages for region in page.regions}
    changed_count, notes = 0, []
    for region_key, targets in targets_by_region.items():
        page, region = regions[region_key]
        new_words, region_changed_count, region_notes = reread_words(router, page, region, targets, workspace)
        for (line_idx, word_idx), word in new_words.items():
            region.lines[line_idx].words[word_idx] = word
        changed_count += region_changed_count
        notes += region_notes
    return changed_count, notes


def _flag_doubted_words(placement: Placement) -> list[Flag]:
    """The pages with the most words that do not look like their print: the first to look at."""
    if not placement.doubted:
        return []
    worst_pages = Counter(page for page, _, _ in placement.doubted).most_common(MAX_REPORTED_PAGES)
    return [Flag(-1, f"{len(placement.doubted)} of {placement.words} words hold a letter unlike the print it stands on "
                     "(font_loop/loop.json, words_doubted): misread, or set in the wrong place; most are on pages "
                     + ", ".join(f"{page} ({n})" for page, n in worst_pages))]
