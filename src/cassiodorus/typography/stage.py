"""Stage 4, typography: the font loop (styles, glyph clusters, letter corrections) until it settles."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

from ..core.run import RunEnv, add_flag, stage
from ..model import Book
from ..recognize.boundaries import reread_refs
from ..recognize.router import Router
from ..recognize.stage import adopt_decisions
from .loop import LabelPolicy, run_font_loop

log = logging.getLogger(__name__)


@stage(4, "typography", "2")
def rebuild_fonts(book: Book, env: RunEnv) -> Book:
    parts = env.tools.typography
    if parts is None:
        add_flag(book, -1, "typography skipped: no font-loop parts chosen; original fonts not rebuilt")
        return book
    adopt_decisions(book, env)
    router = Router(env.tools.recognizers, env.profile, env.tools.judge)

    def reread(refs):
        changed, notes = reread_refs(router, book, refs, env.workspace)
        for note in notes:
            add_flag(book, -1, f"typography loop: {note}")
        return changed

    profile = env.profile
    report = run_font_loop(book, env.workspace, parts, profile.max_font_iterations, profile.font_loop_min_gain,
                           LabelPolicy(profile.relabel_margin, profile.min_style_support), reread)
    for p in report.passes:
        log.info("typography pass %d: %d clusters, %d cuts moved, match %.4f, %d letters corrected",
                 p.iteration, p.clusters.clusters, p.clusters.moved, p.mean_match, p.corrections)
    log.info("typography: stopped (%s)", report.stopped_because)
    out = env.workspace.stage_dir(4, "typography") / "loop.json"
    out.write_text(json.dumps({"stopped_because": report.stopped_because,
                               "passes": [asdict(p) for p in report.passes],
                               "corrections": getattr(parts.corrector, "changes", [])},
                              indent=1, ensure_ascii=False))
    return book
