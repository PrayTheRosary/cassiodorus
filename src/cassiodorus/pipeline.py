"""The pipeline: the eight stages called in order, each on the previous one's result.

A stage is skipped when its cached output was made from the same input (the previous stage's output)
under the same key: profile, stage version, the code the stage can run, its tools and the settings it
reads, so a change reruns the stages it could affect and no others. Under a profile without network
access, every stage runs inside the network guard. Both are done by the @stage decorator (core/run.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

from .assets.stage import crop_images
from .core.config import Profile
from .core.run import Run, RunEnv, StageOutcome
from .core.workspace import create_workspace
from .emit.stage import write_outputs
from .ingest.stage import extract_pages
from .layout.stage import find_regions
from .preprocess.stage import clean_pages
from .recognize.stage import read_text
from .structure.stage import mark_structure
from .tools import Toolkit
from .typography.stage import rebuild_fonts

log = logging.getLogger(__name__)

STAGES = (extract_pages, clean_pages, find_regions, read_text, rebuild_fonts, mark_structure, crop_images,
          write_outputs)


def run_pipeline(source: Path, work_dir: Path, profile: Profile, tools: Toolkit,
                 first: int = 0, last: int = len(STAGES) - 1, force: bool = False,
                 workers: int = 1) -> list[StageOutcome]:
    """Run stages first..last on `source` in `work_dir`; `workers` pages at once in page-by-page stages."""
    ws = create_workspace(work_dir, source)
    log.info("book %s, work folder %s, profile %s, %d page workers", source.name, work_dir, profile.name, workers)
    env = RunEnv(ws, profile, tools, workers)
    run = Run(ws, first, last, force)
    book = extract_pages(run.start(), env)
    book = clean_pages(book, env)
    book = find_regions(book, env)
    book = read_text(book, env)
    book = rebuild_fonts(book, env)
    book = mark_structure(book, env)
    book = crop_images(book, env)
    write_outputs(book, env)
    return run.outcomes
