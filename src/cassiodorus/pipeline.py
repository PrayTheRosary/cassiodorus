"""The pipeline: the ten stages called in order, each on the previous one's result.

A stage is skipped when its cached output was made from the same input (the previous stage's output)
under the same key: profile, stage version, the code the stage can run, its tools and the settings it
reads, so a change reruns the stages it could affect and no others. Under a profile without network
access, every stage runs inside the network guard. Both are done by the @stage decorator (core/stage_runner.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

from cassiodorus.stages.assets.assets_stage import crop_images
from cassiodorus.shared.core.run_profiles import Profile
from cassiodorus.shared.core.stage_runner import Run, RunEnvironment, StageOutcome
from cassiodorus.shared.core.workspace import create_workspace
from cassiodorus.stages.emit.emit_stage import write_outputs
from cassiodorus.stages.ingest.ingest_stage import extract_pages
from cassiodorus.stages.layout.layout_stage import find_regions
from cassiodorus.stages.preprocess.preprocess_stage import clean_pages
from cassiodorus.stages.first_read.first_read_stage import read_text
from cassiodorus.stages.special_blocks.special_blocks_stage import set_special_blocks_apart
from cassiodorus.stages.complete_read.complete_read_stage import complete_text
from cassiodorus.stages.structure.structure_stage import mark_structure
from cassiodorus.toolkit import Toolkit
from cassiodorus.stages.font_loop.font_loop_stage import rebuild_fonts

log = logging.getLogger(__name__)

STAGES = (extract_pages, clean_pages, find_regions, read_text, set_special_blocks_apart, complete_text, rebuild_fonts,
          mark_structure, crop_images, write_outputs)


def run_pipeline(source: Path, work_dir: Path, profile: Profile, tools: Toolkit,
                 first_stage: int = 0, last_stage: int = len(STAGES) - 1, force: bool = False,
                 workers: int = 1) -> list[StageOutcome]:
    """Run stages first..last on `source` in `work_dir`; `workers` pages at once in page-by-page stages."""
    workspace = create_workspace(work_dir, source)
    log.info("book %s, work folder %s, profile %s, %d page workers", source.name, work_dir, profile.name, workers)
    environment = RunEnvironment(workspace, profile, tools, workers)
    run = Run(workspace, first_stage, last_stage, force)
    book = extract_pages(run.start(), environment)
    book = clean_pages(book, environment)
    book = find_regions(book, environment)
    book = read_text(book, environment)
    book = set_special_blocks_apart(book, environment)
    book = complete_text(book, environment)
    book = rebuild_fonts(book, environment)
    book = mark_structure(book, environment)
    book = crop_images(book, environment)
    write_outputs(book, environment)
    return run.outcomes
