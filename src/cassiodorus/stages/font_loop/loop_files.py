"""What stage 6 leaves beside its book: the rebuilt fonts, and a report of the loop's passes."""

from __future__ import annotations

from pathlib import Path

from cassiodorus.shared.core.workspace import Workspace

FONT_LOOP_STAGE = 6, "font_loop"  # its number and name


def find_font_path(workspace: Workspace, file_name: str) -> Path:
    return workspace.make_stage_folder(*FONT_LOOP_STAGE) / "fonts" / file_name


def find_loop_report_path(workspace: Workspace) -> Path:
    return workspace.make_stage_folder(*FONT_LOOP_STAGE) / "loop.json"
