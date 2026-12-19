"""Stage 6, assets: crops of figures and of regions that fell back to an image."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.core.run import RunEnv, stage, with_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Flag, Page, Provenance, Region, RegionType


def _crop_region(cropper, page: Page, region: Region, dest_dir: Path,
                 workspace: Workspace) -> tuple[Region, list[Flag]]:
    wants_image = region.type == RegionType.FIGURE or region.fallback_image is not None
    if not wants_image or region.fallback_image:
        return region, []
    if cropper is None:
        region = replace(region, fallback_image=region.fallback_image if region.fallback_image is not None else "")
        return region, [Flag(page.index, "crop not produced: no cropper chosen", region.id)]
    b = region.box
    path = cropper.crop(page, (b.x, b.y, b.w, b.h), dest_dir / f"{region.id}.png", workspace)
    return replace(region, fallback_image=workspace.rel(path),
                   provenance=[*region.provenance, Provenance("assets", cropper.name)]), []


@stage(6, "assets", "1", slots=("cropper",))
def crop_images(book: Book, env: RunEnv) -> Book:
    cropper, dest_dir = env.tools.cropper, env.workspace.out_dir("images")
    pages, flags = [], []
    for page in book.pages:
        cropped = [_crop_region(cropper, page, region, dest_dir, env.workspace) for region in page.regions]
        pages.append(replace(page, regions=[region for region, _ in cropped]))
        flags += [f for _, region_flags in cropped for f in region_flags]
    return with_flags(replace(book, pages=pages), *flags)
