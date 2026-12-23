"""Stage 6, assets: crops of figures and of regions that fell back to an image, and the inks the text is in."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.core.stage_runner import RunEnv, stage, with_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Page, Provenance, Region, RegionType
from .ink_colors import find_inks


def _crop_region(cropper, page: Page, region: Region, dest_dir: Path,
                 workspace: Workspace) -> tuple[Region | None, list[Flag]]:
    """The region with its image, and what went wrong; no region when all of its image is set as text."""
    wants_image = region.type == RegionType.FIGURE or region.fallback_image is not None
    if not wants_image:
        return region, []
    b = region.box
    if region.fallback_image:  # an image made before: the page's decoration, in gray
        layer = workspace.to_absolute(region.fallback_image)
        typeset = [replace(i.letter.box, x=i.letter.box.x - b.x, y=i.letter.box.y - b.y) for i in page.initials
                   if i.letter.style_id is not None]
        if cropper and typeset:
            layer = cropper.clear(layer, typeset, dest_dir / f"{region.id}.png")
            if layer is None:
                return None, []
            region = replace(region, fallback_image=workspace.rel(layer))
        colored = cropper and cropper.color_layer(page, layer, (b.x, b.y, b.w, b.h), dest_dir / f"{region.id}.png",
                                                  workspace)
        return (replace(region, fallback_image=workspace.rel(colored)) if colored else region), []
    if cropper is None:
        region = replace(region, fallback_image=region.fallback_image if region.fallback_image is not None else "")
        return region, [Flag(page.index, "crop not produced: no cropper chosen", region.id)]
    path = cropper.crop(page, (b.x, b.y, b.w, b.h), dest_dir / f"{region.id}.png", workspace,
                        print_only=region.type in TEXT_REGIONS)
    return replace(region, fallback_image=workspace.rel(path),
                   provenance=[*region.provenance, Provenance("assets", cropper.name)]), []


@stage(6, "assets", "2", slots=("cropper",))
def crop_images(book: Book, env: RunEnv) -> Book:
    cropper, dest_dir = env.tools.cropper, env.workspace.out_dir("images")
    pages, flags = [], []
    for page in book.pages:
        cropped = [_crop_region(cropper, page, region, dest_dir, env.workspace) for region in page.regions]
        pages.append(replace(page, regions=[region for region, _ in cropped if region is not None]))
        flags += [f for _, region_flags in cropped for f in region_flags]
    return with_flags(find_inks(replace(book, pages=pages), env.workspace, env.workers), *flags)
