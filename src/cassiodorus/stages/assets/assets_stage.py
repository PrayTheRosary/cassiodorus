"""Stage 6, assets: crops of figures and of regions that fell back to an image, and the inks the text is in."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Flag, Page, Provenance, Region, RegionType
from cassiodorus.stages.first_read.unread_pages import UNREAD_PAGE_REASON
from .ink_colors import find_inks


@stage(6, "assets", "2", slots=("cropper",))
def crop_images(book: Book, environment: RunEnvironment) -> Book:
    cropper, dest_dir = environment.tools.cropper, environment.workspace.make_output_folder("images")
    pages, flags = [], []
    for page in book.pages:
        cropped = [_crop_region(cropper, page, region, dest_dir, environment.workspace) for region in page.regions]
        pages.append(replace(page, regions=[region for region, _ in cropped if region is not None]))
        flags += [f for _, region_flags in cropped for f in region_flags]
    return add_flags(find_inks(replace(book, pages=pages), environment.workspace, environment.workers), *flags)


def _crop_region(cropper, page: Page, region: Region, dest_dir: Path,
                 workspace: Workspace) -> tuple[Region | None, list[Flag]]:
    """The region with its image, and what went wrong; no region when all of its image is set as text."""
    wants_image = region.type == RegionType.FIGURE or region.fallback_image is not None
    if not wants_image:
        return region, []
    box = region.box
    if region.fallback_image:  # an image made before: the page's decoration, in gray
        layer_path = workspace.to_absolute(region.fallback_image)
        typeset_boxes = [replace(i.letter.box, x=i.letter.box.x - box.x, y=i.letter.box.y - box.y)
                         for i in page.initials if i.letter.style_id is not None]
        if cropper and typeset_boxes:
            layer_path = cropper.clear(layer_path, typeset_boxes, dest_dir / f"{region.id}.png")
            if layer_path is None:
                return None, []
            region = replace(region, fallback_image=workspace.to_relative(layer_path))
        colored_path = cropper and cropper.color_layer(page, layer_path, (box.x, box.y, box.w, box.h),
                                                       dest_dir / f"{region.id}.png",
                                                       workspace)
        return (replace(region, fallback_image=workspace.to_relative(colored_path)) if colored_path else region), []
    if cropper is None:
        region = replace(region, fallback_image=region.fallback_image if region.fallback_image is not None else "")
        return region, [Flag(page.index, "crop not produced: no cropper chosen", region.id)]
    path = cropper.crop(page, (box.x, box.y, box.w, box.h), dest_dir / f"{region.id}.png", workspace,
                        print_only=region.type in TEXT_REGIONS,
                        ink_only=region.fallback_reason == UNREAD_PAGE_REASON)
    return replace(region, fallback_image=workspace.to_relative(path),
                   provenance=[*region.provenance, Provenance("assets", cropper.name)]), []
