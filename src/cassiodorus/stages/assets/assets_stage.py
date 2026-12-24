"""Stage 6, assets: crops of figures and of regions that fell back to an image, and the inks the text is in."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.core.stage_runner import RunEnvironment, stage
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Page, Provenance, Region, RegionType
from cassiodorus.stages.first_read.unread_pages import UNREAD_PAGE_REASON
from .crop_assets import AssetCropper
from .ink_colors import find_inks


@stage(6, "assets", "2")
def crop_images(book: Book, environment: RunEnvironment) -> Book:
    cropper, dest_dir = AssetCropper(), environment.workspace.make_output_folder("images")
    pages = []
    for page in book.pages:
        cropped = [_crop_region(cropper, page, region, dest_dir, environment.workspace) for region in page.regions]
        pages.append(replace(page, regions=[region for region in cropped if region is not None]))
    return find_inks(replace(book, pages=pages), environment.workspace, environment.workers)


def _crop_region(cropper: AssetCropper, page: Page, region: Region, dest_dir: Path,
                 workspace: Workspace) -> Region | None:
    """The region with its image; None when all of its image is set as text."""
    wants_image = region.type == RegionType.FIGURE or region.fallback_image is not None
    if not wants_image:
        return region
    box = region.box
    if region.fallback_image:  # an image made before: the page's decoration, in gray
        layer_path = workspace.to_absolute(region.fallback_image)
        typeset_boxes = [replace(i.letter.box, x=i.letter.box.x - box.x, y=i.letter.box.y - box.y)
                         for i in page.initials if i.letter.style_id is not None]
        if typeset_boxes:
            layer_path = cropper.clear(layer_path, typeset_boxes, dest_dir / f"{region.id}.png")
            if layer_path is None:
                return None
            region = replace(region, fallback_image=workspace.to_relative(layer_path))
        colored_path = cropper.color_layer(page, layer_path, (box.x, box.y, box.w, box.h),
                                           dest_dir / f"{region.id}.png", workspace)
        return replace(region, fallback_image=workspace.to_relative(colored_path)) if colored_path else region
    path = cropper.crop(page, (box.x, box.y, box.w, box.h), dest_dir / f"{region.id}.png", workspace,
                        print_only=region.type in TEXT_REGIONS,
                        ink_only=region.fallback_reason == UNREAD_PAGE_REASON)
    return replace(region, fallback_image=workspace.to_relative(path),
                   provenance=[*region.provenance, Provenance("assets", cropper.name)])
