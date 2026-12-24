"""Stage 8, assets: crops of figures and of regions that fell back to an image, and the inks the text is in."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Page, Provenance, Region, RegionType
from cassiodorus.stages.special_blocks.table_reading import PICTURE_ID_PART
from cassiodorus.stages.complete_read.unread_pages import UNREAD_PAGE_REASON
from .crop_assets import AssetCropper
from .ink_colors import find_inks
from .leaf_back import LeafBack, find_leaf_back


@stage(8, "assets", "3")
def crop_images(book: Book, environment: RunEnvironment) -> Book:
    leaf_backs = _find_leaf_backs(book, environment)
    cropper, dest_dir = AssetCropper(leaf_backs), environment.workspace.make_output_folder("images")
    pages = []
    for page in book.pages:
        cropped = [_crop_region(cropper, page, region, dest_dir, environment.workspace) for region in page.regions]
        pages.append(replace(page, regions=[region for region in cropped if region is not None]))
    return find_inks(replace(book, pages=pages), environment.workspace, environment.workers)


def _find_leaf_backs(book: Book, environment: RunEnvironment) -> dict[int, LeafBack]:
    """For the pages with pictures, the page that shows through them, by page index. The other layers of stages 4 and 5
    hold ink alone."""
    neighbors = {page.index: book.pages[max(page_idx - 1, 0):page_idx] + book.pages[page_idx + 1:page_idx + 2]
                 for page_idx, page in enumerate(book.pages)}
    pages = [page for page in book.pages
             if any(_wants_image(region) and (region.fallback_image is None or PICTURE_ID_PART in region.id)
                    for region in page.regions)]
    backs = map_pages(environment.workers, "print of the leaf's other side", pages,
                      lambda page: find_leaf_back(page, neighbors[page.index], environment.workspace))
    return {page.index: back for page, back in zip(pages, backs) if back is not None}


def _crop_region(cropper: AssetCropper, page: Page, region: Region, dest_dir: Path,
                 workspace: Workspace) -> Region | None:
    """The region with its image; None when all of its image is set as text."""
    if not _wants_image(region):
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
        finished_path = cropper.finish_layer(page, layer_path, (box.x, box.y, box.w, box.h),
                                             dest_dir / f"{region.id}.png", workspace)
        return replace(region, fallback_image=workspace.to_relative(finished_path)) if finished_path else region
    path = cropper.crop(page, (box.x, box.y, box.w, box.h), dest_dir / f"{region.id}.png", workspace,
                        print_only=region.type in TEXT_REGIONS,
                        ink_only=region.fallback_reason == UNREAD_PAGE_REASON)
    return replace(region, fallback_image=workspace.to_relative(path),
                   provenance=[*region.provenance, Provenance("assets", cropper.name)])


def _wants_image(region: Region) -> bool:
    return region.type == RegionType.FIGURE or region.fallback_image is not None
