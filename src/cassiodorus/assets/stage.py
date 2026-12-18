"""Stage 6, assets: crops of figures and of regions that fell back to an image."""

from __future__ import annotations

from ..core.run import RunEnv, add_flag, stage
from ..model import Book, Provenance, RegionType


@stage(6, "assets", "1")
def crop_images(book: Book, env: RunEnv) -> Book:
    cropper = env.tools.cropper
    dest_dir = env.workspace.out_dir("images")
    for page in book.pages:
        for region in page.regions:
            wants_image = region.type == RegionType.FIGURE or region.fallback_image is not None
            if not wants_image or region.fallback_image:
                continue
            if cropper is None:
                add_flag(book, page.index, "crop not produced: no cropper chosen", region.id)
                region.fallback_image = region.fallback_image if region.fallback_image is not None else ""
                continue
            b = region.box
            path = cropper.crop(page, (b.x, b.y, b.w, b.h), dest_dir / f"{region.id}.png", env.workspace)
            region.fallback_image = env.workspace.rel(path)
            region.provenance.append(Provenance("assets", cropper.name))
    return book
