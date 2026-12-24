"""Stage 0 tools: page images out of a PDF (pikepdf, Poppler), a DjVu file (DjVuLibre) or a folder of images.

A page that is one image is copied out unchanged. Any other page is rendered, in color if it has any: at the
resolution of its scan when it is a scan in layers (scan_layers.py), at RENDER_DPI when it was made on a
computer. pikepdf reads the PDF's structure in process; Poppler's and DjVuLibre's programs decode and render.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pikepdf
from PIL import Image

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from .scan_layers import PageContent, find_lone_scan, find_scan_resolution, read_page_content, read_page_contents

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".jp2", ".bmp", ".pgm", ".ppm", ".pbm", ".webp"}
RENDER_DPI = 400  # for pages that hold no scan
MIN_SCAN_WIDTH_PX = 500  # a narrower image is no scan of a page...
MIN_SCAN_WIDTH_UNDER_TEXT_PX = 1200  # ...and with text drawn over it, may be the bare paper behind drawn letters
DEFAULT_DPI = 300.0  # when an image records none


@dataclass
class ExtractedPage:
    image: Path  # written inside the workspace
    width: int
    height: int
    dpi: float


def extract_source_pages(source: Path, workspace: Workspace, workers: int = 1) -> list[ExtractedPage]:
    """Every page's scan at its native resolution, from a PDF (needs Poppler), a DjVu file (needs DjVuLibre) or a folder
    of page images."""
    if source.is_dir():
        pages = []
        for page_idx, image in enumerate(list_folder_images(source)):
            page_folder = workspace.make_page_folder(page_idx)
            for old_master in page_folder.glob("master.*"):
                old_master.unlink()  # a rerun on a changed folder must not keep the previous page
            master_path = page_folder / ("master" + image.suffix.lower())
            shutil.copy2(image, master_path)
            pages.append(_build_extracted_page(master_path))
        return pages
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        page_contents = read_page_contents(source)
        return map_pages(workers, "ingest", range(len(page_contents)),
                         lambda i: _extract_pdf_page(source, i + 1, page_contents[i], workspace.make_page_folder(i)))
    if suffix == ".djvu":
        if shutil.which("ddjvu") is None:
            raise RuntimeError("DjVu source but DjVuLibre (ddjvu) is not installed")
        return map_pages(workers, "ingest", range(1, count_djvu_pages(source) + 1),
                         lambda n: extract_djvu_page(source, n, workspace.make_page_folder(n - 1)))
    raise RuntimeError(f"unsupported source {source.name}: expected a PDF, a DjVu file or a folder of images")


def list_folder_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def read_image_dpi(path: Path) -> float:
    try:
        with Image.open(path) as image:
            dpi = image.info.get("dpi")
    except OSError:
        return DEFAULT_DPI
    if dpi and dpi[0] and float(dpi[0]) > 50:
        return float(dpi[0])
    return DEFAULT_DPI


def extract_pdf_page(pdf: Path, page_number: int, page_folder: Path) -> ExtractedPage:
    """Page `page_number` (1-based) alone, as an image file in page_folder."""
    with pikepdf.open(pdf) as document:
        content = read_page_content(document.pages[page_number - 1])
    page_folder.mkdir(parents=True, exist_ok=True)
    return _extract_pdf_page(pdf, page_number, content, page_folder)


def count_djvu_pages(djvu: Path) -> int:
    return int(_run_program(["djvused", "-e", "n", str(djvu)]).strip())


def extract_djvu_page(djvu: Path, page_number: int, page_folder: Path) -> ExtractedPage:
    """Page `page_number` (1-based) rendered by ddjvu at the page's full resolution."""
    page_folder.mkdir(parents=True, exist_ok=True)
    # the page's own chunk dump carries its INFO chunk: "DjVu 1878x3074, v25, 132 dpi"
    dump = _run_program(["djvused", "-e", f"select {page_number}; dump", str(djvu)])
    dpi_match = re.search(r"INFO \[\d+\]\s+DjVu \d+x\d+, v\d+, (\d+) dpi", dump)
    dpi = float(dpi_match.group(1)) if dpi_match else None
    master_path = page_folder / "master.tif"
    _run_program(["ddjvu", "-format=tiff", f"-page={page_number}", "-quality=100", str(djvu), str(master_path)])
    return _build_extracted_page(master_path, dpi)


def _extract_pdf_page(pdf: Path, page_number: int, content: PageContent, page_folder: Path) -> ExtractedPage:
    """The page as an image file: the scan itself if the page is one image."""
    scan = find_lone_scan(content)
    if scan is not None and scan.width >= MIN_SCAN_WIDTH_PX:
        prefix = page_folder / "master"
        _run_program(["pdfimages", "-f", str(page_number), "-l", str(page_number), "-j", "-png", str(pdf), str(prefix)])
        extracted_files = sorted(page_folder.glob("master-*"))
        if len(extracted_files) == 1:
            master_path = page_folder / ("master" + extracted_files[0].suffix)
            extracted_files[0].replace(master_path)
            return _build_extracted_page(master_path, float(round(scan.horizontal_ppi)) or None)
        for extracted_file in extracted_files:
            extracted_file.unlink()
    return _render_pdf_page(pdf, page_number, _choose_render_resolution(content), page_folder)


def _choose_render_resolution(content: PageContent) -> tuple[float, float]:
    """Pixels per inch, across and down the page as it is shown."""
    across, down = find_scan_resolution(content) or (0.0, 0.0)
    min_width = MIN_SCAN_WIDTH_UNDER_TEXT_PX if content.visible_characters else MIN_SCAN_WIDTH_PX
    if across * content.width / 72 < min_width:
        return float(RENDER_DPI), float(RENDER_DPI)
    return (down, across) if content.rotation in (90, 270) else (across, down)


def _render_pdf_page(pdf: Path, page_number: int, resolution: tuple[float, float], page_folder: Path) -> ExtractedPage:
    """The page drawn at `resolution`: in color, for the rubrics of a liturgical book, or in gray if it has none."""
    rendered_path, master_path = page_folder / "rendered.ppm", page_folder / "master.png"
    # Poppler rounds the page's size up to whole pixels: a hair less keeps 2040.0001 from becoming 2041, and with it
    # every pixel of the scan in its place
    across, down = (f"{ppi - 1e-4:.4f}" for ppi in resolution)
    _run_program(["pdftoppm", "-f", str(page_number), "-l", str(page_number), "-rx", across, "-ry", down, "-singlefile",
                  str(pdf), str(rendered_path.with_suffix(""))])  # Poppler itself takes seconds to write a PNG
    image = cv2.imread(str(rendered_path), cv2.IMREAD_COLOR)
    rendered_path.unlink()
    if image is None:
        raise RuntimeError(f"pdftoppm drew no page {page_number} of {pdf.name}")
    blue, green, red = cv2.split(image)
    if np.array_equal(blue, green) and np.array_equal(green, red):
        image = green
    cv2.imwrite(str(master_path), image)
    return _build_extracted_page(master_path, float(round(resolution[0])))


def _build_extracted_page(image_path: Path, dpi: float | None = None) -> ExtractedPage:
    with Image.open(image_path) as image:
        w, h = image.size
    return ExtractedPage(image_path, w, h, dpi or read_image_dpi(image_path))


def _run_program(command: list[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{command[0]} failed ({completed.returncode}): {completed.stderr.strip()[:500]}")
    return completed.stdout
