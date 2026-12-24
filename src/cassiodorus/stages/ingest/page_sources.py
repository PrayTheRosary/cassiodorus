"""Stage 0 tools: page images out of a PDF (pikepdf, Poppler), a DjVu file (DjVuLibre) or a folder of images.

Scans are copied out at their native resolution whenever the page is exactly one image; pages that
are not (vector text, several images) are rendered at RENDER_DPI, in color if they have any. pikepdf
reads the PDF's structure in process (page count, the images each page draws and their resolution);
Poppler's and DjVuLibre's programs decode and render.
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

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".jp2", ".bmp", ".pgm", ".ppm", ".pbm", ".webp"}
RENDER_DPI = 400
DEFAULT_DPI = 300.0  # when an image records none


@dataclass
class ExtractedPage:
    image: Path  # written inside the workspace
    width: int
    height: int
    dpi: float


@dataclass
class PdfImage:
    """One image a PDF page draws (not a stencil mask or soft mask), as `pdfimages -list` shows it.

    Optional content is taken as visible. Poppler hides an image whose optional-content group it cannot
    look up (two scans in the corpus draw 1x1 fills that way); here such images count. On the 670
    corpus pages compared, that is the only difference, and it never changes how a page is extracted.
    """

    width: int
    height: int
    ppi: float  # pixels per inch along the image's width where it is drawn


class SourceExtractor:
    """PageExtractor for every source kind. PDFs need Poppler; DjVu files need DjVuLibre."""

    name = "poppler+djvulibre"

    def extract(self, source: Path, workspace: Workspace, workers: int = 1) -> list[ExtractedPage]:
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
            return map_pages(workers, "ingest", range(1, count_pdf_pages(source) + 1),
                             lambda n: extract_pdf_page(source, n, workspace.make_page_folder(n - 1)))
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


def count_pdf_pages(pdf: Path) -> int:
    with pikepdf.open(pdf) as document:
        return len(document.pages)


def extract_pdf_page(pdf: Path, page_number: int, page_folder: Path) -> ExtractedPage:
    """Page `page_number` (1-based) as an image file in page_folder: the scan itself if the page is one image."""
    page_folder.mkdir(parents=True, exist_ok=True)
    with pikepdf.open(pdf) as document:
        images = find_page_images(document, page_number)
    if len(images) == 1 and images[0].width >= 500:
        prefix = page_folder / "master"
        _run_program(["pdfimages", "-f", str(page_number), "-l", str(page_number), "-j", "-png", str(pdf), str(prefix)])
        extracted_files = sorted(page_folder.glob("master-*"))
        if len(extracted_files) == 1:
            master_path = page_folder / ("master" + extracted_files[0].suffix)
            extracted_files[0].replace(master_path)
            return _build_extracted_page(master_path, images[0].ppi or None)
        for extracted_file in extracted_files:
            extracted_file.unlink()
    return _render_pdf_page(pdf, page_number, page_folder)


def find_page_images(pdf: pikepdf.Pdf, page_number: int) -> list[PdfImage]:
    """The images page `page_number` (1-based) draws, in drawing order, with their resolution."""
    page = pdf.pages[page_number - 1]
    images: list[PdfImage] = []
    _collect_images(page, _find_inherited_resources(page.obj), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), set(), images)
    return images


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


def _collect_images(stream, resources, current_matrix: tuple, seen_forms: set, images: list[PdfImage]) -> None:
    """Walk a content stream with its graphics state, appending each image it draws (forms are entered)."""
    xobjects = resources.get("/XObject", {}) if resources is not None else {}
    saved_matrices = []
    for instruction in pikepdf.parse_content_stream(stream):
        if isinstance(instruction, pikepdf.ContentStreamInlineImage):
            image = instruction.iimage
            if not image.image_mask:
                _add_drawn_image(image.width, image.height, current_matrix, images)
            continue
        operator = str(instruction.operator)
        if operator == "q":
            saved_matrices.append(current_matrix)
        elif operator == "Q":
            current_matrix = saved_matrices.pop() if saved_matrices else current_matrix
        elif operator == "cm":
            current_matrix = _multiply_matrices(tuple(float(x) for x in instruction.operands), current_matrix)
        elif operator == "Do":
            xobject = xobjects.get(instruction.operands[0])
            if xobject is None:
                continue
            subtype = xobject.get("/Subtype")
            if subtype == "/Image":
                if not bool(xobject.get("/ImageMask", False)):
                    _add_drawn_image(int(xobject.Width), int(xobject.Height), current_matrix, images)
            elif subtype == "/Form" and xobject.objgen not in seen_forms:
                form_matrix = tuple(float(x) for x in xobject.get("/Matrix", (1, 0, 0, 1, 0, 0)))
                _collect_images(xobject, xobject.get("/Resources", resources),
                                _multiply_matrices(form_matrix, current_matrix),
                                seen_forms | {xobject.objgen}, images)


def _add_drawn_image(width: int, height: int, current_matrix: tuple, images: list[PdfImage]) -> None:
    if abs(current_matrix[0] * current_matrix[3] - current_matrix[1] * current_matrix[2]) < 1e-9:
        return  # drawn at zero size: nothing shows, and Poppler does not list it
    # the image fills the unit square, so its drawn width in points is the length of the CTM's x axis
    inches = (current_matrix[0] ** 2 + current_matrix[1] ** 2) ** 0.5 / 72
    images.append(PdfImage(width, height, float(round(width / inches))))


def _find_inherited_resources(node):
    # /Resources may sit on an ancestor in the page tree
    while node is not None:
        if "/Resources" in node:
            return node.Resources
        node = node.get("/Parent")
    return None


def _render_pdf_page(pdf: Path, page_number: int, page_folder: Path) -> ExtractedPage:
    """The page drawn at RENDER_DPI: in color, for the rubrics of a liturgical book, or in gray if it has none."""
    rendered_path, master_path = page_folder / "rendered.ppm", page_folder / "master.png"
    _run_program(["pdftoppm", "-f", str(page_number), "-l", str(page_number), "-r", str(RENDER_DPI), "-singlefile",
                  str(pdf), str(rendered_path.with_suffix(""))])  # Poppler itself takes seconds to write a PNG
    image = cv2.imread(str(rendered_path), cv2.IMREAD_COLOR)
    rendered_path.unlink()
    if image is None:
        raise RuntimeError(f"pdftoppm drew no page {page_number} of {pdf.name}")
    blue, green, red = cv2.split(image)
    if np.array_equal(blue, green) and np.array_equal(green, red):
        image = green
    cv2.imwrite(str(master_path), image)
    return _build_extracted_page(master_path, float(RENDER_DPI))


def _multiply_matrices(m: tuple, n: tuple) -> tuple:
    """The matrix product m x n of PDF matrices (a b c d e f): apply m, then n."""
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (a * a2 + b * c2, a * b2 + b * d2, c * a2 + d * c2, c * b2 + d * d2,
            e * a2 + f * c2 + e2, e * b2 + f * d2 + f2)


def _build_extracted_page(image_path: Path, dpi: float | None = None) -> ExtractedPage:
    with Image.open(image_path) as image:
        w, h = image.size
    return ExtractedPage(image_path, w, h, dpi or read_image_dpi(image_path))


def _run_program(command: list[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{command[0]} failed ({completed.returncode}): {completed.stderr.strip()[:500]}")
    return completed.stdout
