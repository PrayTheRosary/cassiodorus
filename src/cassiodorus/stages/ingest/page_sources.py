"""Stage 0 tools: page images out of a PDF (pikepdf, Poppler), a DjVu file (DjVuLibre) or a folder of images.

Scans are copied out at their native resolution whenever the page is exactly one image; pages that
are not (vector text, several images, text of the page's own beside a figure) are rendered at RENDER_DPI.
pikepdf reads the PDF's structure in process (page count, the images each page draws and their resolution);
Poppler's and DjVuLibre's programs decode and render.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pikepdf
from PIL import Image

from cassiodorus.shared.core.workspace import Workspace


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".jp2", ".bmp", ".pgm", ".ppm", ".pbm", ".webp"}
RENDER_DPI = 400
DEFAULT_DPI = 300.0  # when an image records none
MIN_OWN_TEXT_CHARS = 20  # painted characters below which a page is not taken to have text of its own
MIN_CHARS_BESIDE_SCAN = 300  # the same beside images that take up most of the page: a line or two is a footer
MIN_MAIN_IMAGE_COVER = 0.5  # share of the page its images cover from which they take up most of it
MIN_SCAN_COVER = 0.8  # share from which all of its text is taken to be a scan's OCR layer
SHOW_TEXT_OPERATORS = frozenset({"Tj", "TJ", "'", '"'})
INVISIBLE_TEXT_MODES = (3, 7)  # text rendering modes that paint nothing: invisible, and only clipping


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
    area: float = 0.0  # square points of page it covers


class SourceExtractor:
    """PageExtractor for every source kind. PDFs need Poppler; DjVu files need DjVuLibre."""

    name = "poppler+djvulibre"

    def extract(self, source: Path, workspace: Workspace) -> list[ExtractedPage]:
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
            return [extract_pdf_page(source, n, workspace.make_page_folder(n - 1))
                    for n in range(1, count_pdf_pages(source) + 1)]
        if suffix == ".djvu":
            if shutil.which("ddjvu") is None:
                raise RuntimeError("DjVu source but DjVuLibre (ddjvu) is not installed")
            return [extract_djvu_page(source, n, workspace.make_page_folder(n - 1))
                    for n in range(1, count_djvu_pages(source) + 1)]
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
    """Page `page_number` (1-based) as an image file in page_folder: the scan itself if the page is one image
    and has no text of its own (else the image is a figure on a page of text)."""
    page_folder.mkdir(parents=True, exist_ok=True)
    with pikepdf.open(pdf) as document:
        images = find_page_images(document, page_number)
        is_scan = len(images) == 1 and images[0].width >= 500 and not has_own_text(document, page_number, images)
    if is_scan:
        prefix = page_folder / "master"
        _run_program(["pdfimages", "-f", str(page_number), "-l", str(page_number), "-j", "-png", str(pdf), str(prefix)])
        extracted_files = sorted(page_folder.glob("master-*"))
        if len(extracted_files) == 1:
            master_path = page_folder / ("master" + extracted_files[0].suffix)
            extracted_files[0].replace(master_path)
            return _build_extracted_page(master_path, images[0].ppi or None)
        for extracted_file in extracted_files:
            extracted_file.unlink()
    prefix = page_folder / "master"
    _run_program(["pdftoppm", "-f", str(page_number), "-l", str(page_number), "-r", str(RENDER_DPI), "-gray", "-png",
                  "-singlefile", str(pdf), str(prefix)])
    return _build_extracted_page(page_folder / "master.png", float(RENDER_DPI))


def find_page_images(pdf: pikepdf.Pdf, page_number: int) -> list[PdfImage]:
    """The images page `page_number` (1-based) draws, in drawing order, with their resolution."""
    page = pdf.pages[page_number - 1]
    images: list[PdfImage] = []
    _collect_images(page, _find_inherited_resources(page.obj), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), set(), images)
    return images


def has_own_text(pdf: pikepdf.Pdf, page_number: int, images: list[PdfImage] | None = None) -> bool:
    """Whether page `page_number` (1-based) is set in text of its own (a born-digital page), not a scan.

    It is when it paints text and its images cover less than MIN_SCAN_COVER of it. Painted text on a page
    its images cover is taken to lie under a scan (some OCR programs paint their text there instead
    of setting it invisibly), so a page of text over a full-page background picture counts as a scan.
    Beside images that take up most of the page, a line or two is taken for the footer that some
    libraries print under their scans: it takes MIN_CHARS_BESIDE_SCAN characters to be a page of text."""
    try:
        painted_chars, _ = count_shown_chars(pdf, page_number)
    except pikepdf.PdfError:
        return False
    if painted_chars < MIN_OWN_TEXT_CHARS:
        return False
    x0, y0, x1, y1 = (float(v) for v in pdf.pages[page_number - 1].cropbox)
    page_area = abs(x1 - x0) * abs(y1 - y0)
    covered_area = sum(image.area for image in (find_page_images(pdf, page_number) if images is None else images))
    if covered_area >= MIN_SCAN_COVER * page_area:
        return False
    return painted_chars >= MIN_CHARS_BESIDE_SCAN or covered_area < MIN_MAIN_IMAGE_COVER * page_area


def count_shown_chars(pdf: pikepdf.Pdf, page_number: int) -> tuple[int, int]:
    """Characters of text page `page_number` (1-based) paints, and characters it sets invisibly (a scan's OCR layer)."""
    page = pdf.pages[page_number - 1]
    counts = [0, 0]
    _count_text(page, _find_inherited_resources(page.obj), 0, 1, set(), counts)
    return counts[0], counts[1]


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
    area = abs(current_matrix[0] * current_matrix[3] - current_matrix[1] * current_matrix[2])
    if area < 1e-9:
        return  # drawn at zero size: nothing shows, and Poppler does not list it
    # the image fills the unit square, so its drawn width in points is the length of the CTM's x axis
    inches = (current_matrix[0] ** 2 + current_matrix[1] ** 2) ** 0.5 / 72
    images.append(PdfImage(width, height, float(round(width / inches)), area))


def _count_text(stream, resources, text_mode: int, bytes_per_char: int, seen_forms: set, counts: list[int]) -> None:
    """Walk a content stream with its text rendering mode and the bytes its font takes for a character, adding the
    characters it shows to counts[0] (painted) or counts[1] (invisible). Forms are entered; an operator without
    the operand it needs is passed over."""
    xobjects = resources.get("/XObject", {}) if resources is not None else {}
    fonts = resources.get("/Font", {}) if resources is not None else {}
    saved_states = []
    for instruction in pikepdf.parse_content_stream(stream):
        if isinstance(instruction, pikepdf.ContentStreamInlineImage):
            continue
        operator = str(instruction.operator)
        operand = instruction.operands[0] if len(instruction.operands) else None
        if operator == "q":
            saved_states.append((text_mode, bytes_per_char))
        elif operator == "Q":
            text_mode, bytes_per_char = saved_states.pop() if saved_states else (text_mode, bytes_per_char)
        elif operator == "Tr" and isinstance(operand, int):
            text_mode = operand
        elif operator == "Tf" and isinstance(operand, pikepdf.Name):
            font = fonts.get(operand)
            bytes_per_char = 2 if font is not None and font.get("/Subtype") == "/Type0" else 1
        elif operator in SHOW_TEXT_OPERATORS:
            counts[text_mode in INVISIBLE_TEXT_MODES] += _count_text_bytes(instruction.operands) // bytes_per_char
        elif operator == "Do" and isinstance(operand, pikepdf.Name):
            xobject = xobjects.get(operand)
            if xobject is not None and xobject.get("/Subtype") == "/Form" and xobject.objgen not in seen_forms:
                _count_text(xobject, xobject.get("/Resources", resources), text_mode, bytes_per_char,
                            seen_forms | {xobject.objgen}, counts)


def _count_text_bytes(operands) -> int:
    byte_count = 0
    for operand in operands:
        if isinstance(operand, pikepdf.String):
            byte_count += len(bytes(operand))
        elif isinstance(operand, pikepdf.Array):
            byte_count += sum(len(bytes(part)) for part in operand if isinstance(part, pikepdf.String))
    return byte_count


def _find_inherited_resources(node):
    # /Resources may sit on an ancestor in the page tree
    while node is not None:
        if "/Resources" in node:
            return node.Resources
        node = node.get("/Parent")
    return None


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
