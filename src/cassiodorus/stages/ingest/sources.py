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


@dataclass
class ExtractedPage:
    image: Path  # written inside the workspace
    width: int
    height: int
    dpi: float


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".jp2", ".bmp", ".pgm", ".ppm", ".pbm", ".webp"}
RENDER_DPI = 400
DEFAULT_DPI = 300.0  # when an image records none


def _run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({done.returncode}): {done.stderr.strip()[:500]}")
    return done.stdout


def image_dpi(path: Path) -> float:
    try:
        with Image.open(path) as im:
            dpi = im.info.get("dpi")
    except OSError:
        return DEFAULT_DPI
    if dpi and dpi[0] and float(dpi[0]) > 50:
        return float(dpi[0])
    return DEFAULT_DPI


def _extracted(image: Path, dpi: float | None = None) -> ExtractedPage:
    with Image.open(image) as im:
        w, h = im.size
    return ExtractedPage(image, w, h, dpi or image_dpi(image))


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


def _times(m: tuple, n: tuple) -> tuple:
    """The matrix product m x n of PDF matrices (a b c d e f): apply m, then n."""
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (a * a2 + b * c2, a * b2 + b * d2, c * a2 + d * c2, c * b2 + d * d2,
            e * a2 + f * c2 + e2, e * b2 + f * d2 + f2)


def _drawn(width: int, height: int, ctm: tuple, out: list[PdfImage]) -> None:
    area = abs(ctm[0] * ctm[3] - ctm[1] * ctm[2])
    if area < 1e-9:
        return  # drawn at zero size: nothing shows, and Poppler does not list it
    # the image fills the unit square, so its drawn width in points is the length of the CTM's x axis
    inches = (ctm[0] ** 2 + ctm[1] ** 2) ** 0.5 / 72
    out.append(PdfImage(width, height, float(round(width / inches)), area))


def _images_in(stream, resources, ctm: tuple, seen: set, out: list[PdfImage]) -> None:
    """Walk a content stream with its graphics state, appending each image it draws (forms are entered)."""
    xobjects = resources.get("/XObject", {}) if resources is not None else {}
    stack = []
    for item in pikepdf.parse_content_stream(stream):
        if isinstance(item, pikepdf.ContentStreamInlineImage):
            image = item.iimage
            if not image.image_mask:
                _drawn(image.width, image.height, ctm, out)
            continue
        op = str(item.operator)
        if op == "q":
            stack.append(ctm)
        elif op == "Q":
            ctm = stack.pop() if stack else ctm
        elif op == "cm":
            ctm = _times(tuple(float(x) for x in item.operands), ctm)
        elif op == "Do":
            xobject = xobjects.get(item.operands[0])
            if xobject is None:
                continue
            subtype = xobject.get("/Subtype")
            if subtype == "/Image":
                if not bool(xobject.get("/ImageMask", False)):
                    _drawn(int(xobject.Width), int(xobject.Height), ctm, out)
            elif subtype == "/Form" and xobject.objgen not in seen:
                matrix = tuple(float(x) for x in xobject.get("/Matrix", (1, 0, 0, 1, 0, 0)))
                _images_in(xobject, xobject.get("/Resources", resources), _times(matrix, ctm),
                           seen | {xobject.objgen}, out)


def _inherited_resources(node):
    # /Resources may sit on an ancestor in the page tree
    while node is not None:
        if "/Resources" in node:
            return node.Resources
        node = node.get("/Parent")
    return None


def page_images(pdf: pikepdf.Pdf, number: int) -> list[PdfImage]:
    """The images page `number` (1-based) draws, in drawing order, with their resolution."""
    page = pdf.pages[number - 1]
    out: list[PdfImage] = []
    _images_in(page, _inherited_resources(page.obj), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), set(), out)
    return out


MIN_OWN_TEXT_CHARS = 20  # painted characters below which a page is not taken to have text of its own
MIN_CHARS_BESIDE_SCAN = 300  # the same beside images that take up most of the page: a line or two is a footer
MOST_OF_PAGE_COVER = 0.5  # share of the page its images cover from which they take up most of it
SCAN_LAYER_COVER = 0.8  # share from which all of its text is taken to be a scan's OCR layer
SHOW_TEXT_OPERATORS = frozenset({"Tj", "TJ", "'", '"'})
INVISIBLE_MODES = (3, 7)  # text rendering modes that paint nothing: invisible, and only clipping


def has_own_text(pdf: pikepdf.Pdf, number: int, images: list[PdfImage] | None = None) -> bool:
    """Whether page `number` (1-based) is set in text of its own (a born-digital page), not a scan.

    It is when it paints text and its images cover less than SCAN_LAYER_COVER of it. Painted text on a page
    its images cover is taken to lie under a scan (some OCR programs paint their text there instead
    of setting it invisibly), so a page of text over a full-page background picture counts as a scan.
    Beside images that take up most of the page, a line or two is taken for the footer that some
    libraries print under their scans: it takes MIN_CHARS_BESIDE_SCAN characters to be a page of text."""
    try:
        painted, _ = shown_text(pdf, number)
    except pikepdf.PdfError:
        return False
    if painted < MIN_OWN_TEXT_CHARS:
        return False
    box = [float(v) for v in pdf.pages[number - 1].cropbox]
    page_area = abs(box[2] - box[0]) * abs(box[3] - box[1])
    covered = sum(image.area for image in (page_images(pdf, number) if images is None else images))
    if covered >= SCAN_LAYER_COVER * page_area:
        return False
    return painted >= MIN_CHARS_BESIDE_SCAN or covered < MOST_OF_PAGE_COVER * page_area


def shown_text(pdf: pikepdf.Pdf, number: int) -> tuple[int, int]:
    """Characters of text page `number` (1-based) paints, and characters it sets invisibly (a scan's OCR layer)."""
    page = pdf.pages[number - 1]
    counts = [0, 0]
    _count_text(page, _inherited_resources(page.obj), 0, 1, set(), counts)
    return counts[0], counts[1]


def _count_text(stream, resources, mode: int, code_bytes: int, seen: set, counts: list[int]) -> None:
    """Walk a content stream with its text rendering mode and the bytes its font takes for a character, adding the
    characters it shows to counts[0] (painted) or counts[1] (invisible). Forms are entered; an operator without
    the operand it needs is passed over."""
    xobjects = resources.get("/XObject", {}) if resources is not None else {}
    fonts = resources.get("/Font", {}) if resources is not None else {}
    stack = []
    for item in pikepdf.parse_content_stream(stream):
        if isinstance(item, pikepdf.ContentStreamInlineImage):
            continue
        operator, operand = str(item.operator), item.operands[0] if len(item.operands) else None
        if operator == "q":
            stack.append((mode, code_bytes))
        elif operator == "Q":
            mode, code_bytes = stack.pop() if stack else (mode, code_bytes)
        elif operator == "Tr" and isinstance(operand, int):
            mode = operand
        elif operator == "Tf" and isinstance(operand, pikepdf.Name):
            font = fonts.get(operand)
            code_bytes = 2 if font is not None and font.get("/Subtype") == "/Type0" else 1
        elif operator in SHOW_TEXT_OPERATORS:
            counts[mode in INVISIBLE_MODES] += _shown_bytes(item.operands) // code_bytes
        elif operator == "Do" and isinstance(operand, pikepdf.Name):
            xobject = xobjects.get(operand)
            if xobject is not None and xobject.get("/Subtype") == "/Form" and xobject.objgen not in seen:
                _count_text(xobject, xobject.get("/Resources", resources), mode, code_bytes,
                            seen | {xobject.objgen}, counts)


def _shown_bytes(operands) -> int:
    count = 0
    for operand in operands:
        if isinstance(operand, pikepdf.String):
            count += len(bytes(operand))
        elif isinstance(operand, pikepdf.Array):
            count += sum(len(bytes(part)) for part in operand if isinstance(part, pikepdf.String))
    return count


def pdf_page_count(pdf: Path) -> int:
    with pikepdf.open(pdf) as doc:
        return len(doc.pages)


def extract_pdf_page(pdf: Path, number: int, dest_dir: Path) -> ExtractedPage:
    """Page `number` (1-based) as an image file in dest_dir: the scan itself if the page is one image
    and has no text of its own (else the image is a figure on a page of text)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with pikepdf.open(pdf) as doc:
        images = page_images(doc, number)
        scan = len(images) == 1 and images[0].width >= 500 and not has_own_text(doc, number, images)
    if scan:
        prefix = dest_dir / "master"
        _run(["pdfimages", "-f", str(number), "-l", str(number), "-j", "-png", str(pdf), str(prefix)])
        made = sorted(dest_dir.glob("master-*"))
        if len(made) == 1:
            final = dest_dir / ("master" + made[0].suffix)
            made[0].replace(final)
            return _extracted(final, images[0].ppi or None)
        for f in made:
            f.unlink()
    prefix = dest_dir / "master"
    _run(["pdftoppm", "-f", str(number), "-l", str(number), "-r", str(RENDER_DPI), "-gray", "-png",
          "-singlefile", str(pdf), str(prefix)])
    return _extracted(dest_dir / "master.png", float(RENDER_DPI))


def djvu_page_count(djvu: Path) -> int:
    return int(_run(["djvused", "-e", "n", str(djvu)]).strip())


def extract_djvu_page(djvu: Path, number: int, dest_dir: Path) -> ExtractedPage:
    """Page `number` (1-based) rendered by ddjvu at the page's full resolution."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    # the page's own chunk dump carries its INFO chunk: "DjVu 1878x3074, v25, 132 dpi"
    dump = _run(["djvused", "-e", f"select {number}; dump", str(djvu)])
    m = re.search(r"INFO \[\d+\]\s+DjVu \d+x\d+, v\d+, (\d+) dpi", dump)
    dpi = float(m.group(1)) if m else None
    dest = dest_dir / "master.tif"
    _run(["ddjvu", "-format=tiff", f"-page={number}", "-quality=100", str(djvu), str(dest)])
    return _extracted(dest, dpi)


def folder_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


class SourceExtractor:
    """PageExtractor for every source kind. PDFs need Poppler; DjVu files need DjVuLibre."""

    name = "poppler+djvulibre"

    def extract(self, source: Path, workspace: Workspace) -> list[ExtractedPage]:
        if source.is_dir():
            pages = []
            for i, image in enumerate(folder_images(source)):
                folder = workspace.page_dir(i)
                for old in folder.glob("master.*"):
                    old.unlink()  # a rerun on a changed folder must not keep the previous page
                dest = folder / ("master" + image.suffix.lower())
                shutil.copy2(image, dest)
                pages.append(_extracted(dest))
            return pages
        suffix = source.suffix.lower()
        if suffix == ".pdf":
            return [extract_pdf_page(source, n, workspace.page_dir(n - 1)) for n in range(1, pdf_page_count(source) + 1)]
        if suffix == ".djvu":
            if shutil.which("ddjvu") is None:
                raise RuntimeError("DjVu source but DjVuLibre (ddjvu) is not installed")
            return [extract_djvu_page(source, n, workspace.page_dir(n - 1))
                    for n in range(1, djvu_page_count(source) + 1)]
        raise RuntimeError(f"unsupported source {source.name}: expected a PDF, a DjVu file or a folder of images")
