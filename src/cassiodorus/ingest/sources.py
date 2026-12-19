"""Stage 0 tools: page images out of a PDF (Poppler), a DjVu file (DjVuLibre) or a folder of images.

Scans are copied out at their native resolution whenever the page is exactly one image; pages that
are not (vector text, several images) are rendered at RENDER_DPI. Every tool runs as a separate
program; nothing is linked into this process.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..core.workspace import Workspace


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
    page: int
    width: int
    height: int
    kind: str  # "image" | "mask" | "smask" | ...
    ppi: float


def pdf_page_count(pdf: Path) -> int:
    m = re.search(r"^Pages:\s+(\d+)", _run(["pdfinfo", str(pdf)]), re.M)
    if not m:
        raise RuntimeError(f"pdfinfo found no page count in {pdf}")
    return int(m.group(1))


def pdf_images(pdf: Path, first: int, last: int) -> list[PdfImage]:
    """`pdfimages -list` rows for pages first..last (1-based)."""
    out = []
    for line in _run(["pdfimages", "-list", "-f", str(first), "-l", str(last), str(pdf)]).splitlines()[2:]:
        f = line.split()
        if len(f) >= 14 and f[0].isdigit():
            try:
                ppi = float(f[12])
            except ValueError:
                ppi = 0.0
            out.append(PdfImage(int(f[0]), int(f[3]), int(f[4]), f[2], ppi))
    return out


def extract_pdf_page(pdf: Path, number: int, dest_dir: Path) -> ExtractedPage:
    """Page `number` (1-based) as an image file in dest_dir: the scan itself if the page is one image."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    images = [i for i in pdf_images(pdf, number, number) if i.kind == "image"]
    if len(images) == 1 and images[0].width >= 500:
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
    info = _run(["djvused", "-e", f"select {number}; size", str(djvu)])
    m = re.search(r"width=(\d+)\s+height=(\d+)", info)
    dpi = None
    dump = _run(["djvudump", str(djvu)])
    found = re.findall(r"INFO \[\d+\]\s+DjVu (\d+)x(\d+), v\d+, (\d+) dpi", dump)
    if m:
        size = (m.group(1), m.group(2))
        dpi = next((float(d) for w, h, d in found if (w, h) == size), None)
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
