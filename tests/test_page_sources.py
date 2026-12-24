"""Page images out of a PDF (ingest/page_sources.py): what is drawn in color stays in color."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pikepdf

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.stages.ingest.page_sources import RENDER_DPI, extract_source_pages

BLACK_BOX, RED_BOX = "0 0 0 rg 20 20 30 30 re f", "0.8 0.1 0.1 rg 80 20 30 30 re f"


def _write_pdf(path: Path, *contents: str) -> None:
    with pikepdf.new() as document:
        for content in contents:
            page = document.add_blank_page(page_size=(144, 72))
            page.Contents = document.make_stream(content.encode())
        document.save(path)


class RenderedPageTest(unittest.TestCase):
    def test_color_is_kept_and_gray_pages_stay_gray(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "book.pdf"
            _write_pdf(source, f"{BLACK_BOX} {RED_BOX}", BLACK_BOX, f"{RED_BOX} {BLACK_BOX}")
            pages = extract_source_pages(source, Workspace(Path(folder) / "work"), 3)
            images = [cv2.imread(str(page.image), cv2.IMREAD_UNCHANGED) for page in pages]
            files = [file.name for file in pages[0].image.parent.iterdir()]
        scale = RENDER_DPI / 72
        for page, image in zip(pages, images):
            self.assertEqual((page.width, page.height, page.dpi), (800, 400, RENDER_DPI))
            self.assertEqual(image.shape[:2], (400, 800))
        red_spot = round((72 - 35) * scale), round(95 * scale)
        for image in (images[0], images[2]):
            np.testing.assert_allclose(image[red_spot], (26, 26, 204), atol=2)  # blue, green, red
        self.assertEqual(images[1].ndim, 2)
        self.assertEqual(files, ["master.png"], "nothing else is left behind")


if __name__ == "__main__":
    unittest.main()
