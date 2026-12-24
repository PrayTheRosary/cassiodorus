"""Page images out of a PDF (ingest/page_sources.py, ingest/scan_layers.py): what is drawn in color stays in
color, and a scan comes out pixel for pixel, whether it is one image or several layers."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pikepdf

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.stages.ingest import scan_layers
from cassiodorus.stages.ingest.page_sources import RENDER_DPI, extract_source_pages

BLACK_BOX, RED_BOX = "0 0 0 rg 20 20 30 30 re f", "0.8 0.1 0.1 rg 80 20 30 30 re f"


RANDOM = np.random.default_rng(7)
PRINT = RANDOM.integers(0, 2, (300, 600), dtype=np.uint8) * 255  # 300 dpi on a page of 144 x 72 pt
PAPER = RANDOM.integers(200, 230, (75, 150), dtype=np.uint8)
FULL_PAGE, SMALL_LOGO = "q 144 0 0 72 0 0 cm /{} Do Q", "q 8 0 0 4 2 2 cm /{} Do Q"
HALF_PAGE = "q 72 0 0 72 0 0 cm /{} Do Q"
SEEN_TEXT, HIDDEN_TEXT = "BT /F1 9 Tf 10 10 Td (word) Tj ET", "BT 3 Tr /F1 9 Tf 10 10 Td (word) Tj ET"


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


class ScanTest(unittest.TestCase):
    def test_a_scan_in_layers_comes_out_pixel_for_pixel(self):
        layers = {"Paper": (PAPER, None), "Ink": (np.zeros((25, 50), np.uint8), 255 - PRINT)}
        image, page = _extract_page([FULL_PAGE.format("Paper"), FULL_PAGE.format("Ink")], layers)
        self.assertEqual((image.shape, page.dpi), ((300, 600), 300))
        np.testing.assert_array_equal(image < 100, PRINT == 0)

    def test_a_logo_does_not_set_the_resolution(self):
        layers = {"Print": (PRINT, None), "Logo": (np.zeros((50, 100), np.uint8), None)}
        image, page = _extract_page([FULL_PAGE.format("Print"), SMALL_LOGO.format("Logo")], layers)
        self.assertEqual((image.shape, page.dpi), ((300, 600), 300))
        np.testing.assert_array_equal(image[:, 100:], PRINT[:, 100:])

    def test_a_page_that_is_one_image_is_copied_out_with_its_hidden_text_left_behind(self):
        for contents in ([FULL_PAGE.format("Print"), HIDDEN_TEXT * 20], [SEEN_TEXT * 20, FULL_PAGE.format("Print")]):
            image, page = _extract_page(contents, {"Print": (PRINT, None)})
            self.assertEqual(page.dpi, 300)
            np.testing.assert_array_equal(image, PRINT)

    def test_text_drawn_beside_or_over_an_image_is_kept(self):
        white = {"White": (np.full((250, 500), 255, np.uint8), None)}
        for contents in ([HALF_PAGE.format("White"), SEEN_TEXT], [FULL_PAGE.format("White"), SEEN_TEXT * 20]):
            image, page = _extract_page(contents, white)
            self.assertEqual(page.dpi, RENDER_DPI, "coarse paper behind drawn letters does not set their resolution")
            self.assertLess(image.min(), 50)

    def test_a_librarys_stamp_over_a_scan_is_left_behind(self):
        image, page = _extract_page([FULL_PAGE.format("Print"), SEEN_TEXT], {"Print": (PRINT, None)})
        self.assertEqual(page.dpi, 300)
        np.testing.assert_array_equal(image, PRINT)

    def test_text_over_a_fine_scan_does_not_change_its_resolution(self):
        image, page = _extract_page([FULL_PAGE.format("Print"), SEEN_TEXT * 20],
                                    {"Print": (np.full((800, 1600), 255, np.uint8), None)})
        self.assertEqual((image.shape, page.dpi), ((800, 1600), 800))
        self.assertLess(image.min(), 50)

    def test_a_turned_page_is_shown_upright(self):
        image, page = _extract_page([FULL_PAGE.format("Print")], {"Print": (PRINT, None)}, rotation=90)
        np.testing.assert_array_equal(image, np.rot90(PRINT, -1))

    def test_a_librarys_line_under_a_scan_does_not_change_its_resolution(self):
        image, page = _extract_page([HALF_PAGE.format("Print"), SEEN_TEXT.replace("10 10 Td", "80 10 Td")],
                                    {"Print": (np.full((600, 600), 255, np.uint8), None)})
        self.assertEqual((image.shape, page.dpi), ((600, 1200), 600))
        self.assertLess(image[:, 650:].min(), 50)

    def test_a_malformed_operator_does_not_stop_the_book(self):
        scan = {"Print": (PRINT, None)}
        for broken in ("Tr", "/F1 Tr", "(3) Tr", "Tf", "3 Tf", "Tj", "5 Tj", "Do", "3 Do", "/None Do", "cm",
                       "1 0 cm", "Q Q"):
            image, _ = _extract_page([HIDDEN_TEXT * 20, FULL_PAGE.format("Print"), broken], scan)
            np.testing.assert_array_equal(image, PRINT, err_msg=broken)

    def test_a_malformed_operator_is_reported_with_its_page(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "book.pdf"
            _write_pdf(source, BLACK_BOX, f"{BLACK_BOX} Tr")
            with self.assertLogs(scan_layers.log, "WARNING") as logged:
                scan_layers.read_page_contents(source)
        self.assertEqual(len(logged.output), 1)
        self.assertIn("page 2 ", logged.output[0])

    def test_a_page_that_cannot_be_examined_is_drawn_and_costs_no_other(self):
        read = scan_layers.read_page_content
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "book.pdf"
            _write_pdf(source, BLACK_BOX, BLACK_BOX)
            calls = iter((True, False))
            with mock.patch.object(scan_layers, "read_page_content",
                                   lambda page: _fail() if next(calls) else read(page)), \
                    self.assertLogs(scan_layers.log, "WARNING"):
                pages = extract_source_pages(source, Workspace(Path(folder) / "work"), 1)
        self.assertEqual([(page.width, page.dpi) for page in pages], [(800, RENDER_DPI)] * 2)

    def test_the_file_is_opened_once(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "book.pdf"
            _write_pdf(source, BLACK_BOX, BLACK_BOX, BLACK_BOX)
            with mock.patch.object(pikepdf, "open", wraps=pikepdf.open) as open_pdf:
                extract_source_pages(source, Workspace(Path(folder) / "work"), 3)
        self.assertEqual(open_pdf.call_count, 1)


def _fail() -> None:
    raise pikepdf.PdfError("broken")


def _extract_page(contents: list[str], images: dict[str, tuple], rotation: int = 0):
    """The image and the page that come of a PDF page drawing `images` (gray pixels, their mask or None)."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "book.pdf"
        with pikepdf.new() as document:
            page = document.add_blank_page(page_size=(144, 72))
            page.Contents = document.make_stream("\n".join(contents).encode())
            page.Rotate = rotation
            font = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                      BaseFont=pikepdf.Name.Helvetica)
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(), Font=pikepdf.Dictionary(F1=font))
            for name, (pixels, mask) in images.items():
                page.Resources.XObject["/" + name] = _make_image(document, pixels)
                if mask is not None:
                    page.Resources.XObject["/" + name].SMask = _make_image(document, mask)
            document.save(source)
        extracted_page = extract_source_pages(source, Workspace(Path(folder) / "work"))[0]
        return cv2.imread(str(extracted_page.image), cv2.IMREAD_UNCHANGED), extracted_page


def _make_image(document: pikepdf.Pdf, pixels: np.ndarray) -> pikepdf.Object:
    return document.make_indirect(document.make_stream(
        pixels.tobytes(), Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image, Width=pixels.shape[1],
        Height=pixels.shape[0], ColorSpace=pikepdf.Name.DeviceGray, BitsPerComponent=8))


if __name__ == "__main__":
    unittest.main()
