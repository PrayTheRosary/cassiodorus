"""Stage 0 on PDFs: telling a page of text with a figure from a scan."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import pikepdf
from pikepdf import Dictionary, Name

from cassiodorus.stages.ingest.page_sources import count_shown_chars, extract_pdf_page, has_own_text

TEXT = b"BT /F1 24 Tf 72 700 Td (Hello world of text layers) Tj ET"
HIDDEN = b"BT 3 Tr /F1 24 Tf 72 700 Td (Hello world of text layers) Tj ET"
FIGURE = b" q 300 0 0 5 72 100 cm /Im1 Do Q"  # the 600-pixel image drawn 300 points wide
FULL_PAGE = b" q 612 0 0 792 0 0 cm /Im1 Do Q"


def make_pdf(folder: Path, content: bytes, crop: tuple | None = None) -> Path:
    pdf = pikepdf.new()
    font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
    wide_font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type0, BaseFont=Name.Helvetica))
    image = pdf.make_stream(bytes(6000), Type=Name.XObject, Subtype=Name.Image, Width=600, Height=10,
                            ColorSpace=Name.DeviceGray, BitsPerComponent=8)
    page = pdf.add_blank_page(page_size=(612, 792))
    page.Resources = Dictionary(Font=Dictionary(F1=font, F2=wide_font), XObject=Dictionary(Im1=image))
    if crop:
        page.CropBox = list(crop)
    page.Contents = pdf.make_stream(content)
    path = folder / "source.pdf"
    pdf.save(path)
    return path


class OwnTextTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def own(self, content: bytes) -> bool:
        with pikepdf.open(make_pdf(self.tmp, content)) as doc:
            return has_own_text(doc, 1)

    def test_painted_and_invisible_text_are_counted_apart(self):
        with pikepdf.open(make_pdf(self.tmp, TEXT + HIDDEN + HIDDEN)) as doc:
            self.assertEqual(count_shown_chars(doc, 1), (26, 52))

    def test_a_page_of_text_has_its_own_and_a_scan_with_an_ocr_layer_does_not(self):
        self.assertTrue(self.own(TEXT))
        self.assertTrue(self.own(TEXT + FIGURE))
        self.assertFalse(self.own(HIDDEN + FULL_PAGE))
        self.assertFalse(self.own(TEXT + FULL_PAGE))  # painted text under a scan
        self.assertFalse(self.own(FULL_PAGE))

    def test_a_footer_beside_a_scan_does_not_make_it_a_page_of_text(self):
        scan = b" q 550 0 0 620 31 100 cm /Im1 Do Q"  # 70% of the sheet
        footer = b"BT /F1 9 Tf 72 40 Td (Downloaded from a library on 1 March 2020) Tj ET"
        self.assertFalse(self.own(scan + footer))
        self.assertFalse(self.own(scan + footer * 3))
        wide = b"BT /F2 9 Tf 72 40 Td <" + b"0041" * 200 + b"> Tj ET"  # 200 characters of two bytes each
        self.assertFalse(self.own(scan + wide))
        self.assertTrue(self.own(scan + footer * 10))  # a large figure on a page of text
        self.assertTrue(self.own(FIGURE + footer))  # a small one beside a single line

    def test_a_scan_is_measured_against_the_part_of_the_sheet_that_shows(self):
        path = make_pdf(self.tmp, TEXT * 20 + b" q 300 0 0 400 100 100 cm /Im1 Do Q", crop=(100, 100, 400, 500))
        with pikepdf.open(path) as doc:
            self.assertFalse(has_own_text(doc, 1))

    def test_malformed_operators_are_passed_over(self):
        for broken in (b" Tr ", b" /F1 Tr ", b" (3) Tr ", b" 1.5 Tr ", b" Tf ", b" 3 Tf ", b" Tj ", b" 5 Tj "):
            with pikepdf.open(make_pdf(self.tmp, broken + TEXT)) as doc:
                self.assertEqual(count_shown_chars(doc, 1), (26, 0), broken)

    @unittest.skipUnless(shutil.which("pdfimages"), "Poppler not installed")
    def test_a_malformed_operator_does_not_stop_the_book(self):
        made = extract_pdf_page(make_pdf(self.tmp, HIDDEN + FULL_PAGE + b" BT Tr ET"), 1, self.tmp / "page")
        self.assertEqual((made.width, made.height), (600, 10))

    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler not installed")
    def test_a_text_page_with_one_figure_is_rendered_whole(self):
        made = extract_pdf_page(make_pdf(self.tmp, TEXT + FIGURE), 1, self.tmp / "page")
        self.assertEqual((made.width, made.height, made.dpi), (3400, 4400, 400.0))  # the page, not the 600x10 image

    @unittest.skipUnless(shutil.which("pdfimages"), "Poppler not installed")
    def test_a_scan_with_an_ocr_layer_is_still_copied_out(self):
        made = extract_pdf_page(make_pdf(self.tmp, HIDDEN + FULL_PAGE), 1, self.tmp / "page")
        self.assertEqual((made.width, made.height), (600, 10))


if __name__ == "__main__":
    unittest.main()
