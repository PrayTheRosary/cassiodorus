"""Born-digital PDF pages: telling them from scans, reading their words, and putting them in place of the read."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import pikepdf
from pikepdf import Dictionary, Name

from cassiodorus.shared.core.config import BackendKind, get_profile
from cassiodorus.shared.core.run import RunEnv
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.stages.ingest.sources import extract_pdf_page, has_own_text, shown_text
from cassiodorus.stages.ingest.textlayer import LayerWord, layer_words, parse_bbox
from cassiodorus.shared.model import Book, Box, Page, PageImages, Region, RegionType
from cassiodorus.stages.recognize.stage import read_text
from cassiodorus.stages.recognize.textlayer import PdfTextLayer
from cassiodorus.tools import Toolkit

from fakes import FakeRecognizer, make_line

TEXT = b"BT /F1 24 Tf 72 700 Td (Hello world of text layers) Tj ET"
HIDDEN = b"BT 3 Tr /F1 24 Tf 72 700 Td (Hello world of text layers) Tj ET"
FIGURE = b" q 300 0 0 5 72 100 cm /Im1 Do Q"  # the 600-pixel image drawn 300 points wide
FULL_PAGE = b" q 612 0 0 792 0 0 cm /Im1 Do Q"


def make_pdf(folder: Path, content: bytes) -> Path:
    pdf = pikepdf.new()
    font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
    image = pdf.make_stream(bytes(6000), Type=Name.XObject, Subtype=Name.Image, Width=600, Height=10,
                            ColorSpace=Name.DeviceGray, BitsPerComponent=8)
    page = pdf.add_blank_page(page_size=(612, 792))
    page.Resources = Dictionary(Font=Dictionary(F1=font), XObject=Dictionary(Im1=image))
    page.Contents = pdf.make_stream(content)
    path = folder / "source.pdf"
    pdf.save(path)
    return path


def on_page(words: list[tuple[str, int, int, int, int]], width: int = 2400, height: int = 3600) -> list[LayerWord]:
    return [LayerWord(t, x0 / width, y0 / height, x1 / width, y1 / height) for t, x0, y0, x1, y1 in words]


class OwnTextTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def own(self, content: bytes) -> bool:
        with pikepdf.open(make_pdf(self.tmp, content)) as doc:
            return has_own_text(doc, 1)

    def test_painted_and_invisible_text_are_counted_apart(self):
        with pikepdf.open(make_pdf(self.tmp, TEXT + HIDDEN + HIDDEN)) as doc:
            self.assertEqual(shown_text(doc, 1), (26, 52))

    def test_a_page_of_text_has_its_own_and_a_scan_with_an_ocr_layer_does_not(self):
        self.assertTrue(self.own(TEXT))
        self.assertTrue(self.own(TEXT + FIGURE))
        self.assertFalse(self.own(HIDDEN + FULL_PAGE))
        self.assertFalse(self.own(TEXT + FULL_PAGE))  # painted text under a scan
        self.assertFalse(self.own(FULL_PAGE))

    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler not installed")
    def test_a_text_page_with_one_figure_is_rendered_whole(self):
        made = extract_pdf_page(make_pdf(self.tmp, TEXT + FIGURE), 1, self.tmp / "page")
        self.assertEqual((made.width, made.height, made.dpi), (3400, 4400, 400.0))  # the page, not the 600x10 image

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler not installed")
    def test_words_come_with_their_place_on_the_page(self):
        words = layer_words(make_pdf(self.tmp, TEXT), 1)
        self.assertEqual([w.text for w in words], ["Hello", "world", "of", "text", "layers"])
        first = words[0]
        self.assertAlmostEqual(first.x0, 72 / 612, places=2)
        self.assertTrue(first.y0 < (792 - 700) / 792 < first.y1)  # the baseline lies inside the font's box
        self.assertIsNone(layer_words(make_pdf(self.tmp, HIDDEN + FULL_PAGE), 1))

    def test_bbox_output_is_read_without_an_xml_parser(self):
        xhtml = ('<page width="100" height="200">\n<word xMin="10" yMin="20" xMax="30" yMax="40">a&amp;b\x0c</word>\n'
                 '<word xMin="1" yMin="2" xMax="3" yMax="4"> </word></page>')
        self.assertEqual(parse_bbox(xhtml), [LayerWord("a&b", 0.1, 0.1, 0.3, 0.2)])


class CorrectTest(unittest.TestCase):
    # make_line sets letters 40 wide and words 30 apart: Hcllo 200-400, wor1d 430-630, today 660-860
    READ = ["Hcllo", "wor1d", "today"]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "source.pdf").write_bytes(b"%PDF-1.4 stand-in")
        self.page = Page(0, 2400, 3600, 400.0, PageImages("pages/0000/master.png"))
        region = Region("r0", RegionType.TEXT, Box(200, 300, 2000, 400), reading_order=0, script="Latn")
        region.lines = [make_line("l0", self.READ, 200, 300), make_line("l1", ["below"], 200, 400)]
        self.page.regions = [region]

    def correct(self, words):
        self.asked = []

        def read(pdf: Path, number: int):
            self.asked.append((pdf.name, number))
            return on_page(words) if words is not None else None

        return PdfTextLayer(read).correct(self.page, Workspace(self.tmp))

    def test_words_and_letters_come_from_the_pdf_and_boxes_from_the_read(self):
        page, use = self.correct([("Hello", 200, 290, 400, 370), ("world", 430, 290, 630, 370),
                                  ("to", 660, 290, 740, 370), ("day", 740, 290, 860, 370),
                                  ("margin", 100, 3000, 300, 3080)])
        line, below = page.regions[0].lines
        self.assertEqual(self.asked, [("source.pdf", 1)])
        self.assertEqual([w.text for w in line.words], ["Hello", "world", "to", "day"])
        self.assertEqual([w.box for w in line.words],
                         [Box(200, 300, 200, 60), Box(430, 300, 200, 60), Box(660, 300, 80, 60), Box(740, 300, 120, 60)])
        self.assertEqual(["".join(g.text for g in w.glyphs) for w in line.words], ["Hello", "world", "to", "day"])
        self.assertEqual({w.confidence for w in line.words}, {1.0})
        self.assertEqual({w.script for w in line.words}, {"Latn"})
        self.assertEqual(below.text, "below")  # a line the PDF's text has no words in keeps the read
        self.assertEqual((use.used, use.words, use.unplaced, use.changed), (True, 4, 1, 1))
        self.assertEqual(page.regions[0].provenance[-1].backend, "pdf-text-layer")
        self.assertEqual(self.page.regions[0].lines[0].text, "Hcllo wor1d today")  # the input is left as it was

    def test_a_word_with_more_letters_than_read_glyphs_gets_equal_slices(self):
        page, _ = self.correct([("Hellooo", 200, 290, 400, 370), ("world", 430, 290, 630, 370),
                                ("today", 660, 290, 860, 370)])
        word = page.regions[0].lines[0].words[0]
        self.assertEqual((word.text, word.box, len(word.glyphs)), ("Hellooo", Box(200, 300, 200, 60), 7))
        self.assertEqual(word.glyphs[-1].box.right, 400)

    def test_text_unlike_the_read_is_not_used(self):
        page, use = self.correct([("Xqzvk", 200, 290, 400, 370), ("pfjgy", 430, 290, 630, 370),
                                  ("%#@&!", 660, 290, 860, 370)])
        self.assertIs(page, self.page)
        self.assertFalse(use.used)
        self.assertLess(use.agreement, 0.4)

    def test_a_scan_and_a_source_that_is_not_a_pdf_are_left_alone(self):
        self.assertEqual(self.correct(None), (self.page, None))
        (self.tmp / "source.pdf").rename(self.tmp / "source.djvu")
        self.assertEqual(self.correct([("Hello", 200, 290, 400, 370)]), (self.page, None))
        self.assertEqual(self.asked, [])

    def test_the_stage_uses_it_and_reports(self):
        layer = PdfTextLayer(lambda pdf, number: on_page([("Der", 200, 290, 320, 370), ("Gott", 350, 290, 510, 370),
                                                           ("ist", 540, 290, 660, 370)]))
        page = Page(0, 2400, 3600, 400.0, PageImages("pages/0000/master.png"))
        page.regions = [Region("r0", RegionType.TEXT, Box(200, 300, 2000, 400), reading_order=0)]
        recognizer = FakeRecognizer("latin", BackendKind.LOCAL, 0.95, lines=[["Der", "Gotf", "ist"]])
        env = RunEnv(Workspace(self.tmp), get_profile("local"), Toolkit(recognizers=[recognizer], text_layer=layer))
        out = read_text.__wrapped__(Book("b", "source.pdf", "0" * 64, pages=[page]), env)
        self.assertEqual(out.pages[0].regions[0].lines[0].text, "Der Gott ist")
        self.assertTrue(any("1 of 1 pages come from the PDF's own text (3 words; it changed 1 read lines" in f.reason
                            for f in out.flags))


if __name__ == "__main__":
    unittest.main()
