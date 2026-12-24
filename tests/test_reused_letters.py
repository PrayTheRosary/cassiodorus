import struct
import tempfile
import unittest
from pathlib import Path

import pikepdf

from cassiodorus.stages.ingest.ingest_stage import _warn_of_reused_letters
from cassiodorus.stages.ingest.reused_letters import LetterReuse, count_marks, measure_letter_reuse
from cassiodorus.shared.model import Book


def segment(number: int, segment_type: int, body: bytes, referred: tuple[int, ...] = ()) -> bytes:
    return (struct.pack(">IBB", number, segment_type, len(referred) << 5) + bytes(referred) + b"\x01"
            + struct.pack(">I", len(body)) + body)


def dictionary(number: int, pictures: int, flags: int = 0, options: int = 8) -> bytes:
    """A dictionary that adds so many pictures and exports one more; `options` bytes stand before the counts."""
    return segment(number, 0, struct.pack(">H", flags) + bytes(options) + struct.pack(">II", pictures + 1, pictures)
                   + b"coded")


def text(number: int, marks: int, flags: int = 0, options: int = 0, segment_type: int = 6) -> bytes:
    return segment(number, segment_type, bytes(17) + struct.pack(">H", flags) + bytes(options)
                   + struct.pack(">I", marks) + b"coded", (1,))


PAGE = segment(0, 48, bytes(19))


class LetterReuseTest(unittest.TestCase):
    def test_marks_and_pictures_are_counted(self):
        self.assertEqual(count_marks(PAGE + dictionary(1, 857) + dictionary(2, 20) + text(3, 3281)), (3281, 877))
        self.assertEqual(count_marks(PAGE + segment(1, 38, b"a picture without letters")), (0, 0))
        self.assertEqual(count_marks(PAGE + text(1, 5, segment_type=4) + text(2, 7, segment_type=7)), (12, 0))

    def test_counts_stand_after_the_options_of_each_coding(self):
        for flags, options in ((1, 0), (1 << 10, 2), (2, 12), (2 | 1 << 12, 8)):
            self.assertEqual(count_marks(dictionary(1, 300, flags, options)), (0, 300), flags)
        for flags, options in ((1, 2), (2, 4), (2 | 1 << 15, 0), (3, 6)):
            self.assertEqual(count_marks(text(1, 300, flags, options)), (300, 0), flags)

    def test_segment_numbers_and_lists_of_other_lengths(self):
        many = struct.pack(">IBI", 300, 0, 7 << 29 | 9) + bytes(2) + 9 * b"\0\1" + b"\x01"  # refers to 9 segments
        body = struct.pack(">H", 0) + bytes(8) + struct.pack(">II", 4, 4)
        self.assertEqual(count_marks(many + struct.pack(">I", len(body)) + body + text(5, 9)), (9, 4))
        large_page = struct.pack(">IBB", 1, 0x40, 0) + bytes(4) + struct.pack(">I", len(body)) + body
        self.assertEqual(count_marks(large_page + text(5, 9)), (9, 4))

    def test_reuse_is_lossy_from_two_marks_a_picture(self):
        self.assertTrue(LetterReuse(2000, 1000).is_lossy())
        self.assertFalse(LetterReuse(1999, 1000).is_lossy())
        self.assertFalse(LetterReuse(900, 10).is_lossy())  # next to no print
        self.assertFalse(LetterReuse().is_lossy())

    def make_pdf(self, folder: str, marks: int, damaged: bool = False) -> Path:
        """Three pages whose masks share a dictionary, one of them with a damaged mask too if asked."""
        pdf = pikepdf.new()
        shared = pdf.make_stream(dictionary(1, 700))
        for page_idx in range(3):
            page = pdf.add_blank_page()
            mask = pdf.make_stream(PAGE + text(2, marks), Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                                   Width=9, Height=9, Filter=pikepdf.Name.JBIG2Decode,
                                   DecodeParms=pikepdf.Dictionary(JBIG2Globals=shared))
            image = pdf.make_stream(b"x", Subtype=pikepdf.Name.Image, Width=9, Height=9, SMask=mask)
            page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
            if damaged and page_idx == 0:
                page.Resources.XObject.Im1 = pdf.make_stream(
                    text(2, 9)[:-12], Subtype=pikepdf.Name.Image, Filter=pikepdf.Array([pikepdf.Name.JBIG2Decode]))
        path = Path(folder) / "scan.pdf"
        pdf.save(path)
        return path

    def test_a_dictionary_that_pages_share_counts_once(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(measure_letter_reuse(self.make_pdf(folder, 500)), LetterReuse(1500, 700))
            self.assertEqual(measure_letter_reuse(self.make_pdf(folder, 500, damaged=True)), LetterReuse(1500, 700))

    def test_the_book_is_flagged(self):
        with tempfile.TemporaryDirectory() as folder:
            book = Book("t", "t.pdf", "")
            with self.assertLogs("cassiodorus.stages.ingest", "WARNING"):
                flagged = _warn_of_reused_letters(book, self.make_pdf(folder, 500))
            self.assertIn("1500 marks with 700", flagged.flags[0].reason)
            self.assertEqual(_warn_of_reused_letters(book, self.make_pdf(folder, 400)).flags, [])
            self.assertEqual(_warn_of_reused_letters(book, Path(folder)).flags, [])  # a folder of photographs


if __name__ == "__main__":
    unittest.main()
