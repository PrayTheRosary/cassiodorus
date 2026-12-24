"""Whether a PDF's scan stores one picture for many letters, and so may show a wrong one.

JBIG2 can code a page as a dictionary of marks and the places where they stand. Two letters that differ little then
share one picture, and the difference is lost for good: in archive.org's PDF of a breviary of 1888 one picture stands
44 times on a page, for the "c" of "Francisci" and for the "e" of others, and "Eccl. Doct." became "Eeel. Doet.". No
reader and no font can see that in the ink; the page photographs, which archive.org keeps beside the PDF, are right.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pikepdf

MIN_MARKS_PER_PICTURE = 2.0  # marks on the pages for each stored picture from which letters share them
MIN_MARKS_IN_BOOK = 1000  # with fewer, nothing is said
SYMBOL_DICTIONARY = 0  # types of JBIG2's segments
TEXT_REGIONS = (4, 6, 7)
REGION_HEADER_BYTES = 17
UNKNOWN_LENGTH = 0xFFFFFFFF


@dataclass(frozen=True)
class LetterReuse:
    marks: int = 0  # that the pages show, of those that a dictionary holds
    pictures: int = 0  # that the dictionaries hold

    def is_lossy(self) -> bool:
        return self.marks >= max(MIN_MARKS_IN_BOOK, MIN_MARKS_PER_PICTURE * self.pictures)


def measure_letter_reuse(pdf: Path) -> LetterReuse:
    """How many marks the PDF's pages show, and how many pictures it stores for them."""
    marks = pictures = 0
    seen_streams: set[tuple[int, int]] = set()
    with pikepdf.open(pdf) as document:
        for page in document.pages:
            for stream, is_shared in _list_jbig2_streams(page):
                if stream.is_indirect and stream.objgen in seen_streams:
                    continue  # a dictionary that pages share
                seen_streams.add(stream.objgen)
                try:
                    stream_marks, stream_pictures = count_marks(stream.read_bytes() if is_shared
                                                              else stream.read_raw_bytes())
                except (pikepdf.PdfError, struct.error, IndexError):
                    continue  # damaged: Poppler says so when it draws the page
                marks += stream_marks
                pictures += stream_pictures
    return LetterReuse(marks, pictures)


def count_marks(jbig2: bytes) -> tuple[int, int]:
    """The marks that a JBIG2 stream places from dictionaries, and the pictures that it adds to them."""
    marks = pictures = 0
    for segment_type, body in _split_segments(jbig2):
        if segment_type == SYMBOL_DICTIONARY:
            flags = struct.unpack_from(">H", body)[0]
            uses_huffman, is_refined, template, refinement_template = (flags & 1, flags >> 1 & 1, flags >> 10 & 3,
                                                                       flags >> 12 & 1)
            template_bytes = 0 if uses_huffman else 8 if template == 0 else 2
            refinement_bytes = 4 if is_refined and not refinement_template else 0
            pictures += struct.unpack_from(">I", body, 2 + template_bytes + refinement_bytes + 4)[0]
        elif segment_type in TEXT_REGIONS:
            flags = struct.unpack_from(">H", body, REGION_HEADER_BYTES)[0]
            uses_huffman, is_refined, refinement_template = flags & 1, flags >> 1 & 1, flags >> 15 & 1
            marks += struct.unpack_from(">I", body, REGION_HEADER_BYTES + 2 + 2 * uses_huffman
                                        + (4 if is_refined and not refinement_template else 0))[0]
    return marks, pictures


def _split_segments(jbig2: bytes) -> Iterator[tuple[int, bytes]]:
    """The type and the data of each segment (ITU-T T.88, 7.2), as PDFs embed them: without a file header."""
    position = 0
    while position + 11 <= len(jbig2):
        number, flags = struct.unpack_from(">IB", jbig2, position)
        position += 5
        referred_count = jbig2[position] >> 5
        if referred_count == 7:  # the long form
            referred_count = struct.unpack_from(">I", jbig2, position)[0] & 0x1FFFFFFF
            position += 4 + (referred_count + 8) // 8
        else:
            position += 1
        position += referred_count * (1 if number <= 256 else 2 if number <= 65536 else 4)
        position += 4 if flags & 0x40 else 1  # the page it belongs to
        length = struct.unpack_from(">I", jbig2, position)[0]
        position += 4
        yield flags & 0x3F, jbig2[position:position + length]
        if length == UNKNOWN_LENGTH:
            return
        position += length


def _list_jbig2_streams(page: pikepdf.Page) -> Iterator[tuple[pikepdf.Object, bool]]:
    """The page's JBIG2 images and masks (False), and the dictionaries that they share with other pages (True)."""
    for image in page.get_images().values():
        for picture in (image, image.get("/SMask"), image.get("/Mask")):
            if not isinstance(picture, pikepdf.Stream) or _find_filter(picture) != "/JBIG2Decode":
                continue
            yield picture, False
            parameters = picture.get("/DecodeParms")
            if isinstance(parameters, pikepdf.Array):
                parameters = parameters[0] if len(parameters) else None
            if parameters is not None and isinstance(shared := parameters.get("/JBIG2Globals"), pikepdf.Stream):
                yield shared, True


def _find_filter(picture: pikepdf.Object) -> str:
    coding = picture.get("/Filter")
    if isinstance(coding, pikepdf.Array):
        coding = coding[0] if len(coding) == 1 else None
    return str(coding)
