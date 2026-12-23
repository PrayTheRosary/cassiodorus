"""The internal document model: the single source of truth every output is generated from.

Each page is described twice over:
- geometry: regions, lines, words and glyphs with boxes, baselines, styles and confidences;
- meaning: region types, reading order, line-end hyphen kinds, and a book-level structure tree
  (headings, paragraphs, footnotes) that refers to lines by id, so it can span pages.

Page-for-page output reads the geometry; the later reflowed output reads the structure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from .geometry import Baseline, Box

MODEL_VERSION = 2


class RegionType(StrEnum):
    TEXT = "text"
    HEADING = "heading"
    FOOTNOTE = "footnote"
    MARGINALIA = "marginalia"
    RUNNING_HEADER = "running-header"
    PAGE_NUMBER = "page-number"
    CATCHWORD = "catchword"  # first word of the next page, printed under the last line
    SIGNATURE_MARK = "signature-mark"  # binder's gathering mark at the foot ("B 2", "3*")
    LINE_NUMBER = "line-number"  # verse or line count printed in the margin ("255")
    CAPTION = "caption"
    FIGURE = "figure"
    TABLE = "table"
    MATH = "math"
    MUSIC = "music"
    CHANT = "chant"
    UNKNOWN = "unknown"


TEXT_REGIONS = frozenset({RegionType.TEXT, RegionType.HEADING, RegionType.FOOTNOTE, RegionType.MARGINALIA,
                          RegionType.RUNNING_HEADER, RegionType.PAGE_NUMBER, RegionType.CAPTION,
                          RegionType.CATCHWORD, RegionType.SIGNATURE_MARK, RegionType.LINE_NUMBER, RegionType.TABLE})
# Page furniture: printed for the reader's navigation or the binder, not part of the running text.
FURNITURE_REGIONS = frozenset({RegionType.RUNNING_HEADER, RegionType.PAGE_NUMBER, RegionType.CATCHWORD,
                               RegionType.SIGNATURE_MARK, RegionType.LINE_NUMBER})


# a second shape's code point: this plus its letter's (Supplementary Private Use Area-A)
ALTERNATE_CODE_POINT_OFFSET = 0xF0000


class Direction(StrEnum):
    LTR = "ltr"
    RTL = "rtl"


class LineEnd(StrEnum):
    """What the end of a line means; decides whether a printed hyphen survives reflow."""

    UNKNOWN = "unknown"
    NONE = "none"  # line ends between words
    WORD_BREAK = "word-break"  # printed hyphen splits a word: dropped when reflowed
    HYPHEN = "hyphen"  # a real hyphen that happens to fall at the line end: kept


class StructureKind(StrEnum):
    PART = "part"
    CHAPTER = "chapter"
    SECTION = "section"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    VERSE = "verse"
    QUOTE = "quote"
    LIST = "list"
    ITEM = "item"
    FOOTNOTE = "footnote"
    ENTRY = "entry"  # dictionary / encyclopedia entry


@dataclass
class Provenance:
    stage: str
    backend: str
    model: str = ""
    version: str = ""
    prompt_sha256: str = ""


@dataclass
class Glyph:
    text: str  # one grapheme cluster: base letter plus its combining marks
    box: Box
    confidence: float = 1.0
    cluster_id: str | None = None  # set by the font loop: which glyph shape this is
    style_id: str | None = None  # only when it differs from its word's style: a change inside a word
    # set by the font builder: page x (pixel edges) of the glyph's origin in its rebuilt font, where its
    # print stands; None for a letter set as part of the ligature before it, or not measured
    origin: float | None = None
    baseline: float | None = None  # set with origin: page y (pixel edges) of the baseline its print stands on
    ink: str | None = None  # only when it differs from its word's ink: a red initial, a black rest
    # set with origin: 1 when the print is its rebuilt font's second shape for its text (a small capital among
    # capitals), set with the character to_alternate_character() gives
    variant: int = 0


@dataclass
class Reading:
    """What another reader read in a word's place."""
    text: str
    confidence: float


@dataclass
class Word:
    text: str
    box: Box
    confidence: float = 1.0
    style_id: str | None = None
    glyphs: list[Glyph] = field(default_factory=list)
    script: str | None = None  # ISO 15924, Latf for Fraktur; None = the line's script
    language: str | None = None  # BCP 47 ("ru", "la"); None = not known
    ink: str | None = None  # one of Book.inks; None = the ink most of the book is printed in
    # the first reader's word, where the second reader's differs and took its place
    # (stages/first_read/second_reading.py)
    first: Reading | None = None


@dataclass
class Line:
    id: str
    box: Box
    words: list[Word] = field(default_factory=list)
    baseline: Baseline | None = None
    direction: Direction = Direction.LTR
    script: str | None = None  # ISO 15924; the majority of its words' scripts, None until detected
    line_end: LineEnd = LineEnd.UNKNOWN
    # a drop cap printed beside the line: the first letter of its first word, which the line's words
    # leave out (the cap is in the page's decoration, and in Page.initials once its letter is known)
    initial: str = ""
    turned: int = 0  # degrees it is printed turned by, against the clock: 90 for a heading that reads upwards
    # set by stage 4: the x-height of the type it is printed in, in page pixels, finer than one and the same for all
    # lines of a size on a page; for a line in capitals, the one that goes with their height. None = not known
    x_height: float | None = None

    @property
    def text(self) -> str:
        texts = [w.text for w in self.words]
        if self.initial and texts:
            texts[0] = prepend_initial(self.initial, texts[0])
        return " ".join(texts)


@dataclass(frozen=True)
class WordRef:
    """Points at one word: the line it sits in and its position there."""

    page: int
    line_id: str
    index: int


@dataclass
class Notation:
    """Transcription of a notation region in the language its typesetter reads."""

    format: str  # "latex" | "gabc" | "musicxml" | "lilypond"
    source: str


@dataclass
class Cell:
    """An entry of a table, in one column and row or over several. Its lines are the region's."""

    row: int
    column: int
    line_ids: list[str] = field(default_factory=list)
    rows: int = 1
    columns: int = 1


@dataclass
class Table:
    """How a table region is laid out. The rules between its cells are the page's."""

    columns: list[float]  # page x of the edges of its columns, from the first one's left to the last one's right
    rows: list[float]  # page y of the edges of its rows, from the first one's top to the last one's bottom
    head: int = 0  # how many of the rows are its head
    cells: list[Cell] = field(default_factory=list)  # those with print, row by row


@dataclass
class Region:
    id: str
    type: RegionType
    box: Box
    lines: list[Line] = field(default_factory=list)
    reading_order: int | None = None
    script: str | None = None
    notation: Notation | None = None
    table: Table | None = None  # of a table that was read cell by cell
    confidence: float | None = None
    # Set when no backend read the region well enough: the region is emitted as this crop of the scan.
    fallback_image: str | None = None
    fallback_reason: str = ""
    provenance: list[Provenance] = field(default_factory=list)


@dataclass
class PageImages:
    """Paths relative to the workspace root."""

    master: str  # native-resolution image from the PDF, untouched
    gray: str = ""  # cleaned grayscale: figure crops and glyph shapes come from here
    bilevel: str = ""  # cleaned black-and-white: OCR input
    dirt: str = ""  # white where the black-and-white image has ink that is no print: a shadow, a stain (stage 3)


@dataclass
class Initial:
    """A drop cap: a print of one of the designs of initials the book uses."""

    letter: Glyph  # its cluster is its design; it has a style and an origin once a font of its own sets it
    line_id: str | None = None  # the line whose first word it begins; None when none was read beside it


@dataclass
class Rule:
    """A printed straight line: a table's, a frame's, one between columns or above footnotes. A double one is two."""

    x0: float  # its middle at one end, in page pixels: the left end of a level rule, the upper end of an upright one...
    y0: float
    x1: float  # ...and at the other
    y1: float
    thickness: float
    ink: str | None = None  # None = the book's usual ink

    @property
    def upright(self) -> bool:
        return abs(self.y1 - self.y0) > abs(self.x1 - self.x0)

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def box(self) -> Box:
        """The print it covers."""
        half = self.thickness / 2
        dx, dy = (half, 0.0) if self.upright else (0.0, half)
        x, y = math.floor(min(self.x0, self.x1) - dx), math.floor(min(self.y0, self.y1) - dy)
        return Box(x, y, math.ceil(max(self.x0, self.x1) + dx) - x, math.ceil(max(self.y0, self.y1) + dy) - y)


@dataclass
class Page:
    index: int  # 0-based position in the PDF
    width: int
    height: int
    dpi: float
    images: PageImages
    label: str = ""  # printed page number, once known
    rotation: float = 0.0  # degrees the (scaled) master was turned by, about its centre, to make the cleaned images
    regions: list[Region] = field(default_factory=list)
    lean: tuple[float, ...] = ()  # degrees its lines still leaned by after that, at even distances from the top of
    # the page to the bottom, before the cleaned images were straightened; () = they did not
    curl: tuple[float, ...] = ()  # pixels by which the print then stood too low at even distances across the page, before
    # its curled line ends were straightened; () = they were straight
    initials: list[Initial] = field(default_factory=list)  # its drop caps of known letter
    rules: list[Rule] = field(default_factory=list)  # its straight printed lines, drawn as such

    def lines(self) -> list[Line]:
        ordered = sorted(self.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
        return [line for r in ordered for line in r.lines]


@dataclass
class TextStyle:
    id: str
    font_id: str | None = None
    size_pt: float | None = None
    italic: bool = False
    bold: bool = False
    small_caps: bool = False
    # styles whose letters stand in for those this one has hardly any of, the nearest in size first
    kin: list[str] = field(default_factory=list)


@dataclass
class Ink:
    """One of the inks a book is printed in: its color on white paper."""

    id: str
    rgb: tuple[int, int, int]


@dataclass
class Font:
    id: str
    family: str
    style_name: str = "Regular"
    scripts: list[str] = field(default_factory=list)
    path: str | None = None  # built OpenType file, relative to the workspace root
    glyph_count: int = 0
    iteration: int = 0  # font-loop pass that produced it


@dataclass
class StructureNode:
    kind: StructureKind
    line_ids: list[str] = field(default_factory=list)
    level: int = 0
    children: list[StructureNode] = field(default_factory=list)
    id: str = ""
    refers_to: str = ""  # e.g. a footnote marker's footnote id


@dataclass
class Flag:
    """Something the quality report must show: a fallback region, a suspect glyph, a stage gap."""

    page: int
    reason: str
    region_id: str = ""


@dataclass
class Decisions:
    """Book-level choices made once, before the pages are read (the book probe). Kept in the book, so a
    stage run later, in another process, reads with the same choices."""

    script: str  # ISO 15924 of the main text ("Latn", "Latf" for Fraktur)
    languages: list[str] = field(default_factory=list)  # BCP 47, most frequent first
    models: dict[str, str] = field(default_factory=dict)  # script -> Tesseract -l value for this book
    probe_pages: list[int] = field(default_factory=list)
    rates: dict[str, float] = field(default_factory=dict)  # probe model -> function-word rate of its read


@dataclass
class Book:
    id: str
    source_pdf: str
    source_sha256: str
    title: str = ""
    year: int | None = None
    languages: list[str] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    styles: list[TextStyle] = field(default_factory=list)
    fonts: list[Font] = field(default_factory=list)
    inks: list[Ink] = field(default_factory=list)  # the usual one first; empty when the book is in one ink
    structure: list[StructureNode] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    decisions: Decisions | None = None  # None until the book probe has run
    model_version: int = MODEL_VERSION


def to_alternate_character(text: str) -> str | None:
    """The private-use character a rebuilt font maps its second shape for `text` to, if it can have one."""
    return chr(ALTERNATE_CODE_POINT_OFFSET + ord(text)) if len(text) == 1 and ord(text) < 0xFFFE else None


def prepend_initial(initial: str, word: str) -> str:
    """A word whose first letter was printed as a drop cap: "Q" + "Uos" -> "Quos", "I" + "N" -> "In",
    "F" + "RATRES" -> "FRATRES". Printers set the letter after a drop cap as a capital; it is lowered
    when the rest of the word is in lower case (case only: the spelling is never changed)."""
    if not word:
        return initial
    first, rest = word[0], word[1:]
    if first.isupper() and (not any(c.isalpha() for c in rest) or any(c.islower() for c in rest)):
        first = first.lower()
    return initial + first + rest
