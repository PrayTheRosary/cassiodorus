"""What a PDF's pages draw: the images a scan is made of, their resolution, and whether text is drawn over them.

A scanned page is often one image. The Internet Archive and others part it into layers instead: the paper as a
coarse picture (100 dpi), the ink's color as another, and the print's shape as a fine mask (300 dpi or more), which is
the resolution of the scan. Many scanned books also carry a library's small logo at a resolution of its own.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pikepdf

log = logging.getLogger(__name__)

# share of the page that the layers of one resolution must cover to count as the scan. In 23 layered PDFs of the
# corpus, print covers 45% at least, logos and other small pictures 2% at most
MIN_SCAN_LAYER_SHARE = 0.1
MIN_COVERING_SHARE = 0.9  # an image that covers so much of the page is all of it, and hides what was drawn before it
MAX_STAMP_CHARACTERS = 60  # so little text over a whole scan is a library's stamp ("www.dacoromanica.ro"), not print
SAME_RESOLUTION_STEP_PPI = 10  # strips of one scan differ by a few pixels per inch: they count as one resolution
INVISIBLE_TEXT_MODES = (3, 7)  # PDF's text rendering modes for the searchable text of a scan: it paints nothing
TEXT_OPERATORS = {"Tj", "TJ", "'", '"'}
IDENTITY_MATRIX = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
MALFORMED_OPERATOR_ERRORS = (AttributeError, IndexError, KeyError, TypeError, ValueError)


@dataclass(frozen=True)
class ScanLayer:
    """An image, a stencil or an image's mask, as a page draws it.

    Optional content is taken as visible. Poppler hides an image whose optional-content group it cannot
    look up (two scans in the corpus draw 1x1 fills that way); here such images count.
    """

    width: int  # pixels, along the image's own rows
    height: int
    horizontal_ppi: float  # pixels per inch across the page, before the page itself is turned
    vertical_ppi: float
    area: float  # square points it covers
    is_mask: bool = False  # a stencil or an image's mask: shapes, not colors
    is_upright: bool = True  # drawn as it is stored, neither turned nor mirrored


@dataclass
class PageContent:
    """What a page draws, as far as ingest needs to know."""

    width: float  # points, before the page is turned
    height: float
    rotation: int = 0  # degrees by which a viewer turns the page
    layers: list[ScanLayer] = field(default_factory=list)  # in drawing order
    visible_characters: int = 0  # of text that no image drawn later hides
    malformed_operators: int = 0

    def is_covered_by(self, layer: ScanLayer) -> bool:
        return layer.area >= MIN_COVERING_SHARE * self.width * self.height


def read_page_contents(pdf: Path) -> list[PageContent]:
    """What each page draws. The file is opened once: opening a book of 800 pages takes up to a second."""
    with pikepdf.open(pdf) as document:
        return [_read_page_or_nothing(page, number) for number, page in enumerate(document.pages, 1)]


def read_page_content(page: pikepdf.Page) -> PageContent:
    left, bottom, right, top = (float(v) for v in page.mediabox)
    content = PageContent(abs(right - left), abs(top - bottom), int(_find_inherited(page.obj, "/Rotate") or 0) % 360)
    _collect_layers(page, _find_inherited(page.obj, "/Resources"), IDENTITY_MATRIX, 0, set(), content)
    return content


def find_lone_scan(content: PageContent) -> ScanLayer | None:
    """The image that is the whole page as it stands, so that it can be copied out unchanged."""
    if len(content.layers) != 1 or content.rotation:
        return None
    layer = content.layers[0]
    max_characters = MAX_STAMP_CHARACTERS if content.is_covered_by(layer) else 0
    return layer if layer.is_upright and not layer.is_mask and content.visible_characters <= max_characters else None


def find_scan_resolution(content: PageContent) -> tuple[float, float] | None:
    """Pixels per inch, across and down, at which the page's scan comes out pixel for pixel: those of its finest layer.
    None when no image covers enough of the page to be a scan of it."""
    layers_by_resolution = defaultdict(list)
    for layer in content.layers:
        layers_by_resolution[round(layer.horizontal_ppi / SAME_RESOLUTION_STEP_PPI)].append(layer)
    min_area = MIN_SCAN_LAYER_SHARE * content.width * content.height
    for _, layers in sorted(layers_by_resolution.items(), reverse=True):
        if sum(layer.area for layer in layers) >= min_area:
            largest = max(layers, key=lambda layer: layer.area)
            return largest.horizontal_ppi, largest.vertical_ppi
    return None


def _read_page_or_nothing(page: pikepdf.Page, page_number: int) -> PageContent:
    """A page whose description cannot be read counts as holding no scan, so that it is drawn as well as Poppler can."""
    try:
        content = read_page_content(page)
        if content.malformed_operators:
            log.warning("ingest: page %d has malformed operators: Poppler may leave out what follows them", page_number)
        return content
    except (pikepdf.PdfError, *MALFORMED_OPERATOR_ERRORS) as error:
        log.warning("ingest: page %d cannot be examined (%s: %s)", page_number, type(error).__name__, error)
        return PageContent(0.0, 0.0)


def _collect_layers(stream, resources, current_matrix: tuple, text_mode: int, seen_forms: set,
                    content: PageContent) -> None:
    """Walk a content stream with its graphics state, adding each image it draws (forms are entered)."""
    xobjects = resources.get("/XObject", {}) if resources is not None else {}
    saved_states = []
    for instruction in pikepdf.parse_content_stream(stream):
        try:
            if isinstance(instruction, pikepdf.ContentStreamInlineImage):
                image = instruction.iimage
                _add_layer(image.width, image.height, current_matrix, bool(image.image_mask), [], content)
                continue
            operator = str(instruction.operator)
            if operator == "q":
                saved_states.append((current_matrix, text_mode))
            elif operator == "Q":
                current_matrix, text_mode = saved_states.pop() if saved_states else (current_matrix, text_mode)
            elif operator == "cm":
                current_matrix = _multiply_matrices(tuple(float(x) for x in instruction.operands), current_matrix)
            elif operator == "Tr":
                text_mode = int(instruction.operands[0])
            elif operator in TEXT_OPERATORS:
                if text_mode not in INVISIBLE_TEXT_MODES:
                    content.visible_characters += _count_characters(instruction.operands[-1])
            elif operator == "Do":
                _collect_drawn_object(xobjects.get(instruction.operands[0]), resources, current_matrix, text_mode,
                                      seen_forms, content)
        except MALFORMED_OPERATOR_ERRORS:  # it lacks what it needs
            content.malformed_operators += 1


def _collect_drawn_object(xobject, resources, current_matrix: tuple, text_mode: int, seen_forms: set,
                          content: PageContent) -> None:
    """An image, or a form with whatever that draws."""
    subtype = xobject.get("/Subtype") if xobject is not None else None
    if subtype == "/Image":
        masks = [xobject[key] for key in ("/SMask", "/Mask") if isinstance(xobject.get(key), pikepdf.Stream)]
        _add_layer(int(xobject.Width), int(xobject.Height), current_matrix, bool(xobject.get("/ImageMask", False)),
                   masks, content)
    elif subtype == "/Form" and xobject.objgen not in seen_forms:
        form_matrix = tuple(float(x) for x in xobject.get("/Matrix", IDENTITY_MATRIX))
        _collect_layers(xobject, xobject.get("/Resources", resources), _multiply_matrices(form_matrix, current_matrix),
                        text_mode, seen_forms | {xobject.objgen}, content)


def _add_layer(width: int, height: int, matrix: tuple, is_stencil: bool, masks: list, content: PageContent) -> None:
    a, b, c, d = matrix[:4]
    area = abs(a * d - b * c)
    if area < 1e-9:
        return  # drawn at zero size: nothing shows
    # an image fills the unit square, so its drawn sides are the lengths of the matrix's axes
    row_inches, column_inches = (a * a + b * b) ** 0.5 / 72, (c * c + d * d) ** 0.5 / 72
    is_turned = abs(b) > abs(a)  # its rows run up or down the page
    is_upright = a > 0 and d > 0 and abs(b) < 1e-3 * a and abs(c) < 1e-3 * d
    shapes = [(width, height, is_stencil)] + [(int(mask.Width), int(mask.Height), True) for mask in masks]
    for columns, rows, is_mask in shapes:
        ppi = columns / row_inches, rows / column_inches
        content.layers.append(ScanLayer(columns, rows, *(reversed(ppi) if is_turned else ppi), area, is_mask,
                                        is_upright))
    if not is_stencil and not masks and content.is_covered_by(content.layers[-1]):
        content.visible_characters = 0


def _count_characters(shown_text) -> int:
    """Bytes of a text operator's string, or of the strings in its array (between them stand kerns)."""
    strings = shown_text if isinstance(shown_text, pikepdf.Array) else [shown_text]
    return sum(len(bytes(string)) for string in strings if isinstance(string, pikepdf.String))


def _find_inherited(node, key: str):
    # /Resources and /Rotate may sit on an ancestor in the page tree
    while node is not None:
        if key in node:
            return node[key]
        node = node.get("/Parent")
    return None


def _multiply_matrices(m: tuple, n: tuple) -> tuple:
    """The matrix product m x n of PDF matrices (a b c d e f): apply m, then n."""
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (a * a2 + b * c2, a * b2 + b * d2, c * a2 + d * c2, c * b2 + d * d2,
            e * a2 + f * c2 + e2, e * b2 + f * d2 + f2)
