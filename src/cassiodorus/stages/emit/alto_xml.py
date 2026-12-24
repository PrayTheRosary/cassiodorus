"""ALTO 4 XML, one file per page. Coordinates in pixels of the page's master image."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from cassiodorus import __version__
from cassiodorus.shared.model import (TEXT_REGIONS, Book, Box, Line, LineEnd, Page, Region, TextStyle,
                                      find_enclosing_box, prepend_initial)
from .style_runs import StyleRun, split_style_runs

ALTO_NAMESPACE = "http://www.loc.gov/standards/alto/ns-v4#"
XSI_NAMESPACE = "http://www.w3.org/2001/XMLSchema-instance"
ALTO_SCHEMA_LOCATION = f"{ALTO_NAMESPACE} http://www.loc.gov/alto/v4/alto-4-4.xsd"


def convert_page_to_alto(book: Book, page: Page) -> ET.ElementTree:
    ET.register_namespace("", ALTO_NAMESPACE)
    ET.register_namespace("xsi", XSI_NAMESPACE)
    root = ET.Element(f"{{{ALTO_NAMESPACE}}}alto", {f"{{{XSI_NAMESPACE}}}schemaLocation": ALTO_SCHEMA_LOCATION})
    _add_description(root, book, page)
    _add_styles(root, book, page)
    layout = _add_element(root, "Layout")
    page_element = _add_element(layout, "Page", ID=f"p{page.index:04d}", PHYSICAL_IMG_NR=str(page.index + 1),
                                PRINTED_IMG_NR=page.label, WIDTH=str(page.width), HEIGHT=str(page.height))
    space = _add_element(page_element, "PrintSpace", Box(0, 0, page.width, page.height))
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    for region in ordered:
        _add_region(space, region)
    for rule_idx, rule in enumerate(page.rules):
        _add_element(space, "GraphicalElement", rule.box, ID=f"p{page.index:04d}-rule{rule_idx}")
    tree = ET.ElementTree(root)
    ET.indent(tree)
    return tree


def _add_description(root: ET.Element, book: Book, page: Page) -> None:
    description = _add_element(root, "Description")
    _add_element(description, "MeasurementUnit").text = "pixel"
    source_image = _add_element(description, "sourceImageInformation")
    # the cleaned page, which all positions refer to: stage 1 may have turned or enlarged the scan
    _add_element(source_image, "fileName").text = page.images.gray or page.images.master
    processing = _add_element(description, "Processing", ID="proc-cassiodorus")
    _add_element(processing, "processingDateTime").text = datetime.now(timezone.utc).isoformat(timespec="seconds")
    software = _add_element(processing, "processingSoftware")
    _add_element(software, "softwareName").text = "Cassiodorus"
    _add_element(software, "softwareVersion").text = __version__


def _add_styles(root: ET.Element, book: Book, page: Page) -> None:
    fonts_by_id = {f.id: f for f in book.fonts}
    ink_colors = {i.id: "%02X%02X%02X" % i.rgb for i in book.inks}
    styles_by_id = {s.id: s for s in book.styles}
    colored_refs = {(run.style_id, run.ink): _format_style_ref(run) for line in page.lines() for word in line.words
                    for run in split_style_runs(word) if run.ink} if ink_colors else {}
    entries = [(s.id, s, "") for s in book.styles]
    entries += [(ref, styles_by_id.get(style or ""), ink_colors.get(ink, "")) for (style, ink), ref in
                sorted(colored_refs.items(), key=lambda item: item[1])]
    if not entries:
        return
    styles_element = _add_element(root, "Styles")
    for style_ref, style, color in entries:
        family = fonts_by_id[style.font_id].family if style and style.font_id in fonts_by_id else ""
        # FONTSIZE is required by the schema; 0 marks "not measured yet"
        _add_element(styles_element, "TextStyle", ID=style_ref, FONTFAMILY=family,
                     FONTSIZE=f"{(style and style.size_pt) or 0:g}",
                     FONTSTYLE=_format_font_style(style) if style else "", FONTCOLOR=color)


def _add_region(space: ET.Element, region: Region) -> None:
    if region.fallback_image is not None or region.type not in TEXT_REGIONS:
        kind = "fallback" if region.fallback_image is not None and region.type in TEXT_REGIONS else region.type.value
        _add_element(space, "Illustration", region.box, ID=region.id, TYPE=kind, FILEID=region.fallback_image or "")
        return
    if region.table is not None:
        _add_table(space, region)
        return
    block = _add_element(space, "TextBlock", region.box, ID=region.id)
    for line in region.lines:
        _add_line(block, line)


def _add_table(space: ET.Element, region: Region) -> None:
    """A table as a block of blocks, one for each entry, named after its row and column (from 0, the head's rows
    first)."""
    table_element = _add_element(space, "ComposedBlock", region.box, ID=region.id, TYPE="table")
    unplaced_lines = {ln.id: ln for ln in region.lines}
    for cell in region.table.cells:
        lines = [unplaced_lines.pop(i) for i in cell.line_ids if i in unplaced_lines]
        if lines:
            rotation = {"ROTATION": f"{lines[0].turned:g}"} if lines[0].turned else {}
            block = _add_element(table_element, "TextBlock", find_enclosing_box([ln.box for ln in lines]),
                                 ID=f"{region.id}-row{cell.row}-column{cell.column}", **rotation)
            for line in lines:
                _add_line(block, line)
    for line in unplaced_lines.values():
        _add_line(_add_element(table_element, "TextBlock", line.box, ID=f"{region.id}-{line.id}"), line)


def _add_line(block: ET.Element, line: Line) -> None:
    """A word whose style changes part-way becomes consecutive Strings with no SP between them."""
    attributes = {"ID": line.id}
    if line.baseline is not None:
        attributes["BASELINE"] = " ".join(f"{x},{y}" for x, y in line.baseline.points)
    line_element = _add_element(block, "TextLine", line.box, **attributes)
    last_word_idx = len(line.words) - 1
    for word_idx, word in enumerate(line.words):
        runs = split_style_runs(word)
        is_hyphenated = (word_idx == last_word_idx and line.line_end == LineEnd.WORD_BREAK
                         and runs[-1].text.endswith(("-", "\u00ad", "\u2010")))
        for run_idx, run in enumerate(runs):
            content = run.text[:-1] if is_hyphenated and run_idx == len(runs) - 1 else run.text
            if word_idx == 0 and run_idx == 0 and line.initial:  # the drop cap's letter, printed beside the line
                content = prepend_initial(line.initial, content)
            string_element = _add_element(line_element, "String", run.box,
                                          ID=f"{line.id}-w{word_idx}" + (f"-{run_idx}" if len(runs) > 1 else ""),
                                          CONTENT=content, WC=f"{word.confidence:.3f}",
                                          STYLEREFS=_format_style_ref(run),
                                          LANG=word.language or "")
            for glyph in run.glyphs:
                _add_element(string_element, "Glyph", glyph.box, CONTENT=glyph.text, GC=f"{glyph.confidence:.3f}")
        if word_idx < last_word_idx:
            _add_element(line_element, "SP")
        elif is_hyphenated:
            _add_element(line_element, "HYP", CONTENT="-")


def _add_element(parent: ET.Element, tag: str, box: Box | None = None, **attributes: str) -> ET.Element:
    element = ET.SubElement(parent, f"{{{ALTO_NAMESPACE}}}{tag}", {k: v for k, v in attributes.items() if v != ""})
    return _set_position(element, box) if box is not None else element


def _set_position(element: ET.Element, box: Box) -> ET.Element:
    element.set("HPOS", str(box.x))
    element.set("VPOS", str(box.y))
    element.set("WIDTH", str(box.w))
    element.set("HEIGHT", str(box.h))
    return element


def _format_font_style(style: TextStyle) -> str:
    return " ".join(name for name, on in (("italics", style.italic), ("bold", style.bold),
                                          ("smallcaps", style.small_caps)) if on)


def _format_style_ref(run: StyleRun) -> str:
    """The TextStyle a run refers to. ALTO keeps color with the font, so a style has one entry per ink."""
    return "-".join(part for part in (run.style_id, run.ink) if part)
