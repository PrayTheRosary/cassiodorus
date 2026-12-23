"""ALTO 4 XML, one file per page. Coordinates in pixels of the page's master image."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from cassiodorus import __version__
from cassiodorus.shared.model import (TEXT_REGIONS, Book, Box, Line, LineEnd, Page, Region, TextStyle, enclosing,
                                      with_initial)
from .style_runs import StyleRun, style_runs

NS = "http://www.loc.gov/standards/alto/ns-v4#"
XSI = "http://www.w3.org/2001/XMLSchema-instance"
SCHEMA = f"{NS} http://www.loc.gov/alto/v4/alto-4-4.xsd"


def _pos(el: ET.Element, box: Box) -> ET.Element:
    el.set("HPOS", str(box.x))
    el.set("VPOS", str(box.y))
    el.set("WIDTH", str(box.w))
    el.set("HEIGHT", str(box.h))
    return el


def _sub(parent: ET.Element, tag: str, box: Box | None = None, **attrs: str) -> ET.Element:
    el = ET.SubElement(parent, f"{{{NS}}}{tag}", {k: v for k, v in attrs.items() if v != ""})
    return _pos(el, box) if box is not None else el


def _font_style(style: TextStyle) -> str:
    return " ".join(name for name, on in (("italics", style.italic), ("bold", style.bold),
                                          ("smallcaps", style.small_caps)) if on)


def _description(root: ET.Element, book: Book, page: Page) -> None:
    desc = _sub(root, "Description")
    _sub(desc, "MeasurementUnit").text = "pixel"
    src = _sub(desc, "sourceImageInformation")
    # the cleaned page, which all positions refer to: stage 1 may have turned or enlarged the scan
    _sub(src, "fileName").text = page.images.gray or page.images.master
    proc = _sub(desc, "Processing", ID="proc-cassiodorus")
    _sub(proc, "processingDateTime").text = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sw = _sub(proc, "processingSoftware")
    _sub(sw, "softwareName").text = "Cassiodorus"
    _sub(sw, "softwareVersion").text = __version__


def _style_ref(run: StyleRun) -> str:
    """The TextStyle a run refers to. ALTO keeps color with the font, so a style has one entry per ink."""
    return "-".join(part for part in (run.style_id, run.ink) if part)


def _styles(root: ET.Element, book: Book, page: Page) -> None:
    fonts = {f.id: f for f in book.fonts}
    inks = {i.id: "%02X%02X%02X" % i.rgb for i in book.inks}
    known = {s.id: s for s in book.styles}
    colored = {(run.style_id, run.ink): _style_ref(run) for line in page.lines() for word in line.words
               for run in style_runs(word) if run.ink} if inks else {}
    entries = [(s.id, s, "") for s in book.styles]
    entries += [(ref, known.get(style or ""), inks.get(ink, "")) for (style, ink), ref in
                sorted(colored.items(), key=lambda item: item[1])]
    if not entries:
        return
    styles = _sub(root, "Styles")
    for ref, s, color in entries:
        family = fonts[s.font_id].family if s and s.font_id in fonts else ""
        # FONTSIZE is required by the schema; 0 marks "not measured yet"
        _sub(styles, "TextStyle", ID=ref, FONTFAMILY=family, FONTSIZE=f"{(s and s.size_pt) or 0:g}",
             FONTSTYLE=_font_style(s) if s else "", FONTCOLOR=color)


def _line(block: ET.Element, line: Line) -> None:
    """A word whose style changes part-way becomes consecutive Strings with no SP between them."""
    attrs = {"ID": line.id}
    if line.baseline is not None:
        attrs["BASELINE"] = " ".join(f"{x},{y}" for x, y in line.baseline.points)
    el = _sub(block, "TextLine", line.box, **attrs)
    last = len(line.words) - 1
    for i, word in enumerate(line.words):
        runs = style_runs(word)
        hyphenated = (i == last and line.line_end == LineEnd.WORD_BREAK
                      and runs[-1].text.endswith(("-", "\u00ad", "\u2010")))
        for j, run in enumerate(runs):
            content = run.text[:-1] if hyphenated and j == len(runs) - 1 else run.text
            if i == 0 and j == 0 and line.initial:  # the drop cap's letter, printed beside the line
                content = with_initial(line.initial, content)
            s = _sub(el, "String", run.box, ID=f"{line.id}-w{i}" + (f"-{j}" if len(runs) > 1 else ""),
                     CONTENT=content, WC=f"{word.confidence:.3f}", STYLEREFS=_style_ref(run),
                     LANG=word.language or "")
            for g in run.glyphs:
                _sub(s, "Glyph", g.box, CONTENT=g.text, GC=f"{g.confidence:.3f}")
        if i < last:
            _sub(el, "SP")
        elif hyphenated:
            _sub(el, "HYP", CONTENT="-")


def _table(space: ET.Element, region: Region) -> None:
    """A table as a block of blocks, one for each entry, named after its row and column (from 0, the head's rows
    first)."""
    table = _sub(space, "ComposedBlock", region.box, ID=region.id, TYPE="table")
    left = {ln.id: ln for ln in region.lines}
    for cell in region.table.cells:
        lines = [left.pop(i) for i in cell.line_ids if i in left]
        if lines:
            turned = {"ROTATION": f"{lines[0].turned:g}"} if lines[0].turned else {}
            block = _sub(table, "TextBlock", enclosing([ln.box for ln in lines]),
                         ID=f"{region.id}-row{cell.row}-column{cell.column}", **turned)
            for line in lines:
                _line(block, line)
    for line in left.values():
        _line(_sub(table, "TextBlock", line.box, ID=f"{region.id}-{line.id}"), line)


def _region(space: ET.Element, region: Region) -> None:
    if region.fallback_image is not None or region.type not in TEXT_REGIONS:
        kind = "fallback" if region.fallback_image is not None and region.type in TEXT_REGIONS else region.type.value
        _sub(space, "Illustration", region.box, ID=region.id, TYPE=kind, FILEID=region.fallback_image or "")
        return
    if region.table is not None:
        _table(space, region)
        return
    block = _sub(space, "TextBlock", region.box, ID=region.id)
    for line in region.lines:
        _line(block, line)


def page_to_alto(book: Book, page: Page) -> ET.ElementTree:
    ET.register_namespace("", NS)
    ET.register_namespace("xsi", XSI)
    root = ET.Element(f"{{{NS}}}alto", {f"{{{XSI}}}schemaLocation": SCHEMA})
    _description(root, book, page)
    _styles(root, book, page)
    layout = _sub(root, "Layout")
    pg = _sub(layout, "Page", ID=f"p{page.index:04d}", PHYSICAL_IMG_NR=str(page.index + 1),
              PRINTED_IMG_NR=page.label, WIDTH=str(page.width), HEIGHT=str(page.height))
    space = _sub(pg, "PrintSpace", Box(0, 0, page.width, page.height))
    ordered = sorted(page.regions, key=lambda r: (r.reading_order is None, r.reading_order or 0))
    for region in ordered:
        _region(space, region)
    for n, rule in enumerate(page.rules):
        _sub(space, "GraphicalElement", rule.box, ID=f"p{page.index:04d}-rule{n}")
    tree = ET.ElementTree(root)
    ET.indent(tree)
    return tree
