"""Gold transcriptions as plain page text, for scoring.

Two sources:
- Wikisource: the page as the wiki renders it (header, body and footer), converted from HTML.
  Rendering on the wiki side means every wiki's templates come out right without reimplementing them.
- DTA: TEI P5 files, split at <pb facs="#fNNNN"/> into one text per facsimile image. Printed forms are
  kept (<sic> over <corr>, <abbr> over <expan>, <orig> over <reg>); footnotes move to the page end,
  where they are printed.

The text keeps line breaks where the source records them (DTA <lb/>; Wikisource only where the
transcriber kept them); scoring does not depend on them except to join line-end hyphens.
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser

_BLOCK_TAGS = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table", "center", "dd", "dt",
               "blockquote", "pre", "hr", "ul", "ol", "dl", "section"}
_SKIPPED_CLASSES = ("prp-page-qualityheader", "mw-editsection", "reference-text-hidden", "noprint", "ws-noexport",
                    "mw-empty-elt", "mw-cite-backlink", "mw-ext-cite-error",
                    "Annotation")  # the last: notes by Wikisource's editors, not print
_ELSEWHERE_CLASS = "iwpage"  # an empty element: this passage is transcribed on another language's Wikisource
# a note's text; the mark where a note goes on to the next page
_NOTE_TEXT_CLASS, _PAGE_TURN_CLASS = "reference-text", "PageNumber"
# German Wikisource's heading over its editors' own notes, and what follows it up to the next heading
_EDITORS_NOTES_PATTERN = re.compile(r'<h\d id="(Anmerkungen_\(Wikisource\))".*?(?=<h\d |\Z)', re.S)
_VOID_TAGS = {"br", "hr", "img", "meta", "link", "input", "wbr", "col", "area", "base", "source"}


_SMALL_CAPS_CLASSES = {"smallcaps", "small-caps", "sc", "wst-sc"}


_TABLE_ROW_PATTERN = re.compile(r"^\|-", re.M)  # wiki code for a table's next row; no page prints a line that starts so
_CELL_STYLE_PATTERN = re.compile(r"^[^|\[]*=[^|]*\|")  # what a cell looks like, before its text: colspan=5 style="..."|


TEI_NAMESPACE = "{http://www.tei-c.org/ns/1.0}"
_TEI_BLOCK_TAGS = {"p", "head", "l", "lg", "item", "list", "table", "row", "cell", "titlePage", "docTitle", "titlePart",
                   "byline", "docImprint", "argument", "closer", "opener", "salute", "signed", "dateline", "trailer",
                   "quote", "sp", "speaker", "stage", "div", "figure", "label", "bibl"}
BODY_STREAM, NOTE_STREAM, FORME_WORK_STREAM = "body", "note", "fw"
_SMALL_GAP_UNITS = {"chars", "words"}  # units of a gap in the transcription that costs a few characters only


# Raw wikitext of Wikisource pages (train books, which have no rendered gold): a plain reading good
# enough to align OCR lines to, where lines it renders badly are rejected by the alignment check.
_NOINCLUDE_PATTERN = re.compile(r"<noinclude>.*?</noinclude>", re.S)
_REFERENCE_PATTERN = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S)
_TABLE_PATTERN = re.compile(r"^\{\|.*?^\|\}", re.S | re.M)
_TEMPLATE_PATTERN = re.compile(r"\{\{([^{}]*)\}\}")
_DROPPED_TEMPLATES = {"rh", "running header", "rule", "nop", "dhr", "gap", "clear", "img float", "float right",
                      "float left", "anchor", "pagenum", "page break", "ppb", "custom rule", "dotted tc line", "dtpl"}
_LINK_PATTERN = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
_EXTERNAL_LINK_PATTERN = re.compile(r"\[(?:https?:)?//\S+\s+([^\]]*)\]")
_TAG_PATTERN = re.compile(r"<[^>]+>")


@dataclass
class PageGold:
    """A page's gold text, split like the pipeline's output: running text, and page furniture."""

    body: str
    furniture: str = ""
    left_out: str = ""  # what the transcription itself says it does not hold ("a table"); "" when complete


def convert_wikitext_to_text(wikitext: str) -> str:
    """The printed body text of one Wikisource page from its wikitext (header and footer sections, notes,
    tables and layout templates dropped; formatting templates and links reduced to their text)."""
    text = _REFERENCE_PATTERN.sub("", _NOINCLUDE_PATTERN.sub("", wikitext))
    text = _TABLE_PATTERN.sub("", text)
    for _ in range(5):  # nested templates, innermost first
        text, replaced_count = _TEMPLATE_PATTERN.subn(_replace_template, text)
        if not replaced_count:
            break
    text = _EXTERNAL_LINK_PATTERN.sub(r"\1", _LINK_PATTERN.sub(r"\1", text))
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = html.unescape(_TAG_PATTERN.sub("", text)).replace("\u00a0", " ").replace("\'\'\'", "").replace("\'\'", "")
    lines = [re.sub(r"^[:;*#]+\s*", "", ln).strip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def convert_html_to_text(page_html: str) -> str:
    """Visible text of rendered wiki HTML: one line per block or <br>, inline runs joined.

    Small capitals come out as capitals: the transcription stores them as lower case with a style,
    but the page prints capitals, and that is what a reader (and OCR) sees.
    """
    return _read_html(page_html)[0]


def build_wikisource_gold(full_html: str, body_html: str | None) -> PageGold:
    """Gold from the whole rendered page and, when fetched, the body rendered alone.

    Furniture is what the header and footer sections add: the lines of the whole page not in the body.
    """
    unprinted = _find_editors_notes(full_html)
    full_text, has_foreign_passage = _read_html(full_html, unprinted)
    left_out = "a passage in another language" if has_foreign_passage else ""
    if body_html is None:
        return PageGold(full_text, left_out=left_out)
    body, _ = _read_html(body_html, unprinted)
    body = _extract_table_cells(body)
    remaining = body.split("\n")
    furniture = []
    for line in full_text.split("\n"):
        if line in remaining:
            remaining.remove(line)
        else:
            furniture.append(line)
    return PageGold(body, "\n".join(furniture), left_out)


def read_tei_pages(xml_bytes: bytes) -> dict[int, PageGold]:
    """Facsimile number -> the page's printed text_element: body then footnotes, and forme work as furniture."""
    root = ET.fromstring(xml_bytes)
    text_element = root.find(f"{TEI_NAMESPACE}text")
    walker = _TeiPageWalker()
    if text_element is not None:
        walker.walk_children(text_element, BODY_STREAM)
    pages = sorted({n for n, _ in walker.parts})
    return {n: PageGold(_join_lines(walker.parts.get((n, BODY_STREAM), []) + ["\n"] + walker.parts.get((n, NOTE_STREAM),
                                                                                                       [])),
                        _join_lines(walker.parts.get((n, FORME_WORK_STREAM), [])), walker.left_out.get(n, ""))
            for n in pages}


class _HtmlTextParser(HTMLParser):
    def __init__(self, unprinted: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.unprinted = unprinted  # ids of elements that are not on the printed page
        self.out: list[str] = []
        self.skip_depth = 0
        self.caps_depth = 0
        self.stack: list[tuple[bool, bool]] = []  # per open element: (starts a skipped subtree, sets small caps)
        self.reference = 0  # how many elements were open around the note being read; 0 outside notes
        self.has_foreign_passage = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        class_names = attributes.get("class") or ""
        self.has_foreign_passage = self.has_foreign_passage or _ELSEWHERE_CLASS in class_names.split()
        style = (attributes.get("style") or "").replace(" ", "").lower()
        is_skipped = (any(c in class_names.split() for c in _SKIPPED_CLASSES) or "display:none" in style
                      or "visibility:hidden" in style  # a blank as wide as the words, before a divided line of verse
                      or tag in ("style", "script") or attributes.get("id") in self.unprinted)
        is_small_caps = "font-variant:small-caps" in style or bool(_SMALL_CAPS_CLASSES & set(class_names.split()))
        if tag in _BLOCK_TAGS:
            self.out.append("\n")
        if tag in _VOID_TAGS:
            return
        if _NOTE_TEXT_CLASS in class_names.split():
            self.reference = len(self.stack) + 1
        elif _PAGE_TURN_CLASS in class_names.split() and 0 < self.reference <= len(self.stack):
            _, is_outer_small_caps = self.stack[self.reference - 1]  # the rest of the note is printed on the next page
            self.skip_depth += not self.stack[self.reference - 1][0]
            self.stack[self.reference - 1] = (True, is_outer_small_caps)
        self.stack.append((is_skipped, is_small_caps))
        self.skip_depth += is_skipped
        self.caps_depth += is_small_caps

    def handle_endtag(self, tag):
        if tag in _VOID_TAGS:
            return
        if tag in _BLOCK_TAGS:
            self.out.append("\n")
        if self.stack:
            is_skipped, is_small_caps = self.stack.pop()
            self.skip_depth -= is_skipped
            self.caps_depth -= is_small_caps
            if len(self.stack) < self.reference:
                self.reference = 0

    def handle_data(self, data):
        if not self.skip_depth:
            self.out.append(_to_capitals(data) if self.caps_depth else data)


class _TeiPageWalker:
    """Walk a TEI text in document order, writing each piece into its page's body, notes or forme work."""

    def __init__(self) -> None:
        self.parts: dict[tuple[int, str], list[str]] = {}
        self.left_out: dict[int, str] = {}
        self.notes: set[tuple[int, str]] = set()  # footnotes written, by page
        self.page: int | None = None

    def write(self, text: str, stream: str) -> None:
        if self.page is not None and text:
            self.parts.setdefault((self.page, stream), []).append(text)

    def walk(self, element: ET.Element, stream: str) -> None:
        tag = element.tag.removeprefix(TEI_NAMESPACE)
        tail = element.tail or ""
        if self.page is not None:
            if tag == "table" and not "".join(element.itertext()).strip():  # <table><row><cell/></row></table>
                self.left_out[self.page] = "a table"
            elif tag == "gap" and element.get("unit") not in _SMALL_GAP_UNITS:
                self.left_out.setdefault(self.page, "a passage")
        if tag == "pb":
            match = re.match(r"#f(\d+)", element.get("facs", ""))
            self.page = int(match.group(1)) if match else (self.page or 0) + 1
        elif tag in ("lb", "cb"):
            self.write("\n", stream)
        elif tag == "choice":
            kept = next((c for c in element if c.tag.removeprefix(TEI_NAMESPACE) in ("sic", "abbr", "orig")), None)
            if kept is not None:
                self.walk_children(kept, stream)
        elif tag == "note" and (element.get("type") == "editorial" or self._is_repeat(element)):
            pass
        elif tag in ("teiHeader", "figDesc", "gap", "milestone", "anchor") or _is_editors_heading(element):
            pass
        else:
            inner_stream = stream
            if tag == "fw":
                inner_stream = FORME_WORK_STREAM
            elif tag == "note" and stream == BODY_STREAM and element.get("place") in ("foot", "end", None, ""):
                inner_stream = NOTE_STREAM
            is_block = tag in _TEI_BLOCK_TAGS or inner_stream != stream
            if is_block:
                self.write("\n", inner_stream)
            self.walk_children(element, inner_stream)
            if is_block:
                self.write("\n", inner_stream)
        self.write(tail, stream)

    def walk_children(self, element: ET.Element, stream: str) -> None:
        self.write(element.text or "", stream)
        for child in element:
            self.walk(child, stream)

    def _is_repeat(self, note: ET.Element) -> bool:
        """Whether the page already has this footnote: the DTA gives it at each of its marks, print gives it once."""
        text = " ".join("".join(note.itertext()).split())
        if self.page is None or not text or note.get("place") not in ("foot", "end"):
            return False
        is_seen = (self.page, text) in self.notes
        self.notes.add((self.page, text))
        return is_seen


def _replace_template(match: re.Match) -> str:
    parts = match.group(1).split("|")
    name = parts[0].strip().lower()
    arguments = [a for a in parts[1:] if "=" not in a]
    if name in _DROPPED_TEMPLATES or not arguments:
        return ""
    if name in ("hws", "hwe", "hyphenated word start", "hyphenated word end"):
        return arguments[0]
    if name in ("sc", "smallcaps", "small-caps", "asc"):
        return _to_capitals(arguments[-1])
    return arguments[-1]


def _read_html(page_html: str, unprinted: frozenset[str] = frozenset()) -> tuple[str, bool]:
    """Visible text of rendered wiki HTML, and whether part of the page is transcribed elsewhere."""
    parser = _HtmlTextParser(unprinted)
    parser.feed(page_html)
    parser.close()
    text = "".join(parser.out).replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line), parser.has_foreign_passage


def _extract_table_cells(body: str) -> str:
    """The text of a table that began on an earlier page, a line per cell. Its opening code stands in the page's
    header section, so the body rendered alone shows the rows as code: "|14.||Lieblich Gedeckt||8ft."."""
    if not _TABLE_ROW_PATTERN.search(body):
        return body
    cell_texts = []
    for line in body.split("\n"):
        if line.startswith(("|-", "|}", "{|")):
            continue
        cells = line[1:].split("||") if line.startswith("|") else [line]
        cell_texts += [text for cell in cells if (text := _CELL_STYLE_PATTERN.sub("", cell).strip())]
    return "\n".join(cell_texts)


def _find_editors_notes(full_html: str) -> frozenset[str]:
    """Ids of the heading over the notes that Wikisource's editors wrote, and of those notes."""
    match = _EDITORS_NOTES_PATTERN.search(full_html)
    if match is None:
        return frozenset()
    return frozenset({match[1], *(html.unescape(i) for i in re.findall(r'<li id="([^"]+)"', match[0]))})


def _to_capitals(text: str) -> str:
    """What small capitals print as: capitals (ß has no capital form in this period's type)."""
    return "".join(c if c == "ß" else c.upper() for c in text)


def _is_editors_heading(element: ET.Element) -> bool:
    """A heading of nothing but supplied text, which no page prints: the DTA puts each entry's name over it so, in a
    lexicon. Supplied letters elsewhere stand in place of damaged print, and are kept."""
    return (element.tag == f"{TEI_NAMESPACE}head" and len(element) > 0 and all(c.tag == f"{TEI_NAMESPACE}supplied"
                                                                               for c in element)
            and not "".join([element.text or "", *(c.tail or "" for c in element)]).strip())


def _join_lines(parts: list[str]) -> str:
    text = "".join(parts)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)
