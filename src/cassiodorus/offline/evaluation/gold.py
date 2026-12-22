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

_BLOCK = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table", "center", "dd", "dt",
          "blockquote", "pre", "hr", "ul", "ol", "dl", "section"}
_SKIP_CLASSES = ("prp-page-qualityheader", "mw-editsection", "reference-text-hidden", "noprint", "ws-noexport",
                 "mw-empty-elt", "mw-cite-backlink", "mw-ext-cite-error",
                 "Annotation")  # the last: notes by Wikisource's editors, not print
_ELSEWHERE = "iwpage"  # an empty element: this passage is transcribed on another language's Wikisource
_REFERENCE, _PAGE_TURN = "reference-text", "PageNumber"  # a note's text; the mark where a note goes on to the next page
# German Wikisource's heading over its editors' own notes, and what follows it up to the next heading
_EDITORS_NOTES = re.compile(r'<h\d id="(Anmerkungen_\(Wikisource\))".*?(?=<h\d |\Z)', re.S)
_VOID = {"br", "hr", "img", "meta", "link", "input", "wbr", "col", "area", "base", "source"}


_SMALL_CAPS_CLASSES = {"smallcaps", "small-caps", "sc", "wst-sc"}


def _caps(text: str) -> str:
    """What small capitals print as: capitals (ß has no capital form in this period's type)."""
    return "".join(c if c == "ß" else c.upper() for c in text)


class _HtmlText(HTMLParser):
    def __init__(self, unprinted: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.unprinted = unprinted  # ids of elements that are not on the printed page
        self.out: list[str] = []
        self.skip_depth = 0
        self.caps_depth = 0
        self.stack: list[tuple[bool, bool]] = []  # per open element: (starts a skipped subtree, sets small caps)
        self.reference = 0  # how many elements were open around the note being read; 0 outside notes
        self.elsewhere = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        self.elsewhere = self.elsewhere or _ELSEWHERE in cls.split()
        style = (a.get("style") or "").replace(" ", "").lower()
        skip = (any(c in cls.split() for c in _SKIP_CLASSES) or "display:none" in style
                or tag in ("style", "script") or a.get("id") in self.unprinted)
        caps = "font-variant:small-caps" in style or bool(_SMALL_CAPS_CLASSES & set(cls.split()))
        if tag in _BLOCK:
            self.out.append("\n")
        if tag in _VOID:
            return
        if _REFERENCE in cls.split():
            self.reference = len(self.stack) + 1
        elif _PAGE_TURN in cls.split() and 0 < self.reference <= len(self.stack):
            _, outer = self.stack[self.reference - 1]  # the rest of the note is printed on the next page
            self.skip_depth += not self.stack[self.reference - 1][0]
            self.stack[self.reference - 1] = (True, outer)
        self.stack.append((skip, caps))
        self.skip_depth += skip
        self.caps_depth += caps

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if tag in _BLOCK:
            self.out.append("\n")
        if self.stack:
            skip, caps = self.stack.pop()
            self.skip_depth -= skip
            self.caps_depth -= caps
            if len(self.stack) < self.reference:
                self.reference = 0

    def handle_data(self, data):
        if not self.skip_depth:
            self.out.append(_caps(data) if self.caps_depth else data)


def _read_html(html: str, unprinted: frozenset[str] = frozenset()) -> tuple[str, bool]:
    """Visible text of rendered wiki HTML, and whether part of the page is transcribed elsewhere."""
    parser = _HtmlText(unprinted)
    parser.feed(html)
    parser.close()
    text = "".join(parser.out).replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line), parser.elsewhere


def html_to_text(html: str) -> str:
    """Visible text of rendered wiki HTML: one line per block or <br>, inline runs joined.

    Small capitals come out as capitals: the transcription stores them as lower case with a style,
    but the page prints capitals, and that is what a reader (and OCR) sees.
    """
    return _read_html(html)[0]


@dataclass
class PageGold:
    """A page's gold text, split like the pipeline's output: running text, and page furniture."""

    body: str
    furniture: str = ""
    left_out: str = ""  # what the transcription itself says it does not hold ("a table"); "" when complete


def _editors_notes(full_html: str) -> frozenset[str]:
    """Ids of the heading over the notes that Wikisource's editors wrote, and of those notes."""
    found = _EDITORS_NOTES.search(full_html)
    if found is None:
        return frozenset()
    return frozenset({found[1], *(html.unescape(i) for i in re.findall(r'<li id="([^"]+)"', found[0]))})


_ROW = re.compile(r"^\|-", re.M)  # wiki code for a table's next row; no page prints a line that starts so
_CELL_STYLE = re.compile(r"^[^|\[]*=[^|]*\|")  # what a cell looks like, before its text: colspan=5 style="..."|


def _table_cells(body: str) -> str:
    """The text of a table that began on an earlier page, a line per cell. Its opening code stands in the page's
    header section, so the body rendered alone shows the rows as code: "|14.||Lieblich Gedeckt||8ft."."""
    if not _ROW.search(body):
        return body
    out = []
    for line in body.split("\n"):
        if line.startswith(("|-", "|}", "{|")):
            continue
        cells = line[1:].split("||") if line.startswith("|") else [line]
        out += [text for cell in cells if (text := _CELL_STYLE.sub("", cell).strip())]
    return "\n".join(out)


def wikisource_gold(full_html: str, body_html: str | None) -> PageGold:
    """Gold from the whole rendered page and, when fetched, the body rendered alone.

    Furniture is what the header and footer sections add: the lines of the whole page not in the body.
    """
    unprinted = _editors_notes(full_html)
    full, elsewhere = _read_html(full_html, unprinted)
    left_out = "a passage in another language" if elsewhere else ""
    if body_html is None:
        return PageGold(full, left_out=left_out)
    body, _ = _read_html(body_html, unprinted)
    body = _table_cells(body)
    remaining = body.split("\n")
    furniture = []
    for line in full.split("\n"):
        if line in remaining:
            remaining.remove(line)
        else:
            furniture.append(line)
    return PageGold(body, "\n".join(furniture), left_out)


TEI = "{http://www.tei-c.org/ns/1.0}"
_TEI_BLOCK = {"p", "head", "l", "lg", "item", "list", "table", "row", "cell", "titlePage", "docTitle", "titlePart",
              "byline", "docImprint", "argument", "closer", "opener", "salute", "signed", "dateline", "trailer",
              "quote", "sp", "speaker", "stage", "div", "figure", "label", "bibl"}
BODY, NOTE, FW = "body", "note", "fw"
_SMALL_GAPS = {"chars", "words"}  # units of a gap in the transcription that costs a few characters only


def _is_editors_heading(el: ET.Element) -> bool:
    """A heading of nothing but supplied text, which no page prints: the DTA puts each entry's name over it so, in a
    lexicon. Supplied letters elsewhere stand in place of damaged print, and are kept."""
    return (el.tag == f"{TEI}head" and len(el) > 0 and all(c.tag == f"{TEI}supplied" for c in el)
            and not "".join([el.text or "", *(c.tail or "" for c in el)]).strip())


class _TeiPages:
    """Walk a TEI text in document order, writing each piece into its page's body, notes or forme work."""

    def __init__(self) -> None:
        self.parts: dict[tuple[int, str], list[str]] = {}
        self.left_out: dict[int, str] = {}
        self.notes: set[tuple[int, str]] = set()  # footnotes written, by page
        self.page: int | None = None

    def write(self, text: str, stream: str) -> None:
        if self.page is not None and text:
            self.parts.setdefault((self.page, stream), []).append(text)

    def _is_repeat(self, note: ET.Element) -> bool:
        """Whether the page already has this footnote: the DTA gives it at each of its marks, print gives it once."""
        text = " ".join("".join(note.itertext()).split())
        if self.page is None or not text or note.get("place") not in ("foot", "end"):
            return False
        seen = (self.page, text) in self.notes
        self.notes.add((self.page, text))
        return seen

    def walk(self, el: ET.Element, stream: str) -> None:
        tag = el.tag.removeprefix(TEI)
        tail = el.tail or ""
        if self.page is not None:
            if tag == "table" and not "".join(el.itertext()).strip():  # <table><row><cell/></row></table>
                self.left_out[self.page] = "a table"
            elif tag == "gap" and el.get("unit") not in _SMALL_GAPS:
                self.left_out.setdefault(self.page, "a passage")
        if tag == "pb":
            m = re.match(r"#f(\d+)", el.get("facs", ""))
            self.page = int(m.group(1)) if m else (self.page or 0) + 1
        elif tag in ("lb", "cb"):
            self.write("\n", stream)
        elif tag == "choice":
            kept = next((c for c in el if c.tag.removeprefix(TEI) in ("sic", "abbr", "orig")), None)
            if kept is not None:
                self.walk_children(kept, stream)
        elif tag == "note" and (el.get("type") == "editorial" or self._is_repeat(el)):
            pass
        elif tag in ("teiHeader", "figDesc", "gap", "milestone", "anchor") or _is_editors_heading(el):
            pass
        else:
            inner = stream
            if tag == "fw":
                inner = FW
            elif tag == "note" and stream == BODY and el.get("place") in ("foot", "end", None, ""):
                inner = NOTE
            block = tag in _TEI_BLOCK or inner != stream
            if block:
                self.write("\n", inner)
            self.walk_children(el, inner)
            if block:
                self.write("\n", inner)
        self.write(tail, stream)

    def walk_children(self, el: ET.Element, stream: str) -> None:
        self.write(el.text or "", stream)
        for child in el:
            self.walk(child, stream)


def _clean(parts: list[str]) -> str:
    text = "".join(parts)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def tei_pages(xml_bytes: bytes) -> dict[int, PageGold]:
    """Facsimile number -> the page's printed text: body then footnotes, and forme work as furniture."""
    root = ET.fromstring(xml_bytes)
    text = root.find(f"{TEI}text")
    walker = _TeiPages()
    if text is not None:
        walker.walk_children(text, BODY)
    pages = sorted({n for n, _ in walker.parts})
    return {n: PageGold(_clean(walker.parts.get((n, BODY), []) + ["\n"] + walker.parts.get((n, NOTE), [])),
                        _clean(walker.parts.get((n, FW), [])), walker.left_out.get(n, "")) for n in pages}


# Raw wikitext of Wikisource pages (train books, which have no rendered gold): a plain reading good
# enough to align OCR lines to, where lines it renders badly are rejected by the alignment check.
_NOINCLUDE = re.compile(r"<noinclude>.*?</noinclude>", re.S)
_REFS = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S)
_TABLE = re.compile(r"^\{\|.*?^\|\}", re.S | re.M)
_TEMPLATE = re.compile(r"\{\{([^{}]*)\}\}")
_DROP_TEMPLATES = {"rh", "running header", "rule", "nop", "dhr", "gap", "clear", "img float", "float right",
                   "float left", "anchor", "pagenum", "page break", "ppb", "custom rule", "dotted tc line", "dtpl"}
_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
_EXTLINK = re.compile(r"\[(?:https?:)?//\S+\s+([^\]]*)\]")
_TAG = re.compile(r"<[^>]+>")


def _template(match: re.Match) -> str:
    parts = match.group(1).split("|")
    name = parts[0].strip().lower()
    args = [a for a in parts[1:] if "=" not in a]
    if name in _DROP_TEMPLATES or not args:
        return ""
    if name in ("hws", "hwe", "hyphenated word start", "hyphenated word end"):
        return args[0]
    if name in ("sc", "smallcaps", "small-caps", "asc"):
        return _caps(args[-1])
    return args[-1]


def wikitext_to_text(wikitext: str) -> str:
    """The printed body text of one Wikisource page from its wikitext (header and footer sections, notes,
    tables and layout templates dropped; formatting templates and links reduced to their text)."""
    text = _REFS.sub("", _NOINCLUDE.sub("", wikitext))
    text = _TABLE.sub("", text)
    for _ in range(5):  # nested templates, innermost first
        text, n = _TEMPLATE.subn(_template, text)
        if not n:
            break
    text = _EXTLINK.sub(r"\1", _LINK.sub(r"\1", text))
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = html.unescape(_TAG.sub("", text)).replace("\u00a0", " ").replace("\'\'\'", "").replace("\'\'", "")
    lines = [re.sub(r"^[:;*#]+\s*", "", ln).strip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
