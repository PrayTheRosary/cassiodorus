"""Reading Tesseract's hOCR (with character boxes) into the document model."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import replace

from cassiodorus.shared.model import Baseline, Box, Glyph, Line, RegionType, Word


XHTML = "{http://www.w3.org/1999/xhtml}"
LINE_CLASSES = {"ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"}
INTO = 0.1  # line heights that a word's last letter may reach into the next word, as slanted letters do


def _title(el: ET.Element) -> dict[str, list[str]]:
    out = {}
    for part in (el.get("title") or "").split(";"):
        bits = part.split()
        if bits:
            out[bits[0]] = bits[1:]
    return out


def _box(values: list[str], dx: int = 0, dy: int = 0) -> Box:
    x0, y0, x1, y1 = (int(v) for v in values[:4])
    return Box(x0 + dx, y0 + dy, max(x1 - x0, 1), max(y1 - y0, 1))


def _classes(el: ET.Element) -> set[str]:
    return set((el.get("class") or "").split())


def _word(el: ET.Element, dx: int, dy: int) -> Word | None:
    t = _title(el)
    glyphs = []
    for c in el.iter(f"{XHTML}span"):
        if "ocrx_cinfo" not in _classes(c):
            continue
        ct = _title(c)
        text = "".join(c.itertext())
        if text and "x_bboxes" in ct:
            glyphs.append(Glyph(text, _box(ct["x_bboxes"], dx, dy), float(ct.get("x_conf", ["0"])[0]) / 100))
    text = "".join(g.text for g in glyphs) if glyphs else "".join(el.itertext()).strip()
    if not text.strip() or "bbox" not in t:
        return None
    return Word(text, _box(t["bbox"], dx, dy), float(t.get("x_wconf", ["0"])[0]) / 100, glyphs=glyphs)


def _apart(words: list[Word], height: int) -> list[Word]:
    """A line's words, each ending where the next begins: now and then Tesseract's box for a word's last letter runs
    on over the words after it, to the end of the line."""
    out = []
    for word, after in zip(words, [*words[1:], None]):
        if after is not None and word.glyphs:
            last, end = word.glyphs[-1].box, after.box.x
            if last.x < end < last.right - INTO * height:
                glyphs = [*word.glyphs[:-1], replace(word.glyphs[-1], box=replace(last, w=end - last.x))]
                word = replace(word, glyphs=glyphs, box=replace(word.box, w=max(end - word.box.x, 1)))
        out.append(word)
    return out


def _line(el: ET.Element, line_id: str, dx: int, dy: int) -> Line | None:
    t = _title(el)
    words = [w for w in (_word(s, dx, dy) for s in el if "ocrx_word" in _classes(s)) if w]
    if not words or "bbox" not in t:
        return None
    box = _box(t["bbox"], dx, dy)
    words = _apart(words, box.h)
    baseline = None
    if "baseline" in t:
        slope, offset = float(t["baseline"][0]), float(t["baseline"][1])
        y0 = box.bottom + offset
        baseline = Baseline(((box.x, round(y0)), (box.right, round(y0 + slope * box.w))))
    return Line(line_id, box, words, baseline)


def _region_type(lines: list[ET.Element]) -> RegionType:
    kinds = {c for el in lines for c in _classes(el) & LINE_CLASSES}
    if kinds == {"ocr_header"}:
        return RegionType.HEADING
    if kinds == {"ocr_caption"}:
        return RegionType.CAPTION
    return RegionType.TEXT


def parse_hocr(hocr: str, id_prefix: str, dx: int = 0, dy: int = 0) -> list[tuple[Box, RegionType, list[Line]]]:
    """Blocks of an hOCR page in Tesseract's reading order: (box, type, lines)."""
    root = ET.fromstring(hocr)
    blocks = []
    for b, area in enumerate(el for el in root.iter(f"{XHTML}div") if "ocr_carea" in _classes(el)):
        line_els = [el for el in area.iter(f"{XHTML}span") if _classes(el) & LINE_CLASSES]
        lines = [ln for ln in (_line(el, f"{id_prefix}-b{b}-l{i}", dx, dy) for i, el in enumerate(line_els)) if ln]
        if lines:
            blocks.append((_box(_title(area)["bbox"], dx, dy), _region_type(line_els), lines))
    return blocks


def _cut(box: Box, area: Box) -> Box:
    """The box without what lies beyond the area's edges, at least a pixel of it."""
    x0, y0 = min(max(box.x, area.x), area.right - 1), min(max(box.y, area.y), area.bottom - 1)
    return Box(x0, y0, max(min(box.right, area.right) - x0, 1), max(min(box.bottom, area.bottom) - y0, 1))


def within(blocks: list[tuple[Box, RegionType, list[Line]]], area: Box) -> list[tuple[Box, RegionType, list[Line]]]:
    """The blocks without what Tesseract saw beyond the area's edges, on paper added around it: boxes end at the
    edge, and words that lie mostly beyond it are marks of its own making."""
    out = []
    for box, rtype, lines in blocks:
        kept = []
        for line in lines:
            words = [replace(w, box=cut, glyphs=[replace(g, box=_cut(g.box, area)) for g in w.glyphs])
                     for w, cut in ((w, _cut(w.box, area)) for w in line.words)
                     if 2 * cut.w * cut.h >= w.box.w * w.box.h]
            if words:
                kept.append(replace(line, box=_cut(line.box, area), words=words))
        if kept:
            out.append((_cut(box, area), rtype, kept))
    return out


def mean_confidence(lines: list[Line]) -> float:
    chars = [(len(w.text), w.confidence) for ln in lines for w in ln.words]
    total = sum(n for n, _ in chars)
    return sum(n * c for n, c in chars) / total if total else 0.0
