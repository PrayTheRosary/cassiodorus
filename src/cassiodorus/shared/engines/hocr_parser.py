"""Reading Tesseract's hOCR (with character boxes) into the document model."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import replace

from cassiodorus.shared.model import Baseline, Box, Glyph, Line, RegionType, Word


XHTML_NAMESPACE = "{http://www.w3.org/1999/xhtml}"
LINE_CLASSES = {"ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"}
# line heights that a word's last letter may reach into the next word, as slanted letters do
MAX_WORD_OVERLAP_LINE_HEIGHTS = 0.1


def compute_mean_confidence(lines: list[Line]) -> float:
    word_confidences = [(len(w.text), w.confidence) for ln in lines for w in ln.words]
    total = sum(n for n, _ in word_confidences)
    return sum(n * c for n, c in word_confidences) / total if total else 0.0


def parse_hocr(hocr: str, id_prefix: str, dx: int = 0, dy: int = 0) -> list[tuple[Box, RegionType, list[Line]]]:
    """Blocks of an hOCR page in Tesseract's reading order: (box, type, lines)."""
    root = ET.fromstring(hocr)
    blocks = []
    for block_idx, block_element in enumerate(el for el in root.iter(f"{XHTML_NAMESPACE}div")
                                              if "ocr_carea" in _get_classes(el)):
        line_elements = [el for el in block_element.iter(f"{XHTML_NAMESPACE}span") if _get_classes(el) & LINE_CLASSES]
        lines = [ln for ln in (_parse_line(el, f"{id_prefix}-b{block_idx}-l{i}", dx, dy)
                               for i, el in enumerate(line_elements)) if ln]
        if lines:
            blocks.append((_parse_box(_parse_title(block_element)["bbox"], dx, dy), _find_region_type(line_elements),
                           lines))
    return blocks


def clip_blocks(blocks: list[tuple[Box, RegionType, list[Line]]],
                area: Box) -> list[tuple[Box, RegionType, list[Line]]]:
    """The blocks without what Tesseract saw beyond the area's edges, on paper added around it: boxes end at the
    edge, and words that lie mostly beyond it are marks of its own making."""
    clipped_blocks = []
    for box, region_type, lines in blocks:
        kept_lines = []
        for line in lines:
            words = [replace(w, box=cut, glyphs=[replace(g, box=_clip_box(g.box, area)) for g in w.glyphs])
                     for w, cut in ((w, _clip_box(w.box, area)) for w in line.words)
                     if 2 * cut.w * cut.h >= w.box.w * w.box.h]
            if words:
                kept_lines.append(replace(line, box=_clip_box(line.box, area), words=words))
        if kept_lines:
            clipped_blocks.append((_clip_box(box, area), region_type, kept_lines))
    return clipped_blocks


def _parse_line(element: ET.Element, line_id: str, dx: int, dy: int) -> Line | None:
    properties = _parse_title(element)
    words = [w for w in (_parse_word(s, dx, dy) for s in element if "ocrx_word" in _get_classes(s)) if w]
    if not words or "bbox" not in properties:
        return None
    box = _parse_box(properties["bbox"], dx, dy)
    words = _cut_overlapping_words(words, box.h)
    baseline = None
    if "baseline" in properties:
        slope, offset = float(properties["baseline"][0]), float(properties["baseline"][1])
        y0 = box.bottom + offset
        baseline = Baseline(((box.x, round(y0)), (box.right, round(y0 + slope * box.w))))
    return Line(line_id, box, words, baseline)


def _parse_word(element: ET.Element, dx: int, dy: int) -> Word | None:
    properties = _parse_title(element)
    glyphs = []
    for character in element.iter(f"{XHTML_NAMESPACE}span"):
        if "ocrx_cinfo" not in _get_classes(character):
            continue
        character_properties = _parse_title(character)
        text = "".join(character.itertext())
        if text and "x_bboxes" in character_properties:
            glyphs.append(Glyph(text, _parse_box(character_properties["x_bboxes"], dx, dy),
                                float(character_properties.get("x_conf", ["0"])[0]) / 100))
    text = "".join(g.text for g in glyphs) if glyphs else "".join(element.itertext()).strip()
    if not text.strip() or "bbox" not in properties:
        return None
    return Word(text, _parse_box(properties["bbox"], dx, dy), float(properties.get("x_wconf", ["0"])[0]) / 100,
                glyphs=glyphs)


def _parse_title(element: ET.Element) -> dict[str, list[str]]:
    properties = {}
    for part in (element.get("title") or "").split(";"):
        fields = part.split()
        if fields:
            properties[fields[0]] = fields[1:]
    return properties


def _cut_overlapping_words(words: list[Word], height: int) -> list[Word]:
    """A line's words, each ending where the next begins: now and then Tesseract's box for a word's last letter runs
    on over the words after it, to the end of the line."""
    cut_words = []
    for word, next_word in zip(words, [*words[1:], None]):
        if next_word is not None and word.glyphs:
            last_box, end = word.glyphs[-1].box, next_word.box.x
            if last_box.x < end < last_box.right - MAX_WORD_OVERLAP_LINE_HEIGHTS * height:
                glyphs = [*word.glyphs[:-1], replace(word.glyphs[-1], box=replace(last_box, w=end - last_box.x))]
                word = replace(word, glyphs=glyphs, box=replace(word.box, w=max(end - word.box.x, 1)))
        cut_words.append(word)
    return cut_words


def _find_region_type(line_elements: list[ET.Element]) -> RegionType:
    kinds = {c for el in line_elements for c in _get_classes(el) & LINE_CLASSES}
    if kinds == {"ocr_header"}:
        return RegionType.HEADING
    if kinds == {"ocr_caption"}:
        return RegionType.CAPTION
    return RegionType.TEXT


def _parse_box(values: list[str], dx: int = 0, dy: int = 0) -> Box:
    x0, y0, x1, y1 = (int(v) for v in values[:4])
    return Box(x0 + dx, y0 + dy, max(x1 - x0, 1), max(y1 - y0, 1))


def _get_classes(element: ET.Element) -> set[str]:
    return set((element.get("class") or "").split())


def _clip_box(box: Box, area: Box) -> Box:
    """The box without what lies beyond the area's edges, at least a pixel of it."""
    x0, y0 = min(max(box.x, area.x), area.right - 1), min(max(box.y, area.y), area.bottom - 1)
    return Box(x0, y0, max(min(box.right, area.right) - x0, 1), max(min(box.bottom, area.bottom) - y0, 1))
