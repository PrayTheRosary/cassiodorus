"""The finished font files measured against the hard rules for fonts (docs/fonts.md), for the report.

The fonts are read back from their files, so that a fault made while writing one shows too. Letters are named that are
in too many pieces or have an open bowl (rule 8), whose flat feet are off the baseline (rule 1), and pairs that touch
(rule 10). Letters of few prints may break a rule that could not be mended: the report says which to look at.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont

from cassiodorus.stages.font_loop.letter_evening import FLAT_END_LETTERS
from cassiodorus.stages.font_loop.letter_wholeness import count_closed_holes, count_expected_pieces

DRAWN_PX_PER_UNIT = 0.5  # letters are drawn at this size to count their pieces and holes
MIN_COUNTED_AREA_PX = 12  # smaller pieces and holes are left out: no reader sees them
MAX_FOOT_DISTANCE_UPM = 2  # rule 1's allowed error, from where the font's letters usually stand
FLAT_FOOTED_LETTERS = frozenset(FLAT_END_LETTERS[0]) - frozenset("kMNRp")  # but for those whose feet have points too
ROW_HEIGHT_UPM = 5  # rows in which letters side by side are compared
MAX_REPORTED_PAIRS = 20
UNITS_PER_EM = 1000


def check_font(path: Path, is_fraktur: bool = False) -> dict[str, list[str]]:
    """What breaks a rule in a font file, by kind of fault; kinds without any are left out."""
    font = TTFont(path)
    outlines = {chr(code): outline for code, name in font.getBestCmap().items()
                if chr(code).isalnum() and (outline := _read_outline(font, name))}
    faults: dict[str, list[str]] = {"too_many_pieces": [], "open_bowls": []}
    for letter, outline in sorted(outlines.items()):
        piece_count, hole_count = _count_pieces_and_holes(outline)
        expected_count = count_expected_pieces(letter)
        has_loose_strokes = is_fraktur and letter.isupper()
        if expected_count is not None and piece_count > expected_count and not has_loose_strokes:
            faults["too_many_pieces"].append(letter)
        if not is_fraktur and hole_count < count_closed_holes(letter):
            faults["open_bowls"].append(letter)
    feet = {letter: min(float(points[:, 1].min()) for points in outline) for letter, outline in sorted(outlines.items())
            if letter in FLAT_FOOTED_LETTERS and not is_fraktur}
    usual_foot = float(np.median(list(feet.values()))) if feet else 0.0
    faults["feet_off_the_baseline"] = [letter for letter, foot in feet.items()
                                       if abs(foot - usual_foot) > MAX_FOOT_DISTANCE_UPM]
    faults["touching_pairs"] = _find_touching_pairs(font, outlines)
    return {kind: letters for kind, letters in faults.items() if letters}


def _read_outline(font: TTFont, glyph_name: str) -> list[np.ndarray]:
    """A glyph's contours as points along them, closed, in thousandths of the em."""
    pen = DecomposingRecordingPen(font.getGlyphSet())
    font.getGlyphSet()[glyph_name].draw(pen)
    scale = UNITS_PER_EM / font["head"].unitsPerEm
    steps = np.linspace(0, 1, 9)[1:, None]
    contours: list[list[np.ndarray]] = []
    for operation, points in pen.value:
        points = np.array(points, float).reshape(-1, 2) * scale
        if operation == "moveTo":
            contours.append([points])
        elif operation == "lineTo":
            contours[-1].append(points)
        elif operation == "curveTo":
            start, (first, second, end) = contours[-1][-1][-1], points
            contours[-1].append((1 - steps) ** 3 * start + 3 * (1 - steps) ** 2 * steps * first
                                + 3 * (1 - steps) * steps ** 2 * second + steps ** 3 * end)
    return [np.vstack([*contour, contour[0][:1]]) for contour in contours]


def _count_pieces_and_holes(outline: list[np.ndarray]) -> tuple[int, int]:
    corner = np.min([points.min(axis=0) for points in outline], axis=0)
    size = np.max([points.max(axis=0) for points in outline], axis=0) - corner
    drawing = np.zeros((int(size[1] * DRAWN_PX_PER_UNIT) + 5, int(size[0] * DRAWN_PX_PER_UNIT) + 5), np.uint8)
    contours = [np.rint((points - corner) * DRAWN_PX_PER_UNIT + 2).astype(np.int32) for points in outline]
    cv2.fillPoly(drawing, contours, 1)
    _, _, pieces, _ = cv2.connectedComponentsWithStats(drawing, connectivity=8)
    _, _, papers, _ = cv2.connectedComponentsWithStats(1 - drawing, connectivity=4)  # the first is around the letter
    return tuple(int(np.count_nonzero(stats[skipped:, cv2.CC_STAT_AREA] >= MIN_COUNTED_AREA_PX))
                 for stats, skipped in ((pieces, 1), (papers, 2)))


def _find_touching_pairs(font: TTFont, outlines: dict[str, list[np.ndarray]]) -> list[str]:
    """The pairs of letters that touch when the font sets them, but for a small letter before a capital."""
    letters = [letter for letter in outlines if letter.isalpha()]
    if not letters:
        return []
    names, kerning = font.getBestCmap(), _read_kerning(font)
    bottom = min(points[:, 1].min() for outline in outlines.values() for points in outline)
    top = max(points[:, 1].max() for outline in outlines.values() for points in outline)
    row_count = int((top - bottom) / ROW_HEIGHT_UPM) + 1
    lefts, rights = np.full((len(letters), row_count), np.inf), np.full((len(letters), row_count), -np.inf)
    for letter_idx, letter in enumerate(letters):
        for points in outlines[letter]:
            for start, end in zip(points, points[1:]):
                count = int(abs(end[1] - start[1]) / ROW_HEIGHT_UPM * 2) + 2
                line = np.linspace(start, end, count)
                rows = ((line[:, 1] - bottom) / ROW_HEIGHT_UPM).astype(int)
                np.minimum.at(lefts[letter_idx], rows, line[:, 0])
                np.maximum.at(rights[letter_idx], rows, line[:, 0])
    scale = UNITS_PER_EM / font["head"].unitsPerEm
    pairs = []
    for letter_idx, letter in enumerate(letters):
        gaps = (font["hmtx"][names[ord(letter)]][0] * scale - rights[letter_idx] + lefts).min(axis=1)
        pairs += [(gap, letter + other) for other, free_gap in zip(letters, gaps)
                  if (gap := free_gap + kerning.get((names[ord(letter)], names[ord(other)]), 0) * scale) <= 0
                  and not (letter.islower() and other.isupper())]
    return [pair for _, pair in sorted(pairs)[:MAX_REPORTED_PAIRS]]


def _read_kerning(font: TTFont) -> dict[tuple[str, str], float]:
    """The font's pair kerning, by the glyphs' names."""
    kerning: dict[tuple[str, str], float] = {}
    lookups = font["GPOS"].table.LookupList.Lookup if "GPOS" in font else []
    for subtable in (getattr(subtable, "ExtSubTable", subtable) for lookup in lookups for subtable in lookup.SubTable):
        if subtable.LookupType == 2 and subtable.Format == 1:
            for first, pair_set in zip(subtable.Coverage.glyphs, subtable.PairSet):
                for record in pair_set.PairValueRecord:
                    kerning.setdefault((first, record.SecondGlyph), getattr(record.Value1, "XAdvance", 0) or 0)
    return kerning
