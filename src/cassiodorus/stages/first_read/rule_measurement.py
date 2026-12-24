"""Printed rules measured: where a straight stroke runs, and how thick it is, so that it can be drawn as a line.

ornaments.py finds the long strokes of a page. Here each is followed along its length: at every step the stroke is a
run of ink across it. A plain rule's runs lie on a straight line and are equally thick; two sets of them side by side
are a double rule, which makes two. A stroke that is anything else (wavy, swelling towards its middle, a chain of small
ornaments, a leaf's edge) is not measured and stays an image of its print.

Short breaks, where the scan or the type is worn, are mended by drawing the whole line. A wide one parts two rules, such
as those under two headings of a table with a third between them.

A straight stroke may still be no rule: one inside a picture is part of the drawing, and an upright one beside the text
that nothing answers is the shadow of the gutter or a leaf's edge. Both stay in the image too.
"""

from __future__ import annotations

import numpy as np

from cassiodorus.shared.model import Box, Rule
from .ornaments import compute_max_rule_thickness

# a rule's middle stays within this many line heights, or pixels, of a straight line...
MAX_BEND_LINE_HEIGHTS_OR_PX = 0.06, 1.5
MAX_BOW_LENGTH_SHARE = 0.002  # ...or this share of its length, which scans bend rules by...
# ...and its thickness within this share, or these pixels, of its usual one...
MAX_THICKNESS_SPREAD_SHARE_OR_PX = 0.35, 1.5
MIN_PLAIN_STEP_SHARE = 0.85  # ...in this share of the steps that show it alone...
MAX_TOUCHED_STEP_SHARE = 0.25  # ...while in at most this share it is thicker, where something touches it...
# ...or this one, where that is the other line of a double rule, the gap between them filled with ink...
MAX_STEP_SHARE_TOUCHED_BY_PARTNER = 0.45
MIN_PARTNER_SHARE = 0.7  # ...which stands at the same distance in this share of the steps that show the rule alone
MAX_PARTNER_DRIFT_SHARE = 0.35  # the distance changes by at most this share of it from the first third to the last
MIN_INKED_LENGTH_SHARE = 0.7  # share of its length that shows ink
# a rule whose ends are out of level by less than this many times its thickness is level
MAX_LEVEL_DROP_THICKNESS_RATIO = 0.75
MAX_STROKES_IN_RULE = 3  # most strokes side by side in one rule...
# ...and the share of its length where they stand apart, for they run together where ink filled the gap
MIN_PARTED_LENGTH_SHARE = 0.3
MIN_STROKE_LENGTH_PX = 20
MAX_WORN_BREAK_LINE_HEIGHTS = 1.0  # line heights of a break after which a worn rule may go on...
MIN_PIECE_AFTER_BREAK_LINE_HEIGHTS = 0.4  # ...with a piece this long, which the strokes of letters are not
MIN_PARTING_BREAK_LINE_HEIGHTS = 1.5  # line heights of a break that parts two rules
MAX_MEETING_GAP_LINE_HEIGHTS = 1.0  # line heights between the end of a side of a frame and what it meets there
# an upright stroke beside the text that leans by more than this is no rule: the page stands straight
MAX_UPRIGHT_LEAN_RATIO = 0.012
# share of the page's lines of text inside a frame, which a drawing with words in it does not have...
MIN_FRAMED_LINES_SHARE = 0.8
MIN_FRAMED_TEXT_AREA_SHARE = 0.1  # ...and the share of its area that they cover
# share of an upright rule's length beside which its counterpart on the text's other side runs
MIN_COUNTERPART_LENGTH_SHARE = 0.6


def find_printed_rules(ink: np.ndarray, boxes: list[Box], stroke_pixels: list[np.ndarray], ornaments: list[Box],
                       lines: list[Box], line_height: float) -> tuple[list[Rule], list[int]]:
    """The rules among a page's long strokes, and which strokes they are.

    ink: the page's ink (bool); boxes, stroke_pixels: each stroke's place and its pixels there; ornaments: ornaments and
    pictures, whose strokes are their own, but for those inside a frame; lines: the lines of text."""
    rules_by_stroke = [measure_rules(ink, pixels, box, line_height) for pixels, box in zip(stroke_pixels, boxes)]
    all_rules = [r for rules in rules_by_stroke for r in rules]
    solid_ornaments = [o for o in ornaments if not _is_text_frame(o, lines)]
    printed_rules, printed_strokes = [], []
    for stroke_idx, stroke_rules in enumerate(rules_by_stroke):
        stroke_box = boxes[stroke_idx]
        is_inside = any(o.x <= stroke_box.x and o.y <= stroke_box.y and o.right >= stroke_box.right
                        and o.bottom >= stroke_box.bottom for o in solid_ornaments)
        if (stroke_rules and not is_inside and not any(_is_shadow(r, all_rules, ornaments, lines, line_height)
                                                       for r in stroke_rules)):
            printed_rules += stroke_rules
            printed_strokes.append(stroke_idx)
    return printed_rules, printed_strokes


def measure_rules(ink: np.ndarray, stroke_pixels: np.ndarray, box: Box, line_height: float) -> list[Rule]:
    """A long stroke as drawn lines, two for a double rule; none when it is not a plain straight one.

    ink: the page's ink (bool); stroke_pixels: the stroke's own pixels in `box`, as found (bool); box: where it is."""
    margin = max(2, round(compute_max_rule_thickness(line_height, max(box.w, box.h))))
    is_upright = box.h > box.w
    if is_upright:
        x, y, right, bottom = max(box.x - margin, 0), 0, box.right + margin, ink.shape[0]
    else:
        x, y, right, bottom = 0, max(box.y - margin, 0), ink.shape[1], box.bottom + margin
    crop = ink[y:bottom, x:right].astype(np.uint8)
    crop_pixels = np.zeros(crop.shape, np.uint8)
    crop_pixels[box.y - y:box.bottom - y, box.x - x:box.right - x] = stroke_pixels
    if is_upright:
        return [Rule(x + a, y + p, x + b, y + q, thickness)
                for p, a, q, b, thickness in _measure_level_rule(crop.T, crop_pixels.T, line_height, box.h)]
    return [Rule(x + p, y + a, x + q, y + b, thickness)
            for p, a, q, b, thickness in _measure_level_rule(crop, crop_pixels, line_height, box.w)]


def _measure_level_rule(ink: np.ndarray, stroke_pixels: np.ndarray, line_height: float,
                        length: int) -> list[tuple[float, float, float, float, float]]:
    """The strokes of a level rule that was found this long; none when it is not a plain one."""
    columns, starts, ends = _find_ink_runs(ink, stroke_pixels)
    thin = ends - starts <= compute_max_rule_thickness(line_height,
                                                       length)  # thicker: something the rule touches or crosses
    crossed_count = len(np.unique(columns[~thin]))  # where another rule or a letter touches it, it cannot be measured
    columns, starts, ends = columns[thin], starts[thin], ends[thin]
    length -= crossed_count
    if not len(columns):
        return []
    order = np.lexsort((starts, columns))
    columns, starts, ends = columns[order], starts[order], ends[order]
    _, first_runs, run_counts = np.unique(columns, return_index=True, return_counts=True)
    for stroke_count in range(MAX_STROKES_IN_RULE, 0, -1):
        found_strokes = []
        for stroke_idx in range(stroke_count):
            run_indices = first_runs[run_counts == stroke_count] + stroke_idx
            min_columns = (MIN_INKED_LENGTH_SHARE if stroke_count == 1 else MIN_PARTED_LENGTH_SHARE) * length
            stroke = _measure_stroke(columns[run_indices], starts[run_indices], ends[run_indices], line_height,
                                     min_columns, ink, stroke_pixels)
            if stroke is None:
                break
            found_strokes.append(stroke)
        else:
            return [part for stroke in found_strokes for part in _split_at_breaks(stroke, ink > 0, line_height)]
    return []


def _find_ink_runs(ink: np.ndarray, stroke_pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The runs of ink down each column that hold a pixel of `stroke_pixels`: column, first row and the row after the
    last."""
    padded = np.zeros((ink.shape[0] + 2, ink.shape[1]), np.int8)
    padded[1:-1] = ink
    ink_changes = np.diff(padded, axis=0).T  # a row per column
    columns, starts = np.nonzero(ink_changes == 1)
    _, ends = np.nonzero(ink_changes == -1)
    pixels_above = np.zeros((stroke_pixels.shape[0] + 1, stroke_pixels.shape[1]), np.int32)
    np.cumsum(stroke_pixels, axis=0, out=pixels_above[1:])
    held = pixels_above[ends, columns] > pixels_above[starts, columns]
    return columns[held], starts[held], ends[held]


def _measure_stroke(columns: np.ndarray, starts: np.ndarray, ends: np.ndarray, line_height: float, min_columns: float,
                    ink: np.ndarray, stroke_pixels: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """(from, its row, to, its row, thickness) of one plain stroke along the columns; None when it is not one, or shows
    in fewer than `min_columns` of them."""
    if len(columns) < max(MIN_STROKE_LENGTH_PX, min_columns):
        return None
    middles, thicknesses = (starts + ends) / 2, ends - starts
    tolerance = max(MAX_BEND_LINE_HEIGHTS_OR_PX[0] * line_height, MAX_BEND_LINE_HEIGHTS_OR_PX[1],
                    MAX_BOW_LENGTH_SHARE * (columns[-1] - columns[0]))
    usual_thickness = float(np.median(thicknesses))
    max_spread = max(MAX_THICKNESS_SPREAD_SHARE_OR_PX[0] * usual_thickness, MAX_THICKNESS_SPREAD_SHARE_OR_PX[1])
    alone = thicknesses <= usual_thickness + max_spread
    if np.mean(alone) < 1 - MAX_STEP_SHARE_TOUCHED_BY_PARTNER:
        return None
    start, slope = _fit_line(columns[alone], middles[alone], tolerance)
    line_ys = start + slope * columns
    if np.mean(alone) < 1 - MAX_TOUCHED_STEP_SHARE and not _has_partner(ink, columns, starts - line_ys, ends - line_ys,
                                                                       line_ys, alone, usual_thickness):
        return None
    straight = np.abs(middles - line_ys) <= tolerance
    if np.mean((straight & (thicknesses >= usual_thickness - max_spread))[alone]) < MIN_PLAIN_STEP_SHARE:
        return None
    straight &= alone
    x0, x1 = int(columns[straight].min()), int(columns[straight].max())
    x0 = _extend_through_crossing(ink, stroke_pixels, x0, -1, start, slope, usual_thickness)
    x1 = _extend_through_crossing(ink, stroke_pixels, x1, 1, start, slope, usual_thickness)
    x0 = float(_extend_past_breaks(ink, x0, -1, start, slope, usual_thickness, tolerance,
                                   MAX_WORN_BREAK_LINE_HEIGHTS * line_height))
    x1 = float(_extend_past_breaks(ink, x1, 1, start, slope, usual_thickness, tolerance,
                                   MAX_WORN_BREAK_LINE_HEIGHTS * line_height) + 1)
    y0, y1 = start + slope * x0, start + slope * x1
    if abs(y1 - y0) < MAX_LEVEL_DROP_THICKNESS_RATIO * max(usual_thickness, 2.0):
        y0 = y1 = (y0 + y1) / 2
    return x0, y0, x1, y1, usual_thickness


def _has_partner(ink: np.ndarray, columns: np.ndarray, run_tops: np.ndarray, run_bottoms: np.ndarray,
                 line_ys: np.ndarray, alone: np.ndarray, thickness: float) -> bool:
    """Whether what touches the stroke is the other line of a double rule: it shows beside the stroke at the same
    distance where the two stand apart. run_tops, run_bottoms: edges of the runs of ink, from the stroke's middle."""
    top, bottom = np.median(run_tops[~alone]), np.median(run_bottoms[~alone])
    if max(bottom, -top) < thickness / 2 + 2.5:  # only its own uneven edge
        return False
    distances = run_bottoms[~alone] if bottom > -top else -run_tops[~alone]  # to the far side of the other line
    third = max(len(distances) // 3, 1)
    if abs(np.median(distances[:third]) - np.median(distances[-third:])) > MAX_PARTNER_DRIFT_SHARE * max(bottom, -top):
        return False  # they run together: an ornament that tapers
    partner_ys = np.round(line_ys[alone] + (bottom - 1.5 if bottom > -top else top + 0.5)).astype(int)
    is_inked = [ink[np.clip(partner_ys + dy, 0, len(ink) - 1), columns[alone]] > 0 for dy in (-1, 0, 1)]
    return bool(np.mean(np.any(is_inked, axis=0)) >= MIN_PARTNER_SHARE)


def _fit_line(columns: np.ndarray, middles: np.ndarray, tolerance: float) -> tuple[float, float]:
    """The straight line (start, slope) most of the points lie on."""
    third = max(len(columns) // 3, 1)
    slope = (np.median(middles[-third:]) - np.median(middles[:third])) / max(np.median(columns[-third:])
                                                                             - np.median(columns[:third]), 1.0)
    start = float(np.median(middles - slope * columns))
    for _ in range(3):
        close_points = np.abs(middles - start - slope * columns) <= 2 * tolerance
        if np.count_nonzero(close_points) < MIN_STROKE_LENGTH_PX:
            break
        slope, start = np.polyfit(columns[close_points], middles[close_points], 1)
    return float(start), float(slope)


def _extend_through_crossing(ink: np.ndarray, stroke_pixels: np.ndarray, end: int, step: int, start: float,
                             slope: float, thickness: float) -> int:
    """How far the stroke goes on from its end inside what it meets there, such as the corner of a frame."""
    x = end + step
    while 0 <= x < ink.shape[1] and stroke_pixels[:, x].any():
        middle_y = start + slope * (x + 0.5)
        if not ink[max(round(middle_y - thickness / 2), 0):round(middle_y + thickness / 2), x].all():
            break
        x += step
    return x - step


def _extend_past_breaks(ink: np.ndarray, end: int, step: int, start: float, slope: float, thickness: float,
                        tolerance: float, max_gap: float) -> int:
    """How far the stroke goes on from its end, a column, in the direction of `step`, past breaks up to `max_gap`
    wide."""
    last_x, inked_count, piece_length, x = end, 0, 0, end + step
    while 0 <= x < ink.shape[1] and abs(x - last_x) <= max_gap:
        middle_y = start + slope * (x + 0.5)
        top = max(round(middle_y - thickness / 2 - tolerance), 0)
        bottom = min(round(middle_y + thickness / 2 + tolerance) + 1, ink.shape[0])
        inked_rows = np.flatnonzero(ink[top:bottom, x]) if bottom > top else []
        if (len(inked_rows)
            and inked_rows[-1] - inked_rows[0] + 1 <= thickness + max(MAX_THICKNESS_SPREAD_SHARE_OR_PX[0] * thickness,
                                                                      MAX_THICKNESS_SPREAD_SHARE_OR_PX[1])):
            inked_count, piece_length = inked_count + 1, piece_length + 1
            if (inked_count >= MIN_INKED_LENGTH_SHARE * abs(x - end)
                and (piece_length >= MIN_PIECE_AFTER_BREAK_LINE_HEIGHTS / MAX_WORN_BREAK_LINE_HEIGHTS * max_gap
                     or last_x == x - step)):
                last_x = x
        else:
            piece_length = 0
        x += step
    return last_x


def _split_at_breaks(stroke: tuple[float, float, float, float, float], ink: np.ndarray,
                     line_height: float) -> list[tuple[float, float, float, float, float]]:
    """The stroke in parts, where wide breaks part it."""
    x0, y0, x1, y1, thickness = stroke
    columns = np.arange(int(x0), int(x1))
    middle_ys = y0 + (y1 - y0) * (columns + 0.5 - x0) / max(x1 - x0, 1.0)
    reach = max(round(thickness / 2 + MAX_BEND_LINE_HEIGHTS_OR_PX[1]), 1)
    inked = np.zeros(len(columns), bool)
    for row_offset in range(-reach, reach + 1):
        inked |= ink[np.clip(np.floor(middle_ys + row_offset).astype(int), 0, ink.shape[0] - 1), columns]
    edges = np.flatnonzero(np.diff(np.concatenate(([False], inked, [False])).astype(np.int8)))
    parts: list[list[int]] = []
    for ink_start, ink_end in zip(edges[::2], edges[1::2]):
        if parts and ink_start - parts[-1][1] < MIN_PARTING_BREAK_LINE_HEIGHTS * line_height:
            parts[-1][1] = int(ink_end)
        else:
            parts.append([int(ink_start), int(ink_end)])
    if len(parts) < 2:
        return [stroke]
    slope = (y1 - y0) / max(x1 - x0, 1.0)
    return [(x0 + a, y0 + slope * a, x0 + b, y0 + slope * b, thickness)
            for a, b in parts if b - a >= MIN_STROKE_LENGTH_PX]


def _is_shadow(rule: Rule, strokes: list[Rule], ornaments: list[Box], lines: list[Box], line_height: float) -> bool:
    """Whether an upright stroke is the gutter's shadow or a leaf's edge: it stands to one side of all lines of text,
    leans, or meets no other rule or ornament and has no counterpart on the other side."""
    if not rule.upright or not lines:
        return False
    x = (rule.x0 + rule.x1) / 2
    left, right = min(b.x for b in lines), max(b.right for b in lines)
    if left < x < right:
        return False
    if _is_leaning(rule):
        return True
    level_boxes = [r.box for r in strokes if not r.upright]
    if _has_neighbor_at_end(rule, level_boxes + ornaments, MAX_MEETING_GAP_LINE_HEIGHTS * line_height):
        return False
    return not any(r.upright and not _is_leaning(r) and (r.x0 + r.x1 > 2 * right
                                                         if x <= left else r.x0 + r.x1 < 2 * left)
                   and min(r.y1, rule.y1) - max(r.y0, rule.y0) >= MIN_COUNTERPART_LENGTH_SHARE * rule.length
                   for r in strokes)


def _is_text_frame(ornament: Box, lines: list[Box]) -> bool:
    """Whether an ornament is a frame around the page's text."""
    lines_within = [b for b in lines if ornament.x <= b.x and ornament.y <= b.y and ornament.right >= b.right
                    and ornament.bottom >= b.bottom]
    return (len(lines_within) >= max(MIN_FRAMED_LINES_SHARE * len(lines), 1)
            and sum(b.w * b.h for b in lines_within) >= MIN_FRAMED_TEXT_AREA_SHARE * ornament.w * ornament.h)


def _is_leaning(rule: Rule) -> bool:
    return abs(rule.x1 - rule.x0) > MAX_UPRIGHT_LEAN_RATIO * rule.length


def _has_neighbor_at_end(rule: Rule, boxes: list[Box], reach: float) -> bool:
    """Whether an upright rule has something at one of its ends."""
    return any(b.x - reach <= x <= b.right + reach and b.y - reach <= y <= b.bottom + reach
               for x, y in ((rule.x0, rule.y0), (rule.x1, rule.y1)) for b in boxes)
