"""Stage 6's font builder: one OpenType font per text style, rebuilt from the book's own glyphs.

For each glyph cluster (for now: one per letter label):
1. Instances are resampled from the gray page image onto a common canvas, at CANVAS_XH pixels per
   x-height, with the line's baseline on a fixed row. Up to MAX_AVERAGED_PRINTS are used.
2. Each instance is aligned to the cluster's mean by phase correlation (sub-pixel), the worst fits are
   dropped, and the rest averaged again. Averaging dozens of aligned prints cancels wear, ink spread and
   paper noise, and the sub-pixel offsets between them recover detail finer than one scan pixel.
3. The mean is cut at half darkness, ink outside the glyph's own cut is removed (neighbours that often
   stand beside it, "u" after "q"), and potrace traces the outline. letter_evening.py then stands the letters
   upright, sets them on common levels and gives accented ones the plain letter's body (docs/fonts.md).
4. Outlines are scaled so that x-height letters measure XHEIGHT_EM of the em, the ratio stage 9 assumes
   when it sizes text from the scan's x-height, so a rebuilt font and the placeholder are sized alike.
5. Side bearings come from the scan: every gap between two neighbouring letters is the right bearing of
   the first plus the left bearing of the second, solved for all letters at once by least squares.
   The space is the median gap between words less the bearings either side; pairs whose gaps stay off
   the solution by more than KERN_MIN in KERN_PAIRS or more prints become kerning pairs.

Steps 1 and 2 are in average_shapes.py, 3 and 4 in letter_outlines.py, 5 and the font file in font_file.py;
letter_positions.py places every letter on its page; this module chooses the prints and finds the ligatures.

Fonts are CFF-flavoured OpenType (potrace draws cubic curves), written with fontTools.
"""

from __future__ import annotations

import logging
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Baseline, Book, Font, TextStyle, fit_ink_baseline
from .letter_evening import even_out_letters, share_bodies
from .font_file import _Spacing, _measure_spacing, _write_font
from .letter_gaps import separate_letters
from .letter_wholeness import mend_letters, merge_incomplete_shapes
from .letter_outlines import _extract_glyph_bitmap, _trace_outline, _measure_x_extent
from .letter_positions import set_origins
from .loop_files import find_font_path
from .average_shapes import _average_prints, _measure_line_xheights, _Print, _Shape


log = logging.getLogger(__name__)
MAX_AVERAGED_PRINTS = 400  # prints averaged per cluster, at most
SAMPLE_SEED = 0  # the sample of prints averaged per cluster is drawn the same way every run
# letter pairs often cast as one joined sort (roman fi, fl, ff; Fraktur ch, ck, tz, long-s pairs); a pair
# becomes a ligature glyph when its prints, averaged, are one joined shape
LIGATURE_CANDIDATES = frozenset({"ch", "ck", "tz", "ſt", "ſſ", "ſi", "ſl", "ſch", "ff", "fi", "fl", "ft", "ffi", "ffl"})
MIN_LIGATURE_PRINTS = 5  # prints
MIN_OWN_PRINTS = 8  # prints of a letter; with fewer, a style borrows some from its kin (TextStyle.kin)...
MAX_BORROWED_PRINTS = 60  # ...so many at most
MIN_JOINED_WIDTH_SHARE = 0.85  # the largest piece of ink spans this share of the pair's ink


class TracedFonts:
    """FontBuilder: fonts traced from the clusterer's glyphs (see the module docstring)."""

    def __init__(self, clusterer, workers: int = 1):
        self.clusterer = clusterer
        self.workers = workers  # pages read at once

    def build(self, book: Book, style: TextStyle, iteration: int, workspace: Workspace) -> Font:
        glyphs = self.clusterer.glyphs()
        if glyphs is None:
            return Font(f"placeholder-{style.id}", "placeholder", iteration=iteration)
        path = find_font_path(workspace, f"{style.id}-pass{iteration}.otf")
        glyph_count, _, _ = build_font(book, glyphs, style, path, workspace, workers=self.workers)
        log.info("font loop: font %s, %d glyphs", path.name, glyph_count)
        scripts = Counter(w.script for p in book.pages for r in p.regions for ln in r.lines for w in ln.words
                          if w.script and w.style_id in (None, style.id))
        return Font(f"{style.id}-pass{iteration}", "Cassiodorus", style.id,
                    scripts=[s for s, _ in scripts.most_common(1)], path=workspace.to_relative(path),
                    glyph_count=glyph_count, iteration=iteration)


def build_font(book: Book, glyphs, style: TextStyle, path: Path, workspace: Workspace,
               family: str = "Cassiodorus", workers: int = 1) -> tuple[int, dict[str, _Shape], _Spacing]:
    """Build the style's font from the book's cut glyphs (a ShapeClusterer's glyphs()); returns the glyph
    count, the traced shapes and the spacing."""
    began = time.monotonic()
    ligatures = _find_ligatures(book, glyphs, style, workspace, workers)
    log.info("font %s: ligatures %s (%.1f s)", style.id, " ".join(sorted(ligatures)) or "none",
             time.monotonic() - began)
    began = time.monotonic()
    prints, words = _collect_prints(book, glyphs, style, ligatures)
    log.info("font %s: %d prints of %d letters in %d words (%.1f s)", style.id, sum(len(v) for v in prints.values()),
             len(prints), len(words), time.monotonic() - began)
    began = time.monotonic()
    shapes = _average_prints(book, workspace, prints, [p for w in words for p in w], workers)
    log.info("font %s: %d average shapes (%.1f s)", style.id, len(shapes), time.monotonic() - began)
    began = time.monotonic()
    is_fraktur = _is_mostly_fraktur(book, style)
    mended_count = mend_letters(shapes, is_fraktur)
    for label in merge_incomplete_shapes(shapes):
        for print_ in prints[label]:
            print_.group = 0
    for shape in shapes.values():
        _trace_outline(shape)
    if not is_fraktur:  # Fraktur stands on points, and its levels are not measured yet
        _even_out_shapes(shapes)
    spacing = _measure_spacing(words, shapes)
    separated_count = separate_letters(shapes, spacing)
    glyph_count = _write_font(path, family, style.id, shapes, spacing)
    set_origins(words, shapes, spacing)
    log.info("font %s: %d letters made whole, %d pairs kept from touching; traced, spaced and written (%.1f s)",
             style.id, mended_count, separated_count, time.monotonic() - began)
    return glyph_count, shapes, spacing


def _find_ligatures(book: Book, glyphs, style: TextStyle, workspace: Workspace, workers: int = 1) -> frozenset[str]:
    """The candidate pairs this book prints joined, and the threes that two of them share a letter of."""
    prints, words = _collect_prints(book, glyphs, style, LIGATURE_CANDIDATES)
    candidates = {label: ps for label, ps in prints.items() if len(label) > 1 and len(ps) >= MIN_LIGATURE_PRINTS}
    if not candidates:
        return frozenset()
    shapes = _average_prints(book, workspace, candidates, [p for w in words for p in w if p.label in candidates],
                             workers)
    joined = {label for label, shape in shapes.items() if _is_joined(shape)}
    # where "ff" and "fi" are both joined sorts, "ffi" may be set as f and fi or as ff and i. The letters do not tell
    # which, so it is one glyph, of as many pieces as it has in print: else every ff would get the i of "Officium"
    return frozenset(joined | {label for label in shapes if {label[:-1], label[1:]} <= joined})


def _collect_prints(book: Book, glyphs, style: TextStyle, ligatures: frozenset[str] = frozenset()
                    ) -> tuple[dict[str, list[_Print]], list[list[_Print]]]:
    """The style's prints by label (single characters, NFC, and the given ligatures), and every word's
    prints in order."""
    xheights = _measure_line_xheights(book)
    baselines: dict[int, Baseline | None] = {}
    words: list[list[_Print]] = []
    current_key: tuple | None = None
    # in reading order, whatever order the clusterer keeps them in: the sample below depends on it
    glyphs_in_order = sorted(glyphs.glyphs, key=lambda g: (g.page, g.line.box.y, g.line.box.x, g.word, g.index))
    for glyph in glyphs_in_order:
        label = unicodedata.normalize("NFC", glyph.label)
        if glyph.line.words[glyph.word].style_id not in (None, style.id) or xheights.get(id(glyph.line), 0) <= 0:
            continue
        text = glyph.line.words[glyph.word].text
        is_mixed_case = any(ch.isupper() for ch in text) and any(ch.islower() for ch in text)
        if id(glyph.line) not in baselines:
            baselines[id(glyph.line)] = fit_ink_baseline(glyph.line)
        print_ = _Print(glyph.page, glyph.line, label, glyph.x0, glyph.x1, xheights[id(glyph.line)], is_mixed_case,
                        baselines[id(glyph.line)], glyphs=(glyph.line.words[glyph.word].glyphs[glyph.index],))
        word_key = (glyph.page, id(glyph.line), glyph.word)
        if word_key != current_key:
            words.append([])
            current_key = word_key
        words[-1].append(print_)
    for word in words:
        labels = ["", *(p.label for p in word), ""]
        for print_, before, after in zip(word, labels, labels[2:]):
            print_.beside = before, after
    unmerged_words = words
    if ligatures:
        words = [_merge_ligatures(w, ligatures) for w in words]
    prints_by_label: dict[str, list[_Print]] = defaultdict(list)
    for word in words:
        for print_ in word:
            if (len(print_.label) == 1 and not print_.label.isspace()) or print_.label in ligatures:
                prints_by_label[print_.label].append(print_)
    # a letter seen too rarely on its own (German c, nearly always in ch or ck) is built from its
    # prints inside ligatures, clipped to its cut: the font needs it for the ligature to apply
    rare_letters = {ch for lig in ligatures for ch in lig if len(prints_by_label.get(ch, ())) < MIN_LIGATURE_PRINTS}
    for word in unmerged_words:
        for print_ in word:
            if print_.label in rare_letters and print_ not in prints_by_label[print_.label]:
                prints_by_label[print_.label].append(replace(print_, is_clipped=True))
    if style.kin:
        letters = {label for label, ps in prints_by_label.items() if len(label) == 1 and len(ps) < MIN_OWN_PRINTS}
        for label, letter_prints in _borrow_prints(glyphs_in_order, xheights, letters, style.kin).items():
            prints_by_label[label] += letter_prints
    rng = np.random.default_rng(SAMPLE_SEED)
    for label, letter_prints in prints_by_label.items():
        if len(letter_prints) > MAX_AVERAGED_PRINTS:
            # measure edges on all, average a deterministic sample
            picked = sorted(rng.choice(len(letter_prints), MAX_AVERAGED_PRINTS, replace=False))
            prints_by_label[label] = [letter_prints[i] for i in picked]
    return dict(prints_by_label), words


def _merge_ligatures(word: list[_Print], ligatures: frozenset[str]) -> list[_Print]:
    """The word's prints with each run of letters forming a ligature (longest first) made one print."""
    merged: list[_Print] = []
    start = 0
    longest = max((len(lig) for lig in ligatures), default=0)
    while start < len(word):
        for length in range(min(longest, len(word) - start), 1, -1):
            run = word[start:start + length]
            label = "".join(p.label for p in run)
            if label in ligatures:
                first = run[0]
                merged.append(replace(first, label=label, x0=min(p.x0 for p in run), x1=max(p.x1 for p in run),
                                      beside=(first.beside[0], run[-1].beside[1]),
                                      glyphs=tuple(g for p in run for g in p.glyphs)))
                start += length
                break
        else:
            merged.append(word[start])
            start += 1
    return merged


def _borrow_prints(glyphs: list, xheights: dict[int, float], letters: set[str],
                   kin: list[str]) -> dict[str, list[_Print]]:
    """Prints of these letters from the styles named, the nearest first."""
    found: dict[tuple[str, str], list[_Print]] = defaultdict(list)
    for glyph in glyphs:
        label, style = unicodedata.normalize("NFC", glyph.label), glyph.line.words[glyph.word].style_id
        if (label in letters and style in kin and len(found[label, style]) < MAX_BORROWED_PRINTS
            and xheights.get(id(glyph.line), 0) > 0):
            found[label, style].append(_Print(glyph.page, glyph.line, label, glyph.x0, glyph.x1,
                                              xheights[id(glyph.line)], False,
                                              fit_ink_baseline(glyph.line)))
    return {label: [p for style in kin for p in found.get((label, style), ())][:MAX_BORROWED_PRINTS]
            for label in letters}


def _is_joined(shape: _Shape) -> bool:
    """Whether the glyph is one piece of ink across its width (pieces under 3% of its ink ignored)."""
    ink = _extract_glyph_bitmap(shape)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    total_ink = stats[1:, cv2.CC_STAT_AREA].sum() if component_count > 1 else 0
    pieces = [i for i in range(1, component_count) if stats[i, cv2.CC_STAT_AREA] >= 0.03 * total_ink]
    if not pieces:
        return False
    left = min(stats[i, cv2.CC_STAT_LEFT] for i in pieces)
    right = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in pieces)
    widest = max(stats[i, cv2.CC_STAT_WIDTH] for i in pieces)
    return widest >= MIN_JOINED_WIDTH_SHARE * (right - left)


def _is_mostly_fraktur(book: Book, style: TextStyle) -> bool:
    """Whether most words of the style are in Fraktur."""
    scripts = Counter(w.script or ln.script for p in book.pages for r in p.regions for ln in r.lines for w in ln.words
                      if w.style_id in (None, style.id))
    return 2 * scripts["Latf"] > scripts.total()


def _even_out_shapes(shapes: dict[str, _Shape]) -> None:
    """Make the traced letters of a font even among each other."""
    for label, contours in share_bodies(even_out_letters({k: s.contours for k, s in shapes.items()
                                                          if s.contours})).items():
        shapes[label].contours = contours
        shapes[label].x_min, shapes[label].x_max = _measure_x_extent(contours)
