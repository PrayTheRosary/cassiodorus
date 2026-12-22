"""Stage 4's font builder: one OpenType font per text style, rebuilt from the book's own glyphs.

For each glyph cluster (for now: one per letter label):
1. Instances are resampled from the gray page image onto a common canvas, at CANVAS_XH pixels per
   x-height, with the line's baseline on a fixed row. Up to MAX_INSTANCES are used.
2. Each instance is aligned to the cluster's mean by phase correlation (sub-pixel), the worst fits are
   dropped, and the rest averaged again. Averaging dozens of aligned prints cancels wear, ink spread and
   paper noise, and the sub-pixel offsets between them recover detail finer than one scan pixel.
3. The mean is cut at half darkness, ink outside the glyph's own cut is removed (neighbours that often
   stand beside it, "u" after "q"), and potrace traces the outline.
4. Outlines are scaled so that x-height letters measure XHEIGHT_EM of the em, the ratio stage 7 assumes
   when it sizes text from the scan's x-height, so a rebuilt font and the placeholder are sized alike.
5. Side bearings come from the scan: every gap between two neighbouring letters is the right bearing of
   the first plus the left bearing of the second, solved for all letters at once by least squares.
   The space is the median gap between words less the bearings either side; pairs whose gaps stay off
   the solution by more than KERN_MIN in KERN_PAIRS or more prints become kerning pairs.

Steps 1 and 2 are in shapes.py, 3 and 4 in outlines.py, 5 and the font file in fontfile.py; this module
chooses the prints, finds the ligatures and places every letter on its page.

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
from cassiodorus.shared.model import Baseline, Book, Font, TextStyle, ink_baseline
from .fontfile import _left_bearing, _Spacing, _spacing, _write_font
from .outlines import _glyph_bitmap, _trace
from .shapes import CANVAS_XH, UPM, XHEIGHT_EM, _average, _is_alt, _line_xheights, _Print, _Shape


log = logging.getLogger(__name__)
MAX_INSTANCES = 400  # prints averaged per cluster, at most
SAMPLE_SEED = 0  # the sample of prints averaged per cluster is drawn the same way every run
# letter pairs often cast as one joined sort (roman fi, fl, ff; Fraktur ch, ck, tz, long-s pairs); a pair
# becomes a ligature glyph when its prints, averaged, are one joined shape
LIGATURE_CANDIDATES = frozenset({"ch", "ck", "tz", "ſt", "ſſ", "ſi", "ſl", "ſch", "ff", "fi", "fl", "ft", "ffi", "ffl"})
MIN_LIGATURE = 5  # prints
JOINED_SHARE = 0.85  # the largest piece of ink spans this share of the pair's ink
MISPLACED = 0.1  # em a letter may stand from where the font's advances put it, both ways, before it is
MISPLACED_LAST = 0.3  # ...taken to be misaligned and set by them (a word's last letter: this far)


def _merge(word: list[_Print], ligatures: frozenset[str]) -> list[_Print]:
    """The word's prints with each run of letters forming a ligature (longest first) made one print."""
    out: list[_Print] = []
    i = 0
    longest = max((len(lig) for lig in ligatures), default=0)
    while i < len(word):
        for n in range(min(longest, len(word) - i), 1, -1):
            run = word[i:i + n]
            label = "".join(p.label for p in run)
            if label in ligatures:
                first = run[0]
                out.append(replace(first, label=label, x0=min(p.x0 for p in run), x1=max(p.x1 for p in run),
                                   glyphs=tuple(g for p in run for g in p.glyphs)))
                i += n
                break
        else:
            out.append(word[i])
            i += 1
    return out


def _prints(book: Book, glyphs, style: TextStyle, ligatures: frozenset[str] = frozenset()
            ) -> tuple[dict[str, list[_Print]], list[list[_Print]]]:
    """The style's prints by label (single characters, NFC, and the given ligatures), and every word's
    prints in order."""
    xh = _line_xheights(book)
    bases: dict[int, Baseline | None] = {}
    words: list[list[_Print]] = []
    current: tuple | None = None
    # in reading order, whatever order the clusterer keeps them in: the sample below depends on it
    order = sorted(glyphs.glyphs, key=lambda g: (g.page, g.line.box.y, g.line.box.x, g.word, g.index))
    for g in order:
        label = unicodedata.normalize("NFC", g.label)
        if g.line.words[g.word].style_id not in (None, style.id) or xh.get(id(g.line), 0) <= 0:
            continue
        text = g.line.words[g.word].text
        mixed = any(ch.isupper() for ch in text) and any(ch.islower() for ch in text)
        if id(g.line) not in bases:
            bases[id(g.line)] = ink_baseline(g.line)
        p = _Print(g.page, g.line, label, g.x0, g.x1, xh[id(g.line)], mixed, bases[id(g.line)],
                   glyphs=(g.line.words[g.word].glyphs[g.index],))
        key = (g.page, id(g.line), g.word)
        if key != current:
            words.append([])
            current = key
        words[-1].append(p)
    whole = words
    if ligatures:
        words = [_merge(w, ligatures) for w in words]
    by_label: dict[str, list[_Print]] = defaultdict(list)
    for word in words:
        for p in word:
            if (len(p.label) == 1 and not p.label.isspace()) or p.label in ligatures:
                by_label[p.label].append(p)
    # a letter seen too rarely on its own (German c, nearly always in ch or ck) is built from its
    # prints inside ligatures, clipped to its cut: the font needs it for the ligature to apply
    rare = {ch for lig in ligatures for ch in lig if len(by_label.get(ch, ())) < MIN_LIGATURE}
    for word in whole:
        for p in word:
            if p.label in rare and p not in by_label[p.label]:
                by_label[p.label].append(replace(p, clipped=True))
    rng = np.random.default_rng(SAMPLE_SEED)
    for label, ps in by_label.items():
        if len(ps) > MAX_INSTANCES:
            # measure edges on all, average a deterministic sample
            pick = sorted(rng.choice(len(ps), MAX_INSTANCES, replace=False))
            by_label[label] = [ps[i] for i in pick]
    return dict(by_label), words


def _joined(shape: _Shape) -> bool:
    """Whether the glyph is one piece of ink across its width (pieces under 3% of its ink ignored)."""
    ink = _glyph_bitmap(shape)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    total = stats[1:, cv2.CC_STAT_AREA].sum() if n > 1 else 0
    pieces = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.03 * total]
    if not pieces:
        return False
    left = min(stats[i, cv2.CC_STAT_LEFT] for i in pieces)
    right = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in pieces)
    widest = max(stats[i, cv2.CC_STAT_WIDTH] for i in pieces)
    return widest >= JOINED_SHARE * (right - left)


def _ligatures(book: Book, glyphs, style: TextStyle, workspace: Workspace, workers: int = 1) -> frozenset[str]:
    """The candidate pairs this book prints joined."""
    prints, words = _prints(book, glyphs, style, LIGATURE_CANDIDATES)
    pairs = {label: ps for label, ps in prints.items() if len(label) > 1 and len(ps) >= MIN_LIGATURE}
    if not pairs:
        return frozenset()
    shapes = _average(book, workspace, pairs, [p for w in words for p in w if p.label in pairs], workers)
    return frozenset(label for label, s in shapes.items() if _joined(s))


def _advance(shapes: dict[str, _Shape], spacing: _Spacing, label: str, after: str | None) -> float:
    """The pen's move from one glyph's origin to the next's in the font, in font units, with kerning."""
    s = shapes[label]
    return (_left_bearing(spacing, label) + (s.x_max - s.x_min) + spacing.rsb.get(label, 0.08 * XHEIGHT_EM * UPM)
            + (spacing.kerning.get((label, after), 0.0) if after else 0.0))


def _print_baseline(p: _Print) -> float:
    """Page y of the baseline the print stands on: its line's, moved by its vertical alignment."""
    line_y = p.base.y_at(p.centre) if p.base else float(p.line.box.bottom)
    return line_y - p.shift[1] * p.xh / CANVAS_XH


def _misplaced(off: list[float | None]) -> set[int]:
    """Letters whose alignment put them far from both neighbours, by off[i], how far letter i stands from
    where the font's advance from letter i - 1 puts it (None where either is unmeasured): more than
    MISPLACED one way from the letter before and the other way from the one after; or, with one
    measured neighbour (not misplaced itself), more than MISPLACED_LAST from it."""
    n = len(off)
    left = [off[i] if i >= 1 else None for i in range(n)]
    right = [off[i + 1] if i + 1 < n else None for i in range(n)]
    out = {i for i in range(n) if left[i] is not None and right[i] is not None
           and abs(left[i]) > MISPLACED and abs(right[i]) > MISPLACED and left[i] * right[i] < 0}
    for i in range(n):
        if i in out:
            continue
        if right[i] is None and left[i] is not None and i - 1 not in out:
            if abs(left[i]) > MISPLACED_LAST:
                out.add(i)
        elif left[i] is None and right[i] is not None and i + 1 not in out:
            if abs(right[i]) > MISPLACED_LAST:
                out.add(i)
    return out


def _set_origins(words: list[list[_Print]], shapes: dict[str, _Shape], spacing: _Spacing) -> None:
    """Each print's glyph origin on the page, from its alignment to its cluster's traced shape, and the
    baseline it stands on, on the book's Glyph: stage 7 sets each letter there. A ligature's later
    letters get none (set with the first). A letter its alignment put far from its neighbours (a thin
    letter aligned onto the next one's stem) goes where the font's advance from a neighbour puts it, on
    its line's baseline."""
    for word in words:
        origins: list[float | None] = []
        for p in word:
            s = shapes.get(p.key)
            if s is None or not s.contours:
                origins.append(None)
                continue
            # the font draws the outline with its leftmost ink at the left bearing: its origin lies that far
            # left of the ink
            origins.append(p.page_x(s.canvas_u(s.x_min - _left_bearing(spacing, p.key))))
        steps = [_advance(shapes, spacing, a.key, b.key) / UPM * a.xh / XHEIGHT_EM
                 if a.key in shapes and shapes[a.key].contours else None for a, b in zip(word, word[1:])]
        off: list[float | None] = [None] * len(word)
        for i in range(1, len(word)):
            if origins[i - 1] is not None and origins[i] is not None and steps[i - 1] is not None:
                off[i] = (origins[i] - origins[i - 1] - steps[i - 1]) / (word[i - 1].xh / XHEIGHT_EM)
        misplaced = _misplaced(off)
        for i in sorted(misplaced):  # left to right, each from a neighbour already in place
            if i >= 1 and origins[i - 1] is not None and steps[i - 1] is not None:
                origins[i] = origins[i - 1] + steps[i - 1]
            elif i + 1 < len(word) and origins[i + 1] is not None and steps[i] is not None:
                origins[i] = origins[i + 1] - steps[i]
            else:
                origins[i] = None
        for i, (p, origin) in enumerate(zip(word, origins)):
            if p.glyphs:
                p.glyphs[0].origin = round(origin, 2) if origin is not None else None
                measured = origin is not None and i not in misplaced
                p.glyphs[0].baseline = round(_print_baseline(p), 2) if measured else None
                p.glyphs[0].variant = int(origin is not None and _is_alt(p.key))
                for g in p.glyphs[1:]:
                    g.origin = g.baseline = None
                    g.variant = 0


def build_font(book: Book, glyphs, style: TextStyle, path: Path, workspace: Workspace,
               family: str = "Cassiodorus", workers: int = 1) -> tuple[int, dict[str, _Shape], _Spacing]:
    """Build the style's font from the book's cut glyphs (a ShapeClusterer's glyphs()); returns the glyph
    count, the traced shapes and the spacing."""
    began = time.monotonic()
    ligatures = _ligatures(book, glyphs, style, workspace, workers)
    log.info("font %s: ligatures %s (%.1f s)", style.id, " ".join(sorted(ligatures)) or "none",
             time.monotonic() - began)
    began = time.monotonic()
    prints, words = _prints(book, glyphs, style, ligatures)
    log.info("font %s: %d prints of %d letters in %d words (%.1f s)", style.id, sum(len(v) for v in prints.values()),
             len(prints), len(words), time.monotonic() - began)
    began = time.monotonic()
    shapes = _average(book, workspace, prints, [p for w in words for p in w], workers)
    log.info("font %s: %d average shapes (%.1f s)", style.id, len(shapes), time.monotonic() - began)
    began = time.monotonic()
    for shape in shapes.values():
        _trace(shape)
    spacing = _spacing(words, shapes)
    count = _write_font(path, family, style.id, shapes, spacing)
    _set_origins(words, shapes, spacing)
    log.info("font %s: traced, spaced and written (%.1f s)", style.id, time.monotonic() - began)
    return count, shapes, spacing


class TracedFonts:
    """FontBuilder: fonts traced from the clusterer's glyphs (see the module docstring)."""

    def __init__(self, clusterer, workers: int = 1):
        self.clusterer = clusterer
        self.workers = workers  # pages read at once

    def build(self, book: Book, style: TextStyle, iteration: int, workspace: Workspace) -> Font:
        glyphs = self.clusterer.glyphs()
        if glyphs is None:
            return Font(f"placeholder-{style.id}", "placeholder", iteration=iteration)
        path = workspace.stage_dir(4, "typography") / "fonts" / f"{style.id}-pass{iteration}.otf"
        count, _, _ = build_font(book, glyphs, style, path, workspace, workers=self.workers)
        log.info("typography: font %s, %d glyphs", path.name, count)
        scripts = Counter(w.script for p in book.pages for r in p.regions for ln in r.lines for w in ln.words
                          if w.script and w.style_id in (None, style.id))
        return Font(f"{style.id}-pass{iteration}", "Cassiodorus", style.id,
                    scripts=[s for s, _ in scripts.most_common(1)], path=workspace.rel(path),
                    glyph_count=count, iteration=iteration)
