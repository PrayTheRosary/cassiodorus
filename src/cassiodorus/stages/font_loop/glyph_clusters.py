"""Stage 6 parts that work on glyph images: cutting, clustering by shape, and correcting misreads.

Findings behind the choices (docs/research.md, "Telling misread letters by shape"):
- Tesseract's glyph boxes drift at ligatures and some letter pairs, and worn print both touches and
  breaks, so glyphs are cut by columns: each boundary between neighbours goes to the column with the
  least ink, and later passes move boundaries next to poorly fitting glyphs to where both glyphs best
  fit their cluster's average shape. A glyph is framed by its cut, not trimmed to its ink.
- Average shapes blur the thin strokes that tell letters apart ("e" from "c"), so misreads are found
  by nearest neighbours: a glyph whose most similar glyphs nearly all carry another label.
- Shape evidence alone flags too many correct glyphs; a letter is changed only when the change also
  turns a non-word into a word of the book's word lists. Changes between two real words are left
  alone: on Fraktur, mis-cut letters ("m" cut to look like "n") turned real words into other words.
  Nor does a letter change accent or case on shape votes: plain letters outnumber accented ones and
  outvote them ("congrégations" in an English book became "congregations").

Fonts are not built yet: until they are, the book keeps one style, its fonts are placeholders, and a
line's match is how well its glyphs fit their clusters.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import functools
import logging
import statistics
import time
import unicodedata

import cv2
import numpy as np

from cassiodorus.shared.core.worker_processes import run_in_order, create_process_pool
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.tesseract_models import LANGUAGE_MODELS
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Font, Line, Page, TextStyle
from cassiodorus.shared.text.lexicon import count_known_words, load_lexicon, split_into_words
from .letter_pieces import find_piece_cuts
from .letter_widths import MAX_CUT_OFFSET_LETTERS, measure_cut_offset, measure_usual_widths, place_usual_cuts
from .loop_control import ClusterChanges, LabelPolicy, LabelChanges, LineMatch, FontLoopParts

log = logging.getLogger(__name__)

CUT_HEIGHT_PX, CUT_WIDTH_PX = 32, 40  # cut-framed shape for clusters and re-cuts: line height -> 32 rows
SHARP_SIZE_PX = 48  # centred shape for neighbours: line height -> 48 rows, 48 columns
PRINCIPAL_COMPONENT_COUNT = 64  # sharp shapes are compared after projection onto this many principal components
MAX_PCA_SAMPLE_GLYPHS = 20000  # glyphs used to fit the projection
SHAPES_PER_BATCH = 4096  # sharp shapes cut and projected at once (memory: SHAPES_PER_BATCH x 9 KB)
NEIGHBOR_COUNT = 9
MAX_PEERS_PER_LABEL = 5000  # neighbours are sought among at most this many glyphs of each label (all of a rare one)
MAX_SEARCH_MEMORY_BYTES = 256 * 2**20  # memory for one block of the neighbour search
PROGRESS_INTERVAL_SECONDS = 30.0  # seconds between progress lines of a long search
MAX_CUT_LEVEL = 255  # cut-framed shapes are kept as bytes, 0..MAX_CUT_LEVEL for 0..1
MIN_GLYPH_INK_PX = 4  # inked pixels a glyph's cut needs to have a shape
# mean letters of its word that a cut between two pieces of ink may lie from its usual place
MAX_PIECE_CUT_OFFSET_LETTERS = 0.5
MIN_GLYPHS_PER_CLUSTER = 5  # glyphs a label needs before it has an average shape
MIN_POOR_FIT_RATIO = 1.2  # a glyph fits poorly when its distance to its cluster exceeds this many times the median
COMPARED_SHAPES_PER_BATCH = 256  # shapes compared at once
RECUT_STEP_PX = 3  # pixels between candidate boundaries
MAX_RECUT_SHIFT_SHARE = 1  # a boundary moves at most this share of its two glyphs' width
# rounds of recutting in the first pass, against average shapes from the recognizer's cuts
MAX_FIRST_PASS_RECUT_ROUNDS = 8
FULL_RECUT_ROUNDS = 3  # ...of which the first revisit every boundary; later ones only those beside a moved glyph
MIN_GLYPHS_FOR_PROCESS_POOL = 100_000  # glyphs from which a book's pages are shared among processes
MAX_OWN_LABEL_VOTES = 2  # a glyph is changed only when at most this many neighbours share its label
MIN_OTHER_LABEL_VOTE_SHARE = 0.6  # share of neighbours that must agree on the other label
# a word printed this often in the book counts as a word, listed or not (names, inflections)
MIN_PRINTS_FOR_BOOK_WORD = 3
EDGE_PUNCTUATION = ".,;:!?'’\"«»„“”()[]"
HYPHENS = "-¬"


def _build_shift_indices() -> np.ndarray:
    """For each small shift (rows -1..1, columns -2..2, wrapping round), where each pixel of the shifted
    shape comes from: shape.ravel()[SHIFT_PIXEL_INDICES] is every shifted copy at once, as np.roll would make them."""
    grid = np.arange(CUT_HEIGHT_PX * CUT_WIDTH_PX).reshape(CUT_HEIGHT_PX, CUT_WIDTH_PX)
    return np.stack([np.roll(np.roll(grid, dy, 0), dx, 1).ravel() for dy in (-1, 0, 1) for dx in (-2, -1, 0, 1, 2)])


CUT_COLUMN_EDGES = np.arange(CUT_WIDTH_PX + 1)
SHIFT_PIXEL_INDICES = _build_shift_indices()
UNSHIFT_PIXEL_INDICES = np.argsort(SHIFT_PIXEL_INDICES,
                                   # each shift undone: <s[SHIFT_PIXEL_INDICES[k]], p> = <s,
                                   # p[UNSHIFT_PIXEL_INDICES[k]]>
                                   axis=1)


_shared_recut_inputs: tuple[_ClusterAverages,
                            set[int] | None] | None = None  # what a recutting process was started with


_shared_axes: tuple[np.ndarray, np.ndarray] | None = None  # mean and axes a projecting process was started with


class ShapeClusterer:
    """Glyph clusters by label, refined each pass: cuts move where both neighbours fit better.

    Keeps the book's cuts and average shapes between passes (one instance per book run)."""

    def __init__(self, workers: int = 1) -> None:
        self.workers = workers
        self._data: _BookGlyphs | None = None
        self._inks: dict[int, _PageInk] = {}
        self._prototypes: dict[str, np.ndarray] = {}
        self._line_fit: dict[int, float] = {}

    def refine(self, book: Book, fonts: list[Font], matches: list[LineMatch], iteration: int,
               workspace: Workspace) -> ClusterChanges:
        moved_count = 0
        if self._data is None or iteration == 1:
            began = time.monotonic()
            self._inks = {p.index: ink for p in book.pages if (ink := _load_ink(p, workspace)) is not None}
            self._data = _collect_glyphs(book)
            log.info("glyphs: %d glyphs on %d pages loaded (%.1f s)", len(self._data.glyphs), len(self._inks),
                     time.monotonic() - began)
            began = time.monotonic()
            _set_initial_cuts(self._data, self._inks)
            _update_cuts_and_fits(self._data, self._inks, {}, self.workers)
            log.info("glyphs: first cuts measured (%.1f s)", time.monotonic() - began)
            moved_glyphs = None
            for round_idx in range(MAX_FIRST_PASS_RECUT_ROUNDS):  # the recognizer's cuts against first average shapes
                began = time.monotonic()
                prototypes = _build_prototypes(self._data)
                _update_cuts_and_fits(self._data, self._inks, prototypes, self.workers)
                moved_glyphs = _recut_book(self._data, self._inks, prototypes,
                                           moved_glyphs if round_idx >= FULL_RECUT_ROUNDS else None,
                                           self.workers)
                log.info("glyphs: recut round %d of at most %d: %d boundaries moved, %d letter shapes (%.1f s)",
                         round_idx + 1, MAX_FIRST_PASS_RECUT_ROUNDS, len(moved_glyphs), len(prototypes),
                         time.monotonic() - began)
                if not moved_glyphs:
                    break
        else:
            for glyph in self._data.glyphs:  # labels may have been corrected since the last pass
                glyph.label = glyph.line.words[glyph.word].glyphs[glyph.index].text
            moved_count = len(_recut_book(self._data, self._inks, self._prototypes, workers=self.workers))
        self._prototypes = _build_prototypes(self._data)
        _update_cuts_and_fits(self._data, self._inks, self._prototypes, self.workers)
        _write_boxes(self._data, self._inks)
        line_fits: dict[int, list[float]] = {}
        for glyph, has_cut, distance in zip(self._data.glyphs, self._data.has_cut.tolist(),
                                            self._data.fit_distances.tolist()):
            glyph.line.words[glyph.word].glyphs[glyph.index].cluster_id = (glyph.label
                                                                           if glyph.label in self._prototypes else None)
            if has_cut and glyph.label in self._prototypes:
                line_fits.setdefault(id(glyph.line),
                                     []).append(1.0 / (1.0 + distance / (CUT_HEIGHT_PX * CUT_WIDTH_PX) * 50))
        self._line_fit = {k: float(np.mean(v)) for k, v in line_fits.items()}
        return ClusterChanges(len(self._prototypes), moved=moved_count)

    def get_line_fit(self, line: Line) -> float:
        """0..1: how well the line's glyphs fit their clusters (1 = every glyph is its cluster's average)."""
        return self._line_fit.get(id(line), 0.0)

    def glyphs(self) -> _BookGlyphs | None:
        return self._data

    def letters(self) -> list[_Glyph]:
        """The book's letters as they are cut and read now."""
        return self._data.glyphs if self._data is not None else []

    def inks(self) -> dict[int, _PageInk]:
        return self._inks


class NeighborCorrector:
    """Changes a letter its nearest neighbours by shape agree is another letter, when the change makes
    a word of the book's word lists. Letters only: punctuation is left alone."""

    def __init__(self, clusterer: ShapeClusterer):
        self.clusterer = clusterer
        self.changes: list[tuple[int, str, str, str]] = []  # page, word before, word after, letter

    def correct(self, book: Book, matches: list[LineMatch], workspace: Workspace) -> int:
        book_glyphs, inks = self.clusterer.glyphs(), self.clusterer.inks()
        lexicons = _load_lexicons(book)
        if book_glyphs is None or not lexicons:
            return 0
        began = time.monotonic()
        rows, projections = _project_sharp_shapes(book_glyphs, inks, self.clusterer.workers)
        if len(rows) <= NEIGHBOR_COUNT * 10:
            return 0
        log.info("glyphs: corrector: %d shapes cut and projected (%.1f s)", len(rows), time.monotonic() - began)
        began = time.monotonic()
        labels = np.array([book_glyphs.glyphs[i].label for i in rows])
        book_words = _count_book_words(book)
        query_rows = _find_changeable_glyphs(book_glyphs, rows, lexicons, book_words)
        neighbors = _find_neighbors(projections, _sample_peers(labels), query_rows=query_rows,
                                    workers=self.clusterer.workers)
        log.info("glyphs: corrector: nearest neighbours of %d glyphs found (%.1f s)", len(query_rows),
                 time.monotonic() - began)
        changed_count = 0
        for row_idx, nearest_rows in zip(query_rows, neighbors):
            glyph = book_glyphs.glyphs[rows[row_idx]]
            votes = Counter(labels[nearest_rows])
            top_label, vote_count = votes.most_common(1)[0]
            if top_label == glyph.label or votes[glyph.label] > MAX_OWN_LABEL_VOTES:
                continue
            if not top_label.isalpha() or _to_base_letter(glyph.label) == _to_base_letter(top_label):
                continue  # accents and case are fine detail that common plain letters outvote
            word = glyph.line.words[glyph.word]
            letters = [x.text for x in word.glyphs]
            before = "".join(letters)
            after = "".join(letters[:glyph.index] + [top_label] + letters[glyph.index + 1:])
            if (vote_count / NEIGHBOR_COUNT < MIN_OTHER_LABEL_VOTE_SHARE
                or not _is_worth_changing(before, after, lexicons, book_words)):
                continue
            if _set_letter(book, glyph, top_label):
                glyph.label = top_label
                labels[row_idx] = top_label
                self.changes.append((glyph.page, before, word.text, top_label))
                log.debug("glyphs: p%d %r -> %r", glyph.page, before, word.text)
                changed_count += 1
        log.info("glyphs: %d letters corrected among %d glyphs", changed_count, len(rows))
        return changed_count


class NoCorrections:
    """Corrector that changes nothing: fonts are built, letters are left as read."""

    changes: list = []

    def correct(self, book: Book, matches: list[LineMatch], workspace: Workspace) -> int:
        return 0


class OneStyleLabeler:
    """Until fonts are built: the book keeps one text style; no word changes style or script."""

    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> LabelChanges:
        styles = book.styles or [TextStyle("s0")]
        return LabelChanges(styles, 0, [])


class PlaceholderFonts:
    """Until fonts are built: each style points at a placeholder font record with no file."""

    def build(self, book: Book, style: TextStyle, iteration: int, workspace: Workspace) -> Font:
        return Font(f"placeholder-{style.id}", "placeholder", iteration=iteration)


class ClusterFitComparer:
    """Until lines can be re-set in rebuilt fonts: a line's match is how well its glyphs fit their clusters."""

    def __init__(self, clusterer: ShapeClusterer):
        self.clusterer = clusterer

    def compare(self, page: Page, line: Line, fonts: list[Font], workspace: Workspace) -> LineMatch:
        return LineMatch(line.id, self.clusterer.get_line_fit(line))


def build_font_loop_parts(has_corrector: bool = True, has_fonts: bool = False, workers: int = 1,
                          has_word_check: bool = True, has_initials: bool = False) -> FontLoopParts:
    """Stage 6 parts for one book run: shape clusters; the neighbour corrector when `has_corrector`; when
    `has_fonts`, roman, italic and bold styles told from the words' pixels (font_loop/text_styles.py) and fonts
    traced from the clusters (font_loop/font_builder.py), and, when `has_word_check`, doubtful words held against the
    scan in them (font_loop/word_check.py) and the letters moved to their ink (font_loop/line_placing.py); else one
    style and placeholder fonts. When `has_initials`, the drop caps get fonts of their own (font_loop/initial_fonts.py).
    `workers` pages or batches of glyphs are worked on at once."""
    from .font_builder import TracedFonts
    from .initial_fonts import build_initial_fonts
    from .accent_marks import MarkReader
    from .line_placing import place_letters
    from .text_styles import SlantStyles
    from .versicles import VersicleReader
    from .word_check import FontWordChecker

    clusterer = ShapeClusterer(workers)
    return FontLoopParts(SlantStyles(workers) if has_fonts else OneStyleLabeler(), clusterer,
                           TracedFonts(clusterer, workers) if has_fonts else PlaceholderFonts(),
                           ClusterFitComparer(clusterer), NeighborCorrector(clusterer)
                         if has_corrector else NoCorrections(),
                           fonts_each_pass=False,  # all of them go by the clusters
                           letter_readers=(MarkReader(clusterer.letters, _set_letter, workers),
                                           VersicleReader(clusterer.letters, _set_letter, workers))
                         if has_corrector else (),
                           words=FontWordChecker(workers) if has_fonts and has_word_check else None,
                           places=functools.partial(place_letters, workers=workers) if has_fonts else None,
                           initials=functools.partial(build_initial_fonts, workers=workers) if has_initials else None,
                           programs=("potrace",) if has_fonts or has_initials else ())


@dataclass(slots=True)
class _Glyph:
    page: int
    line: Line
    word: int
    index: int
    label: str
    x0: int
    x1: int
    is_fragment: bool  # its word is split by a line-end hyphen
    cut_span: tuple[int, int] | None = None  # the bounds its cut-framed shape was taken at


@dataclass
class _BookGlyphs:
    """A book's glyphs: a small record each, and their images and fits in arrays with a row per glyph. (An
    image of its own in every record took 5 GB on an 825-page book, and measured slower.)"""

    glyphs: list[_Glyph] = field(default_factory=list)
    words: dict[tuple[int, str, int], list[int]] = field(default_factory=dict)  # (page, line, word) -> glyphs
    cuts: np.ndarray = field(default_factory=lambda: np.zeros((0, CUT_HEIGHT_PX * CUT_WIDTH_PX),
                                                              np.uint8))  # cut-framed
    has_cut: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # False: no ink in its bounds
    fit_distances: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # distance to its average shape
    is_parted: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # its word is cut in the paper: settled

    def allocate(self) -> None:
        """The arrays, once every glyph is in."""
        glyph_count = len(self.glyphs)
        self.cuts = np.zeros((glyph_count, CUT_HEIGHT_PX * CUT_WIDTH_PX), np.uint8)
        self.has_cut, self.fit_distances = np.zeros(glyph_count, bool), np.zeros(glyph_count, np.float32)
        self.is_parted = np.zeros(glyph_count, bool)

    def group_cut_rows(self) -> dict[str, np.ndarray]:
        """Rows of the glyphs that have a cut, by label, in order of the labels' first glyph."""
        rows: dict[str, list[int]] = {}
        for glyph_idx, (glyph, has_cut) in enumerate(zip(self.glyphs, self.has_cut.tolist())):
            if has_cut:
                rows.setdefault(glyph.label, []).append(glyph_idx)
        return {label: np.array(r, np.int64) for label, r in rows.items()}


@dataclass
class _PageInk:
    """A page's ink, bit-packed (a 300-page book unpacked would take gigabytes); unpacked a line at a time."""

    packed: np.ndarray
    width: int
    _cache: tuple[int, int, np.ndarray] | None = None

    def band(self, line: Line) -> np.ndarray:
        return self.rows(line.box.y, line.box.bottom)

    def rows(self, y0: int, y1: int) -> np.ndarray:
        if self._cache is None or self._cache[:2] != (y0, y1):
            rows = np.unpackbits(self.packed[y0:y1], axis=1, count=self.width)
            self._cache = (y0, y1, rows)
        return self._cache[2]


class _WordInk:
    """A word's ink, ready to give the cut-framed shapes of many candidate cuts at once: shrinking by area
    is an average over columns, so with running sums along the line a shape is one difference per column.
    (A resize per candidate took most of the font loop.) The same shapes as _frame_cut, to rounding."""

    def __init__(self, rows: np.ndarray, height: int, x0: int, x1: int):
        self.x0, self.rows, self.height = max(x0, 0), rows, max(height, 1)  # height: the line box's
        band = rows[:, self.x0:max(x1, self.x0 + 1)].astype(np.float32)
        self.ink = np.concatenate(([0.0], np.cumsum(band.sum(0))))
        self.column_sums: np.ndarray | None = None
        if len(rows) >= CUT_HEIGHT_PX and band.shape[1]:  # OpenCV interpolates where it enlarges: no running sums there
            scaled_ink = cv2.resize(band, (band.shape[1], CUT_HEIGHT_PX), interpolation=cv2.INTER_AREA)
            self.column_sums = np.zeros((band.shape[1] + 1, CUT_HEIGHT_PX), np.float32)
            np.cumsum(scaled_ink.T, 0, out=self.column_sums[1:])

    def has_ink(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Which of the cuts starts..ends hold enough ink to have a shape."""
        last_column = len(self.ink) - 1
        return self.ink[np.clip(ends - self.x0, 0, last_column)] - self.ink[np.clip(starts - self.x0, 0,
                                                                                    last_column)] >= MIN_GLYPH_INK_PX

    def shapes(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """The inked cuts starts..ends as shapes, a row each, column by column (see _shift_prototype_by_columns)."""
        if self.column_sums is None:
            return np.stack([_frame_cut(self.rows, self.height, a, b).reshape(CUT_HEIGHT_PX, CUT_WIDTH_PX).T.ravel()
                             for a, b in zip(starts.tolist(), ends.tolist())])
        last_column = len(self.column_sums) - 1
        starts, ends = np.clip(starts - self.x0, 0, last_column), np.clip(ends - self.x0, 0, last_column)
        cut_widths = ends - starts
        shape_widths = np.clip(np.rint(cut_widths * (CUT_HEIGHT_PX / self.height)), 1, CUT_WIDTH_PX)
        column_steps = cut_widths / shape_widths  # line columns to a column of the shape
        edge_positions = starts[:, None] + np.clip(CUT_COLUMN_EDGES - ((CUT_WIDTH_PX - shape_widths) // 2)[:, None], 0,
                                                   shape_widths[:, None]) * column_steps[:, None]
        whole_columns = edge_positions.astype(np.int64)
        lower_sums = self.column_sums[whole_columns]
        edge_sums = lower_sums + (self.column_sums[np.minimum(whole_columns + 1,
                                                              last_column)]
                                  - lower_sums) * (edge_positions - whole_columns).astype(np.float32)[..., None]
        cut_shapes = edge_sums[:, 1:] - edge_sums[:, :-1]
        cut_shapes /= column_steps.astype(np.float32)[:, None, None]
        return cut_shapes.reshape(len(starts), -1)


@dataclass
class _RecutWord:
    """What recutting needs of a word, small enough to send to another process."""

    top: int  # the rows of its line's box
    bottom: int
    rows: list[int]  # its glyphs' rows in the book
    labels: list[str]
    fits: list[float]
    x0: list[int]
    x1: list[int]


@dataclass
class _ClusterAverages:
    """The clusters as recutting uses them."""

    shifted: dict[str, np.ndarray]  # each average shape under every small shift, column by column
    square: dict[str, float]
    median: dict[str, float]  # median distance of a cluster's glyphs


def _load_ink(page: Page, workspace: Workspace) -> _PageInk | None:
    image_path = page.images.bilevel or page.images.gray
    if not image_path:
        return None
    image = cv2.imread(str(workspace.to_absolute(image_path)), cv2.IMREAD_GRAYSCALE)
    return None if image is None else _PageInk(np.packbits(image < 128, axis=1), image.shape[1])


def _collect_glyphs(book: Book) -> _BookGlyphs:
    book_glyphs = _BookGlyphs()
    for page in book.pages:
        previous_line, is_previous_hyphenated = None, False
        for region in page.regions:
            if region.type not in TEXT_REGIONS or region.fallback_image is not None:
                continue
            for line in region.lines:
                for word_idx, word in enumerate(line.words):
                    if not word.glyphs:
                        continue
                    is_first_in_line = line is not previous_line
                    last_character = word.glyphs[-1].text
                    is_fragment = last_character in HYPHENS or (is_first_in_line and is_previous_hyphenated)
                    previous_line, is_previous_hyphenated = line, last_character in HYPHENS
                    word_key = (page.index, line.id, word_idx)
                    book_glyphs.words[word_key] = []
                    for glyph_idx, glyph in enumerate(word.glyphs):
                        book_glyphs.words[word_key].append(len(book_glyphs.glyphs))
                        book_glyphs.glyphs.append(_Glyph(page.index, line, word_idx, glyph_idx, glyph.text, glyph.box.x,
                                                         glyph.box.right, is_fragment))
    book_glyphs.allocate()
    return book_glyphs


def _set_initial_cuts(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk]) -> None:
    for (page, _, _), members in book_glyphs.words.items():
        ink = inks.get(page)
        if ink is None:
            continue
        line = book_glyphs.glyphs[members[0]].line
        column_ink = ink.band(line).sum(0, dtype=np.int64)
        word = line.words[book_glyphs.glyphs[members[0]].word]
        _set_word_cuts(book_glyphs, members, _find_cut_columns(column_ink, [g.box for g in word.glyphs]))
    _recut_by_usual_widths(book_glyphs, inks)


def _recut_by_usual_widths(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk]) -> None:
    """Cut the words again between their pieces of ink where each is a letter (letter_pieces.py), and those whose letters
    share their width unlike in the rest of the book (letter_widths.py)."""
    cut_words = [members for (page, _, _), members in book_glyphs.words.items() if page in inks and len(members) > 1]
    own_cuts = _cut_between_pieces(book_glyphs, inks, cut_words)

    def list_letters_and_cuts() -> Iterator[tuple[tuple[str, ...], list[int]]]:
        for members in cut_words:
            glyphs = [book_glyphs.glyphs[i] for i in members]
            yield tuple(g.label for g in glyphs), [glyphs[0].x0, *(g.x1 for g in glyphs)]

    usual_widths = measure_usual_widths(list_letters_and_cuts())
    recut_count = parted_count = 0
    for members, (letters, cuts) in zip(cut_words, list_letters_and_cuts()):
        if members[0] in own_cuts:
            usual_cuts = place_usual_cuts(letters, cuts[0], cuts[-1], usual_widths)
            if usual_cuts is None or measure_cut_offset(cuts, usual_cuts) <= MAX_PIECE_CUT_OFFSET_LETTERS:
                parted_count += 1
                book_glyphs.is_parted[members] = True
                continue
            cuts = own_cuts[members[0]]  # as many pieces as letters by chance: two touch, and another is broken
            _set_word_cuts(book_glyphs, members, cuts)
        usual_cuts = place_usual_cuts(letters, cuts[0], cuts[-1], usual_widths)
        if usual_cuts is None or measure_cut_offset(cuts, usual_cuts) <= MAX_CUT_OFFSET_LETTERS:
            continue
        first_glyph = book_glyphs.glyphs[members[0]]
        column_ink = inks[first_glyph.page].band(first_glyph.line).sum(0, dtype=np.int64)
        edges = np.rint(usual_cuts).astype(int).tolist()
        new_cuts = _find_cut_columns(column_ink, [Box(left, 0, right - left, 0)
                                                  for left, right in zip(edges, edges[1:])])
        if _sum_ink_on_cuts(column_ink, new_cuts) <= _sum_ink_on_cuts(column_ink, cuts):
            _set_word_cuts(book_glyphs, members, new_cuts)
            recut_count += 1
    log.info("clusters: %d of %d words cut between their pieces of ink, %d again by their letters' usual widths",
             parted_count, len(cut_words), recut_count)


def _cut_between_pieces(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk],
                        cut_words: list[list[int]]) -> dict[int, list[int]]:
    """Cuts the words that have a piece of ink for each letter between these; the cuts they had, by their first glyph."""
    own_cuts: dict[int, list[int]] = {}
    middle_and_height_by_line: dict[int, tuple[int, float] | None] = {}
    for members in cut_words:
        glyphs = [book_glyphs.glyphs[i] for i in members]
        line = glyphs[0].line
        if id(line) not in middle_and_height_by_line:
            heights = [glyph.box.h for word in line.words for glyph in word.glyphs if glyph.text.isalpha()]
            middle_and_height_by_line[id(line)] = ((_find_middle_row(line) - line.box.y, statistics.median(heights))
                                                   if heights else None)
        if middle_and_height_by_line[id(line)] is None:
            continue
        x0 = max(glyphs[0].x0, 0)
        cuts = find_piece_cuts(inks[glyphs[0].page].band(line)[:, x0:glyphs[-1].x1], [g.label for g in glyphs],
                               *middle_and_height_by_line[id(line)])
        if cuts is not None:
            own_cuts[members[0]] = [glyphs[0].x0, *(g.x1 for g in glyphs)]
            _set_word_cuts(book_glyphs, members, [x0 + cut for cut in cuts])
    return own_cuts


def _set_word_cuts(book_glyphs: _BookGlyphs, members: list[int], cuts: list[int]) -> None:
    for glyph_idx, left, right in zip(members, cuts, cuts[1:]):
        book_glyphs.glyphs[glyph_idx].x0, book_glyphs.glyphs[glyph_idx].x1 = left, right


def _sum_ink_on_cuts(column_ink: np.ndarray, cuts: list[int]) -> int:
    inner_cuts = np.array(cuts[1:-1], np.int64)
    return int(column_ink[inner_cuts[inner_cuts < len(column_ink)]].sum())


def _find_cut_columns(column_ink: np.ndarray, boxes: list[Box]) -> list[int]:
    """Cut columns for a word's glyphs: each inner boundary moved to the column with the least ink
    within a third of a glyph width of Tesseract's boundary."""
    edges = [boxes[0].x]
    for left, right in zip(boxes, boxes[1:]):
        x = (left.right + right.x) // 2
        reach = max(2, min(left.w, right.w) // 3)
        first_column, last_column = max(x - reach, edges[-1] + 1), min(x + reach, len(column_ink) - 1)
        edges.append(first_column + int(np.argmin(column_ink[first_column:last_column + 1]))
                     if last_column > first_column else max(x, edges[-1] + 1))
    edges.append(max(boxes[-1].right, edges[-1] + 1))
    return edges


def _update_cuts_and_fits(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk], prototypes: dict[str, np.ndarray],
                          workers: int = 1) -> None:
    """Each glyph's cut (taken again only where its bounds moved) and its distance to its cluster; the
    distances `workers` batches at a time (threads: NumPy works outside Python)."""
    for glyph_idx, glyph in enumerate(book_glyphs.glyphs):
        if glyph.cut_span != (glyph.x0, glyph.x1):
            ink = inks.get(glyph.page)
            cut = None if ink is None else _cut_shape(ink, glyph.line, glyph.x0, glyph.x1)
            book_glyphs.has_cut[glyph_idx] = cut is not None
            if cut is not None:
                book_glyphs.cuts[glyph_idx] = np.rint(cut * MAX_CUT_LEVEL)
            glyph.cut_span = (glyph.x0, glyph.x1)
    book_glyphs.fit_distances[:] = 0.0

    def measure_batch(batch: tuple[str, np.ndarray]) -> None:
        label, rows = batch
        book_glyphs.fit_distances[rows] = _measure_distances_to_prototype(book_glyphs.cuts[rows].astype(np.float32)
                                                                          / MAX_CUT_LEVEL, prototypes[label])

    batches = [(label, rows[k:k + COMPARED_SHAPES_PER_BATCH]) for label, rows in book_glyphs.group_cut_rows().items()
               if label in prototypes for k in range(0, len(rows), COMPARED_SHAPES_PER_BATCH)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _ in pool.map(measure_batch, batches):
            pass


def _cut_shape(ink: _PageInk, line: Line, x0: int, x1: int) -> np.ndarray | None:
    return _frame_cut(ink.band(line), line.box.h, x0, x1)


def _build_prototypes(book_glyphs: _BookGlyphs) -> dict[str, np.ndarray]:
    prototypes = {}
    for label, rows in book_glyphs.group_cut_rows().items():
        if len(rows) >= MIN_GLYPHS_PER_CLUSTER:
            total = np.zeros(CUT_HEIGHT_PX * CUT_WIDTH_PX, np.float64)
            for batch_start in range(0, len(rows), SHAPES_PER_BATCH):
                total += book_glyphs.cuts[rows[batch_start:batch_start + SHAPES_PER_BATCH]].sum(0, dtype=np.float64)
            prototypes[label] = (total / (len(rows) * MAX_CUT_LEVEL)).astype(np.float32)
    return prototypes


def _recut_book(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk], prototypes: dict[str, np.ndarray],
                allowed_glyphs: set[int] | None = None, workers: int = 1) -> set[int]:
    """Move boundaries next to poorly fitting glyphs to where both neighbours best fit their clusters.
    Only boundaries beside a glyph in `allowed_glyphs`, when given, and none of a word whose letters stand apart.
    Returns the glyphs whose bounds moved. A word is recut on its own, so a large book's pages are shared among
    `workers` processes (the many small steps hold Python's lock: threads gain nothing), with the same result."""
    fits = book_glyphs.fit_distances
    words_by_page: dict[int, list[list[int]]] = {}  # the glyphs of each word to look at
    for (page, _, _), members in book_glyphs.words.items():
        if (page in inks and len(members) > 1 and not book_glyphs.is_parted[members[0]]
                and (allowed_glyphs is None or not allowed_glyphs.isdisjoint(members))):
            words_by_page.setdefault(page, []).append(members)
    recut_inputs = _build_cluster_averages(book_glyphs, prototypes), allowed_glyphs

    def build_page_job(page: int) -> tuple[_PageInk, list[_RecutWord]]:
        page_words = []
        for members in words_by_page[page]:
            glyphs = [book_glyphs.glyphs[i] for i in members]
            box = glyphs[0].line.box
            page_words.append(_RecutWord(box.y, box.bottom, members, [g.label for g in glyphs],
                                         fits[members].tolist(), [g.x0 for g in glyphs], [g.x1 for g in glyphs]))
        return inks[page], page_words

    jobs = map(build_page_job, words_by_page)
    moved_glyphs: set[int] = set()

    def apply_cuts(results: Iterable[list[list[tuple[int, int]]]]) -> None:
        for page_words, page_cuts in zip(words_by_page.values(), results):
            for members, cuts in zip(page_words, page_cuts):
                for left_idx, x in cuts:
                    left, right = members[left_idx], members[left_idx + 1]
                    book_glyphs.glyphs[left].x1 = book_glyphs.glyphs[right].x0 = x
                    moved_glyphs.update((left, right))

    if (workers > 1 and sum(len(members) for page_words in words_by_page.values()
                            for members in page_words) >= MIN_GLYPHS_FOR_PROCESS_POOL):
        with create_process_pool(workers, _share_recut_inputs, *recut_inputs) as pool:
            apply_cuts(run_in_order(pool, _recut_page, jobs, 2 * workers))
    else:
        apply_cuts([_recut_word(word, ink, *recut_inputs) for word in page_words] for ink, page_words in jobs)
    return moved_glyphs


def _recut_page(job: tuple[_PageInk, list[_RecutWord]]) -> list[list[tuple[int, int]]]:
    ink, page_words = job
    return [_recut_word(word, ink, *_shared_recut_inputs) for word in page_words]


def _recut_word(word: _RecutWord, ink: _PageInk, averages: _ClusterAverages,
                allowed_glyphs: set[int] | None) -> list[tuple[int, int]]:
    """The word's moved boundaries: (position of the glyph on the left, new column)."""
    glyph_count, moved_boundaries = len(word.rows), []
    x0, x1, word_ink = list(word.x0), list(word.x1), None
    for left_idx in range(glyph_count - 1):
        if (allowed_glyphs is not None and word.rows[left_idx] not in allowed_glyphs
            and word.rows[left_idx + 1] not in allowed_glyphs):
            continue
        left_label, right_label = word.labels[left_idx], word.labels[left_idx + 1]
        if left_label not in averages.shifted or right_label not in averages.shifted:
            continue
        # a cluster whose glyphs all lack cuts has no median, and no poor fits either
        if (word.fits[left_idx] <= MIN_POOR_FIT_RATIO * averages.median.get(left_label, 0.0)
                and word.fits[left_idx + 1] <= MIN_POOR_FIT_RATIO * averages.median.get(right_label, 0.0)):
            continue
        x, reach = x1[left_idx], max(RECUT_STEP_PX, int((x1[left_idx + 1] - x0[left_idx]) * MAX_RECUT_SHIFT_SHARE))
        candidates = np.arange(x - reach // RECUT_STEP_PX * RECUT_STEP_PX, x + reach + 1, RECUT_STEP_PX)
        candidates = candidates[(candidates != x) & (candidates >= x0[left_idx] + 2) & (candidates <= x1[left_idx + 1]
                                                                                        - 2)]
        if not len(candidates):
            continue
        if word_ink is None:
            word_ink = _WordInk(ink.rows(word.top, word.bottom), word.bottom - word.top, min(x0), max(x1))
        starts, ends = np.full(len(candidates), x0[left_idx]), np.full(len(candidates), x1[left_idx + 1])
        is_inked = word_ink.has_ink(starts, candidates) & word_ink.has_ink(candidates, ends)
        candidates, starts, ends = candidates[is_inked], starts[is_inked], ends[is_inked]
        if not len(candidates):
            continue
        shapes = word_ink.shapes(np.concatenate((starts, candidates)), np.concatenate((candidates, ends)))
        costs = (_measure_distances_to_shifted(shapes[:len(candidates)], averages.shifted[left_label],
                                               averages.square[left_label])
                 + _measure_distances_to_shifted(shapes[len(candidates):], averages.shifted[right_label],
                                                 averages.square[right_label]))
        best_idx = int(np.argmin(costs))
        if costs[best_idx] < word.fits[left_idx] + word.fits[left_idx + 1] - 1e-6:
            x1[left_idx] = x0[left_idx + 1] = int(candidates[best_idx])
            moved_boundaries.append((left_idx, x1[left_idx]))
    return moved_boundaries


def _frame_cut(rows: np.ndarray, height: int, x0: int, x1: int) -> np.ndarray | None:
    """Columns x0..x1 of a line's ink (`rows`, of a line box `height` tall) as a cut-framed shape."""
    band = rows[:, x0:x1].astype(np.float32)
    if x1 <= x0 or band.sum() < MIN_GLYPH_INK_PX:
        return None
    scale = CUT_HEIGHT_PX / max(height, 1)
    w = max(1, min(CUT_WIDTH_PX, round(band.shape[1] * scale)))
    shape = np.zeros((CUT_HEIGHT_PX, CUT_WIDTH_PX), np.float32)
    left_margin = (CUT_WIDTH_PX - w) // 2
    shape[:, left_margin:left_margin + w] = cv2.resize(band, (w, CUT_HEIGHT_PX), interpolation=cv2.INTER_AREA)
    return shape.ravel()


def _write_boxes(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk]) -> None:
    """Glyph boxes from the cuts: the cut's columns, and the rows of the ink in them that reaches into
    the recognizer's box (the line's band can hold a neighbouring line's descenders and accents). That box may be of a
    letter's accent or dot alone, even one above the line's box; every letter has ink half-way up its line as well."""
    middle_by_line: dict[int, int] = {}
    for cut_glyph in book_glyphs.glyphs:
        ink = inks.get(cut_glyph.page)
        glyph = cut_glyph.line.words[cut_glyph.word].glyphs[cut_glyph.index]
        if ink is None or cut_glyph.x1 <= cut_glyph.x0:
            continue
        line = cut_glyph.line
        y0, top, bottom = line.box.y, glyph.box.y, glyph.box.bottom - 1
        if glyph.text.isalpha():
            y0 = max(top, 0) if bottom < y0 else y0
            if id(line) not in middle_by_line:
                middle_by_line[id(line)] = _find_middle_row(line)
            top, bottom = min(top, middle_by_line[id(line)]), max(bottom, middle_by_line[id(line)])
        ink_rows = _find_ink_rows(ink.rows(y0, line.box.bottom)[:, cut_glyph.x0:cut_glyph.x1].any(1),
                                  top - y0, bottom - y0)
        if ink_rows:
            glyph.box = Box(cut_glyph.x0, y0 + ink_rows[0], cut_glyph.x1 - cut_glyph.x0, ink_rows[1] - ink_rows[0] + 1)


def _find_middle_row(line: Line) -> int:
    """The page's row half-way up most of a line's letters."""
    return round(statistics.median(glyph.box.y + glyph.box.h / 2 for word in line.words for glyph in word.glyphs
                                   if glyph.text.isalpha()))


def _find_ink_rows(is_inked: np.ndarray, top: int, bottom: int) -> tuple[int, int] | None:
    """First and last inked row (indices into `is_inked`, a row mask) of the runs of inked rows that overlap
    rows top..bottom: ink in a run of its own, apart by blank rows, belongs to a neighbouring line."""
    inked_rows = np.flatnonzero(is_inked)
    if inked_rows.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(inked_rows) > 1)
    starts = np.concatenate(([inked_rows[0]], inked_rows[breaks + 1]))
    ends = np.concatenate((inked_rows[breaks], [inked_rows[-1]]))
    is_overlapping = (ends >= top) & (starts <= bottom)
    if not is_overlapping.any():
        return None
    return int(starts[is_overlapping].min()), int(ends[is_overlapping].max())


def _project_sharp_shapes(book_glyphs: _BookGlyphs, inks: dict[int, _PageInk],
                          workers: int = 1) -> tuple[list[int], np.ndarray]:
    """The glyphs that have a sharp shape, and each one's projection onto the principal axes of a sample
    of them. Shapes are cut a page at a time (a large book's pages in `workers` processes), so only the
    projections (PRINCIPAL_COMPONENT_COUNT numbers a glyph) are kept: a whole book's sharp shapes (9 KB each) would not
    fit in memory."""

    def find_cut(glyph: _Glyph) -> tuple[int, int, int, int]:
        return glyph.line.box.y, glyph.line.box.bottom, glyph.x0, glyph.x1

    random_generator = np.random.default_rng(0)
    sample_order = random_generator.permutation(len(book_glyphs.glyphs))[:MAX_PCA_SAMPLE_GLYPHS]
    sample, sample_count = np.zeros((len(sample_order), SHARP_SIZE_PX * SHARP_SIZE_PX), np.float32), 0
    for glyph in (book_glyphs.glyphs[i] for i in sample_order):
        if glyph.page in inks and (shape := _cut_sharp_shape(inks[glyph.page], *find_cut(glyph))) is not None:
            sample[sample_count], sample_count = shape, sample_count + 1
    if not sample_count:
        return [], np.zeros((0, PRINCIPAL_COMPONENT_COUNT), np.float32)
    mean, axes = _find_principal_axes(sample[:sample_count])
    del sample  # 180 MB
    glyphs_by_page: dict[int, list[int]] = {}
    for glyph_idx, glyph in enumerate(book_glyphs.glyphs):
        if glyph.page in inks:
            glyphs_by_page.setdefault(glyph.page, []).append(glyph_idx)
    jobs = ((inks[page], [find_cut(book_glyphs.glyphs[i]) for i in members])
            for page, members in glyphs_by_page.items())
    rows, projections = [], []

    def gather_projections(results: Iterable[tuple[list[int], np.ndarray]]) -> None:
        for members, (found_rows, page_projections) in zip(glyphs_by_page.values(), results):
            rows.extend(members[k] for k in found_rows)
            projections.append(page_projections)

    if workers > 1 and len(book_glyphs.glyphs) >= MIN_GLYPHS_FOR_PROCESS_POOL:
        with create_process_pool(workers, _share_axes, mean, axes) as pool:
            gather_projections(run_in_order(pool, _project_job, jobs, 2 * workers))
    else:
        gather_projections(_project_page(ink, cuts, mean, axes) for ink, cuts in jobs)
    return rows, np.concatenate(projections)


def _find_principal_axes(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and leading principal axes of a sample of sharp shapes. Works on SHAPES_PER_BATCH shapes at a time: a
    centred float64 copy of the whole sample is twice its size."""
    mean = sample.mean(0)
    # the leading eigenvectors of the sample's scatter matrix: the SVD's leading right singular
    # vectors, 9 times faster to find (the SVD of the 20000 x 2304 sample took most of the font loop)
    scatter = np.zeros((sample.shape[1], sample.shape[1]))
    for batch_start in range(0, len(sample), SHAPES_PER_BATCH):
        centered = (sample[batch_start:batch_start + SHAPES_PER_BATCH] - mean).astype(np.float64)
        scatter += centered.T @ centered
    _, vectors = np.linalg.eigh(scatter)
    return mean, vectors[:, ::-1][:, :PRINCIPAL_COMPONENT_COUNT].astype(np.float32)


def _project_job(job: tuple[_PageInk, list[tuple[int, int, int, int]]]) -> tuple[list[int], np.ndarray]:
    return _project_page(*job, *_shared_axes)


def _project_page(ink: _PageInk, cuts: list[tuple[int, int, int, int]], mean: np.ndarray,
                  axes: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Which of a page's cuts have a sharp shape, and those shapes' projections. SHAPES_PER_BATCH at a time."""
    rows, projections = [], [np.zeros((0, PRINCIPAL_COMPONENT_COUNT), np.float32)]
    for batch_start in range(0, len(cuts), SHAPES_PER_BATCH):
        found_shapes = [(k, shape) for k, cut in enumerate(cuts[batch_start:batch_start + SHAPES_PER_BATCH],
                                                           batch_start)
                        if (shape := _cut_sharp_shape(ink, *cut)) is not None]
        if found_shapes:
            rows.extend(k for k, _ in found_shapes)
            projections.append(_project_shapes(np.array([s for _, s in found_shapes], np.float32), mean, axes))
    return rows, np.concatenate(projections)


def _cut_sharp_shape(ink: _PageInk, top: int, bottom: int, x0: int, x1: int) -> np.ndarray | None:
    """The ink of columns x0..x1 of a line (its box's rows top..bottom), centred, blurred, of length 1."""
    band = ink.rows(top, bottom)[:, x0:x1].astype(np.float32)
    if x1 <= x0 or band.sum() < MIN_GLYPH_INK_PX:
        return None
    w = max(1, round(band.shape[1] * SHARP_SIZE_PX / max(bottom - top, 1)))
    scaled_ink = cv2.resize(band, (w, SHARP_SIZE_PX), interpolation=cv2.INTER_AREA)
    ink_center_x = (scaled_ink.sum(0) * np.arange(w)).sum() / max(scaled_ink.sum(), 1e-6)
    shape = np.zeros((SHARP_SIZE_PX, SHARP_SIZE_PX), np.float32)
    offset = int(round(SHARP_SIZE_PX / 2 - ink_center_x))
    target_start, source_start = max(0, offset), max(0, -offset)
    column_count = min(SHARP_SIZE_PX - target_start, w - source_start)
    if column_count > 0:
        shape[:, target_start:target_start + column_count] = scaled_ink[:, source_start:source_start + column_count]
    shape = cv2.GaussianBlur(shape, (5, 5), 1.0).ravel()
    return shape / max(float(np.linalg.norm(shape)), 1e-6)


def _find_changeable_glyphs(book_glyphs: _BookGlyphs, rows: list[int], lexicons: list[frozenset[str]],
                            book_words: Counter) -> np.ndarray:
    """Positions in `rows` of the glyphs the corrector may change: letters of changeable words. Neighbours
    are searched for these alone (8% of the glyphs of an 825-page missal, 17% on the dev books)."""
    verdicts: dict[str, bool] = {}
    positions = []
    for position, glyph_idx in enumerate(rows):
        glyph = book_glyphs.glyphs[glyph_idx]
        if glyph.is_fragment or not glyph.label.isalpha():
            continue
        text = "".join(x.text for x in glyph.line.words[glyph.word].glyphs)
        if text not in verdicts:
            verdicts[text] = _is_changeable(text, lexicons, book_words)
        if verdicts[text]:
            positions.append(position)
    return np.array(positions, np.int64)


def _find_neighbors(projections: np.ndarray, peers: np.ndarray | None = None, neighbor_count: int = NEIGHBOR_COUNT,
                    query_rows: np.ndarray | None = None, workers: int = 1) -> np.ndarray:
    """For each row of z in `query_rows` (default all), the rows (among `peers`, default all) nearest to it,
    itself left out. Searched `workers` blocks at a time (threads: NumPy works outside Python), which
    share MAX_SEARCH_MEMORY_BYTES."""
    peers = np.arange(len(projections)) if peers is None else peers
    query_rows = np.arange(len(projections)) if query_rows is None else query_rows
    peer_positions = np.full(len(projections), -1, np.int64)
    peer_positions[peers] = np.arange(len(peers))
    peer_projections = np.ascontiguousarray(projections[peers].T)
    # a block holds float32 similarities + int64 partition indices
    block_size = max(1, MAX_SEARCH_MEMORY_BYTES // (max(1, workers) * max(1, len(peers)) * 12))
    neighbors = np.zeros((len(query_rows), neighbor_count), np.int64)

    def search_block(block_start: int) -> int:
        block = query_rows[block_start:block_start + block_size]
        similarities = projections[block] @ peer_projections
        block_rows = np.arange(len(block))
        own_positions = peer_positions[block]
        similarities[block_rows[own_positions >= 0], own_positions[own_positions >= 0]] = -2.0  # not itself
        neighbors[block_start:block_start + block_size] = peers[np.argpartition(similarities, -neighbor_count,
                                                                                axis=1)[:, -neighbor_count:]]
        return block_start + len(block)

    began = last_report = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done in pool.map(search_block, range(0, len(query_rows), block_size)):
            now = time.monotonic()
            if now - last_report >= PROGRESS_INTERVAL_SECONDS:
                last_report = now
                log.info("glyphs: neighbour search: %d of %d, about %.0f min left", done, len(query_rows),
                         (now - began) / done * (len(query_rows) - done) / 60)
    return neighbors


def _sample_peers(labels: np.ndarray) -> np.ndarray:
    """Rows the neighbour search looks among: every glyph of a label with at most MAX_PEERS_PER_LABEL, an
    even sample of a commoner one. A book-sized search otherwise grows with the square of its glyphs."""
    random_generator = np.random.default_rng(0)
    kept_rows = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        kept_rows.append(rows if len(rows) <= MAX_PEERS_PER_LABEL else random_generator.choice(rows,
                                                                                               MAX_PEERS_PER_LABEL,
                                                                                               replace=False))
    return np.sort(np.concatenate(kept_rows)) if kept_rows else np.zeros(0, np.int64)


def _set_letter(book: Book, glyph: _Glyph, letter: str) -> bool:
    word = glyph.line.words[glyph.word]
    if "".join(x.text for x in word.glyphs) != word.text:
        return False  # the word's text is not the run of its glyphs: leave it
    word.glyphs[glyph.index].text = letter
    word.text = "".join(x.text for x in word.glyphs)
    return True


def _measure_distances_to_prototype(shapes: np.ndarray, prototype: np.ndarray) -> np.ndarray:
    return _measure_distances_to_shifted(shapes, prototype[UNSHIFT_PIXEL_INDICES].T, float(prototype @ prototype))


def _build_cluster_averages(book_glyphs: _BookGlyphs, prototypes: dict[str, np.ndarray]) -> _ClusterAverages:
    median_distances = {label: float(np.median(book_glyphs.fit_distances[rows].astype(np.float64)))
                        for label, rows in book_glyphs.group_cut_rows().items() if label in prototypes}
    return _ClusterAverages({label: _shift_prototype_by_columns(p) for label, p in prototypes.items()},
                            {label: float(p @ p) for label, p in prototypes.items()}, median_distances)


def _shift_prototype_by_columns(prototype: np.ndarray) -> np.ndarray:
    """A prototype under every shift (one to a column of the result), its pixels in _WordInk's order."""
    shifted = prototype[UNSHIFT_PIXEL_INDICES].reshape(-1, CUT_HEIGHT_PX, CUT_WIDTH_PX)
    return np.ascontiguousarray(shifted.transpose(0, 2, 1).reshape(len(shifted), -1).T)


def _share_recut_inputs(averages: _ClusterAverages, allowed_glyphs: set[int] | None) -> None:
    global _shared_recut_inputs
    _shared_recut_inputs = averages, allowed_glyphs


def _measure_distances_to_shifted(shapes: np.ndarray, shifted: np.ndarray, squared_norm: float) -> np.ndarray:
    """_measure_shift_distance for each row of shapes, given the prototype under every shift (a column each) and
    its squared norm. A wrapping shift keeps a shape's norm, so each distance is
    |s|^2 + |p|^2 - 2 <s, p shifted back>: one product with the shifted prototypes."""
    norm_sums = np.einsum("ij,ij->i", shapes, shapes)[:, None] + squared_norm
    return np.maximum(norm_sums - 2.0 * (shapes @ shifted), 0.0).min(1)


def _load_lexicons(book: Book) -> list[frozenset[str]]:
    return [lex for lex in (load_lexicon(LANGUAGE_MODELS[lang]) for lang in book.languages if lang in LANGUAGE_MODELS)
            if lex]


def _share_axes(mean: np.ndarray, axes: np.ndarray) -> None:
    global _shared_axes
    _shared_axes = mean, axes


def _project_shapes(shapes: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Shapes projected onto the axes, scaled to unit length."""
    projections = (shapes - mean) @ axes
    return projections / np.maximum(np.linalg.norm(projections, axis=1, keepdims=True), 1e-6)


def _count_book_words(book: Book) -> Counter:
    return Counter(w for page in book.pages for region in page.regions for line in region.lines
                   for word in line.words for w in split_into_words(word.text))


def _to_base_letter(letter: str) -> str:
    return unicodedata.normalize("NFD", letter)[0].lower()


def _is_worth_changing(before: str, after: str, lexicons: list[frozenset[str]], book_words: Counter) -> bool:
    """Only a changeable word becomes a word of the lists; changes the word lists cannot see (long s for
    s) and changes between two real words are left alone: shape alone is too weak for those."""
    return (split_into_words(before) != split_into_words(after) and _is_changeable(before, lexicons, book_words)
            and _is_word(after, lexicons))


def _is_changeable(text: str, lexicons: list[frozenset[str]], book_words: Counter) -> bool:
    """Whether the corrector may change a letter of this word: only a non-word made wholly of letters. A
    word the book prints MIN_PRINTS_FOR_BOOK_WORD times or more is a real word even when the lists lack it."""
    found_words = split_into_words(text)
    return (_strip_edge_punctuation(text).isalpha() and len(found_words) == 1
            and book_words[found_words[0]] < MIN_PRINTS_FOR_BOOK_WORD
            and not _is_word(text, lexicons))


def _strip_edge_punctuation(text: str) -> str:
    return text.strip(EDGE_PUNCTUATION)


def _is_word(text: str, lexicons: list[frozenset[str]]) -> bool:
    hits, total = count_known_words(text, lexicons)
    return total == 1 and hits == 1


def _measure_shift_distance(shape: np.ndarray, prototype: np.ndarray) -> float:
    """Squared distance between two cut-framed shapes, the best over small shifts."""
    return float((np.square(shape[SHIFT_PIXEL_INDICES] - prototype)).sum(1).min())
