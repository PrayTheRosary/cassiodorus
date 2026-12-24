"""Stage 6's font loop: rebuild the book's fonts, use them to correct the text and its boundaries, repeat.

Each pass:
1. re-decide every word's text style (face, size, italic, bold, small caps) and script, letting a
   style change inside a word; the first pass starts from stage 5's labels, later passes use the
   fonts the previous pass built;
2. read again the words whose script changed, with a recognizer for the new script;
3. refine the glyph clusters, one per distinct printed shape: the first pass seeds them from stage 5's
   labels and styles; later passes take the previous pass's fonts as prototypes and its line matches
   as a map of where the fit is poor, and reassign glyphs to their best prototype, split clusters
   holding two shapes, merge clusters whose prototypes converged, re-cut glyphs that are touching or
   broken, and set aside outliers (blots, damage) so they do not blur a prototype;
4. build one OpenType font per style from its clusters (merged shapes, traced outlines, metrics); only after
   the last pass while no part reads the fonts of the pass before (FontLoopParts.fonts_each_pass);
5. re-set every line in the rebuilt fonts and compare it with the scan;
6. correct glyphs whose image disagrees with their label (e.g. a cluster member that matches 'e' better).

After the last pass, letters get the accents that the readers do not know (accent_marks.py), versicle signs are told
from capitals (versicles.py) and the fonts are built. The doubtful words are set in the finished fonts and held against
the scan, each beside the other readings the book makes likely (WordChecker, word_check.py). Then every line is, and the
letters of words that were cut in the wrong place move to their ink (line_placing.py).

Stopping: a pass that changed a word's style or script is always followed by another. Otherwise the loop
ends when nothing changed at all, or when the mean match improved by less than the profile's minimum
gain. Cuts still moving do not keep it going: a few hundred of them shift back and forth on every pass
without improving the match, which took most books to the iteration cap for nothing. The
control flow lives here; the parts that touch pixels and font files are protocols, so they can be
chosen (and swapped) after the tool review.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Font, Line, Page, TextStyle, WordRef

log = logging.getLogger(__name__)


@dataclass
class LineMatch:
    line_id: str
    score: float  # 0..1 similarity between the re-rendered line and the scan
    suspects: list[tuple[int, int]] = field(default_factory=list)  # (word index, glyph index)


@dataclass(frozen=True)
class LabelPolicy:
    margin: float  # switch a word's style or script only when another wins by this much
    min_support: int  # a style needs glyphs from this many words before it can claim a word


@dataclass
class LabelChanges:
    styles: list[TextStyle]
    restyled: int  # words (or parts of words) whose style changed this pass
    rescripted: list[WordRef]  # words whose script changed this pass: they are read again


class BoundaryLabeler(Protocol):
    def assign(self, book: Book, fonts: list[Font], policy: LabelPolicy, workspace: Workspace) -> LabelChanges:
        """Decide each word's style and script; set Word.style_id, Word.script, and Glyph.style_id for
        changes inside a word.

        First pass (no fonts yet): start from stage 5's labels and the words' pixels. Later passes: render
        each word in each candidate style's font and keep the best match. Guard against self-reinforcement
        by scoring a word against fonts built without its own glyphs, and against flip-flopping by switching
        only when another label wins by policy.margin.
        """


@dataclass
class ClusterChanges:
    clusters: int  # clusters after this pass
    moved: int = 0  # glyphs reassigned to another cluster
    split: int = 0
    merged: int = 0
    recut: int = 0  # glyphs whose cut was changed (touching or broken letters)
    set_aside: int = 0  # outliers kept out of every prototype

    @property
    def change_count(self) -> int:
        return self.moved + self.split + self.merged + self.recut


class GlyphClusterer(Protocol):
    def refine(self, book: Book, fonts: list[Font], matches: list[LineMatch], iteration: int,
               workspace: Workspace) -> ClusterChanges:
        """Set Glyph.cluster_id on every glyph. Pass 1 (no fonts yet) seeds clusters from the labels and
        styles; later passes improve the previous clusters, using the previous fonts' glyphs as
        prototypes and the previous matches to find where they fit the scan poorly."""


class FontBuilder(Protocol):
    def build(self, book: Book, style: TextStyle, iteration: int, workspace: Workspace) -> Font:
        """Merge each cluster's samples, trace outlines, measure spacing/kerning/mark anchors, write OTF."""


class LineComparer(Protocol):
    def compare(self, page: Page, line: Line, fonts: list[Font], workspace: Workspace) -> LineMatch:
        """Render the line's text in the rebuilt fonts at its measured position; score it against the scan."""


class Corrector(Protocol):
    def correct(self, book: Book, matches: list[LineMatch], workspace: Workspace) -> int:
        """Relabel suspect glyphs where another cluster fits the image better; return how many changed."""


class LetterReader(Protocol):
    def read(self, book: Book, workspace: Workspace) -> int:
        """Change letters into those that are printed, where the readers do not know these; return how many."""


class WordChecker(Protocol):
    def check(self, book: Book, fonts: list[Font], workspace: Workspace) -> int:
        """Set doubtful words in the finished fonts and change those another reading fits better; return how many."""


@dataclass
class Placement:
    """What became of the words when they were moved to their ink."""

    words: int = 0
    moved: int = 0
    doubted: list[tuple[int, str, str]] = field(default_factory=list)  # page, line and text of the words with a letter
    # that is unlike the print it stands on: misread, or set in the wrong place or type


@dataclass
class FontLoopParts:
    labeler: BoundaryLabeler
    glyphs: GlyphClusterer
    fonts: FontBuilder
    comparer: LineComparer
    corrector: Corrector
    fonts_each_pass: bool = True  # whether a part reads the fonts of the pass before; if none does, they are
    # built once, after the last pass: a book's fonts take minutes
    letter_readers: tuple[LetterReader, ...] = ()  # run once, before the last fonts are built
    words: WordChecker | None = None  # run once, on the last fonts
    places: Callable[[Book, list[Font], Workspace], Placement] | None = None  # moves letters to their ink, in the last
    # fonts
    initials: Callable[[Book, Workspace], int] | None = None  # sets the book's drop caps in fonts of their own
    programs: tuple[str, ...] = ()  # system programs the parts run


@dataclass
class PassStatistics:
    iteration: int
    styles: int
    restyled: int
    rescripted: int
    reread_changed: int
    clusters: ClusterChanges
    mean_match: float
    corrections: int

    @property
    def relabeled_count(self) -> int:
        return self.restyled + self.rescripted


@dataclass
class LoopReport:
    passes: list[PassStatistics] = field(default_factory=list)
    stopped_because: str = ""
    letters_learned: int = 0  # by the readers of letters that were not known, after the last pass
    words_changed: int = 0  # by the word check, after that
    placement: Placement = field(default_factory=Placement)  # the move to their ink, after that


def run_font_loop(book: Book, workspace: Workspace, parts: FontLoopParts, max_iterations: int,
                  min_gain: float, policy: LabelPolicy,
                  reread: Callable[[list[WordRef]], int] | None = None) -> LoopReport:
    """Run the passes described above. `reread` reads the given words again and returns how many changed."""
    report = LoopReport()

    def build_fonts(styles: list[TextStyle], iteration: int) -> list[Font]:
        began = time.monotonic()
        fonts = [parts.fonts.build(book, style, iteration, workspace) for style in styles]
        for style, font in zip(styles, fonts):
            style.font_id = font.id
        book.styles, book.fonts = styles, fonts
        log.info("font loop pass %d: %d fonts built (%.1f s)", iteration, len(fonts), time.monotonic() - began)
        return fonts

    lines = _find_text_lines(book)
    if not lines:
        report.stopped_because = "no text lines"
        return report
    previous_match: float | None = None
    fonts: list[Font] = []
    matches: list[LineMatch] = []
    log.info("font loop: %d lines on %d pages, at most %d passes", len(lines),
             len({page.index for page, _ in lines}), max_iterations)
    loop_began = time.monotonic()
    for iteration in range(1, max_iterations + 1):
        began = step_began = time.monotonic()

        def format_step_time() -> str:  # the time since the last step, for the log
            nonlocal step_began
            now, last = time.monotonic(), step_began
            step_began = now
            return f"{now - last:.1f} s"

        labels = parts.labeler.assign(book, fonts, policy, workspace)
        log.info("font loop pass %d: %d styles (%s); %d words restyled, %d rescripted (%s)", iteration,
                 len(labels.styles), ", ".join(s.id for s in labels.styles), labels.restyled,
                 len(labels.rescripted), format_step_time())
        reread_changed = reread(labels.rescripted) if reread and labels.rescripted else 0
        if labels.rescripted:
            log.info("font loop pass %d: %d words read again, %d changed (%s)", iteration,
                     len(labels.rescripted), reread_changed, format_step_time())
        clusters = parts.glyphs.refine(book, fonts, matches, iteration, workspace)
        log.info("font loop pass %d: %d clusters, %d cuts moved (%s)", iteration, clusters.clusters,
                 clusters.moved, format_step_time())
        if parts.fonts_each_pass:
            fonts = build_fonts(labels.styles, iteration)
            format_step_time()
        matches = [parts.comparer.compare(page, line, fonts, workspace) for page, line in lines]
        mean_match = sum(m.score for m in matches) / len(matches)
        log.info("font loop pass %d: %d lines compared, mean match %.4f (%s)", iteration, len(matches), mean_match,
                 format_step_time())
        corrections = parts.corrector.correct(book, matches, workspace)
        log.info("font loop pass %d: %d letters corrected (%s); pass took %.1f s", iteration, corrections,
                 format_step_time(), time.monotonic() - began)
        pass_statistics = PassStatistics(iteration, len(labels.styles), labels.restyled, len(labels.rescripted),
                                         reread_changed, clusters, mean_match, corrections)
        report.passes.append(pass_statistics)
        if pass_statistics.relabeled_count == 0:
            if corrections == 0 and clusters.change_count == 0:
                report.stopped_because = "stable: no labels, clusters or text changed"
                break
            if previous_match is not None and mean_match - previous_match < min_gain:
                report.stopped_because = f"match gain under {min_gain}"
                break
        previous_match = mean_match
    else:
        report.stopped_because = "iteration cap"
    report.letters_learned = sum(reader.read(book, workspace) for reader in parts.letter_readers)
    if not parts.fonts_each_pass:
        fonts = build_fonts(labels.styles, len(report.passes))
    if parts.words is not None:
        report.words_changed = parts.words.check(book, fonts, workspace)
    if parts.places is not None:
        report.placement = parts.places(book, fonts, workspace)
    log.info("font loop: stopped after %d passes, %.1f s (%s)", len(report.passes), time.monotonic() - loop_began,
             report.stopped_because)
    return report


def _find_text_lines(book: Book) -> list[tuple[Page, Line]]:
    return [(page, line) for page in book.pages for region in page.regions
            if region.type in TEXT_REGIONS and region.fallback_image is None for line in region.lines]
