"""The eight pipeline stages. Each reads the document model, changes it, and records what it did.

Degradation rule: a stage whose tool slot is empty passes the book through and adds a flag, so a run
always reaches the output stage. The only exception is ingest, which has nothing to pass through.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Protocol, TypeVar

from .recognize.router import Router
from .recognize.boundaries import label_from_text, misread_scripts, reread_refs, reread_words
from .core.config import Profile
from .emit import book_to_latex, build_report, page_to_alto
from .model import TEXT_REGIONS, Book, Box, Flag, Page, PageImages, Provenance, Region, RegionType
from .text.scripts import Support, script_info
from .tools import Toolkit
from .typography.loop import LabelPolicy, run_font_loop
from .core.workspace import Workspace

log = logging.getLogger(__name__)
T = TypeVar("T")
PROGRESS_STEPS = 20  # page-progress log lines per stage


class MissingTool(RuntimeError):
    pass


@dataclass
class Context:
    book: Book
    workspace: Workspace
    profile: Profile
    tools: Toolkit
    workers: int = 1  # pages read at once in the page-by-page stages (threads: the tools run outside Python)


class Stage(Protocol):
    number: int
    name: str
    version: str  # bump when a stage's behaviour changes, so cached results are recomputed

    def run(self, ctx: Context) -> None: ...


def _adopt_decisions(ctx: Context) -> None:
    """Hand the book's probe decisions to every tool session that reads with them."""
    tools = [*ctx.tools.layout, *ctx.tools.recognizers]
    sessions = {id(s): s for t in tools for s in (getattr(t, "session", None),) if s is not None}
    for session in sessions.values():
        session.adopt(ctx.book.decisions)


def _flag(ctx: Context, page: int, reason: str, region_id: str = "") -> None:
    log.debug("flag p%s %s: %s", page, region_id, reason)
    ctx.book.flags.append(Flag(page, reason, region_id))


def _fall_back(flags: list[Flag], page: Page, region: Region, reason: str) -> None:
    region.fallback_reason = reason
    region.fallback_image = region.fallback_image or ""  # "" = crop pending; stage 6 fills the path
    flags.append(Flag(page.index, f"image fallback: {reason}", region.id))


def _progress(label: str, done: int, total: int, start: float) -> None:
    step = max(1, total // PROGRESS_STEPS)
    if done % step and done != total:
        return
    rate = (time.monotonic() - start) / done
    log.info("%s: %d/%d pages, %.1f s/page, about %.0f min left", label, done, total, rate,
             rate * (total - done) / 60)


def _map_pages(ctx: Context, label: str, pages: list[Page], work: Callable[[Page], T]) -> list[T]:
    """`work` on every page, ctx.workers at a time; results in page order, whatever order they finish in."""
    start = time.monotonic()
    results: list[T | None] = [None] * len(pages)
    if ctx.workers <= 1 or len(pages) <= 1:
        for i, page in enumerate(pages):
            results[i] = work(page)
            _progress(label, i + 1, len(pages), start)
        return results
    with ThreadPoolExecutor(max_workers=ctx.workers) as pool:
        futures = {pool.submit(work, page): i for i, page in enumerate(pages)}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            _progress(label, done, len(pages), start)
    return results


class Ingest:
    number, name, version = 0, "ingest", "1"

    def run(self, ctx: Context) -> None:
        extractor = ctx.tools.page_extractor
        if extractor is None:
            raise MissingTool("stage 0 needs a page extractor (source -> native page images); none chosen yet")
        ws = ctx.workspace
        log.info("ingest: extracting page images from %s", ws.source.name)
        ctx.book.pages = [
            Page(index=i, width=p.width, height=p.height, dpi=p.dpi, images=PageImages(master=ws.rel(p.image)))
            for i, p in enumerate(extractor.extract(ws.source, ws))
        ]
        log.info("ingest: %d pages", len(ctx.book.pages))


class Preprocess:
    number, name, version = 1, "preprocess", "1"

    def run(self, ctx: Context) -> None:
        pre = ctx.tools.preprocessor
        if pre is None:
            for page in ctx.book.pages:
                page.images.gray = page.images.gray or page.images.master
                page.images.bilevel = page.images.bilevel or page.images.master
            _flag(ctx, -1, "preprocessing skipped: no preprocessor chosen")
            return
        processed = _map_pages(ctx, "preprocess", ctx.book.pages, lambda page: pre.process(page, ctx.workspace))
        pages = [out for outs in processed for out in outs]
        for i, page in enumerate(pages):
            page.index = i
        ctx.book.pages = pages


class Layout:
    number, name, version = 2, "layout", "1"

    def run(self, ctx: Context) -> None:
        analyzers = [a for a in ctx.tools.layout if a.kind in ctx.profile.allowed and a.available()]
        if analyzers and hasattr(analyzers[0], "prepare"):  # book-level decisions before the pages
            log.info("layout: probing the book (typeface, languages, models)")
            for note in analyzers[0].prepare(ctx.book, ctx.workspace):
                log.info("layout: %s", note)
                _flag(ctx, -1, note)
        if analyzers:
            regions = _map_pages(ctx, "layout", ctx.book.pages, lambda page: analyzers[0].analyze(page, ctx.workspace))
            for page, found in zip(ctx.book.pages, regions):
                page.regions = found
        else:  # whole page as one region: it will fall back to an image
            for page in ctx.book.pages:
                page.regions = [Region(f"p{page.index:04d}-r0", RegionType.UNKNOWN, Box(0, 0, page.width, page.height),
                                       reading_order=0)]
        if not analyzers:
            _flag(ctx, -1, "layout skipped: no layout analyzer chosen; pages kept whole")


class Recognize:
    """First reading of every region, and the first estimate of each word's script.

    Words labelled with a script their recognizer does not read are read again by one that does.
    The typography loop revisits every one of these decisions.
    """

    number, name, version = 3, "recognize", "2"

    def run(self, ctx: Context) -> None:
        _adopt_decisions(ctx)
        router = Router(ctx.tools.recognizers, ctx.profile, ctx.tools.judge)
        tagger = ctx.tools.script_tagger
        flags = _map_pages(ctx, "recognize", ctx.book.pages, lambda page: self._page(ctx, router, tagger, page))
        for page_flags in flags:  # in page order, so the output does not depend on thread timing
            for f in page_flags:
                log.debug("flag p%s %s: %s", f.page, f.region_id, f.reason)
            ctx.book.flags.extend(page_flags)
        if tagger is None:
            _flag(ctx, -1, "no script tagger chosen: first script estimate from recognized text only")

    @staticmethod
    def _page(ctx: Context, router: Router, tagger, page: Page) -> list[Flag]:
        flags: list[Flag] = []
        for region in page.regions:
            if region.type in (RegionType.FIGURE, RegionType.TABLE):
                continue  # figures are assets; tables wait for their own recognizer
            if tagger is not None and region.type in TEXT_REGIONS and region.script is None:
                region.script = tagger.region_script(page, region, ctx.workspace)
            if region.type in TEXT_REGIONS and region.script:
                support = script_info(region.script).support
                if support != Support.FULL:
                    _fall_back(flags, page, region, f"script {region.script} is {support.value}")
                    continue
            routed = router.read(page, region, ctx.workspace)
            if routed is None:
                _fall_back(flags, page, region, "no backend read it with enough confidence")
                continue
            read = routed.read
            region.lines, region.notation, region.confidence = read.lines, read.notation, read.confidence
            region.provenance.append(read.provenance)
            if region.type not in TEXT_REGIONS:
                continue
            if tagger is not None:
                tagger.tag_words(page, region, ctx.workspace)
            notes = label_from_text(region)
            targets = misread_scripts(router, read.provenance.backend, region)
            if targets:
                notes += reread_words(router, page, region, targets, ctx.workspace)[1]
            flags.extend(Flag(page.index, note, region.id) for note in notes)
        return flags


class Typography:
    number, name, version = 4, "typography", "2"

    def run(self, ctx: Context) -> None:
        parts = ctx.tools.typography
        if parts is None:
            _flag(ctx, -1, "typography skipped: no font-loop parts chosen; original fonts not rebuilt")
            return
        _adopt_decisions(ctx)
        router = Router(ctx.tools.recognizers, ctx.profile, ctx.tools.judge)

        def reread(refs):
            changed, notes = reread_refs(router, ctx.book, refs, ctx.workspace)
            for note in notes:
                _flag(ctx, -1, f"typography loop: {note}")
            return changed

        profile = ctx.profile
        report = run_font_loop(ctx.book, ctx.workspace, parts, profile.max_font_iterations,
                               profile.font_loop_min_gain,
                               LabelPolicy(profile.relabel_margin, profile.min_style_support), reread)
        for p in report.passes:
            log.info("typography pass %d: %d clusters, %d cuts moved, match %.4f, %d letters corrected",
                     p.iteration, p.clusters.clusters, p.clusters.moved, p.mean_match, p.corrections)
        log.info("typography: stopped (%s)", report.stopped_because)
        out = ctx.workspace.stage_dir(self.number, self.name) / "loop.json"
        out.write_text(json.dumps({"stopped_because": report.stopped_because,
                                   "passes": [asdict(p) for p in report.passes],
                                   "corrections": getattr(parts.corrector, "changes", [])},
                                  indent=1, ensure_ascii=False))


class Structure:
    number, name, version = 5, "structure", "1"

    def run(self, ctx: Context) -> None:
        if ctx.tools.structure is None:
            _flag(ctx, -1, "structure skipped: no structure analyzer chosen")
            return
        ctx.tools.structure.analyze(ctx.book, ctx.workspace)


class Assets:
    number, name, version = 6, "assets", "1"

    def run(self, ctx: Context) -> None:
        cropper = ctx.tools.cropper
        dest_dir = ctx.workspace.out_dir("images")
        for page in ctx.book.pages:
            for region in page.regions:
                wants_image = region.type == RegionType.FIGURE or region.fallback_image is not None
                if not wants_image or region.fallback_image:
                    continue
                if cropper is None:
                    _flag(ctx, page.index, "crop not produced: no cropper chosen", region.id)
                    region.fallback_image = region.fallback_image if region.fallback_image is not None else ""
                    continue
                b = region.box
                path = cropper.crop(page, (b.x, b.y, b.w, b.h), dest_dir / f"{region.id}.png", ctx.workspace)
                region.fallback_image = ctx.workspace.rel(path)
                region.provenance.append(Provenance(self.name, cropper.name))


class Emit:
    number, name, version = 7, "emit", "1"

    def run(self, ctx: Context) -> None:
        ws = ctx.workspace
        alto_dir = ws.out_dir("alto")
        for page in ctx.book.pages:
            page_to_alto(ctx.book, page).write(alto_dir / f"{page.index:04d}.xml", encoding="utf-8",
                                                xml_declaration=True)
        (ws.out_dir("latex") / "book.tex").write_text(book_to_latex(ctx.book, ws.root))
        (ws.out_dir("report") / "report.json").write_text(
            json.dumps(build_report(ctx.book), ensure_ascii=False, indent=1))


STAGES: list[Stage] = [Ingest(), Preprocess(), Layout(), Recognize(), Typography(), Structure(), Assets(), Emit()]
