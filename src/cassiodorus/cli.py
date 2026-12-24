"""Command line: `cassiodorus run SOURCE --work DIR [--profile local] [--from N] [--to N]`.

SOURCE is a PDF, a DjVu file, or a folder of page images.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path

from cassiodorus.shared.core.run_profiles import PROFILES, get_profile
from cassiodorus.shared.core.memory_guard import guard_memory
from cassiodorus.shared.core.run_settings import parse_settings
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.pipeline import STAGES, run_pipeline
from cassiodorus.toolkit import build_default_toolkit, open_resources


log = logging.getLogger("cassiodorus.cli")
MAX_LISTED_PAGES = 10  # pages with something amiss that are named on the terminal
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
THREAD_COUNT_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


SETTING_OPTION_HELP = "a setting, section.key=value (core/settings.py), e.g. preprocess.min_rotation=0.15"


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _configure_logging(args.verbose)
    if args.command != "batch":  # its books are guarded, each in its own process: low memory costs one book
        guard_memory()
    return args.func(args)


def _build_parser() -> argparse.ArgumentParser:
    common_options = argparse.ArgumentParser(add_help=False)
    common_options.add_argument("-v", "--verbose", action="count", default=0,
                                help="-v: progress of stages and pages; -vv: also every tool call and flag")
    parser = argparse.ArgumentParser(prog="cassiodorus")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_command(name: str, **parser_options) -> argparse.ArgumentParser:
        return subparsers.add_parser(name, parents=[common_options], **parser_options)  # every command takes -v

    run = add_command("run", help="convert one book")
    run.add_argument("source", help="a PDF, a DjVu file, or a folder of page images")
    run.add_argument("--work", required=True, help="working directory for this book")
    run.add_argument("--profile", default="local", choices=sorted(PROFILES))
    run.add_argument("--from", dest="first", type=int, default=0)
    run.add_argument("--to", dest="last", type=int, default=len(STAGES) - 1)
    run.add_argument("--force", action="store_true", help="re-run stages even when cached")
    run.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2),
                     help="pages read at once (default: the CPUs this process may use, less two)")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SETTING_OPTION_HELP)
    run.add_argument("--keep", default="all", choices=["all", "outputs"],
                     help="outputs: once the book is done, delete the page images, stage results and caches that "
                          "the files in out/ do not name (the book can be neither resumed nor typeset)")
    run.set_defaults(func=_run_book)
    batch = add_command("batch", help="convert every book under a folder, each in its own process")
    batch.add_argument("folder", help="searched for PDF and DjVu files and folders of page images")
    batch.add_argument("--out", required=True, help="results.jsonl and one work folder per book go here")
    batch.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2),
                       help="pages read at once within a book")
    batch.add_argument("--timeout", type=float, default=86400,
                       help="seconds after which a book is stopped (default: one day)")
    batch.add_argument("--keep", default="outputs", choices=["all", "outputs"],
                       help="what a finished book's work folder keeps (default: its outputs only)")
    batch.add_argument("--limit", type=int, default=0, help="at most this many books this time (0 = all)")
    batch.add_argument("--retry", action="store_true",
                       help="also run the books again that failed, were blocked, ran out of memory or time")
    batch.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SETTING_OPTION_HELP)
    batch.set_defaults(func=_run_batch)
    typeset = add_command("typeset", help="make a converted book's PDF and hold its pages against the scan")
    typeset.add_argument("work", help="the book's working directory, once `cassiodorus run` is done")
    typeset.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2), help="pages compared at once")
    typeset.set_defaults(func=_typeset_book)
    review = add_command("review", help="have a vision model compare finished pages with their scans, and write up "
                                        "the faults (sends pages to Google's Gemini)")
    review.add_argument("work", help="the book's working directory, once `cassiodorus typeset` is done")
    review.add_argument("--book", default="", help="the book's name in the issues (default: the source file's name)")
    review.add_argument("--public-domain", action="store_true",
                        help="state that the book may be sent to an outside service; nothing is sent without it")
    review.add_argument("--pages", type=int, default=20, help="pages to look at: the worst of each kind of anomaly")
    review.add_argument("--random-pages", type=int, default=4, help="how many of them are drawn at random")
    review.add_argument("--only", type=int, nargs="+", metavar="PAGE", help="look at these pages of the PDF instead")
    review.add_argument("--max-dollars", type=float, default=1.0, help="ask no more once this could be passed")
    review.add_argument("--model", default="", help="another Gemini model")
    review.add_argument("--rank-only", action="store_true", help="only rank and choose pages; sends nothing")
    review.add_argument("--publish", default="", metavar="OWNER/REPO",
                        help="open the faults as GitHub issues there (with gh), instead of only drafting them")
    review.add_argument("--out", default="", help="folder for the results (default: WORK/review)")
    review.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2))
    review.set_defaults(func=_review_book)
    bench = add_command("bench", help="score the pipeline on gold pages of corpus books")
    bench.add_argument("--name", required=True, help="run name: results go to RUNS/NAME")
    bench.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    bench.add_argument("--strata", default="", help="comma-separated strata (default: all)")
    bench.add_argument("--books", type=int, default=0, help="at most this many books (0 = all)")
    bench.add_argument("--pages", type=int, default=12, help="gold pages per book")
    bench.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2))
    bench.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SETTING_OPTION_HELP)
    bench.add_argument("--same-as", default="", help="score exactly the books of this earlier run")
    bench.add_argument("--from", dest="first", type=int, default=0, metavar="N",
                       help="run only stages N and later, on copies of the --same-as run's work folders")
    bench.add_argument("--typeset", action="store_true",
                       help="also typeset the pages (stages 8-9, LuaLaTeX) and hold their words against the "
                            "scan, which measures the rebuilt fonts and the setting")
    bench.add_argument("--corpus", default="corpus")
    bench.add_argument("--list", default="milestone1.csv",
                       help="book list in the corpus folder, e.g. samples-latin.csv (default: milestone1.csv)")
    bench.add_argument("--runs", default="runs/bench")
    bench.set_defaults(func=_run_benchmark)
    lines = add_command("lines", help="cut training lines (image + gold text) from train-split books (DTA, Wikisource)")
    lines.add_argument("--out", required=True)
    lines.add_argument("--strata", default="")
    lines.add_argument("--pages", type=int, default=40, help="pages per book")
    lines.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2))
    lines.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SETTING_OPTION_HELP)
    lines.add_argument("--corpus", default="corpus")
    lines.set_defaults(func=_cut_training_lines)
    confusions = add_command("confusions",
                             help="learn which letters are read for which others from a bench run of train books "
                                  "(the word check's table)")
    confusions.add_argument("run", help="the run's name, scored with bench --split train")
    confusions.add_argument("--out", default="src/cassiodorus/stages/font_loop/letter_confusions.py")
    confusions.add_argument("--runs", default="runs/bench")
    confusions.add_argument("--corpus", default="corpus")
    confusions.set_defaults(func=_learn_confusions)
    training = add_command("train-tess", help="fine-tune a Tesseract model on line pairs from `lines`")
    training.add_argument("--lines", required=True, help="output folders of `cassiodorus lines`, comma-separated")
    training.add_argument("--max-cer", type=float, default=0.25,
                          help="leave out lines whose OCR and gold disagree more")
    training.add_argument("--per-book", type=int, default=0, help="at most this many lines from one book (0 = all)")
    training.add_argument("--extend", type=int, default=0, metavar="N",
                          help="add characters the base model lacks that occur at least N times in the gold")
    training.add_argument("--base", required=True,
                          help="float base model, e.g. models/tessdata_best/Fraktur.traineddata")
    training.add_argument("--name", required=True, help="name of the new model")
    training.add_argument("--models", default="models/tessdata_mixed", help="folder the new model is written to")
    training.add_argument("--iterations", type=int, default=10000)
    training.add_argument("--learning-rate", type=float, default=0.0001)
    training.add_argument("--typeface", default="",
                          help="only lines from books of this typeface (Fraktur, Antiqua; !Fraktur = all others)")
    training.add_argument("--workers", type=int, default=max(1, _count_usable_cpus() - 2))
    training.set_defaults(func=_train_tesseract)
    comparison = add_command("compare", help="compare two bench runs per book on the pages both scored")
    comparison.add_argument("a")
    comparison.add_argument("b")
    comparison.add_argument("--runs", default="runs/bench")
    comparison.set_defaults(func=_compare_runs)
    packing = add_command("pack-models",
                          help="build a release folder of our fine-tuned models and rewrite the manifest")
    packing.add_argument("--tag", required=True, help="release tag, e.g. models-v1")
    packing.add_argument("--out", default="", help="folder to write (default: dist/TAG)")
    packing.set_defaults(func=_pack_models)
    add_command("fetch-models", help="download our fine-tuned models and the tessdata_best ones; set up models/")\
        .set_defaults(func=_fetch_models)
    add_command("stages", help="list the stages").set_defaults(func=_list_stages)
    add_command("profiles", help="list the run profiles").set_defaults(func=_list_profiles)
    return parser


def _run_book(args: argparse.Namespace) -> int:
    if not Path(args.source).exists():
        print(f"cassiodorus: no such source: {args.source}", file=sys.stderr)
        return 2
    options = dict(kv.split("=", 1) for kv in args.set)
    try:
        parse_settings(options)
    except ValueError as e:
        print(f"cassiodorus: {e}", file=sys.stderr)
        return 2
    workspace = Workspace(Path(args.work))
    if refusal := workspace.explain_source_refusal(Path(args.source)):
        print(f"cassiodorus: {refusal}", file=sys.stderr)
        return 2
    if args.keep == "outputs" and (refusal := workspace.explain_keep_refusal(Path(args.source))):
        print(f"cassiodorus: --keep outputs refused: {refusal}", file=sys.stderr)
        return 2
    _add_run_log(Path(args.work))
    log.info("run started: stages %d-%d, settings %s", args.first, args.last, options or "default")
    try:
        with open_resources() as resources:
            outcomes = run_pipeline(Path(args.source), Path(args.work), get_profile(args.profile),
                                    build_default_toolkit(resources, **options), first_stage=args.first,
                                    last_stage=args.last, force=args.force, workers=args.workers)
    except BaseException as e:  # Ctrl-C too: the log says how the run ended
        log.info("run ended: %s: %s", type(e).__name__, e)
        raise
    log.info("run finished: %s", ", ".join(f"{o.name} {o.status}" for o in outcomes))
    for outcome in outcomes:
        print(f"{outcome.number} {outcome.name:11} {outcome.status}{': ' + outcome.detail if outcome.detail else ''}")
    if any(o.status == "blocked" for o in outcomes):
        return 1
    missing_ink = _describe_missing_ink(Path(args.work)) if outcomes and outcomes[-1].name == "emit" else ""
    if args.keep == "outputs" and args.last == len(STAGES) - 1:
        workspace.keep_outputs(Path(args.source))
    if missing_ink:
        print(f"cassiodorus: {missing_ink}", file=sys.stderr)
        return 3
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    from cassiodorus.batch import run_batch

    if not Path(args.folder).is_dir():
        print(f"cassiodorus: no such folder: {args.folder}", file=sys.stderr)
        return 2
    try:
        parse_settings(dict(kv.split("=", 1) for kv in args.set))
    except ValueError as e:
        print(f"cassiodorus: {e}", file=sys.stderr)
        return 2
    if Path(args.out).resolve() == Path(args.folder).resolve():
        print("cassiodorus: --out has to be another folder than the one with the books", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))  # so that the running book is stopped too
    print(run_batch(Path(args.folder), Path(args.out), args.workers, args.timeout, args.keep, args.set, args.limit,
                    args.retry))
    return 0


def _typeset_book(args: argparse.Namespace) -> int:
    _share_threads(args.workers)  # before numpy is imported
    from cassiodorus.shared.core.workspace import Workspace
    from cassiodorus.shared.model import load_book
    from cassiodorus.stages.emit.finished_pages import check_finished_pages, typeset_book

    work_folder = Path(args.work)
    book_file, latex_folder = work_folder / "stages" / "08-assets" / "book.json", work_folder / "out" / "latex"
    if not book_file.exists() or not (latex_folder / "book.tex").exists():
        print(f"cassiodorus: no finished run in {work_folder}", file=sys.stderr)
        return 2
    pdf = typeset_book(latex_folder)
    summary = check_finished_pages(load_book(book_file), Workspace(work_folder), pdf, args.workers)
    summary_file = work_folder / "out" / "report" / "finished-pages.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"{pdf}: {summary['pages']} pages")
    for kind, meaning in (("missing", "print of the scan is missing"), ("added", "something is not on the scan"),
                          ("displaced", "print stands off its place")):
        print(f"  {meaning} on {len(summary[kind])}: {_list_pdf_pages(summary[kind])}")
    print(f"  see {summary_file}")
    return 3 if summary["missing"] else 0


def _review_book(args: argparse.Namespace) -> int:
    _share_threads(args.workers)  # before numpy is imported
    from cassiodorus.offline.page_review.book_review import review_book
    from cassiodorus.offline.page_review.fault_issues import publish_issues
    from cassiodorus.offline.page_review.visual_reviewer import DEFAULT_MODEL, VisualReviewer

    work_folder = Path(args.work)
    if not (work_folder / "out" / "latex" / "book.pdf").exists():
        print(f"cassiodorus: no finished PDF in {work_folder}: run `cassiodorus typeset` first", file=sys.stderr)
        return 2
    if not (args.rank_only or args.public_domain):
        print("cassiodorus: review sends pages to an outside service: state that the book is in the public domain with "
              "--public-domain, or only rank the pages with --rank-only", file=sys.stderr)
        return 2
    out_folder = Path(args.out) if args.out else work_folder / "review"
    book_name = args.book or next((p.stem for p in work_folder.glob("source.*")), work_folder.name)
    reviewer = None if args.rank_only else VisualReviewer(out_folder / "answers", args.max_dollars,
                                                          args.model or DEFAULT_MODEL)
    review = review_book(work_folder, book_name, out_folder, reviewer, args.pages, args.random_pages, args.workers,
                         [number - 1 for number in args.only] if args.only else None)
    for choice in review.chosen:
        failure = review.failures.get(choice.page)
        faults = sum(finding.page == choice.page for finding in review.findings)
        result = failure or f"{faults} faults" if reviewer else ""
        print(f"  page {choice.page + 1:4d}  {choice.reason:22}{result}")
    if reviewer is None:
        return 0
    print(f"{len(review.reviewed_pages)} pages reviewed for ${reviewer.spent_dollars:.2f}; "
          f"drafts of {len(review.issues)} issues in {out_folder / 'issues'}")
    if args.publish:
        print("\n".join(publish_issues(review.issues, args.publish)))
    return 1 if review.failures else 0


def _add_run_log(work_folder: Path) -> None:
    """Keep the run's progress in WORK/run.log as well, whatever -v shows: a run that ends early (killed, or
    stopped for memory) leaves its last steps there. Runs add to the file."""
    work_folder.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(work_folder / "run.log", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))  # with the date: a run can take days
    package_logger = logging.getLogger("cassiodorus")
    package_logger.addHandler(handler)
    package_logger.setLevel(min(package_logger.level, logging.INFO))


def _describe_missing_ink(work_folder: Path) -> str:
    """What the last check found missing, by the run's report; "" when nothing is."""
    report_path = work_folder / "out" / "report" / "report.json"
    ink_report = json.loads(report_path.read_text()).get("ink") if report_path.exists() else None
    if not ink_report or ink_report["complete"]:
        return ""
    return (
        f"ink of the scan is missing from the finished book on {len(ink_report['missing'])} of {ink_report['pages']} "
        f"pages ({_list_pdf_pages(ink_report['missing'])}); see {report_path}"
    )


def _list_pdf_pages(rows: list[dict]) -> str:
    """The first pages of a report's list, by their numbers in the finished PDF: reports count pages from 0."""
    pages = [str(row["page"] + 1) for row in rows]
    return (", ".join(pages[:MAX_LISTED_PAGES]) + (", ..." if pages[MAX_LISTED_PAGES:] else "")
            + " (pages of the PDF)" * bool(pages))


def _run_benchmark(args: argparse.Namespace) -> int:
    _share_threads(args.workers)  # before numpy is imported
    # imports the tool adapters; keep plain commands fast
    from cassiodorus.offline.evaluation.benchmark import run_benchmark

    if args.first and (not args.same_as or args.same_as == args.name):
        print("cassiodorus: bench --from needs --same-as RUN, another run to take the earlier stages from",
              file=sys.stderr)
        return 2
    options = dict(kv.split("=", 1) for kv in args.set)
    strata = set(args.strata.split(",")) if args.strata else None
    same_as = Path(args.runs) / args.same_as if args.same_as else None
    print(run_benchmark(Path(args.corpus), Path(args.runs) / args.name, args.split, strata, args.books, args.pages,
                        args.workers, options, same_as, args.list, args.first, args.typeset))
    return 0


def _cut_training_lines(args: argparse.Namespace) -> int:
    _share_threads(args.workers)  # before numpy is imported
    from cassiodorus.offline.training.training_lines import build_lines

    options = dict(kv.split("=", 1) for kv in args.set)
    strata = set(args.strata.split(",")) if args.strata else None
    print(build_lines(Path(args.corpus), Path(args.out), "train", strata, args.pages, args.workers, options))
    return 0


def _train_tesseract(args: argparse.Namespace) -> int:
    from cassiodorus.offline.training.train_tesseract import train

    model = train([Path(p) for p in args.lines.split(",")], Path(args.base), args.name, Path(args.models),
                  args.iterations, args.workers, args.learning_rate, args.typeface, args.max_cer, args.per_book,
                  args.extend)
    print(f"wrote {model}; use it with: cassiodorus bench --set tessdata={args.models} ...")
    return 0


def _pack_models(args: argparse.Namespace) -> int:
    from cassiodorus.offline.release.pack_models import pack_release

    release_folder = pack_release(args.tag, Path(args.out or f"dist/{args.tag}"))
    print(
        f"wrote {release_folder} and the manifest (src/cassiodorus/offline/release/manifest.json); then:\n"
        f"  gh release create {args.tag} {release_folder}/* --title 'Fine-tuned models ({args.tag})' "
        f"--notes-file {release_folder}/release-notes.md"
    )
    return 0


def _fetch_models(_args: argparse.Namespace) -> int:
    from cassiodorus.offline.release.fetch_models import fetch_models

    for line in fetch_models():
        print(line)
    return 0


def _list_profiles(_args: argparse.Namespace) -> int:
    for profile in PROFILES.values():
        kinds = ", ".join(sorted(k.value for k in profile.allowed))
        print(f"{profile.name:12} backends: {kinds}; escalate below {profile.escalate_below}, image fallback below "
              f"{profile.fallback_below}, font loop up to {profile.max_font_iterations} passes")
    return 0


def _configure_logging(verbosity: int) -> None:
    """Warnings only by default; -v: progress (stages, pages, the book probe); -vv: every tool call and flag."""
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, datefmt="%H:%M:%S")
    for handler in logging.getLogger().handlers:
        handler.setLevel(level)
    logging.getLogger("cassiodorus").setLevel(level)


def _share_threads(workers: int) -> None:
    """Each worker process gets its share of the CPUs for numerical and OpenMP threads; otherwise every
    worker's maths uses all of them and the machine is oversubscribed. Set before any pool starts."""
    threads_per_worker = str(max(1, _count_usable_cpus() // max(1, workers)))
    for variable in THREAD_COUNT_VARIABLES:
        os.environ.setdefault(variable, threads_per_worker)


def _count_usable_cpus() -> int:
    """CPUs this process may use (fewer than the machine's when pinned with taskset)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)


def _learn_confusions(args: argparse.Namespace) -> int:
    from cassiodorus.offline.training.count_confusions import learn_confusions

    print(learn_confusions(Path(args.runs) / args.run, Path(args.corpus), Path(args.out)))
    return 0


def _compare_runs(args: argparse.Namespace) -> int:
    from cassiodorus.offline.evaluation.benchmark import compare_runs

    print(compare_runs(Path(args.runs) / args.a, Path(args.runs) / args.b))
    return 0


def _list_stages(_args: argparse.Namespace) -> int:
    for s in STAGES:
        print(f"{s.number} {s.name} (v{s.version}): {s.__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
