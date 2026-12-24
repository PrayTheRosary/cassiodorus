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

from cassiodorus.shared.core.config import PROFILES, get_profile
from cassiodorus.shared.core.memguard import guard_memory
from cassiodorus.shared.core.settings import settings
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.pipeline import STAGES, run_pipeline
from cassiodorus.tools import default_toolkit, open_resources


log = logging.getLogger("cassiodorus.cli")
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _cpus() -> int:
    """CPUs this process may use (fewer than the machine's when pinned with taskset)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)


def _share_threads(workers: int) -> None:
    """Each worker process gets its share of the CPUs for numerical and OpenMP threads; otherwise every
    worker's maths uses all of them and the machine is oversubscribed. Set before any pool starts."""
    share = str(max(1, _cpus() // max(1, workers)))
    for var in THREAD_VARS:
        os.environ.setdefault(var, share)


def _logging(verbosity: int) -> None:
    """Warnings only by default; -v: progress (stages, pages, the book probe); -vv: every tool call and flag."""
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, datefmt="%H:%M:%S")
    for handler in logging.getLogger().handlers:
        handler.setLevel(level)
    logging.getLogger("cassiodorus").setLevel(level)


def _log_to(work: Path) -> None:
    """Keep the run's progress in WORK/run.log as well, whatever -v shows: a run that ends early (killed, or
    stopped for memory) leaves its last steps there. Runs add to the file."""
    work.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(work / "run.log", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))  # with the date: a run can take days
    ours = logging.getLogger("cassiodorus")
    ours.addHandler(handler)
    ours.setLevel(min(ours.level, logging.INFO))


def _missing_ink(work: Path) -> str:
    """What the last check found missing, by the run's report; "" when nothing is."""
    path = work / "out" / "report" / "report.json"
    ink = json.loads(path.read_text()).get("ink") if path.exists() else None
    if not ink or ink["complete"]:
        return ""
    pages = [m["page"] for m in ink["missing"]]
    return (f"ink of the scan is missing from the finished book on {len(pages)} of {ink['pages']} pages "
            f"({', '.join(map(str, pages[:10]))}{', ...' if len(pages) > 10 else ''}); see {path}")


def _cmd_run(args: argparse.Namespace) -> int:
    if not Path(args.source).exists():
        print(f"cassiodorus: no such source: {args.source}", file=sys.stderr)
        return 2
    options = dict(kv.split("=", 1) for kv in args.set)
    try:
        settings(options)
    except ValueError as e:
        print(f"cassiodorus: {e}", file=sys.stderr)
        return 2
    if args.keep == "outputs" and (refusal := Workspace(Path(args.work)).keep_refusal(Path(args.source))):
        print(f"cassiodorus: --keep outputs refused: {refusal}", file=sys.stderr)
        return 2
    _log_to(Path(args.work))
    log.info("run started: stages %d-%d, settings %s", args.first, args.last, options or "default")
    try:
        with open_resources() as resources:
            outcomes = run_pipeline(Path(args.source), Path(args.work), get_profile(args.profile),
                                    default_toolkit(resources, **options), first=args.first, last=args.last,
                                    force=args.force, workers=args.workers)
    except BaseException as e:  # Ctrl-C too: the log says how the run ended
        log.info("run ended: %s: %s", type(e).__name__, e)
        raise
    log.info("run finished: %s", ", ".join(f"{o.name} {o.status}" for o in outcomes))
    for o in outcomes:
        print(f"{o.number} {o.name:11} {o.status}{': ' + o.detail if o.detail else ''}")
    if any(o.status == "blocked" for o in outcomes):
        return 1
    missing = _missing_ink(Path(args.work)) if outcomes and outcomes[-1].name == "emit" else ""
    if args.keep == "outputs" and args.last == len(STAGES) - 1:
        Workspace(Path(args.work)).keep_outputs(Path(args.source))
    if missing:
        print(f"cassiodorus: {missing}", file=sys.stderr)
        return 3
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    from cassiodorus.batch import run_batch

    if not Path(args.folder).is_dir():
        print(f"cassiodorus: no such folder: {args.folder}", file=sys.stderr)
        return 2
    try:
        settings(dict(kv.split("=", 1) for kv in args.set))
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


def _cmd_bench(args: argparse.Namespace) -> int:
    _share_threads(args.workers)  # before numpy is imported
    from cassiodorus.offline.evaluation.bench import run_bench  # imports the tool adapters; keep plain commands fast

    if args.first and (not args.same_as or args.same_as == args.name):
        print("cassiodorus: bench --from needs --same-as RUN, another run to take the earlier stages from",
              file=sys.stderr)
        return 2
    options = dict(kv.split("=", 1) for kv in args.set)
    strata = set(args.strata.split(",")) if args.strata else None
    same_as = Path(args.runs) / args.same_as if args.same_as else None
    print(run_bench(Path(args.corpus), Path(args.runs) / args.name, args.split, strata, args.books, args.pages,
                    args.workers, options, same_as, args.list, args.first, args.typeset))
    return 0


def _cmd_lines(args: argparse.Namespace) -> int:
    _share_threads(args.workers)  # before numpy is imported
    from cassiodorus.offline.training.lines import build_lines

    options = dict(kv.split("=", 1) for kv in args.set)
    strata = set(args.strata.split(",")) if args.strata else None
    print(build_lines(Path(args.corpus), Path(args.out), "train", strata, args.pages, args.workers, options))
    return 0


def _cmd_confusions(args: argparse.Namespace) -> int:
    from cassiodorus.offline.training.confusions import learn

    print(learn(Path(args.runs) / args.run, Path(args.corpus), Path(args.out)))
    return 0


def _cmd_train_tess(args: argparse.Namespace) -> int:
    from cassiodorus.offline.training.tesseract_train import train

    model = train([Path(p) for p in args.lines.split(",")], Path(args.base), args.name, Path(args.models),
                  args.iterations, args.workers, args.learning_rate, args.typeface, args.max_cer, args.per_book,
                  args.extend)
    print(f"wrote {model}; use it with: cassiodorus bench --set tessdata={args.models} ...")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from cassiodorus.offline.evaluation.bench import compare_runs

    print(compare_runs(Path(args.runs) / args.a, Path(args.runs) / args.b))
    return 0


def _cmd_pack_models(args: argparse.Namespace) -> int:
    from cassiodorus.offline.release.pack import pack_release

    out = pack_release(args.tag, Path(args.out or f"dist/{args.tag}"))
    print(f"wrote {out} and the manifest (src/cassiodorus/offline/release/manifest.json); then:\n"
          f"  gh release create {args.tag} {out}/* --title 'Fine-tuned models ({args.tag})' --notes-file {out}/release-notes.md")
    return 0


def _cmd_fetch_models(_args: argparse.Namespace) -> int:
    from cassiodorus.offline.release.fetch import fetch_models

    for line in fetch_models():
        print(line)
    return 0


def _cmd_stages(_args: argparse.Namespace) -> int:
    for s in STAGES:
        print(f"{s.number} {s.name} (v{s.version}): {s.__name__}")
    return 0


def _cmd_profiles(_args: argparse.Namespace) -> int:
    for p in PROFILES.values():
        kinds = ", ".join(sorted(k.value for k in p.allowed))
        print(f"{p.name:12} backends: {kinds}; escalate below {p.escalate_below}, image fallback below "
              f"{p.fallback_below}, font loop up to {p.max_font_iterations} passes")
    return 0


SET_HELP = "a setting, section.key=value (core/settings.py), e.g. preprocess.min_rotation=0.15"


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v: progress of stages and pages; -vv: also every tool call and flag")
    ap = argparse.ArgumentParser(prog="cassiodorus")
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name: str, **kw) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], **kw)  # every command takes -v

    run = add("run", help="convert one book")
    run.add_argument("source", help="a PDF, a DjVu file, or a folder of page images")
    run.add_argument("--work", required=True, help="working directory for this book")
    run.add_argument("--profile", default="local", choices=sorted(PROFILES))
    run.add_argument("--from", dest="first", type=int, default=0)
    run.add_argument("--to", dest="last", type=int, default=len(STAGES) - 1)
    run.add_argument("--force", action="store_true", help="re-run stages even when cached")
    run.add_argument("--workers", type=int, default=max(1, _cpus() - 2),
                     help="pages read at once (default: the CPUs this process may use, less two)")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    run.add_argument("--keep", default="all", choices=["all", "outputs"],
                     help="outputs: once the book is done, delete the page images, stage results and caches that "
                          "the files in out/ do not name (the book cannot be resumed)")
    run.set_defaults(func=_cmd_run)
    batch = add("batch", help="convert every book under a folder, each in its own process")
    batch.add_argument("folder", help="searched for PDF and DjVu files and folders of page images")
    batch.add_argument("--out", required=True, help="results.jsonl and one work folder per book go here")
    batch.add_argument("--workers", type=int, default=max(1, _cpus() - 2), help="pages read at once within a book")
    batch.add_argument("--timeout", type=float, default=86400,
                       help="seconds after which a book is stopped (default: one day)")
    batch.add_argument("--keep", default="outputs", choices=["all", "outputs"],
                       help="what a finished book's work folder keeps (default: its outputs only)")
    batch.add_argument("--limit", type=int, default=0, help="at most this many books this time (0 = all)")
    batch.add_argument("--retry", action="store_true",
                       help="also run the books again that failed, were blocked, ran out of memory or time")
    batch.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    batch.set_defaults(func=_cmd_batch)
    bench = add("bench", help="score the pipeline on gold pages of corpus books")
    bench.add_argument("--name", required=True, help="run name: results go to RUNS/NAME")
    bench.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    bench.add_argument("--strata", default="", help="comma-separated strata (default: all)")
    bench.add_argument("--books", type=int, default=0, help="at most this many books (0 = all)")
    bench.add_argument("--pages", type=int, default=12, help="gold pages per book")
    bench.add_argument("--workers", type=int, default=max(1, _cpus() - 2))
    bench.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    bench.add_argument("--same-as", default="", help="score exactly the books of this earlier run")
    bench.add_argument("--from", dest="first", type=int, default=0, metavar="N",
                       help="run only stages N and later, on copies of the --same-as run's work folders")
    bench.add_argument("--typeset", action="store_true",
                       help="also typeset the pages (stages 6-7, LuaLaTeX) and hold their words against the "
                            "scan, which measures the rebuilt fonts and the setting")
    bench.add_argument("--corpus", default="corpus")
    bench.add_argument("--list", default="milestone1.csv",
                       help="book list in the corpus folder, e.g. samples-latin.csv (default: milestone1.csv)")
    bench.add_argument("--runs", default="runs/bench")
    bench.set_defaults(func=_cmd_bench)
    lines = add("lines", help="cut training lines (image + gold text) from train-split books (DTA, Wikisource)")
    lines.add_argument("--out", required=True)
    lines.add_argument("--strata", default="")
    lines.add_argument("--pages", type=int, default=40, help="pages per book")
    lines.add_argument("--workers", type=int, default=max(1, _cpus() - 2))
    lines.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    lines.add_argument("--corpus", default="corpus")
    lines.set_defaults(func=_cmd_lines)
    conf = add("confusions", help="learn which letters are read for which others from a bench run of train books "
                                  "(the word check's table)")
    conf.add_argument("run", help="the run's name, scored with bench --split train")
    conf.add_argument("--out", default="src/cassiodorus/stages/typography/confusions.py")
    conf.add_argument("--runs", default="runs/bench")
    conf.add_argument("--corpus", default="corpus")
    conf.set_defaults(func=_cmd_confusions)
    tt = add("train-tess", help="fine-tune a Tesseract model on line pairs from `lines`")
    tt.add_argument("--lines", required=True, help="output folders of `cassiodorus lines`, comma-separated")
    tt.add_argument("--max-cer", type=float, default=0.25, help="leave out lines whose OCR and gold disagree more")
    tt.add_argument("--per-book", type=int, default=0, help="at most this many lines from one book (0 = all)")
    tt.add_argument("--extend", type=int, default=0, metavar="N",
                    help="add characters the base model lacks that occur at least N times in the gold")
    tt.add_argument("--base", required=True, help="float base model, e.g. models/tessdata_best/Fraktur.traineddata")
    tt.add_argument("--name", required=True, help="name of the new model")
    tt.add_argument("--models", default="models/tessdata_mixed", help="folder the new model is written to")
    tt.add_argument("--iterations", type=int, default=10000)
    tt.add_argument("--learning-rate", type=float, default=0.0001)
    tt.add_argument("--typeface", default="", help="only lines from books of this typeface (Fraktur, Antiqua; !Fraktur = all others)")
    tt.add_argument("--workers", type=int, default=max(1, _cpus() - 2))
    tt.set_defaults(func=_cmd_train_tess)
    cmp_ = add("compare", help="compare two bench runs per book on the pages both scored")
    cmp_.add_argument("a")
    cmp_.add_argument("b")
    cmp_.add_argument("--runs", default="runs/bench")
    cmp_.set_defaults(func=_cmd_compare)
    pack = add("pack-models", help="build a release folder of our fine-tuned models and rewrite the manifest")
    pack.add_argument("--tag", required=True, help="release tag, e.g. models-v1")
    pack.add_argument("--out", default="", help="folder to write (default: dist/TAG)")
    pack.set_defaults(func=_cmd_pack_models)
    add("fetch-models", help="download our fine-tuned models and the tessdata_best ones; set up models/")\
        .set_defaults(func=_cmd_fetch_models)
    add("stages", help="list the stages").set_defaults(func=_cmd_stages)
    add("profiles", help="list the run profiles").set_defaults(func=_cmd_profiles)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _logging(args.verbose)
    if args.command != "batch":  # its books are guarded, each in its own process: low memory costs one book
        guard_memory()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
