"""Command line: `clear-eyes run BOOK.pdf --work DIR [--profile local] [--from N] [--to N]`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PROFILES, get_profile
from .pipeline import run_pipeline
from .stages import STAGES
from .tools import default_toolkit


def _cmd_run(args: argparse.Namespace) -> int:
    if not Path(args.pdf).is_file():
        print(f"clear-eyes: no such PDF: {args.pdf}", file=sys.stderr)
        return 2
    outcomes = run_pipeline(Path(args.pdf), Path(args.work), get_profile(args.profile), default_toolkit(),
                            first=args.first, last=args.last, force=args.force)
    for o in outcomes:
        print(f"{o.number} {o.name:11} {o.status}{': ' + o.detail if o.detail else ''}")
    return 1 if any(o.status == "blocked" for o in outcomes) else 0


def _cmd_stages(_args: argparse.Namespace) -> int:
    for s in STAGES:
        print(f"{s.number} {s.name} (v{s.version})")
    return 0


def _cmd_profiles(_args: argparse.Namespace) -> int:
    for p in PROFILES.values():
        kinds = ", ".join(sorted(k.value for k in p.allowed))
        print(f"{p.name:12} backends: {kinds}; escalate below {p.escalate_below}, image fallback below "
              f"{p.fallback_below}, font loop up to {p.max_font_iterations} passes")
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="clear-eyes")
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="convert one PDF")
    run.add_argument("pdf")
    run.add_argument("--work", required=True, help="working directory for this book")
    run.add_argument("--profile", default="local", choices=sorted(PROFILES))
    run.add_argument("--from", dest="first", type=int, default=0)
    run.add_argument("--to", dest="last", type=int, default=len(STAGES) - 1)
    run.add_argument("--force", action="store_true", help="re-run stages even when cached")
    run.set_defaults(func=_cmd_run)
    sub.add_parser("stages", help="list the stages").set_defaults(func=_cmd_stages)
    sub.add_parser("profiles", help="list the run profiles").set_defaults(func=_cmd_profiles)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
