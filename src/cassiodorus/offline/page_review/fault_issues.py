"""Faults found in a review, written as GitHub issues: one for each kind of fault in a book, not one a page.

An issue holds page numbers and short quotations, never pictures of pages. Each carries a hidden line that names its
book and kind of fault: while an issue with that line is open, a later review adds the pages that are new to it as a
comment instead of opening another. Issues are written with the `gh` program, as whoever is logged in to it."""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .visual_reviewer import FaultKind, Finding

MIN_REPORTED_SEVERITY = 2  # faults that are hardly seen are counted, not reported
MIN_REPORTED_CONFIDENCE = 0.8
MAX_LISTED_FAULTS = 20  # in one issue
MAX_QUOTED_CHARACTERS = 80
ISSUE_LABEL = "page-review"
LABEL_DESCRIPTION = "Found by comparing finished pages with their scans"
MAX_SEARCHED_ISSUES = 500

TITLES = {
    FaultKind.TEXT_MISSING: "text of the scan is missing from the finished page",
    FaultKind.TEXT_ADDED: "text stands on the page twice, or was never printed",
    FaultKind.TEXT_MISREAD: "misread text",
    FaultKind.TEXT_OVERLAPPING: "lines or words stand over each other",
    FaultKind.TEXT_MISPLACED: "text is off its place",
    FaultKind.WRONG_TYPEFACE: "text in the wrong typeface or style",
    FaultKind.WRONG_SIZE: "text in the wrong size",
    FaultKind.MALFORMED_LETTERS: "badly formed letters",
    FaultKind.WRONG_COLOR: "print in the wrong color",
    FaultKind.BROKEN_TABLE: "broken tables",
    FaultKind.BROKEN_PICTURE: "broken pictures or ornaments",
    FaultKind.BROKEN_RULE: "broken or missing rules",
    FaultKind.OTHER: "other faults of the finished page",
}
Runner = Callable[[Sequence[str]], str]  # runs a program and gives its output


@dataclass(frozen=True)
class FaultIssue:
    kind: FaultKind
    title: str
    body: str
    marker: str  # the hidden line that names book and kind
    pages: tuple[int, ...]  # numbers in the PDF, from 1


def write_issues(book_name: str, findings: list[Finding], reviewed_pages: int) -> list[FaultIssue]:
    """An issue for each kind of fault that is worth one, the kind on most pages first."""
    findings_by_kind = defaultdict(list)
    for finding in findings:
        if finding.severity >= MIN_REPORTED_SEVERITY and finding.confidence >= MIN_REPORTED_CONFIDENCE:
            findings_by_kind[finding.kind].append(finding)
    issues = [_write_issue(book_name, kind, rows, reviewed_pages) for kind, rows in findings_by_kind.items()]
    return sorted(issues, key=lambda issue: (-len(issue.pages), issue.kind))


def publish_issues(issues: list[FaultIssue], repository: str, run: Runner | None = None) -> list[str]:
    """Opens each issue, or adds its new pages to the open one of its kind; what was done, a line for each."""
    run = run or _run_program
    open_issues = json.loads(run(["gh", "issue", "list", "--repo", repository, "--state", "open", "--limit",
                                  str(MAX_SEARCHED_ISSUES), "--json", "number,body,comments"]))
    run(["gh", "label", "create", ISSUE_LABEL, "--repo", repository, "--description", LABEL_DESCRIPTION, "--force"])
    done = []
    for issue in issues:
        known = next((row for row in open_issues if issue.marker in row["body"]), None)
        if known is None:
            url = run(["gh", "issue", "create", "--repo", repository, "--title", issue.title, "--body", issue.body,
                       "--label", ISSUE_LABEL])
            done.append(f"opened {url.strip()}: {issue.title}")
            continue
        texts = [known["body"], *(comment["body"] for comment in known["comments"])]
        known_pages = {int(number) for text in texts for number in re.findall(r"^\| (\d+) \|", text, re.M)}
        new_pages = [page for page in issue.pages if page not in known_pages]
        if new_pages:
            run(["gh", "issue", "comment", str(known["number"]), "--repo", repository, "--body",
                 "Seen again in a later review.\n\n" + _keep_pages(issue.body, set(new_pages))])
        done.append(f"#{known['number']} is open already: " + (f"pages {_list_numbers(new_pages)} added" if new_pages
                                                               else "nothing new"))
    return done


def _write_issue(book_name: str, kind: FaultKind, findings: list[Finding], reviewed_pages: int) -> FaultIssue:
    findings = sorted(findings, key=lambda finding: (-finding.severity, -finding.confidence, finding.page))
    pages = tuple(sorted({finding.page + 1 for finding in findings}))
    marker = f"<!-- cassiodorus page review: {re.sub(r'[^a-z0-9]+', '-', book_name.lower()).strip('-')} / {kind} -->"
    rows = [f"| {finding.page + 1} | {_escape(finding.description)} | {_quote(finding.in_scan)} | "
            f"{_quote(finding.in_finished_page)} |" for finding in findings[:MAX_LISTED_FAULTS]]
    unlisted = len(findings) - len(rows)
    body = "\n".join([
        f"Finished pages of *{_escape(book_name)}* were compared with their scans, and {len(pages)} of the "
        f"{reviewed_pages} looked at show this. Most of these pages were chosen because something about them measured "
        "badly, so the share says nothing about the whole book.", "",
        "| PDF page | Fault | In the scan | In the finished page |", "| --- | --- | --- | --- |", *rows, "",
        *([f"{unlisted} more are not listed.", ""] if unlisted else []),
        "Found by `cassiodorus review`, whose vision model can be wrong: look at a page before working on it.", "",
        marker])
    return FaultIssue(kind, f"{book_name}: {TITLES[kind]}", body, marker, pages)


def _keep_pages(body: str, pages: set[int]) -> str:
    """The issue's table with the rows of these pages alone."""
    rows = [line for line in body.splitlines() if line.startswith("|")]
    return "\n".join(rows[:2] + [row for row in rows[2:] if int(row.split("|")[1]) in pages])


def _quote(text: str) -> str:
    """The text as code, so that nothing in it is read as a link, a mention or a table's border."""
    text = " ".join(text.replace("`", "'").replace("|", "¦").split())
    if len(text) > MAX_QUOTED_CHARACTERS:
        text = text[:MAX_QUOTED_CHARACTERS].rstrip() + "…"
    return f"`{text}`" if text else ""


def _escape(text: str) -> str:
    """Plain words for a table: no mentions, references, links or HTML."""
    return re.sub(r"([\\`*_\[\]<>])", r"\\\1", " ".join(text.replace("|", "¦").split())).replace("@", "@\u200b") \
        .replace("#", "#\u200b").replace("://", ":\u200b//")


def _list_numbers(numbers: list[int]) -> str:
    return ", ".join(map(str, numbers))


def _run_program(command: Sequence[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:3])} failed: {completed.stderr.strip()[:300]}")
    return completed.stdout
