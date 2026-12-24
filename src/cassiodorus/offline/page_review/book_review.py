"""The review of a finished book: rank its pages, choose some, have them compared with their scans, write up the faults.

Everything it makes goes to one folder: `pages.json` (every page with an anomaly, the worst first), `findings.json`,
`pictures/` (each reviewed page beside its scan, for people) and `issues/` (a draft for each kind of fault)."""

from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from .fault_issues import FaultIssue, write_issues
from .page_anomalies import ChosenPage, choose_pages, measure_anomalies, rank_pages
from .page_pictures import draw_finished_page, encode_for_review, find_master, place_side_by_side, read_picture
from .visual_reviewer import BudgetSpentError, Finding, VisualReviewer

log = logging.getLogger(__name__)
PAGES_ASKED_AT_ONCE = 4


@dataclass
class BookReview:
    chosen: list[ChosenPage]
    findings: list[Finding]
    reviewed_pages: list[int]
    issues: list[FaultIssue]
    failures: dict[int, str]  # page -> why it was not reviewed


def review_book(work_folder: Path, book_name: str, out_folder: Path, reviewer: VisualReviewer | None, page_count: int,
                random_count: int, workers: int = 1, only_pages: list[int] | None = None) -> BookReview:
    """Reviews `page_count` pages of a converted book, or `only_pages` (indices). Without a reviewer the pages are only
    ranked and chosen."""
    pdf = work_folder / "out" / "latex" / "book.pdf"
    book_pages = len(list((work_folder / "pages").iterdir()))
    out_folder.mkdir(parents=True, exist_ok=True)
    if only_pages is None:
        anomalies = measure_anomalies(work_folder, pdf, workers)
        ranked = rank_pages(anomalies)
        (out_folder / "pages.json").write_text(json.dumps([asdict(row) for row in ranked], indent=1))
        chosen = choose_pages(anomalies, book_pages, page_count, random_count)
        log.info("review: %d of %d pages have an anomaly (%s)", len(ranked), book_pages,
                 ", ".join(f"{kind} {len(pages)}" for kind, pages in anomalies.items()))
    else:
        chosen = [ChosenPage(page, "asked for") for page in only_pages]
    review = BookReview(chosen, [], [], [], {})
    if reviewer is None:
        return review

    def review_page(choice: ChosenPage) -> list[Finding] | str:
        try:
            return _review_page(work_folder, pdf, choice.page, out_folder, reviewer)
        except BudgetSpentError as error:
            return str(error)
        except (RuntimeError, OSError, ValueError, KeyError) as error:  # the other pages are still worth having
            return f"{type(error).__name__}: {error}"

    with ThreadPoolExecutor(PAGES_ASKED_AT_ONCE) as pool:
        for choice, result in zip(chosen, pool.map(review_page, chosen)):
            if isinstance(result, str):
                review.failures[choice.page] = result
            else:
                review.reviewed_pages.append(choice.page)
                review.findings += result
    review.issues = write_issues(book_name, review.findings, len(review.reviewed_pages))
    _write_results(review, out_folder)
    return review


def _review_page(work_folder: Path, pdf: Path, page: int, out_folder: Path, reviewer: VisualReviewer) -> list[Finding]:
    master = find_master(work_folder, page)
    if master is None:
        raise RuntimeError(f"no scan of page {page + 1}")
    scan, finished = read_picture(master), draw_finished_page(pdf, page)
    picture_folder = out_folder / "pictures"
    picture_folder.mkdir(exist_ok=True)
    cv2.imwrite(str(picture_folder / f"p{page + 1:04d}.jpg"), place_side_by_side(scan, finished))
    return reviewer.review_page(page, encode_for_review(scan), encode_for_review(finished))


def _write_results(review: BookReview, out_folder: Path) -> None:
    (out_folder / "findings.json").write_text(json.dumps(
        {"pages": [asdict(choice) for choice in review.chosen], "failures": review.failures,
         "findings": [asdict(finding) for finding in review.findings]}, indent=1, ensure_ascii=False))
    issue_folder = out_folder / "issues"
    shutil.rmtree(issue_folder, ignore_errors=True)  # drafts of kinds that are no longer found must not be published
    issue_folder.mkdir()
    for issue in review.issues:
        (issue_folder / f"{issue.kind}.md").write_text(f"# {issue.title}\n\n{issue.body}\n")
