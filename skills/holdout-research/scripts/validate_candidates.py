"""Validate a holdout-book candidate CSV against the corpus schema and anti-duplicate rules.

Uses only the Python standard library. Never modifies the candidate file or corpus directory.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

EXPECTED_COLUMNS = (
    "role",
    "stratum",
    "split",
    "source",
    "tier",
    "year",
    "language",
    "script",
    "typeface",
    "title",
    "author",
    "pages",
    "bytes",
    "format",
    "url",
    "scan_url",
    "notes",
)
REQUIRED_FIELDS = ("role", "stratum", "split", "source", "year", "language", "script", "title", "format", "url")
ALLOWED_ROLES = {"core", "design-check"}
ALLOWED_TIERS = {"", "gold", "gold-B"}
MAX_PUBLIC_DOMAIN_YEAR = 1930
CORPUS_BOOK_LISTS = ("milestone1.csv", "variety.csv", "samples-latin.csv", "stress.csv")
EXCLUDED_LIST = "excluded.csv"


@dataclass
class ValidationReport:
    row_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    by_source: Counter[str] = field(default_factory=Counter)
    by_format: Counter[str] = field(default_factory=Counter)
    by_language: Counter[str] = field(default_factory=Counter)
    by_tier: Counter[str] = field(default_factory=Counter)

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_candidates(candidates_path: Path, corpus_dir: Path) -> ValidationReport:
    """Validate `candidates_path` against schema, public-domain year, URL, and `corpus_dir` duplicates."""
    report = ValidationReport()
    existing_urls, existing_titles, excluded_urls = _load_existing_corpus(corpus_dir)
    seen_urls: set[str] = set()
    seen_titles: set[tuple[str, str]] = set()

    with candidates_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if header != EXPECTED_COLUMNS:
            report.errors.append(
                f"header mismatch: expected {list(EXPECTED_COLUMNS)}, got {list(header)}"
            )
            return report

        for row_number, row in enumerate(reader, start=2):
            report.row_count += 1
            _validate_row(row_number, row, existing_urls, existing_titles, excluded_urls,
                          seen_urls, seen_titles, report)

    if report.row_count == 0:
        report.errors.append("candidate CSV contains no data rows")
    return report


def format_report(report: ValidationReport) -> str:
    """Render a short human-readable summary of validation results and batch diversity."""
    status = "PASS" if report.is_valid else "FAIL"
    lines = [
        f"{status}: {report.row_count} candidate row(s), "
        f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)",
    ]
    if report.row_count:
        lines += [
            f"  sources:   {_format_counts(report.by_source)}",
            f"  formats:   {_format_counts(report.by_format)}",
            f"  languages: {_format_counts(report.by_language)}",
            f"  tiers:     {_format_counts(report.by_tier)}",
        ]
    lines.extend(f"  ERROR: {message}" for message in report.errors)
    lines.extend(f"  WARN:  {message}" for message in report.warnings)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a holdout candidate CSV against corpus/*.csv.")
    parser.add_argument("candidates", type=Path, help="Path to candidates-YYYY-MM-DD.csv")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"), help="Path to cassiodorus corpus/ directory")
    args = parser.parse_args(argv)

    if not args.candidates.is_file():
        print(f"ERROR: candidate file not found: {args.candidates}", file=sys.stderr)
        return 2
    if not args.corpus.is_dir():
        print(f"ERROR: corpus directory not found: {args.corpus}", file=sys.stderr)
        return 2

    report = validate_candidates(args.candidates, args.corpus)
    print(format_report(report))
    return 0 if report.is_valid else 1


def _validate_row(
    row_number: int,
    row: dict[str, str | None],
    existing_urls: set[str],
    existing_titles: set[tuple[str, str]],
    excluded_urls: set[str],
    seen_urls: set[str],
    seen_titles: set[tuple[str, str]],
    report: ValidationReport,
) -> None:
    if None in row or any(value is None for value in row.values()):
        report.errors.append(f"row {row_number}: wrong number of columns")
        return

    cleaned = {key: (value or "").strip() for key, value in row.items()}
    missing = [name for name in REQUIRED_FIELDS if not cleaned[name]]
    if missing:
        report.errors.append(f"row {row_number}: missing required field(s): {', '.join(missing)}")

    role = cleaned["role"]
    if role and role not in ALLOWED_ROLES:
        report.errors.append(f"row {row_number}: invalid role {role!r} (expected one of {sorted(ALLOWED_ROLES)})")

    tier = cleaned["tier"]
    if tier not in ALLOWED_TIERS:
        report.errors.append(
            f"row {row_number}: invalid tier {tier!r} (expected '', 'gold', or 'gold-B')"
        )

    split = cleaned["split"]
    if split and split != "test":
        report.warnings.append(f"row {row_number}: split is {split!r}; holdout candidates normally use 'test'")

    year_text = cleaned["year"]
    if year_text:
        if not year_text.isdigit():
            report.errors.append(f"row {row_number}: non-numeric year {year_text!r}")
        elif int(year_text) > MAX_PUBLIC_DOMAIN_YEAR:
            report.errors.append(
                f"row {row_number}: year {year_text} exceeds US public-domain cutoff {MAX_PUBLIC_DOMAIN_YEAR}"
            )

    for url_field in ("url", "scan_url"):
        raw_url = cleaned[url_field]
        if not raw_url:
            continue
        if not _is_http_url(raw_url):
            report.errors.append(f"row {row_number}: invalid {url_field} {raw_url!r}")
            continue
        normalized_url = _normalize_url(raw_url)
        if normalized_url in excluded_urls:
            report.errors.append(f"row {row_number}: {url_field} is listed in corpus/{EXCLUDED_LIST}: {raw_url}")
        elif normalized_url in existing_urls:
            report.errors.append(f"row {row_number}: {url_field} duplicates existing corpus entry: {raw_url}")
        elif normalized_url in seen_urls:
            report.errors.append(f"row {row_number}: duplicate {url_field} within candidate CSV: {raw_url}")
        seen_urls.add(normalized_url)

    title_key = (_normalize_title(cleaned["title"]), year_text)
    if title_key[0] and year_text:
        if title_key in existing_titles:
            report.errors.append(f"row {row_number}: title/year duplicates existing corpus entry: {cleaned['title']!r} ({year_text})")
        elif title_key in seen_titles:
            report.errors.append(f"row {row_number}: duplicate title/year within candidate CSV: {cleaned['title']!r} ({year_text})")
        seen_titles.add(title_key)

    if not cleaned["notes"]:
        report.warnings.append(f"row {row_number}: empty notes; describe what blind spot and source license apply")

    report.by_source[cleaned["source"] or "(blank)"] += 1
    report.by_format[cleaned["format"] or "(blank)"] += 1
    report.by_language[cleaned["language"] or "(blank)"] += 1
    report.by_tier[tier or "none"] += 1


def _load_existing_corpus(corpus_dir: Path) -> tuple[set[str], set[tuple[str, str]], set[str]]:
    existing_urls: set[str] = set()
    existing_titles: set[tuple[str, str]] = set()
    excluded_urls: set[str] = set()

    for filename in CORPUS_BOOK_LISTS:
        path = corpus_dir / filename
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                for url_field in ("url", "scan_url"):
                    value = (row.get(url_field) or "").strip()
                    if value and _is_http_url(value):
                        existing_urls.add(_normalize_url(value))
                title = _normalize_title(row.get("title") or "")
                year = (row.get("year") or "").strip()
                if title and year:
                    existing_titles.add((title, year))

    excluded_path = corpus_dir / EXCLUDED_LIST
    if excluded_path.is_file():
        with excluded_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                value = (row.get("url") or "").strip()
                if value and _is_http_url(value):
                    excluded_urls.add(_normalize_url(value))

    return existing_urls, existing_titles, excluded_urls


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _normalize_url(value: str) -> str:
    parsed = urlparse(value.strip())
    return f"{parsed.netloc.lower()}{parsed.path.rstrip('/')}"


def _normalize_title(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def _format_counts(counts: Counter[str]) -> str:
    return ", ".join(f"{key}={value}" for key, value in counts.most_common())


if __name__ == "__main__":
    raise SystemExit(main())
