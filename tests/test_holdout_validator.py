"""Tests for skills/holdout-research/scripts/validate_candidates.py."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

VALIDATOR_PATH = Path(__file__).resolve().parents[1] / "skills" / "holdout-research" / "scripts" / "validate_candidates.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_candidates", VALIDATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


def _write_csv(path: Path, header: tuple[str, ...], rows: list[list[str]]) -> None:
    lines = [",".join(header), *(",".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _row(
    *,
    role: str = "core",
    stratum: str = "la",
    split: str = "test",
    source: str = "archive.org",
    tier: str = "",
    year: str = "1888",
    language: str = "la",
    script: str = "Latn",
    typeface: str = "Antiqua",
    title: str = "Breviarium Romanum",
    author: str = "",
    pages: str = "966",
    bytes_size: str = "",
    fmt: str = "pdf",
    url: str = "https://archive.org/details/example-breviarium-1888",
    scan_url: str = "",
    notes: str = "MRC layered PDF with red rubrics",
) -> list[str]:
    return [role, stratum, split, source, tier, year, language, script, typeface,
            title, author, pages, bytes_size, fmt, url, scan_url, notes]


class ValidateCandidatesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        _write_csv(
            self.corpus / "milestone1.csv",
            validator.EXPECTED_COLUMNS,
            [_row(title="Existing Book", year="1890", url="https://example.org/existing-book")],
        )
        _write_csv(
            self.corpus / "excluded.csv",
            ("url", "reason"),
            [["https://example.org/excluded-book", "modern reprint"]],
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_valid_candidate_passes(self) -> None:
        path = self.root / "candidates.csv"
        _write_csv(path, validator.EXPECTED_COLUMNS, [_row()])
        report = validator.validate_candidates(path, self.corpus)
        self.assertTrue(report.is_valid, report.errors)
        self.assertEqual(report.row_count, 1)
        self.assertEqual(report.warnings, [])

    def test_rejects_post_1930_year(self) -> None:
        path = self.root / "candidates.csv"
        _write_csv(path, validator.EXPECTED_COLUMNS, [_row(year="1931")])
        report = validator.validate_candidates(path, self.corpus)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("1931" in error for error in report.errors))

    def test_rejects_corpus_and_excluded_duplicates(self) -> None:
        path = self.root / "candidates.csv"
        _write_csv(
            path,
            validator.EXPECTED_COLUMNS,
            [
                _row(title="Different Title", url="https://example.org/existing-book/"),
                _row(title="Existing Book", year="1890", url="https://example.org/other-url"),
                _row(title="Excluded Entry", url="https://example.org/excluded-book"),
            ],
        )
        report = validator.validate_candidates(path, self.corpus)
        self.assertFalse(report.is_valid)
        self.assertEqual(len(report.errors), 3)

    def test_rejects_internal_duplicates_and_bad_url(self) -> None:
        path = self.root / "candidates.csv"
        _write_csv(
            path,
            validator.EXPECTED_COLUMNS,
            [
                _row(title="Book One", url="https://archive.org/details/book-one"),
                _row(title="Book One", url="https://archive.org/details/book-one?foo=bar"),
                _row(title="Bad URL", url="not-a-url"),
            ],
        )
        report = validator.validate_candidates(path, self.corpus)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("duplicate url" in error for error in report.errors))
        self.assertTrue(any("duplicate title/year" in error for error in report.errors))
        self.assertTrue(any("invalid url" in error for error in report.errors))

    def test_rejects_header_mismatch(self) -> None:
        path = self.root / "candidates.csv"
        _write_csv(path, ("title", "url"), [["Book", "https://example.org/book"]])
        report = validator.validate_candidates(path, self.corpus)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("header mismatch" in error for error in report.errors))

    def test_warns_when_split_is_not_test(self) -> None:
        path = self.root / "candidates.csv"
        _write_csv(path, validator.EXPECTED_COLUMNS, [_row(split="dev", notes="")])
        report = validator.validate_candidates(path, self.corpus)
        self.assertTrue(report.is_valid)
        self.assertEqual(len(report.warnings), 2)


if __name__ == "__main__":
    unittest.main()
