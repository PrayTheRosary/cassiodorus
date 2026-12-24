"""The review of finished books: ranking and choosing pages, the model's budget and answers, and issues of faults."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cassiodorus import cli
from cassiodorus.offline.page_review import page_anomalies, visual_reviewer
from cassiodorus.offline.page_review.fault_issues import publish_issues, write_issues
from cassiodorus.offline.page_review.page_anomalies import (PrintedText, choose_pages, find_overlapping_words,
                                                            find_unusual_type, measure_colored_share, rank_pages,
                                                            read_pdf_text)
from cassiodorus.offline.page_review.visual_reviewer import (BudgetSpentError, FaultKind, Finding, VisualReviewer)


def _make_text(text: str, left: float, top: float, font: str = "s0 10") -> PrintedText:
    return PrintedText(text, left, top, 6.0 * len(text), 12.0, font)


def _make_finding(page: int, kind: FaultKind = FaultKind.TEXT_MISREAD, severity: int = 2, confidence: float = 0.9,
                  description: str = "wrong letter", in_scan: str = "hac") -> Finding:
    return Finding(page, kind, description, in_scan, "hae", [0, 0, 9, 9], [0, 0, 9, 9], severity, confidence)


class ChoosePagesTest(unittest.TestCase):
    ANOMALIES = {"missing": {page: 100.0 - page for page in range(30)}, "overlap": {5: 3.0, 40: 9.0}, "color": {}}

    def test_each_kind_of_anomaly_is_looked_at(self):
        chosen = choose_pages(self.ANOMALIES, 60, 6, 2)
        self.assertEqual([(c.page, c.reason) for c in chosen[:4]],
                         [(0, "missing"), (40, "overlap"), (1, "missing"), (5, "overlap")])
        self.assertEqual({c.reason for c in chosen[4:]}, {page_anomalies.RANDOM_PAGE})
        self.assertEqual(len({c.page for c in chosen}), 6)
        self.assertEqual(chosen, choose_pages(self.ANOMALIES, 60, 6, 2), "the same book gives the same pages")

    def test_a_book_without_anomalies_is_looked_at_at_random(self):
        self.assertEqual(len(choose_pages({"missing": {}}, 5, 20, 4)), 5)

    def test_kinds_count_alike_whatever_their_unit(self):
        ranked = rank_pages({"missing": {1: 5000.0, 2: 10.0}, "overlap": {2: 1.0, 3: 1.0}})
        self.assertEqual([row.page for row in ranked], [2, 1, 3])
        self.assertEqual(ranked[0].amounts, {"missing": 10.0, "overlap": 1.0})


class MeasureTest(unittest.TestCase):
    def test_words_over_each_other_are_told_from_lines_of_text(self):
        lines = [_make_text("in nomine Patris", 10, 100), _make_text("et Filii et", 10, 112)]
        self.assertEqual(find_overlapping_words(lines), [])
        self.assertEqual(find_overlapping_words(lines + [_make_text("octavo", 20, 105)]),
                         [("in nomine Patris", "octavo"), ("octavo", "et Filii et")])
        self.assertEqual(find_overlapping_words([lines[0], _make_text("beside", 200, 103)]), [])

    def test_a_small_line_close_under_a_heading_does_not_stand_over_it(self):
        heading = PrintedText("SS. INNOCENTIUM.", 244, 72, 101, 10, "s0 7")
        self.assertEqual(find_overlapping_words([heading, PrintedText("Statio ad", 252, 80, 84, 6, "s2 4")]), [])
        self.assertEqual(len(find_overlapping_words([heading, PrintedText("Statio ad", 252, 77, 84, 6, "s2 4")])), 1)

    def test_a_titles_type_in_running_text_is_unusual(self):
        book = [[_make_text("a" * 60, 10, 10)] * 20 for _ in range(10)]
        self.assertEqual(find_unusual_type(book), {})
        book[3] = book[3] + [_make_text("b" * 50, 10, 200, "c2 13")]
        book[4] = book[4] + [_make_text("KYRIE ELEISON" * 5, 10, 200, "c2 13")]
        self.assertEqual(find_unusual_type(book), {3: 50})

    def test_colored_ink_is_told_from_toned_paper(self):
        page = np.full((100, 100, 3), (110, 180, 215), np.uint8)  # yellowed paper: blue, green, red
        page[10:30, 10:30] = (30, 35, 40)
        self.assertEqual(measure_colored_share(page), 0.0)
        page[50:60, 50:60] = (50, 45, 200)
        self.assertAlmostEqual(measure_colored_share(page), 0.01)

    def test_the_pdfs_text_is_read_with_its_font(self):
        output = ('<page number="1" top="0" left="0" height="9" width="9">\n'
                  '<fontspec id="0" size="10" family="GPJPSA+Cassiodorus-s0" color="#000000"/>\n'
                  '<text top="23" left="279" width="18" height="15" font="0"><i>S. &amp; M.</i></text>\n</page>\n')
        with mock.patch.object(page_anomalies.subprocess, "run", return_value=mock.Mock(stdout=output.encode())):
            pages = read_pdf_text(Path("book.pdf"))
        self.assertEqual(pages, [[PrintedText("S. & M.", 139.5, 11.5, 9, 7.5, "Cassiodorus-s0 10")]])


class VisualReviewerTest(unittest.TestCase):
    ROW = {"kind": "text_misread", "description": "d", "in_scan": "c", "in_finished_page": "e",
           "box_in_scan": [1, 2, 3, 4], "box_in_finished_page": [1, 2, 3, 4], "severity": 2, "confidence": 0.9}

    def _review(self, folder: str, max_dollars: float, pages: list[int]) -> tuple[list, VisualReviewer, int]:
        answer = {"candidates": [{"content": {"parts": [{"text": "...", "thought": True},
                                                        {"text": json.dumps([self.ROW])}]}}],
                  "usageMetadata": {"promptTokenCount": 2000, "candidatesTokenCount": 1000, "thoughtsTokenCount": 5000}}
        reviewer = VisualReviewer(Path(folder), max_dollars)
        with mock.patch.object(visual_reviewer, "_post", return_value=answer) as post:
            findings = [f for page in pages for f in reviewer.review_page(page, b"scan%d" % page, b"finished")]
        return findings, reviewer, post.call_count

    def test_answers_are_read_priced_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            findings, reviewer, asked = self._review(folder, 1.0, [3])
            self.assertEqual((findings[0].page, findings[0].kind, asked), (3, FaultKind.TEXT_MISREAD, 1))
            self.assertAlmostEqual(reviewer.spent_dollars, 0.003 + 0.045)
            findings_again, reviewer, asked = self._review(folder, 1.0, [3])
            self.assertEqual((findings_again, reviewer.spent_dollars, asked), (findings, 0.0, 0))

    def test_the_model_gets_the_fidelity_rules_as_they_stand(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(visual_reviewer, "_post") as post:
            post.return_value = {"candidates": [{"content": {"parts": [{"text": "[]"}]}}]}
            rules_file = Path(folder) / "fidelity.md"
            for rules in (visual_reviewer.FIDELITY_RULES_FILE.read_text(encoding="utf-8"), "- Rules {1} may ſtay.\n"):
                rules_file.write_text(rules, encoding="utf-8")
                with mock.patch.object(visual_reviewer, "FIDELITY_RULES_FILE", rules_file):
                    VisualReviewer(Path(folder) / "answers", 1.0).review_page(3, b"scan", b"finished")
                sent = json.loads(post.call_args.args[1])["contents"][0]["parts"][0]["text"]
                self.assertIn(f"<fidelity_rules>\n{rules.strip()}\n</fidelity_rules>", sent)
        self.assertEqual(post.call_count, 2)  # an answer under other rules does not count

    def test_no_more_is_asked_than_the_budget_allows(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(BudgetSpentError):
                self._review(folder, 0.15, [1, 2, 3, 4])
            self.assertEqual(len(list(Path(folder).iterdir())), 2)

    def test_nothing_is_sent_unless_the_book_is_in_the_public_domain(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "out" / "latex" / "book.pdf"
            pdf.parent.mkdir(parents=True)
            pdf.touch()
            with mock.patch("sys.stderr"), mock.patch.object(visual_reviewer, "_post") as post, \
                    mock.patch("cassiodorus.offline.page_review.book_review.review_book") as review:
                self.assertEqual(cli.main(["review", folder]), 2)
        self.assertFalse(post.called or review.called)


class FaultIssueTest(unittest.TestCase):
    def test_a_kind_of_fault_makes_one_issue_without_the_slight_and_doubtful_ones(self):
        findings = [_make_finding(4), _make_finding(8), _make_finding(6, severity=1), _make_finding(9, confidence=0.5),
                    _make_finding(2, FaultKind.BROKEN_TABLE)]
        misread, table = write_issues("Breviary of 1888", findings, 20)
        self.assertEqual((misread.title, misread.pages), ("Breviary of 1888: misread text", (5, 9)))
        self.assertEqual(table.pages, (3,))
        self.assertIn("| 5 | wrong letter | `hac` | `hae` |", misread.body)

    def test_nothing_quoted_becomes_a_mention_a_link_or_markup(self):
        finding = _make_finding(0, description="see @someone in #12 | <b>x</b> https://a.example", in_scan="`@me` | b")
        row = next(line for line in write_issues("B", [finding], 1)[0].body.splitlines() if line.startswith("| 1 |"))
        self.assertEqual(row.count("|"), 5)
        for text in ("@someone", "#12", "<b>", "https://", "`@me`"):
            self.assertNotIn(text, row)

    def test_an_open_issue_of_the_same_kind_gets_the_new_pages(self):
        first, = write_issues("B", [_make_finding(4)], 9)
        later, = write_issues("B", [_make_finding(4), _make_finding(6)], 9)
        for known_body, expected in ((first.body, "comment"), ("unrelated", "create")):
            calls = []

            def run(command):
                calls.append(command)
                return json.dumps([{"number": 7, "body": known_body, "comments": []}]) if "list" in command else "url\n"

            publish_issues([later], "o/r", run)
            action = calls[-1]
            self.assertEqual(action[:3], ["gh", "issue", expected])
            text = action[action.index("--body") + 1]
            self.assertIn("| 7 |", text)
            self.assertEqual("| 5 |" in text, expected == "create")

    def test_nothing_is_said_twice(self):
        issue, = write_issues("B", [_make_finding(4)], 9)
        calls = []

        def run(command):
            calls.append(command[2])
            return json.dumps([{"number": 7, "body": issue.body, "comments": []}])

        self.assertEqual(publish_issues([issue], "o/r", run), ["#7 is open already: nothing new"])
        self.assertEqual(calls, ["list", "create"], "the label alone")


if __name__ == "__main__":
    unittest.main()
