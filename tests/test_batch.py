"""Plain text output, keeping only a finished book's outputs, and the batch runner."""

from __future__ import annotations

import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cassiodorus.batch import book_id, find_sources, load_results, run_batch, run_book, summarize
from cassiodorus.shared.core.config import BackendKind, get_profile
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.stages.emit import book_to_text, page_to_text
from cassiodorus.shared.model import Book, Box, LineEnd, Page, PageImages, Region, RegionType
from cassiodorus.pipeline import run_pipeline
from cassiodorus.tools import Toolkit

from fakes import FakeCropper, FakeExtractor, FakeLayout, FakeRecognizer, make_line


def region(rid: str, kind: RegionType, order: int, lines) -> Region:
    made = Region(rid, kind, Box(0, 0, 100, 100), reading_order=order)
    made.lines = lines
    return made


class TextTest(unittest.TestCase):
    def page(self) -> Page:
        page = Page(0, 2400, 3600, 400.0, PageImages("pages/0000/master.png"))
        page.regions = [
            region("second", RegionType.TEXT, 2, [make_line("l2", ["and", "more"], 0, 0)]),
            region("header", RegionType.RUNNING_HEADER, 0, [make_line("l0", ["CHAPTER", "12"], 0, 0)]),
            region("first", RegionType.TEXT, 1, [make_line("l1", ["some", "run-"], 0, 0, LineEnd.WORD_BREAK),
                                                 make_line("l3", ["ning", "well-"], 0, 0, LineEnd.HYPHEN),
                                                 make_line("l4", ["known", "text"], 0, 0)]),
        ]
        return page

    def test_reading_order_without_furniture_and_split_words_joined(self):
        self.assertEqual(page_to_text(self.page()), "some running well-\nknown text\n\nand more")

    def test_a_region_kept_as_an_image_is_left_out(self):
        page = self.page()
        page.regions[0].fallback_image = "out/images/x.png"
        self.assertEqual(page_to_text(page), "some running well-\nknown text")

    def test_pages_are_parted_by_form_feeds_and_empty_pages_keep_their_place(self):
        empty = Page(1, 2400, 3600, 400.0, PageImages("pages/0001/master.png"))
        text = book_to_text(Book("b", "source.pdf", "0" * 64, pages=[self.page(), empty, self.page()]))
        self.assertEqual([len(piece.strip()) > 0 for piece in text.split("\f")], [True, False, True])


class KeepOutputsTest(unittest.TestCase):
    def test_a_finished_book_keeps_its_outputs_only(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "in.pdf").write_bytes(b"%PDF-1.4 stand-in")
        tools = Toolkit(page_extractor=FakeExtractor(), layout=[FakeLayout()], cropper=FakeCropper(),
                        recognizers=[FakeRecognizer("local", BackendKind.LOCAL, 0.95)])
        run_pipeline(tmp / "in.pdf", tmp / "work", get_profile("local"), tools)
        self.assertTrue((tmp / "work/out/text/book.txt").read_text().strip())
        Workspace(tmp / "work").keep_outputs()
        self.assertEqual(sorted(p.name for p in (tmp / "work").iterdir()), ["out"])
        self.assertTrue((tmp / "work/out/latex/book.tex").exists())
        self.assertTrue((tmp / "in.pdf").exists())  # the source itself is not the work folder's to delete

    def test_a_folder_of_images_is_unlinked_not_emptied(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "scans").mkdir()
        (tmp / "scans/0001.png").write_bytes(b"png")
        (tmp / "work").mkdir()
        (tmp / "work/source").symlink_to(tmp / "scans")
        Workspace(tmp / "work").keep_outputs()
        self.assertFalse((tmp / "work/source").exists())
        self.assertTrue((tmp / "scans/0001.png").exists())


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.folder = self.tmp / "in"
        for name in ("b/two.PDF", "a/one.djvu", "a/notes.txt", "c/scans/0001.png", "c/scans/inner/x.pdf"):
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not a book")

    def test_books_are_found_in_path_order_and_a_folder_of_images_is_one_book(self):
        found = [str(p.relative_to(self.folder)) for p in find_sources(self.folder)]
        self.assertEqual(found, ["a/one.djvu", "b/two.PDF", "c/scans"])

    def test_two_books_of_one_name_get_work_folders_of_their_own(self):
        (self.folder / "d").mkdir()
        (self.folder / "d/one.djvu").write_bytes(b"")
        a, d = book_id(self.folder / "a/one.djvu", self.folder), book_id(self.folder / "d/one.djvu", self.folder)
        self.assertNotEqual(a, d)
        self.assertTrue(a.startswith("one.djvu-"))

    def test_a_broken_book_fails_alone_and_is_not_run_again(self):
        summary = run_batch(self.folder, self.tmp / "out", workers=1, timeout=120, limit=2)
        results = load_results(self.tmp / "out")
        self.assertEqual([Path(r["source"]).name for r in results], ["one.djvu", "two.PDF"])
        self.assertTrue(all(r["status"] == "failed" and r["error"] for r in results), results)
        self.assertIn("2 books", summary)
        run_batch(self.folder, self.tmp / "out", workers=1, timeout=120, limit=1)
        self.assertEqual([Path(r["source"]).name for r in load_results(self.tmp / "out")],
                         ["one.djvu", "two.PDF", "scans"])

    def test_a_book_that_does_not_end_is_stopped(self):
        result = run_book(self.folder / "b/two.PDF", self.tmp / "w", workers=1, timeout=0.01, keep="outputs", options=[])
        self.assertEqual(result["status"], "timeout")
        self.assertLess(result["seconds"], 30)

    def fake_run(self, script: str) -> dict:
        """run_book with a Python script in place of `cassiodorus run`."""
        real = subprocess.Popen
        with mock.patch("cassiodorus.batch.subprocess.Popen",
                        lambda cmd, **kw: real([sys.executable, "-c", script], **kw)):
            return run_book(self.folder / "b/two.PDF", self.tmp / "w", workers=1, timeout=60, keep="all", options=[])

    def test_the_exit_code_gives_the_status(self):
        for code, status in ((0, "ok"), (3, "incomplete"), (75, "memory"), (1, "failed")):
            result = self.fake_run(f"import sys; print('last words'); sys.exit({code})")
            self.assertEqual(result["status"], status)
            self.assertEqual("error" in result, status in ("memory", "failed"))
        self.assertEqual(self.fake_run("print('1 preprocess  blocked: no tool'); raise SystemExit(1)")["status"], "blocked")

    def test_an_interrupted_batch_stops_the_book_it_was_running(self):
        started = []
        real = subprocess.Popen

        def popen(cmd, **kw):
            started.append(real([sys.executable, "-c", "import time; time.sleep(60)"], **kw))
            return started[0]

        with mock.patch("cassiodorus.batch.subprocess.Popen", popen), \
                mock.patch("cassiodorus.batch.os.wait4", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            run_book(self.folder / "b/two.PDF", self.tmp / "w", workers=1, timeout=60, keep="all", options=[])
        self.assertEqual(started[0].returncode, -signal.SIGKILL)

    def test_the_summary_counts_and_groups_failures(self):
        ok = {"status": "ok", "pages": 10, "seconds": 20.0, "cpu_seconds": 30.0, "bytes": 5_000_000,
              "text_bytes": 20_000, "tex_bytes": 160_000, "work_bytes": 700_000, "peak_memory": 900_000_000}
        bad = {"status": "failed", "error": "Traceback\n  ...\nValueError: no pages\n"}
        summary = summarize([ok, bad, dict(bad), {"status": "timeout", "error": ""}])
        self.assertIn("4 books: 2 failed, 1 ok, 1 timeout", summary)
        self.assertIn("10 pages in 20 s (2.00 s/page, 3.00 CPU-s/page)", summary)
        self.assertIn("   2 failed: ValueError: no pages", summary)


if __name__ == "__main__":
    unittest.main()
