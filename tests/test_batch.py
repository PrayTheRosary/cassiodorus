"""Plain text output, keeping only a finished book's outputs, and the batch runner."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from cassiodorus.batch import build_book_id, find_sources, load_results, run_batch, run_book, summarize
from cassiodorus.cli import main
from cassiodorus.shared.core.run_profiles import BackendKind, get_profile
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.stages.emit import convert_book_to_text, convert_page_to_text
from cassiodorus.shared.model import Book, Box, LineEnd, Page, PageImages, Region, RegionType
from cassiodorus.pipeline import run_pipeline
from cassiodorus.toolkit import Toolkit

from fakes import FakeLayout, FakeRecognizer, make_line, write_scans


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
        self.assertEqual(convert_page_to_text(self.page()), "some running well-\nknown text\n\nand more")

    def test_a_region_kept_as_an_image_is_left_out(self):
        page = self.page()
        page.regions[0].fallback_image = "out/images/x.png"
        self.assertEqual(convert_page_to_text(page), "some running well-\nknown text")

    def test_pages_are_parted_by_form_feeds_and_empty_pages_keep_their_place(self):
        empty = Page(1, 2400, 3600, 400.0, PageImages("pages/0001/master.png"))
        text = convert_book_to_text(Book("b", "source.pdf", "0" * 64, pages=[self.page(), empty, self.page()]))
        self.assertEqual([len(piece.strip()) > 0 for piece in text.split("\f")], [True, False, True])


class KeepOutputsTest(unittest.TestCase):
    def test_a_finished_book_keeps_its_outputs_only(self):
        tmp = Path(tempfile.mkdtemp())
        source = write_scans(tmp / "in")
        tools = Toolkit(layout=[FakeLayout()], recognizers=[FakeRecognizer("local", BackendKind.LOCAL, 0.95)])
        run_pipeline(source, tmp / "work", get_profile("local"), tools)
        self.assertTrue((tmp / "work/out/text/book.txt").read_text().strip())
        named = {name for f in (tmp / "work/out/alto").iterdir()
                 for name in re.findall("fileName>(.*?)<", f.read_text())}
        Workspace(tmp / "work").keep_outputs(source)
        left = sorted(str(p.relative_to(tmp / "work")) for p in (tmp / "work").rglob("*") if p.is_file())
        self.assertTrue(all(name.startswith("out/") or name in named for name in left), left)
        self.assertTrue((tmp / "work/out/latex/book.tex").exists())
        self.assertTrue(list(source.iterdir()))  # the source itself is not the work folder's to delete

    def workspace(self) -> Workspace:
        """A finished book whose outputs name a font, a picture and a page image outside out/."""
        root = Path(tempfile.mkdtemp()) / "a book, (1)"
        for name in ("pages/0000/gray.png", "pages/0000/bilevel.png", "pages/0000/picture1.png",
                     "pages/0000/crops/a.png", "stages/03-first_read/book.json", "stages/04-font_loop/book.json",
                     "stages/04-font_loop/fonts/s0.otf", "run.log"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(name)
        ws = Workspace(root)
        real = root.resolve()
        (ws.make_output_folder("latex") / "book.tex").write_text(
            f"\\newfontfamily\\cefonta{{s0.otf}}[Path={real}/stages/04-font_loop/fonts/,Scale=1]\n"
            f"\\includegraphics[width=1bp]{{{real}/pages/0000/picture1.png}}")
        (ws.make_output_folder("alto") / "0000.xml").write_text("<a:fileName>pages/0000/gray.png</a:fileName>")
        return ws

    def left(self, root: Path) -> list[str]:
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

    def test_files_that_the_outputs_name_stay_in_their_places(self):
        ws = self.workspace()
        ws.keep_outputs(Path("elsewhere.pdf"))
        self.assertEqual(self.left(ws.root), [
            "out/alto/0000.xml", "out/latex/book.tex", "pages/0000/gray.png", "pages/0000/picture1.png", "run.log",
            "stages/04-font_loop/fonts/s0.otf"])
        self.assertFalse((ws.root / "stages/03-first_read").exists())

    def test_files_that_the_outputs_name_from_their_own_folder_stay_too(self):
        ws = self.workspace()
        (ws.root / "out/latex/book.tex").write_text(r"\includegraphics{../../pages/0000/picture1.png}")
        ws.keep_outputs(Path("elsewhere.pdf"))
        self.assertIn("pages/0000/picture1.png", self.left(ws.root))

    def test_files_that_no_run_made_are_not_deleted(self):
        ws = self.workspace()
        (ws.root / "pages/scan one.png").write_text("mine")
        (ws.root / "source.txt").write_text("mine")
        (ws.root / "source.pdf").write_text("another book")
        scans = ws.root.parent / "scans"
        scans.mkdir()
        (scans / "0001.png").write_text("mine")
        (ws.root / "source").symlink_to(scans)
        (ws.root / "pages/0001").symlink_to(scans)
        given = ws.root.parent / "given.pdf"
        given.write_text("this book")
        ws.keep_outputs(given)
        for name in ("pages/scan one.png", "source.txt", "source.pdf"):
            self.assertTrue((ws.root / name).exists(), name)
        self.assertTrue((scans / "0001.png").exists())
        self.assertFalse((ws.root / "source").exists())  # the run's own link
        self.assertTrue(given.exists())

    def test_the_runs_copy_of_the_source_goes(self):
        for put in (os.link, shutil.copy2):
            ws = self.workspace()
            given = ws.root.parent / "given.pdf"
            given.write_text("this book")
            put(given, ws.root / "source.pdf")
            ws.keep_outputs(given)
            self.assertFalse((ws.root / "source.pdf").exists())
            self.assertTrue(given.exists())

    def test_a_source_in_the_work_folder_is_refused_and_untouched(self):
        for name in ("pages/0001.png", "source.pdf"):
            work = Path(tempfile.mkdtemp())
            (work / name).parent.mkdir(exist_ok=True)
            (work / name).write_text("mine")
            source = work / "pages" if name.startswith("pages") else work / name
            code = main(["run", str(source), "--work", str(work), "--keep", "outputs"])
            self.assertEqual(code, 2)
            self.assertEqual(self.left(work), [name])

    def test_a_work_folder_with_pages_of_its_own_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "in.pdf").write_text("a book")
        (tmp / "work/pages/0001").mkdir(parents=True)
        self.assertEqual(main(["run", str(tmp / "in.pdf"), "--work", str(tmp / "work"), "--keep", "outputs"]), 2)
        self.assertEqual(Workspace(self.workspace().root).explain_keep_refusal(tmp / "in.pdf"), "")  # a run was here


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.folder = self.tmp / "in"
        for name in ("b/two.PDF", "a/one.djvu", "a/notes.txt", "c/scans/0001.png", "c/scans/inner/x.pdf"):
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not a book")

    def found(self, out: Path | None = None) -> list[str]:
        return [str(p.relative_to(self.folder)) for p in find_sources(self.folder, out)]

    def test_books_are_found_in_path_order_and_a_folder_of_images_is_one_book(self):
        self.assertEqual(self.found(), ["a/one.djvu", "b/two.PDF", "c/scans", "c/scans/inner/x.pdf"])

    def test_a_cover_beside_books_hides_nothing(self):
        (self.folder / "b/cover.jpg").write_bytes(b"")
        (self.folder / "b/more").mkdir()
        (self.folder / "b/more/three.pdf").write_bytes(b"")
        with self.assertLogs("cassiodorus.batch", "WARNING") as logged:
            found = self.found()
        self.assertEqual(found, ["a/one.djvu", "b/more/three.pdf", "b/two.PDF", "c/scans", "c/scans/inner/x.pdf"])
        self.assertIn("1 images left out", logged.output[0])

    def test_the_batchs_own_work_folders_are_no_books(self):
        before = self.found()
        out = self.folder / "results"
        (out / "books/one/pages/0000").mkdir(parents=True)
        (out / "books/one/pages/0000/gray.png").write_bytes(b"")
        (out / "books/one/source.pdf").write_bytes(b"")
        self.assertEqual(self.found(out), before)
        self.assertEqual(main(["batch", str(self.folder), "--out", str(self.folder)]), 2)

    def test_a_loop_of_links_lists_a_book_once(self):
        before = self.found()
        (self.folder / "a/up").symlink_to(self.folder)
        (self.folder / "d").symlink_to(self.folder / "d")
        self.assertEqual(self.found(), before)

    @unittest.skipIf(os.geteuid() == 0, "root reads every folder")
    def test_a_folder_that_cannot_be_read_is_left_out(self):
        for mode in (0o000, 0o400):
            (self.folder / "a").chmod(mode)
            try:
                with self.assertLogs("cassiodorus.batch", "WARNING"):
                    self.assertEqual(self.found(), ["b/two.PDF", "c/scans", "c/scans/inner/x.pdf"])
            finally:
                (self.folder / "a").chmod(0o700)

    def test_a_half_written_line_runs_its_book_again(self):
        out = self.tmp / "out"
        out.mkdir()
        one = {"source": str(self.folder / "a/one.djvu"), "status": "ok", "seconds": 1.0}
        (out / "results.jsonl").write_text(json.dumps(one) + "\n" + '{"source": "' + str(self.folder / "b/tw"))
        with self.assertLogs("cassiodorus.batch", "WARNING"):
            run_batch(self.folder, out, workers=1, timeout=120, limit=1)
            self.assertEqual([Path(r["source"]).name for r in load_results(out)], ["one.djvu", "two.PDF"])

    def test_retry_runs_books_again_that_did_not_finish(self):
        def result(source, *_):
            tried.append(source.name)
            return {"source": str(source), "status": statuses[source.name], "seconds": 0.0}

        statuses = {"one.djvu": "ok", "two.PDF": "timeout", "scans": "incomplete", "x.pdf": "failed"}
        with mock.patch("cassiodorus.batch.run_book", result), \
                mock.patch("cassiodorus.batch.summarize", lambda results: Counter(r["status"] for r in results)):
            for retry, expected in ((False, list(statuses)), (False, []), (True, ["two.PDF", "x.pdf"])):
                tried: list[str] = []
                counts = run_batch(self.folder, self.tmp / "out", 1, 60, retry=retry)
                self.assertEqual(tried, expected)
                statuses["two.PDF"] = "ok" if expected == [] else statuses["two.PDF"]
        self.assertEqual(counts, {"ok": 2, "incomplete": 1, "failed": 1})  # a book's last line counts

    def test_the_memory_guard_watches_the_books_not_the_batch(self):
        with mock.patch("cassiodorus.cli.guard_memory") as guard:
            main(["batch", str(self.tmp / "nothing"), "--out", str(self.tmp / "out")])
            guard.assert_not_called()
            main(["run", str(self.tmp / "nothing"), "--work", str(self.tmp / "w")])
            guard.assert_called_once()

    def test_sigterm_stops_the_running_book_too(self):
        script = ("import subprocess, sys\nfrom unittest import mock\nfrom cassiodorus.cli import main\n"
                  "real = subprocess.Popen\n"
                  "def popen(command, **options):\n"
                  "    book = real([sys.executable, '-c', 'import time; time.sleep(60)'], **options)\n"
                  "    print(book.pid, flush=True)\n"
                  "    return book\n"
                  "with mock.patch('cassiodorus.batch.subprocess.Popen', popen):\n"
                  f"    main(['batch', {str(self.folder)!r}, '--out', {str(self.tmp / 'out')!r}])\n")
        batch = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
        with batch:
            book = int(batch.stdout.readline())
            time.sleep(0.5)  # until the batch waits for the book
            batch.terminate()
            self.assertEqual(batch.wait(timeout=20), 128 + signal.SIGTERM)
        with self.assertRaises(ProcessLookupError):
            os.kill(book, 0)

    def test_two_books_of_one_name_get_work_folders_of_their_own(self):
        (self.folder / "d").mkdir()
        (self.folder / "d/one.djvu").write_bytes(b"")
        a, d = (build_book_id(self.folder / name, self.folder) for name in ("a/one.djvu", "d/one.djvu"))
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
        result = run_book(self.folder / "b/two.PDF", self.tmp / "w", workers=1, timeout=0.01, keep="outputs",
                          options=[])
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
        blocked = self.fake_run("print('1 preprocess  blocked: no tool'); raise SystemExit(1)")
        self.assertEqual(blocked["status"], "blocked")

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
