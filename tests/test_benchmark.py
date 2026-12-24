"""The benchmark's reruns from a later stage, comparing runs, and the typeset score."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cassiodorus.offline.evaluation import benchmark
from cassiodorus.offline.evaluation.benchmark import (ArchiveScan, _copy_base_run, _extract_page_image, compare_runs,
                                                      find_books,
                                                      run_benchmark)
from cassiodorus.offline.evaluation.typeset_check import MAX_DISTANCE_PENALTY_IOU, score_word
from cassiodorus.shared.core.workspace import create_workspace
from cassiodorus.stages.emit.finished_pages import find_ink_place
from cassiodorus.shared.model import Box


class RerunTest(unittest.TestCase):
    def test_the_copy_keeps_earlier_stages_only_and_leaves_the_base_alone(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / "base", Path(d) / "out"
            for stage in ("03-first_read", "06-font_loop", "07-structure"):
                (base / "work/stages" / stage).mkdir(parents=True)
                (base / "work/stages" / stage / "book.json").write_text(stage)
            (base / "src").mkdir()
            (base / "src/0007.png").write_text("scan")
            _copy_base_run(base, out, 4)
            self.assertEqual([p.name for p in (out / "work/stages").iterdir()], ["03-first_read"])
            self.assertTrue((out / "src/0007.png").exists())
            (out / "work/stages/03-first_read/book.json").write_text("changed")
            self.assertEqual((base / "work/stages/03-first_read/book.json").read_text(), "03-first_read")

    def test_the_copy_reads_its_own_sample_though_its_images_were_extracted_again(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / "base", Path(d) / "out"
            (base / "work/stages").mkdir(parents=True)
            (base / "src").mkdir()
            (base / "src/0007.png").write_text("scan")
            create_workspace(base / "work", base / "src")
            _copy_base_run(base, out, 4)
            (out / "src/0007.png").write_text("the scan as today's ingest extracts it")
            self.assertEqual(create_workspace(out / "work", out / "src").source.resolve(), (out / "src").resolve())
            self.assertEqual((base / "work/source").resolve(), (base / "src").resolve())

    def test_a_later_start_needs_a_base_run(self):
        with self.assertRaises(ValueError):
            run_benchmark(Path("corpus"), Path("unused"), "dev", None, 0, 12, 1, {}, first_stage=4)


    def test_figures_on_stages_that_other_code_made_carry_a_warning(self):
        page = {"book": "a", "page": 1, "role": "core", "body": {"chars": 100, "errors": 4}}
        with tempfile.TemporaryDirectory() as tmp:
            for run, stages in (("fresh", []), ("kept", ["layout"])):
                (Path(tmp) / run).mkdir()
                (Path(tmp) / run / "results.jsonl").write_text(json.dumps({**page, "outdated_stages": stages}) + "\n")
            text = compare_runs(Path(tmp) / "fresh", Path(tmp) / "kept")
            self.assertIn("kept kept layout from an earlier run", text)
            self.assertNotIn("Not what the code does now", compare_runs(Path(tmp) / "fresh", Path(tmp) / "fresh"))


class ArchiveScanTest(unittest.TestCase):
    """A DTA book whose page images come from an Internet Archive scan."""

    def test_pages_are_found_on_their_leaves(self):
        scan = ArchiveScan(Path("item"), "1:0 576:577")
        self.assertEqual([scan.find_leaf(n) for n in (1, 12, 575, 576, 613)], [0, 11, 574, 577, 614])

    def test_the_book_is_read_from_the_other_scan_under_a_name_of_its_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            book, item = corpus / "data/dta/buch_1898", corpus / "data/ia/item"
            book.mkdir(parents=True)
            item.mkdir(parents=True)
            line = "Eine Zeile mit genug Text, damit die Seite zählt. " * 10
            pages = "".join(f'<pb facs="#f{n:04d}"/><p>{line}{n}</p>' for n in (1, 2))
            (book / "tei.xml").write_text('<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
                                          f"{pages}</body></text></TEI>")
            with zipfile.ZipFile(item / "item_jp2.zip", "w") as z:
                for leaf in (0, 5):
                    z.writestr(f"item_jp2/item_{leaf:04d}.jp2", f"leaf {leaf}")
            url, scan_url = "https://www.deutschestextarchiv.de/buch_1898", "https://archive.org/details/item"
            head = "role,stratum,split,source,url,scan_url\n"
            (corpus / "new.csv").write_text(f"{head}core,x,dev,dta,{url},{scan_url}\n")
            (corpus / "old.csv").write_text(f"{head}core,x,dev,dta,{url},\n")
            (corpus / "scans.csv").write_text(f"url,scan_url,leaves,reason\n{url},{scan_url},1:0 2:5,test\n")
            (new,), (old,) = (find_books(corpus, "dev", listing=name) for name in ("new.csv", "old.csv"))
            self.assertEqual((new.key, old.key), ("dta-buch_1898-item", "dta-buch_1898"))
            self.assertEqual([_extract_page_image(new, n).read_text() for n in (1, 2)], ["leaf 0", "leaf 5"])
            (corpus / "scans.csv").write_text("url,scan_url,leaves,reason\n")
            with self.assertRaises(ValueError):  # which leaf is which page is never guessed
                find_books(corpus, "dev", listing="new.csv")


class PageImageTest(unittest.TestCase):
    def test_a_scan_that_is_one_image_is_its_own_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp)
            (book / "scan.jpg").write_bytes(b"image")
            (book / "meta.json").write_text(json.dumps({"scan_file": "scan.jpg"}))
            found = _extract_page_image(SimpleNamespace(scan=None, source="wikisource", directory=book), 1)
            self.assertEqual(found, book / "scan.jpg")

    def test_pages_are_extracted_again_when_ingest_changes(self):
        def extract(pdf, page_number, page_dir):
            page_dir.mkdir(parents=True)
            (page_dir / "master.png").touch()
            return SimpleNamespace(image=page_dir / "master.png")

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "meta.json").write_text(json.dumps({"scan_file": "scan.pdf"}))
            (Path(tmp) / "scan.pdf").touch()
            book = SimpleNamespace(scan=None, source="wikisource", directory=Path(tmp))
            with (mock.patch.object(benchmark, "extract_pdf_page", side_effect=extract) as extract_mock,
                  mock.patch.object(benchmark, "hash_module_code", side_effect=["a", "a", "b"])):
                first, again, after_change = (_extract_page_image(book, 1) for _ in range(3))
                self.assertTrue(first.exists(), "earlier runs link to the images of their version")
            self.assertEqual((first, extract_mock.call_count), (again, 2))
            self.assertNotEqual(first, after_change)


class CompareTest(unittest.TestCase):
    def test_a_book_that_failed_in_one_run_is_named(self):
        page = {"page": 1, "role": "core", "body": {"chars": 100, "errors": 4}}
        with tempfile.TemporaryDirectory() as tmp:
            for run, rows in (("old", [{"book": "a", **page}, {"book": "b", **page},
                                       {"book": "c", "error": "no scan"}]),
                              ("new", [{"book": "a", **page}, {"book": "b", "error": "ValueError: empty"}])):
                (Path(tmp) / run).mkdir()
                (Path(tmp) / run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = compare_runs(Path(tmp) / "old", Path(tmp) / "new")
        self.assertIn("b failed in new: ValueError: empty", out)
        self.assertNotIn("c failed", out)  # scored in neither


class WordScoreTest(unittest.TestCase):
    def test_a_word_beside_its_print_is_found_there(self):
        ink = np.zeros((20, 30), bool)
        ink[5:15, 5:9] = ink[12:15, 9:22] = True
        around = np.zeros((40, 70), bool)  # reaches 20 pixels aside and 10 up and down
        around[7:27, 26:56] = ink
        iou, *place = find_ink_place(ink, around, MAX_DISTANCE_PENALTY_IOU)
        self.assertAlmostEqual(iou, 1.0, places=5)
        self.assertEqual(place, [6, -3])

    def test_of_two_places_that_fit_alike_the_nearer_one_is_meant(self):
        ink = np.ones((10, 4), bool)
        around = np.zeros((30, 44), bool)
        around[10:20, 4:8] = around[10:20, 25:29] = True
        self.assertEqual(find_ink_place(ink, around, MAX_DISTANCE_PENALTY_IOU)[1:], (5, 0))

    def test_letters_as_fat_as_the_black_and_white_page_are_told_from_the_print(self):
        gray, fat = np.full((60, 200), 250, np.uint8), np.full((60, 200), 255, np.uint8)
        right = fat.copy()
        for x in range(20, 180, 16):
            gray[20:40, x - 1:x + 5], fat[20:40, x - 1:x + 5] = 160, 0  # a gray edge, black on that page
            gray[20:40, x:x + 4], right[20:40, x:x + 4] = 20, 0
        box = Box(18, 20, 164, 20)
        iou, iou_gray, weight, *place = score_word(fat, gray, fat, box, 135, (30, 5))
        self.assertAlmostEqual(iou, 1.0, places=5)
        self.assertEqual((weight, place), (1.5, [0, 0]))
        self.assertAlmostEqual(iou_gray, 2 / 3)
        self.assertEqual(score_word(fat, gray, right, box, 135, (30, 5))[1:3], (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
