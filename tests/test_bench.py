"""The benchmark's reruns from a later stage, comparing runs, and the typeset score."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cassiodorus.offline.evaluation.bench import _copy_base, compare_runs, run_bench
from cassiodorus.offline.evaluation.typeset import line_overlap


class RerunTest(unittest.TestCase):
    def test_the_copy_keeps_earlier_stages_only_and_leaves_the_base_alone(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / "base", Path(d) / "out"
            for stage in ("03-recognize", "04-typography", "05-structure"):
                (base / "work/stages" / stage).mkdir(parents=True)
                (base / "work/stages" / stage / "book.json").write_text(stage)
            (base / "src").mkdir()
            (base / "src/0007.png").write_text("scan")
            _copy_base(base, out, 4)
            self.assertEqual([p.name for p in (out / "work/stages").iterdir()], ["03-recognize"])
            self.assertTrue((out / "src/0007.png").exists())
            (out / "work/stages/03-recognize/book.json").write_text("changed")
            self.assertEqual((base / "work/stages/03-recognize/book.json").read_text(), "03-recognize")

    def test_a_later_start_needs_a_base_run(self):
        with self.assertRaises(ValueError):
            run_bench(Path("corpus"), Path("unused"), "dev", None, 0, 12, 1, {}, first=4)


class CompareTest(unittest.TestCase):
    def test_a_book_that_failed_in_one_run_is_named(self):
        page = {"page": 1, "role": "core", "body": {"chars": 100, "errors": 4}}
        with tempfile.TemporaryDirectory() as tmp:
            for run, rows in (("old", [{"book": "a", **page}, {"book": "b", **page}, {"book": "c", "error": "no scan"}]),
                              ("new", [{"book": "a", **page}, {"book": "b", "error": "ValueError: empty"}])):
                (Path(tmp) / run).mkdir()
                (Path(tmp) / run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = compare_runs(Path(tmp) / "old", Path(tmp) / "new")
        self.assertIn("b failed in new: ValueError: empty", out)
        self.assertNotIn("c failed", out)  # scored in neither


class LineOverlapTest(unittest.TestCase):
    def test_same_ink_and_ink_one_pixel_off(self):
        ink = np.zeros((20, 20), bool)
        ink[5:15, 5:9] = True
        self.assertEqual(line_overlap(ink, ink), (1.0, 1.0))
        iou, f1 = line_overlap(ink, np.roll(ink, 1, axis=1))
        self.assertAlmostEqual(iou, 0.6)
        self.assertAlmostEqual(f1, 1.0)


if __name__ == "__main__":
    unittest.main()
