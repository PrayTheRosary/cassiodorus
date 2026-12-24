"""The simulated prints of known fonts (offline/evaluation/font_simulation.py), on a font from TeX Live."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cassiodorus.offline.evaluation import font_simulation
from cassiodorus.offline.evaluation.font_simulation import (Cut, Grade, alter_grade, benchmark_grades, rebuild_font,
                                                            match_letters, score_letters, simulate,
                                                              summarize_scores)

FONTS = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/oldstandard")
ROMAN, BOLD = FONTS / "OldStandard-Regular.otf", FONTS / "OldStandard-Bold.otf"
TEXT = "the quick brown fox jumps over the lazy dog and sees that no other animal has ever run as far as it did " * 3


class MatchTest(unittest.TestCase):
    def test_moved_and_heavier_ink(self):
        ring = np.zeros((200, 200), np.uint8)
        cv2.circle(ring, (100, 100), 50, 1, 10)
        iou, rough, weight = match_letters(np.roll(ring, 12, axis=1) > 0, ring > 0)
        self.assertGreater(iou, 0.99)
        self.assertLess(rough, 0.002)
        heavy = cv2.dilate(ring, np.ones((5, 5), np.uint8)) > 0
        iou, rough, weight = match_letters(heavy, ring > 0)
        self.assertLess(iou, 0.85)
        self.assertAlmostEqual(weight, 2 / font_simulation.DRAWN_PX_PER_X_HEIGHT, delta=0.006)


@unittest.skipUnless(ROMAN.exists() and shutil.which("potrace"), "Old Standard or potrace not installed")
class SimulateTest(unittest.TestCase):
    def test_glyphs_lie_on_their_ink(self):
        with tempfile.TemporaryDirectory() as folder:
            made = simulate([Cut(ROMAN)], TEXT, Grade(letters=150, wrong=0.1), 1, Path(folder))
            gray = cv2.imread(str(Path(folder) / "0.png"), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(len(made.records), len(made.truth))
            self.assertTrue(any(r.label != t.char for r, t in zip(made.records, made.truth)))
            for record, truth in zip(made.records, made.truth):
                box = record.line.words[record.word].glyphs[record.index].box
                self.assertLessEqual(box.right, gray.shape[1])
                if truth.char in "mnox":
                    self.assertAlmostEqual(box.h, made.grade.xheight, delta=3)
                    self.assertLess(gray[box.y:box.bottom, box.x:box.right].min(), 120)

    def test_rebuilt_letters_are_near_the_true_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            made = simulate([Cut(ROMAN)], TEXT, alter_grade("clean", letters=400), 1, Path(folder))
            found = summarize_scores(score_letters(made, rebuild_font(made, Path(folder) / "font.otf"), min_prints=4))
        self.assertGreater(found["letters"], 15)
        self.assertGreater(found["iou"], 0.9)

    def test_two_cuts_are_set_in_their_shares(self):
        with tempfile.TemporaryDirectory() as folder:
            made = simulate([Cut(ROMAN, 0.7), Cut(BOLD, 0.3, 0.8)], TEXT, Grade(letters=1500), 1, Path(folder))
        share = np.mean([t.cut for t in made.truth])
        self.assertAlmostEqual(share, 0.3, delta=0.08)

    def test_the_benchmark_scores_every_grade_asked_for(self):
        small = {"tiny": alter_grade("clean", letters=300)}
        with tempfile.TemporaryDirectory() as folder, patch.dict(font_simulation.GRADES, small):
            found = benchmark_grades([ROMAN, BOLD], TEXT, Path(folder), ["tiny"])
            self.assertTrue((Path(folder) / "tiny" / "font.otf").exists())
        self.assertEqual(list(found), ["tiny"])
        self.assertGreater(found["tiny"]["iou"], 0.6)


if __name__ == "__main__":
    unittest.main()
