"""The scan's true resolution (stages/preprocess/scan_resolution.py)."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page, PageImages
from cassiodorus.stages.preprocess.scan_resolution import correct_resolutions

HEIGHT, WIDTH = 2400, 1600


class ResolutionTest(unittest.TestCase):
    """Pages of letters 21 pixels high: 1.78 mm at 300 dpi, on a page 8 inches high."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Workspace(Path(folder.name))
        image = np.full((HEIGHT, WIDTH), 235, np.uint8)
        for y in range(200, 2200, 50):
            for x in range(200, 1400, 24):
                image[y:y + 21, x:x + 14] = 30
        cv2.imwrite(str(Path(folder.name) / "master.png"), image)

    def pages(self, *dpi: float) -> list[Page]:
        return [Page(index=i, width=WIDTH, height=HEIGHT, dpi=d, images=PageImages(master="master.png"))
                for i, d in enumerate(dpi)]

    def test_a_believable_claim_stays(self):
        for dpi in (250, 300, 400):
            pages = self.pages(dpi, dpi)
            self.assertEqual(correct_resolutions(pages, self.workspace, 1), (pages, ""))

    def test_an_impossible_claim_is_replaced_by_an_estimate(self):
        for claimed in (72, 100, 1200):
            pages, note = correct_resolutions(self.pages(claimed, claimed), self.workspace, 1)
            self.assertTrue(all(270 < p.dpi < 330 for p in pages), [p.dpi for p in pages])
            self.assertIn(f"claims {claimed} dpi", note)

    def test_a_page_with_a_claim_of_its_own_takes_the_books(self):
        pages, note = correct_resolutions(self.pages(300, 72, 300, 300), self.workspace, 1)
        self.assertEqual([p.dpi for p in pages], [300] * 4)
        self.assertTrue(note.startswith("1 pages"))

    def test_the_user_knows_best(self):
        pages, note = correct_resolutions(self.pages(300, 72), self.workspace, 1, given_dpi=240)
        self.assertEqual(([p.dpi for p in pages], note), ([240, 240], ""))


if __name__ == "__main__":
    unittest.main()
