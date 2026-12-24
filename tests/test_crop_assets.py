"""What stage 8 keeps of a page of writing: its ink, on white paper."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page, PageImages, Region, RegionType, Box
from cassiodorus.stages.assets.assets_stage import _crop_region
from cassiodorus.stages.assets.crop_assets import AssetCropper, _clear_paper
from cassiodorus.stages.complete_read.unread_pages import UNREAD_PAGE_REASON

BLACK, RED, FAINT_RED = (30, 30, 30), (90, 80, 200), (228, 226, 246)  # inks (blue, green, red)
STAIN, SHOW_THROUGH = (170, 200, 230), (225, 225, 222)


class PageOfWritingTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((400, 400, 3), 252, np.uint8)
        for x, color in ((40, BLACK), (90, RED), (110, FAINT_RED), (300, FAINT_RED), (200, STAIN), (240, SHOW_THROUGH)):
            self.image[100:160, x:x + 8] = color
        self.image[300:304, 90:94] = RED  # a speck
        self.is_ink = np.zeros((400, 400), bool)
        self.is_ink[100:160, 40:48] = True

    def test_only_ink_is_kept(self):
        cleared = _clear_paper(self.image, self.is_ink)
        self.assertEqual([tuple(cleared[130, x + 4].tolist()) for x in (40, 90, 110)], [BLACK, RED, FAINT_RED])
        for y, x in ((130, 304), (130, 204), (130, 244), (302, 92), (20, 20)):
            self.assertEqual(cleared[y, x].tolist(), [255, 255, 255], (y, x))

    def test_only_a_page_of_writing_kept_whole_is_cleared(self):
        self.assertEqual(self._crop_stains(), {"whole": [255, 255, 255], "picture": list(STAIN)})

    def test_an_engraved_page_keeps_its_tones(self):
        self.is_ink |= np.arange(400)[:, None] % 40 < 8  # hatched all over
        self.assertEqual(self._crop_stains()["whole"], list(STAIN))

    def _crop_stains(self) -> dict[str, list[int]]:
        """What becomes of a stain on a page kept whole and in a picture."""
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            cv2.imwrite(f"{folder}/color.png", self.image)
            cv2.imwrite(f"{folder}/bilevel.png", np.where(self.is_ink, 0, 255).astype(np.uint8))
            page = Page(0, 400, 400, 300.0, PageImages("color.png", "", "bilevel.png"))
            cropper = AssetCropper()
            cropper._load_page_image = lambda page, workspace: self.image
            stains = {}
            for name, kind, reason in (("whole", RegionType.FIGURE, UNREAD_PAGE_REASON),
                                       ("picture", RegionType.FIGURE, "picture")):
                region = Region(name, kind, Box(0, 0, 400, 400), fallback_image="", fallback_reason=reason)
                _crop_region(cropper, page, region, workspace.make_output_folder("images"), workspace)
                stains[name] = cv2.imread(f"{folder}/out/images/{name}.png")[130, 204].tolist()
        return stains


if __name__ == "__main__":
    unittest.main()
