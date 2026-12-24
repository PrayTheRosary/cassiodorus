"""Print of a leaf's other side that shows through beside a picture: it goes, and what is printed on this side stays."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Page, PageImages, Region, RegionType
from cassiodorus.stages.assets import assets_stage
from cassiodorus.stages.assets.crop_assets import AssetCropper
from cassiodorus.stages.assets.leaf_back import find_leaf_back, find_show_through

HEIGHT, WIDTH = 1200, 900
ORNAMENT = (slice(500, 700), slice(250, 650))
SHOWING = (18, slice(5, 120))  # in the box of the ornament: left of it, where letters show through
SHADING = (slice(800, 1000), slice(200, 700))


class ShowThroughTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Workspace(Path(folder.name))
        self.back = self._write_page(1, draw_text(seed=1))
        self.other = self._write_page(3, draw_text(seed=2))
        behind = np.roll(draw_text(seed=1)[:, ::-1], (7, -9), (0, 1))  # as the leaf lay when this side was scanned
        self.shows = cv2.GaussianBlur(behind.astype(np.float32), (0, 0), 1.5)
        self.ornament = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.ellipse(self.ornament, (450, 600), (180, 80), 0, 0, 360, 1, 12)
        self.drawn = cv2.GaussianBlur(self.ornament.astype(np.float32), (0, 0), 1)
        self.darkness = np.maximum(30 * self.shows, 235 * self.drawn)
        self.page = self._write_page(2, self.ornament > 0, 255 - self.darkness)

    def test_the_side_of_the_leaf_is_found(self):
        back = find_leaf_back(self.page, [self.other, self.back], self.workspace)
        self.assertEqual(back.bilevel, self.back.images.bilevel)
        np.testing.assert_allclose(back.transform, [[1, 0, -9], [0, 1, 7]], atol=1.5)

    def test_nothing_is_taken_for_the_back_that_does_not_show(self):
        other_book = self._write_page(5, draw_text(seed=2, line_pitch=41))
        self.assertIsNone(find_leaf_back(self.page, [other_book], self.workspace))
        self.assertIsNone(find_leaf_back(self._write_page(4, self.ornament > 0, 255 - 235 * self.drawn),
                                         [self.back, self.other], self.workspace))

    def test_letters_go_up_to_the_ornament_and_its_soft_edge_stays(self):
        before = 255 - self.darkness
        after = np.where(self._find_show_through(), 255, before)
        is_far = cv2.distanceTransform((before > 170).astype(np.uint8), cv2.DIST_L2, 3)[ORNAMENT] > 3
        marks_before, marks_after = ((tone[ORNAMENT] < 245) & is_far for tone in (before, after))
        self.assertGreater(marks_before.sum(), 5000)
        self.assertLess(marks_after.sum(), 0.01 * marks_before.sum())
        soft_edge = (self.drawn > 0.1) & (self.drawn < 0.95)
        np.testing.assert_array_equal(after[soft_edge], before[soft_edge])

    def test_shading_of_this_side_stays(self):
        shading = np.zeros((HEIGHT, WIDTH), np.float32)
        shading[SHADING][::4] = 60  # fine hatching, no darker than what shows through
        darkness = np.maximum(self.darkness, cv2.GaussianBlur(shading, (0, 0), 1.2))
        self.page = self._write_page(2, self.ornament > 0, 255 - darkness)
        inner = self._find_show_through()[SHADING][20:-20, 20:-20]
        self.assertLess(inner.mean(), 0.01)

    def test_crops_and_picture_layers_lose_it(self):
        back = find_leaf_back(self.page, [self.back], self.workspace)
        rows, columns = ORNAMENT
        box = columns.start, rows.start, columns.stop - columns.start, rows.stop - rows.start
        tone = np.rint(255 - self.darkness).astype(np.uint8)[ORNAMENT]
        layer = self.workspace.root / "layer.png"
        cv2.imwrite(str(layer), cv2.merge([tone, tone, tone, np.full_like(tone, 200)]))
        for backs, is_cleared in (({2: back}, True), ({}, False)):
            with self.subTest(is_cleared=is_cleared):
                cropper = AssetCropper(backs)
                crop_path = cropper.crop(self.page, box, self.workspace.root / "crop.png", self.workspace)
                crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
                self.assertEqual(crop[SHOWING].min() > 250, is_cleared)
                finished = cropper.finish_layer(self.page, layer, box, self.workspace.root / "done.png", self.workspace)
                self.assertEqual(finished is not None, is_cleared)
        image = cv2.imread(str(self.workspace.root / "done.png"), cv2.IMREAD_UNCHANGED)
        self.assertTrue((image[..., 3] == 200).all())
        self.assertGreater(image[..., 0][SHOWING].min(), 250)
        self.assertEqual(image[..., 0].min(), tone.min())

    def test_only_pages_with_pictures_are_searched(self):
        box = Box(0, 0, 10, 10)
        regions = [Region("p0000-decoration", RegionType.FIGURE, box, fallback_image="ink.png"),
                   Region("p0001-picture0", RegionType.FIGURE, box, fallback_image="picture.png"),
                   Region("r2", RegionType.TEXT, box), Region("r3", RegionType.FIGURE, box)]
        pages = [replace(self.page, index=index, regions=[region]) for index, region in enumerate(regions)]
        environment = SimpleNamespace(workers=1, workspace=self.workspace)
        with mock.patch.object(assets_stage, "find_leaf_back", side_effect=lambda page, neighbors, _: [
                neighbor.index for neighbor in neighbors]):
            self.assertEqual(assets_stage._find_leaf_backs(SimpleNamespace(pages=pages), environment),
                             {1: [0, 2], 3: [2]})

    def _find_show_through(self) -> np.ndarray:
        back = find_leaf_back(self.page, [self.back, self.other], self.workspace)
        return find_show_through(self.page, back, self.workspace)

    def _write_page(self, index: int, ink: np.ndarray, tone: np.ndarray | None = None) -> Page:
        folder = self.workspace.make_page_folder(index)
        images = PageImages("", *(self.workspace.to_relative(folder / name) for name in ("gray.png", "bilevel.png")))
        bilevel = np.where(ink, 0, 255).astype(np.uint8)
        cv2.imwrite(str(folder / "bilevel.png"), bilevel)
        cv2.imwrite(str(folder / "gray.png"), bilevel if tone is None else np.rint(tone).astype(np.uint8))
        return Page(index, WIDTH, HEIGHT, 150, images)


def draw_text(seed: int, line_pitch: int = 34) -> np.ndarray:
    """A page of made-up words, as ink."""
    random = np.random.default_rng(seed)
    page = np.zeros((HEIGHT, WIDTH), np.uint8)
    for y in range(80, HEIGHT - 60, line_pitch):
        x = 60 + int(random.integers(0, 40))
        while x < WIDTH - 180:
            word = "".join(random.choice(list("abcdefghilmnopqrstuv"), int(random.integers(2, 8))))
            cv2.putText(page, word, (x, y), cv2.FONT_HERSHEY_COMPLEX, 0.8, 1, 2)
            x += cv2.getTextSize(word, cv2.FONT_HERSHEY_COMPLEX, 0.8, 2)[0][0] + int(random.integers(10, 26))
    return page > 0


if __name__ == "__main__":
    unittest.main()
