"""Staves of music taken off a page before it is read, and kept as images."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.engines.music_staves import find_staves, remove_staves
from cassiodorus.shared.model import Page, PageImages, RegionType
from cassiodorus.stages.special_blocks.page_decoration import decorate_page

HEIGHT, WIDTH, STEP = 2600, 1800, 24


def staff(ink: np.ndarray, x0: int, x1: int, y: int, lines: int = 4, lean: float = 0.0, notes: int = 8) -> None:
    """Draws a staff with notes on and between its lines."""
    for n in range(lines):
        cv2.line(ink, (x0, y + n * STEP), (x1, round(y + n * STEP + lean * (x1 - x0))), 1, 2)
    for n in range(notes):
        x = x0 + 60 + n * (x1 - x0 - 100) // notes
        middle = round(y + (n % (2 * lines - 1)) * STEP / 2 + lean * (x - x0))
        ink[middle - 9:middle + 10, x:x + 20] = 1


def blank() -> np.ndarray:
    return np.zeros((HEIGHT, WIDTH), np.uint8)


class FindStavesTest(unittest.TestCase):
    def test_two_columns_of_chant(self):
        ink = blank()
        for y in (300, 500, 700):
            staff(ink, 200, 870, y)
            staff(ink, 900, 1600, y, lean=0.01)
        cv2.line(ink, (885, 250), (885, 900), 1, 2)  # the rule between them is no staff's
        found = find_staves(ink)
        self.assertEqual(len(found), 6)
        self.assertEqual({s.lines for s in found}, {4})
        for s in found:
            self.assertTrue(s.box.right <= 885 or s.box.x >= 887, s.box)
        left = remove_staves(ink, found, 0)
        self.assertGreater(left[250:900, 884:887].sum(), 600)
        self.assertEqual(int(left.sum()), int(left[:, 880:890].sum()))  # nothing else is left

    def test_worn_lines_and_a_note_below(self):
        ink = blank()
        staff(ink, 200, 1000, 400)
        staff(ink, 200, 1000, 800)  # a whole one, that shows how far the lines lie apart
        for n, step in ((1, 70), (3, 45)):
            for x in range(200, 1000, step):
                ink[400 + n * STEP - 3:400 + n * STEP + 4, x:x + step // 2] = 0
        ink[490:508, 600:620] = 1  # just under the staff
        found = find_staves(ink)
        self.assertEqual([s.lines for s in found], [4, 4])
        self.assertEqual(int(remove_staves(ink, found, 0).sum()), 0)

    def test_a_drop_cap_under_the_clef_stays_whole(self):
        """The clef's stem runs down into the initial, and the last line of the staff through it."""
        ink = blank()
        staff(ink, 200, 1000, 400)
        ink[400 - 4:400 + 3 * STEP - 14, 210:213] = 1  # the clef's stem...
        ink[400:400 + 12, 204:222] = 1
        cap = np.zeros_like(ink)
        cap[400 + 3 * STEP - 14:400 + 3 * STEP + 70, 200:255] = 1  # ...ends on the initial
        [found] = find_staves(ink | cap)
        left = remove_staves(ink | cap, [found], 0)
        self.assertLess(int((left != cap).sum()), 5)

    def test_music_of_five_lines(self):
        ink = blank()
        staff(ink, 200, 1600, 400, lines=5)
        self.assertEqual([s.lines for s in find_staves(ink)], [5])

    def test_frames_tables_and_text_are_none(self):
        ink = blank()
        for n in range(4):  # a frame, its lines close to each other and nothing on them
            cv2.line(ink, (100, 100 + n * STEP), (1700, 100 + n * STEP), 1, 2)
        for n in range(6):  # a table, with print in its rows that touches no line
            cv2.line(ink, (200, 400 + n * 34), (1000, 400 + n * 34), 1, 2)
            for x in range(220, 980, 24):
                ink[400 + n * 34 + 10:400 + n * 34 + 25, x:x + 4] = 1
        for y in range(1000, 1400, 40):  # lines of text
            for x in range(200, 1500, 16):
                ink[y:y + 20, x:x + 4] = ink[y + 16:y + 20, x:x + 10] = 1
        self.assertEqual(find_staves(ink), [])

    def test_no_staves_change_nothing(self):
        ink = blank()
        self.assertIs(remove_staves(ink, [], 0), ink)


class KeptTest(unittest.TestCase):
    def test_staves_become_images_of_their_ink(self):
        ink = blank()
        staff(ink, 200, 1000, 400)
        staff(ink, 200, 1000, 700, lines=5)
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            where = workspace.make_page_folder(0)
            where.mkdir(parents=True, exist_ok=True)
            for name in ("gray", "bilevel"):
                cv2.imwrite(str(where / f"{name}.png"), (1 - ink) * 255)
            rel = {name: workspace.to_relative(where / f"{name}.png") for name in ("gray", "bilevel")}
            page = Page(0, WIDTH, HEIGHT, 300.0, PageImages(rel["gray"], gray=rel["gray"], bilevel=rel["bilevel"]))
            page, caps, dropped = decorate_page(page, 40.0, None, workspace)
            self.assertEqual([r.type for r in page.regions], [RegionType.CHANT, RegionType.MUSIC])
            image = cv2.imread(str(workspace.to_absolute(page.regions[0].fallback_image)), cv2.IMREAD_UNCHANGED)
            box = page.regions[0].box
            self.assertEqual(image.shape, (box.h, box.w, 4))
            shown = ink[box.y:box.bottom, box.x:box.right] > 0
            self.assertTrue((image[..., 3][shown] > 0).all())


if __name__ == "__main__":
    unittest.main()
