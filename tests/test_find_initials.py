"""The file that keeps a book's drop caps for the stage that finds their letters (special_blocks/find_initials.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box
from cassiodorus.stages.special_blocks.find_initials import (DROP_CAPS, PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX, Cap,
                                                             make_cap_picture, read_drop_caps, write_drop_caps)


class DropCapFileTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Workspace(Path(folder.name))

    def test_caps_come_back_as_they_were(self):
        ink = np.random.default_rng(1).random((90, 70)) > 0.4
        caps = [Cap(7, Box(100, 200, 80, 90), "l1", ("P", "ſ"), 2.2 / 3, make_cap_picture(ink), "l0"),
                Cap(8, Box(1, 2, 3, 4), None, (), 2.0, make_cap_picture(~ink))]
        write_drop_caps(self.workspace, caps, 5)
        read_caps, dropped_word_count = read_drop_caps(self.workspace)
        self.assertEqual(dropped_word_count, 5)
        self.assertEqual([(c.page, c.box, c.line_id, c.hints, c.height, c.line_id_above) for c in read_caps],
                         [(c.page, c.box, c.line_id, c.hints, c.height, c.line_id_above) for c in caps])
        for cap, read_cap in zip(caps, read_caps):
            self.assertEqual(read_cap.picture.shape, (PICTURE_HEIGHT_PX, PICTURE_WIDTH_PX))
            self.assertTrue((read_cap.picture == cap.picture).all())

    def test_no_caps_is_not_the_same_as_not_looked_for(self):
        write_drop_caps(self.workspace, [], 0)
        self.assertEqual(read_drop_caps(self.workspace), ([], 0))
        write_drop_caps(self.workspace, None, 0)
        self.assertEqual(read_drop_caps(self.workspace), (None, 0))
        self.assertEqual([path.name for path in DROP_CAPS.find_path(self.workspace).parent.iterdir()],
                         ["drop_caps.json"])


if __name__ == "__main__":
    unittest.main()
