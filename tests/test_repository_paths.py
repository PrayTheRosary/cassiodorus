"""Where Tesseract's own models are looked for."""

from __future__ import annotations

import unittest
from pathlib import Path

from cassiodorus.shared.core.repository_paths import MODELS, SYSTEM_TESSDATA
from cassiodorus.shared.engines import tesseract_models
from cassiodorus.shared.text import lexicon


class TessdataTest(unittest.TestCase):
    def test_ubuntu_folder_or_the_flat_folder_of_links(self) -> None:
        ubuntu = Path("/usr/share/tesseract-ocr/5/tessdata")
        self.assertEqual(SYSTEM_TESSDATA, ubuntu if ubuntu.is_dir() else MODELS / "tessdata_flat")

    def test_one_folder_for_every_reader(self) -> None:
        self.assertEqual(tesseract_models.SYSTEM_TESSDATA, SYSTEM_TESSDATA)
        self.assertEqual(lexicon.TESSDATA, SYSTEM_TESSDATA)


if __name__ == "__main__":
    unittest.main()
