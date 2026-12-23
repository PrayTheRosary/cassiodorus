"""fetch-models: downloads are checked against the manifest's checksums; a present file is kept."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from cassiodorus.offline.release.fetch_models import _download


class DownloadTest(unittest.TestCase):
    def test_downloads_checks_and_keeps(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src.bin"
            source.write_bytes(b"weights")
            sha = hashlib.sha256(b"weights").hexdigest()
            dest = Path(tmp) / "out" / "model.traineddata"
            self.assertIn("downloaded", _download(source.as_uri(), dest, sha))
            self.assertEqual(dest.read_bytes(), b"weights")
            self.assertIn("present", _download(source.as_uri(), dest, sha))
            with self.assertRaises(RuntimeError):
                _download(source.as_uri(), Path(tmp) / "other.traineddata", "0" * 64)
            self.assertFalse((Path(tmp) / "other.traineddata").exists())
            self.assertFalse((Path(tmp) / "other.traineddata.part").exists())


if __name__ == "__main__":
    unittest.main()
