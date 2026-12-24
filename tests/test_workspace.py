"""One work folder holds one source: another one is refused, the same one (or a copy of it) is not."""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cassiodorus.cli import main
from cassiodorus.shared.core import workspace
from cassiodorus.shared.core.workspace import create_workspace


class SourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.work = self.tmp / "work"

    def write_file(self, name: str, content: bytes) -> Path:
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def assert_refused(self, first: Path, second: Path) -> None:
        held = create_workspace(self.work, first).source
        before = sorted(self.work.iterdir()), held.resolve()
        with self.assertRaises(RuntimeError) as caught:
            create_workspace(self.work, second)
        self.assertIn(str(second), str(caught.exception))
        self.assertIn(str(held), str(caught.exception))
        self.assertEqual((sorted(self.work.iterdir()), held.resolve()), before)

    def test_another_file_is_refused(self):
        self.assert_refused(self.write_file("a.pdf", b"one"), self.write_file("b.pdf", b"two"))

    def test_another_kind_of_source_is_refused(self):
        pdf, folder = self.write_file("a.pdf", b"one"), self.write_file("scans/1.png", b"one").parent
        self.assert_refused(pdf, self.write_file("a.djvu", b"one"))
        self.assert_refused(pdf, folder)
        self.work = self.tmp / "work2"
        self.assert_refused(folder, pdf)

    def test_another_folder_is_refused(self):
        self.assert_refused(self.write_file("a/1.png", b"one").parent, self.write_file("b/1.png", b"two").parent)

    def test_a_folder_that_is_gone_is_not_replaced_by_another(self):
        folder = self.write_file("a/1.png", b"one").parent
        create_workspace(self.work, folder)
        folder.rename(self.tmp / "b")
        with self.assertRaisesRegex(RuntimeError, "already holds another source"):
            create_workspace(self.work, self.tmp / "b")

    def test_the_same_source_is_taken_again(self):
        source = self.write_file("a.PDF", b"one")
        link = self.tmp / "link.pdf"
        link.symlink_to(source)
        for again in (source, source, link, self.work / "source.pdf", self.write_file("copy.pdf", b"one")):
            self.assertEqual(create_workspace(self.work, again).source.read_bytes(), b"one")

    def test_a_folder_may_change_its_contents_or_be_an_identical_copy(self):
        folder = self.write_file("a/1.png", b"one").parent
        create_workspace(self.work, folder)
        shutil.rmtree(folder)  # as the benchmark does when its sample changes
        self.write_file("a/2.png", b"two")
        for again in (folder, self.tmp / "a" / ".." / "a", self.write_file("copy/2.png", b"two").parent):
            self.assertEqual([p.name for p in create_workspace(self.work, again).source.iterdir()], ["2.png"])

    def test_a_copy_stopped_halfway_is_not_taken_for_the_source(self):
        source = self.write_file("a.pdf", b"one")

        def stop_halfway(_, destination):
            Path(destination).write_bytes(b"o")
            raise KeyboardInterrupt

        with mock.patch.object(os, "link", side_effect=OSError("cross-device link")):
            with (mock.patch.object(workspace.shutil, "copy2", side_effect=stop_halfway),
                  self.assertRaises(KeyboardInterrupt)):
                create_workspace(self.work, source)
            for _ in range(2):
                self.assertEqual(create_workspace(self.work, source).source.read_bytes(), b"one")
        self.assertEqual([p.name for p in self.work.iterdir()], ["source.pdf"])


class RunCommandTest(unittest.TestCase):
    def test_another_source_is_a_message_and_leaves_the_work_folder_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "b.pdf").write_bytes(b"b")
            (tmp / "work").mkdir()
            (tmp / "work" / "source.pdf").write_bytes(b"a")
            error_output = io.StringIO()
            with contextlib.redirect_stderr(error_output):
                exit_code = main(["run", str(tmp / "b.pdf"), "--work", str(tmp / "work")])
            self.assertEqual(exit_code, 2)
            self.assertRegex(error_output.getvalue(), r"^cassiodorus: .*use another work folder for .*b\.pdf")
            self.assertEqual([p.name for p in (tmp / "work").iterdir()], ["source.pdf"])


if __name__ == "__main__":
    unittest.main()
