"""What a stage's cache key covers: the code it runs, its tools' setup, its models' contents."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cassiodorus.shared.core.code_fingerprint import PACKAGE_ROOT, _find_module_file, _read_module, hash_stage_code
from cassiodorus.shared.core.tool_identity import (
    describe, find_tool_modules, hash_model_files, list_program_versions)
from cassiodorus.shared.core.workspace import is_current
from cassiodorus.shared.engines.kraken_reader import KrakenLayout, SecondReader
from cassiodorus.shared.engines import tesseract_reader
from cassiodorus.shared.engines.tesseract_reader import TesseractConfig, TesseractRecognizer
from cassiodorus.toolkit import build_default_toolkit

VERSION = "cassiodorus.shared.engines.tesseract_reader.get_tesseract_version"


def reached(*modules: str) -> set[str]:
    todo, seen = [_find_module_file(m) for m in modules], set()
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo += _read_module(path)[1]
    return {str(p.relative_to(PACKAGE_ROOT)) for p in seen}


class CodeTest(unittest.TestCase):
    def test_a_reading_stage_covers_its_tools_modules(self):
        tools = build_default_toolkit().list_modules(("layout",))
        self.assertIn("cassiodorus.shared.engines.tesseract_reader", tools)
        self.assertNotEqual(hash_stage_code("layout"), hash_stage_code("layout", tools))

    def test_the_kraken_worker_counts_though_it_is_run_and_not_imported(self):
        self.assertIn("shared/engines/kraken_worker.py", reached("shared.engines.kraken_reader"))

    def test_the_writer_does_not_depend_on_the_readers(self):
        self.assertNotIn("shared/engines/tesseract_reader.py", reached("stages.emit.latex_page",
                                                                       "stages.emit.alto_xml"))

    def test_comments_and_docstrings_do_not_count(self):
        with tempfile.TemporaryDirectory(dir=PACKAGE_ROOT / "shared") as d:
            a, b, c = (Path(d) / n for n in ("a.py", "b.py", "c.py"))
            a.write_text('"""One."""\ndef f():\n    return 1\n')
            b.write_text('"""Two."""\n# why\ndef f():\n    """Doc."""\n    return 1\n')
            c.write_text("def f():\n    return 2\n")
            self.assertEqual(_read_module(a)[0], _read_module(b)[0])
            self.assertNotEqual(_read_module(a)[0], _read_module(c)[0])


class ToolTest(unittest.TestCase):
    def test_setup_shows_through_wrapping_tools(self):
        def second(mode: str) -> SecondReader:
            return SecondReader(TesseractRecognizer(TesseractConfig(mode=mode), "Latn"))

        self.assertNotEqual(describe(second("lang")), describe(second("script")))
        self.assertEqual(find_tool_modules([second("lang")]),
                         {"cassiodorus.shared.engines.kraken_reader", "cassiodorus.shared.engines.tesseract_reader"})

    def test_a_model_trained_again_under_its_name_is_a_new_model(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "Latin.traineddata"
            model.write_bytes(b"one")
            recognizer = TesseractRecognizer(TesseractConfig(tessdata=d), "Latn")
            before = hash_model_files([recognizer])
            model.write_bytes(b"other")
            self.assertNotEqual(before, hash_model_files([recognizer]))

    def test_another_version_of_tesseract_reads_again(self):
        tools = build_default_toolkit()
        with mock.patch(VERSION, return_value="5.3.4"):
            before = {slot: tools.describe((slot,)) for slot in ("layout", "recognizers", "second_reader")}
            self.assertEqual(before["layout"], tools.describe(("layout",)))
            # through the tools that hold it: the Kraken layout probes the book with Tesseract
            self.assertEqual(list_program_versions([KrakenLayout(), None]), "tesseract 5.3.4")
        with mock.patch(VERSION, return_value="5.5.6"):
            self.assertNotEqual(before["layout"], tools.describe(("layout",)))
            self.assertNotEqual(before["recognizers"], tools.describe(("recognizers",)))
            self.assertEqual(before["second_reader"], tools.describe(("second_reader",)))  # it does not use it


class CachedReadTest(unittest.TestCase):
    def test_a_read_by_another_version_of_tesseract_is_made_again(self):
        def read(image, model, psm, tessdata=""):
            return (tesseract_reader._build_hocr_head() + f"<p>read {next(count)}</p>"
                    + tesseract_reader._HOCR_TAIL)

        with tempfile.TemporaryDirectory() as d, mock.patch.object(tesseract_reader, "read_hocr", read):
            count = iter(range(9))
            image = Path(d) / "gray.png"
            image.write_bytes(b"x")
            config = TesseractConfig(tessdata=d)
            with mock.patch(VERSION, return_value="5.3.4"):
                first = config.get_hocr(image, "Latin", 3)
                self.assertEqual(config.get_hocr(image, "Latin", 3), first)
            with mock.patch(VERSION, return_value="5.5.6"):
                second = config.get_hocr(image, "Latin", 3)
                self.assertIn("read 1", second)
                self.assertIn("tesseract 5.5.6", second)
                self.assertEqual(config.get_hocr(image, "Latin", 3), second)

    def test_a_read_holds_until_its_image_or_model_changes(self):
        with tempfile.TemporaryDirectory() as d:
            image, model, read = (Path(d) / n for n in ("page.png", "Latin.traineddata", "page.hocr"))
            for f in (image, model):
                f.write_text("x")
            self.assertFalse(is_current(read, image, [model]))
            read.write_text("x")
            later = image.stat().st_mtime + 60
            os.utime(read, (later, later))
            self.assertTrue(is_current(read, image, [model]))
            os.utime(model, (later + 60, later + 60))
            self.assertFalse(is_current(read, image, [model]))


if __name__ == "__main__":
    unittest.main()
