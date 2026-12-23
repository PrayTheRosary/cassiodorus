"""What a stage's cache key covers: the code it runs, its tools' setup, its models' contents."""

import os
import tempfile
import unittest
from pathlib import Path

from cassiodorus.shared.core.code_fingerprint import PACKAGE, _module_file, _read_module, stage_code
from cassiodorus.shared.core.tool_identity import describe, model_hashes, tool_modules
from cassiodorus.shared.core.workspace import is_current
from cassiodorus.shared.engines.kraken_reader import SecondReader
from cassiodorus.shared.engines.tesseract_reader import TesseractConfig, TesseractRecognizer
from cassiodorus.toolkit import default_toolkit


def reached(*modules: str) -> set[str]:
    todo, seen = [_module_file(m) for m in modules], set()
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo += _read_module(path)[1]
    return {str(p.relative_to(PACKAGE)) for p in seen}


class CodeTest(unittest.TestCase):
    def test_a_reading_stage_covers_its_tools_modules(self):
        tools = default_toolkit().modules(("layout",))
        self.assertIn("cassiodorus.shared.engines.tesseract_reader", tools)
        self.assertNotEqual(stage_code("layout"), stage_code("layout", tools))

    def test_the_kraken_worker_counts_though_it_is_run_and_not_imported(self):
        self.assertIn("shared/engines/kraken_worker.py", reached("shared.engines.kraken_reader"))

    def test_the_writer_does_not_depend_on_the_readers(self):
        self.assertNotIn("shared/engines/tesseract_reader.py", reached("stages.emit.latex_page", "stages.emit.alto_xml"))

    def test_comments_and_docstrings_do_not_count(self):
        with tempfile.TemporaryDirectory(dir=PACKAGE / "shared") as d:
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
        self.assertEqual(tool_modules([second("lang")]),
                         {"cassiodorus.shared.engines.kraken_reader", "cassiodorus.shared.engines.tesseract_reader"})

    def test_a_model_trained_again_under_its_name_is_a_new_model(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "Latin.traineddata"
            model.write_bytes(b"one")
            recognizer = TesseractRecognizer(TesseractConfig(tessdata=d), "Latn")
            before = model_hashes([recognizer])
            model.write_bytes(b"other")
            self.assertNotEqual(before, model_hashes([recognizer]))


class CachedReadTest(unittest.TestCase):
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
