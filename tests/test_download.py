"""The corpus downloader: which scan a Wikisource index's pages belong to."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "corpus" / "download.py"
_spec = importlib.util.spec_from_file_location("corpus_download", SCRIPT)
download = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(download)


def page(n: int, title: str) -> dict:
    return {"n": n, "label": "", "title": title, "revid": 1, "quality": 3, "wikitext": "text " * 100}


class PagesInScanTest(unittest.TestCase):
    def test_pages_take_their_numbers_from_the_file_their_titles_name(self):
        name, pages = download.match_pages_to_scan([page(1, "Strona:Kometa.djvu/07"), page(2, "Strona:Kometa.djvu/10")])
        self.assertEqual(name, "Kometa.djvu")
        self.assertEqual([p["n"] for p in pages], [7, 10])

    def test_of_several_volumes_the_one_with_the_most_pages(self):
        name, pages = download.match_pages_to_scan([page(1, "Strona:Tom I.djvu/1"), page(2, "Strona:Tom II.djvu/1"),
                                              page(3, "Strona:Tom II.djvu/2")])
        self.assertEqual((name, [p["n"] for p in pages]), ("Tom II.djvu", [1, 2]))

    def test_separate_page_images_have_no_scan(self):
        self.assertEqual(download.match_pages_to_scan([page(1, "Seite:Buch 001.jpg"), page(2, "Seite:Buch 002.jpg")]), ("", []))


class WikisourceTest(unittest.TestCase):
    def test_an_index_with_another_name_than_its_scan(self):
        row = {"url": "https://pl.wikisource.org/wiki/Indeks:Kometa_(Lewestam)", "scan_url": "", "split": "train"}

        def api(wiki, **params):
            found = params["titles"] == "File:Kometa.djvu"
            return {"query": {"pages": [{"imageinfo": [{"url": "https://example.org/k/Kometa.djvu"}]} if found else {}]}}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(download, "DATA_DIR", Path(tmp)), \
                mock.patch.object(download, "call_api", api), \
                mock.patch.object(download, "fetch_wikisource_pages", lambda *_: [page(1, "Strona:Kometa.djvu/03")]), \
                mock.patch.object(download, "fetch", lambda url, kind="file", data=None: url.encode()):
            book = download.get_wikisource_book(row)
            self.assertEqual((book / "scan.djvu").read_text(), "https://example.org/k/Kometa.djvu")
            self.assertEqual(json.loads((book / "pages.jsonl").read_text())["n"], 3)
            self.assertEqual(json.loads((book / "meta.json").read_text())["scan_file"], "scan.djvu")


if __name__ == "__main__":
    unittest.main()
