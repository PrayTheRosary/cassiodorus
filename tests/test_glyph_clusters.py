"""Glyph cuts, the corrector's word rule and neighbour search, discrete-GPU selection, the memory guard."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cassiodorus.shared.core import gpu, memory_guard
from cassiodorus.shared.core.network_guard import NetworkBlockedError, block_network
from cassiodorus.shared.core.worker_processes import create_process_pool
from cassiodorus.stages.font_loop import glyph_clusters
from cassiodorus.stages.font_loop.glyph_clusters import (
    _find_ink_rows,
    _find_neighbors,
    _sample_peers,
    _find_cut_columns,
    _is_worth_changing,
)
from cassiodorus.shared.model import Box, Glyph, Line, Word

LEXICON = [frozenset({"vous", "toujours", "garçons", "inden", "indem", "ausschuss"})]


def _fake_gpu(root: Path, node: int, simd: int, location: int, vram: int | None) -> None:
    props = root / "nodes" / str(node)
    props.mkdir(parents=True)
    (props / "properties").write_text(f"cpu_cores_count 0\nsimd_count {simd}\nlocation_id {location}\ndomain 0\n")
    if vram is not None:
        bus = location >> 8
        dev = root / "pci" / f"0000:{bus:02x}:00.0"
        dev.mkdir(parents=True)
        (dev / "mem_info_vram_total").write_text(str(vram))


class CutTest(unittest.TestCase):
    def test_boundary_moves_to_the_emptiest_column_near_tesseracts(self):
        cols = np.full(100, 9)
        cols[47] = 0  # the gap between the two letters, two columns left of Tesseract's boundary
        edges = _find_cut_columns(cols, [Box(20, 0, 30, 10), Box(50, 0, 30, 10)])
        self.assertEqual(edges, [20, 47, 80])

    def test_a_boundary_never_moves_far(self):
        cols = np.full(100, 9)
        cols[25] = 0  # far inside the first letter: not a candidate
        edges = _find_cut_columns(cols, [Box(20, 0, 30, 10), Box(50, 0, 30, 10)])
        self.assertTrue(40 <= edges[1] <= 60)


def _connect(_job: int) -> None:
    socket.create_connection(("127.0.0.1", 9), timeout=1)


class ProcessPoolTest(unittest.TestCase):
    def test_workers_may_not_use_the_network_either(self):
        with create_process_pool(1, int) as pool, self.assertRaises(NetworkBlockedError):
            list(pool.map(_connect, [0]))


class RecutTest(unittest.TestCase):
    """Recutting against a plain reference: a resize for every candidate cut."""

    @staticmethod
    def _book(height: int, words: int = 12) -> tuple[glyph_clusters._BookGlyphs, dict, dict]:
        """Words "abab" of blocks and bars on one page, their cuts off by up to 5 columns."""
        rng = np.random.default_rng(1)
        page = np.zeros((height + 20, words * 160), np.uint8)
        data = glyph_clusters._BookGlyphs()
        line = SimpleNamespace(box=Box(0, 10, page.shape[1], height))
        for w in range(words):
            edges = [w * 160 + 10 + 30 * k for k in range(5)]
            for k in range(4):
                a = edges[k]
                page[14:height + 4, a + 4:a + (10 if k % 2 else 26)] = 1
                page[14:20, a + 4:a + 26] = 1
            cuts = [edges[0], *(e + int(rng.integers(-5, 6)) for e in edges[1:4]), edges[4]]
            data.words[(0, "l", w)] = list(range(4 * w, 4 * w + 4))
            data.glyphs += [glyph_clusters._Glyph(0, line, w, k, "ab"[k % 2], cuts[k], cuts[k + 1], False)
                            for k in range(4)]
        data.allocate()
        inks = {0: glyph_clusters._PageInk(np.packbits(page, axis=1), page.shape[1])}
        glyph_clusters._update_cuts_and_fits(data, inks, {})
        protos = glyph_clusters._build_prototypes(data)
        glyph_clusters._update_cuts_and_fits(data, inks, protos)
        return data, inks, protos

    def test_shapes_equal_a_resize_for_each_cut(self):
        for height in (24, 32, 57):  # enlarged, unchanged, shrunk
            data, inks, _ = self._book(height)
            starts, ends = np.array([10, 12, 40]), np.array([41, 97, 73])
            rows = inks[0].rows(10, 10 + height)
            got = glyph_clusters._WordInk(rows, height, 10, 130).shapes(starts, ends)
            for shape, a, b in zip(got, starts, ends):
                want = glyph_clusters._frame_cut(rows, height, a, b).reshape(glyph_clusters.CUT_HEIGHT_PX,
                                                                             glyph_clusters.CUT_WIDTH_PX).T.ravel()
                np.testing.assert_allclose(shape, want, atol=1e-4)

    def test_moves_improve_the_fit_and_neighbours_stay_joined(self):
        data, inks, protos = self._book(57)
        before = float(data.fit_distances.sum())
        moved = glyph_clusters._recut_book(data, inks, protos)
        self.assertTrue(moved)
        for members in data.words.values():
            for a, b in zip(members, members[1:]):
                self.assertEqual(data.glyphs[a].x1, data.glyphs[b].x0)
        glyph_clusters._update_cuts_and_fits(data, inks, protos)
        self.assertLess(float(data.fit_distances.sum()), before)

    def test_processes_give_the_same_cuts(self):
        results = []
        for workers in (1, 2):
            data, inks, protos = self._book(57)
            with mock.patch.object(glyph_clusters, "MIN_GLYPHS_FOR_PROCESS_POOL",
                                   0), block_network():  # as in a `local` run
                moved = glyph_clusters._recut_book(data, inks, protos, workers=workers)
            results.append((moved, [(g.x0, g.x1) for g in data.glyphs]))
        self.assertEqual(*results)

    def test_processes_give_the_same_projections(self):
        data, inks, _ = self._book(57, words=24)  # more glyphs than DIMS
        rows, z = glyph_clusters._project_sharp_shapes(data, inks)
        with mock.patch.object(glyph_clusters, "MIN_GLYPHS_FOR_PROCESS_POOL", 0), block_network():
            pooled_rows, pooled = glyph_clusters._project_sharp_shapes(data, inks, workers=2)
        self.assertEqual(rows, list(range(len(data.glyphs))))
        self.assertEqual(rows, pooled_rows)
        np.testing.assert_array_equal(z, pooled)

    def test_only_boundaries_beside_the_named_glyphs_move(self):
        data, inks, protos = self._book(57)
        self.assertLessEqual(glyph_clusters._recut_book(data, inks, protos, allowed_glyphs={5}), {4, 5, 6})

    def test_words_cut_in_the_paper_between_their_letters_stay_so(self):
        moved_glyphs = glyph_clusters._recut_book(*self._book(57))
        word = min(moved_glyphs) // 4  # of four letters
        data, inks, protos = self._book(57)
        data.is_parted[4 * word:4 * word + 4] = True
        self.assertEqual({k for k in moved_glyphs if k // 4 != word}, glyph_clusters._recut_book(data, inks, protos))


class InkRowsTest(unittest.TestCase):
    def test_neighbouring_lines_left_out(self):
        inked = np.zeros(70, bool)
        inked[2:8] = True  # a descender of the line above
        inked[20:28] = True  # an accent
        inked[30:52] = True  # the letter
        inked[62:69] = True  # an accent of the line below
        self.assertEqual(_find_ink_rows(inked, 22, 51), (20, 51))

    def test_no_ink_in_the_box(self):
        inked = np.zeros(30, bool)
        inked[0:3] = True
        self.assertIsNone(_find_ink_rows(inked, 10, 20))

    def test_a_letter_whose_dots_alone_were_boxed_gets_its_body(self):
        page = np.zeros((160, 200), np.uint8)
        page[10:18, 70:90] = 1  # a descender of the line above
        for x in (10, 40, 70, 100):
            page[40:80, x:x + 20] = 1  # four letters...
        page[30:35, 72:76] = page[30:35, 84:88] = 1  # ...the third with dots...
        page[76:88, 130:136] = 1  # ...and a comma, above it a stroke that is none of its own
        page[50:70, 128:131] = 1
        page[100:140, 10:30] = 1  # the line below
        for line_top, comma_box, mark_text in ((38, Box(130, 76, 6, 12), ","), (28, Box(130, 76, 6, 12), ","),
                                               (38, Box(130, 30, 6, 4), "'")):
            glyphs = [Glyph("N", Box(10, 40, 20, 40)), Glyph("O", Box(40, 40, 20, 40)), Glyph("Ë", Box(72, 30, 4, 5)),
                      Glyph("S", Box(100, 40, 20, 40)), Glyph(mark_text, comma_box)]
            word = Word("NOËS,", Box(10, 30, 130, 58), glyphs=glyphs)
            line = Line("l", Box(10, line_top, 130, 90 - line_top), [word])
            data = glyph_clusters._BookGlyphs()
            cuts = (10, 35, 65, 95, 125, 137)
            data.glyphs = [glyph_clusters._Glyph(0, line, 0, k, g.text, cuts[k], cuts[k + 1], False)
                           for k, g in enumerate(glyphs)]
            glyph_clusters._write_boxes(data, {0: glyph_clusters._PageInk(np.packbits(page, axis=1), 200)})
            self.assertEqual([(g.box.y, g.box.bottom) for g in glyphs[:4]], [(40, 80), (40, 80), (30, 80), (40, 80)])
            self.assertEqual(glyphs[2].box, Box(65, 30, 30, 50))
            # a mark has no ink half-way up its line
            self.assertEqual((glyphs[4].box.y, glyphs[4].box.bottom), (76, 88) if mark_text == "," else (30, 34))


class WordRuleTest(unittest.TestCase):
    def test_a_non_word_may_become_a_word(self):
        self.assertTrue(_is_worth_changing("yous", "vous", LEXICON, Counter()))
        self.assertTrue(_is_worth_changing("tuujours,", "toujours,", LEXICON, Counter()))

    def test_a_real_word_is_never_turned_into_another(self):
        self.assertFalse(_is_worth_changing("indem", "inden", LEXICON, Counter()))

    def test_a_word_the_book_prints_often_counts_as_real(self):
        self.assertFalse(_is_worth_changing("yous", "vous", LEXICON, Counter({"yous": 3})))

    def test_changes_the_word_lists_cannot_see_are_left_alone(self):
        self.assertFalse(_is_worth_changing("Ausſchuß", "Ausschuß", LEXICON, Counter()))

    def test_garbled_words_are_left_alone(self):
        self.assertFalse(_is_worth_changing("gewe>t", "gehe>t", LEXICON, Counter()))
        self.assertFalse(_is_worth_changing("yous", "vous-même", LEXICON, Counter()))


class DiscreteGpuTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        _fake_gpu(self.root, 0, 0, 0, None)  # the CPU node
        _fake_gpu(self.root, 1, 160, 0x300, 16 << 30)  # a discrete GPU, 16 GB
        _fake_gpu(self.root, 2, 4, 0x1200, 512 << 20)  # integrated graphics, 512 MB carve-out
        patch = mock.patch.multiple(gpu, KFD_TOPOLOGY_FOLDER=self.root / "nodes", PCI_DEVICES_FOLDER=self.root / "pci")
        patch.start()
        self.addCleanup(patch.stop)

    def test_only_gpus_with_their_own_memory_are_used(self):
        self.assertEqual(gpu.find_discrete_gpus(), [0])
        device, env = gpu.build_gpu_environment("cuda:0", {})
        self.assertEqual((device, env["ROCR_VISIBLE_DEVICES"]), ("cuda:0", "0"))

    def test_no_discrete_gpu_means_the_cpu(self):
        with mock.patch.object(gpu, "MIN_DISCRETE_VRAM_BYTES", 64 << 30):
            self.assertEqual(gpu.build_gpu_environment("cuda:0", {}), ("cpu", {}))

    def test_cpu_work_is_left_alone(self):
        self.assertEqual(gpu.build_gpu_environment("cpu", {"A": "1"}), ("cpu", {"A": "1"}))

    def test_an_apple_chip_is_asked_for_its_own_graphics(self):
        for system, machine, device in (("darwin", "arm64", "mps"), ("darwin", "x86_64", "cuda:0"),
                                        ("linux", "aarch64", "cuda:0"), ("linux", "x86_64", "cuda:0")):
            with mock.patch.object(gpu.sys, "platform", system), mock.patch.object(gpu.platform, "machine",
                                                                                   lambda: machine):
                self.assertEqual(gpu.choose_default_device(), device)
        self.assertEqual(gpu.build_gpu_environment("mps", {"A": "1"}), ("mps", {"A": "1"}))


class NeighbourSearchTest(unittest.TestCase):
    def setUp(self):
        z = np.random.default_rng(1).normal(size=(300, 8)).astype(np.float32)
        self.z = z / np.linalg.norm(z, axis=1, keepdims=True)

    def brute(self) -> list[set[int]]:
        sim = self.z @ self.z.T
        np.fill_diagonal(sim, -2.0)
        return [set(np.argsort(-row)[:glyph_clusters.NEIGHBOR_COUNT]) for row in sim]

    def test_blocks_of_one_row_find_the_same_neighbours(self):
        with mock.patch.object(glyph_clusters, "MAX_SEARCH_MEMORY_BYTES", 1):
            near = _find_neighbors(self.z)
        self.assertEqual([set(r) for r in near], self.brute())
        self.assertEqual([set(r) for r in _find_neighbors(self.z, workers=4)], self.brute())

    def test_never_its_own_neighbour_among_sampled_peers(self):
        peers = np.arange(0, 300, 2)
        near = _find_neighbors(self.z, peers)
        self.assertTrue(all(i not in row and set(row) <= set(peers) for i, row in enumerate(near)))

    def test_asking_for_some_rows_gives_their_rows_of_the_full_search(self):
        peers, asked = np.arange(0, 300, 2), np.array([3, 4, 250])
        some, full = _find_neighbors(self.z, peers, query_rows=asked), _find_neighbors(self.z, peers)
        self.assertEqual([set(r) for r in some], [set(full[i]) for i in asked])
        self.assertEqual(_find_neighbors(self.z, peers, query_rows=np.zeros(0, np.int64)).shape,
                         (0, glyph_clusters.NEIGHBOR_COUNT))

    def test_peers_keep_rare_labels_whole_and_cap_common_ones(self):
        labels = np.array(["e"] * 50 + ["ſ"] * 3)
        with mock.patch.object(glyph_clusters, "MAX_PEERS_PER_LABEL", 10):
            peers = _sample_peers(labels)
        self.assertEqual(Counter(labels[peers]), Counter({"e": 10, "ſ": 3}))


class MemoryGuardTest(unittest.TestCase):
    def test_floor_is_a_share_of_memory_but_never_under_the_minimum(self):
        self.assertEqual(memory_guard.compute_floor_bytes(64 * 2**30), int(6.4 * 2**30))
        self.assertEqual(memory_guard.compute_floor_bytes(8 * 2**30), 2 * 2**30)

    @unittest.skipUnless(Path("/proc").is_dir(), "the memory guard reads Linux's /proc")
    def test_descendants_include_grandchildren(self):
        child = subprocess.Popen(["sh", "-c", "sleep 30 & wait"])
        try:
            for _ in range(50):
                found = memory_guard._find_descendants(os.getpid())
                if len(found) >= 2:
                    break
                subprocess.run(["sleep", "0.05"])
            self.assertIn(child.pid, found)
            self.assertGreaterEqual(len(found), 2)
        finally:
            for pid in memory_guard._find_descendants(child.pid):
                os.kill(pid, 9)
            child.kill()
            child.wait()


class KrakenPoolTest(unittest.TestCase):
    def test_one_reader_per_model_and_device_closed_with_the_run(self):
        from cassiodorus.toolkit import open_resources

        with open_resources() as resources:
            pool = resources.kraken
            first = pool.get_reader("a.mlmodel", "cpu")
            self.assertIs(pool.get_reader("a.mlmodel", "cpu"), first)
            self.assertIsNot(pool.get_reader("a.mlmodel", "cuda:0"), first)
        self.assertEqual(pool._readers, {})  # closed: no worker outlives the run


if __name__ == "__main__":
    unittest.main()
