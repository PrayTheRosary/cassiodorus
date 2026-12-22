"""Glyph cuts, the corrector's word rule and neighbour search, discrete-GPU selection, the memory guard."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from cassiodorus.shared.core import gpu, memguard
from cassiodorus.stages.typography import glyphs
from cassiodorus.stages.typography.glyphs import _ink_rows, _neighbours, _peers, _word_edges, _worth_changing
from cassiodorus.shared.model import Box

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
        edges = _word_edges(cols, [Box(20, 0, 30, 10), Box(50, 0, 30, 10)])
        self.assertEqual(edges, [20, 47, 80])

    def test_a_boundary_never_moves_far(self):
        cols = np.full(100, 9)
        cols[25] = 0  # far inside the first letter: not a candidate
        edges = _word_edges(cols, [Box(20, 0, 30, 10), Box(50, 0, 30, 10)])
        self.assertTrue(40 <= edges[1] <= 60)


class InkRowsTest(unittest.TestCase):
    def test_neighbouring_lines_left_out(self):
        inked = np.zeros(70, bool)
        inked[2:8] = True  # a descender of the line above
        inked[20:28] = True  # an accent
        inked[30:52] = True  # the letter
        inked[62:69] = True  # an accent of the line below
        self.assertEqual(_ink_rows(inked, 22, 51), (20, 51))

    def test_no_ink_in_the_box(self):
        inked = np.zeros(30, bool)
        inked[0:3] = True
        self.assertIsNone(_ink_rows(inked, 10, 20))


class WordRuleTest(unittest.TestCase):
    def test_a_non_word_may_become_a_word(self):
        self.assertTrue(_worth_changing("yous", "vous", LEXICON, Counter()))
        self.assertTrue(_worth_changing("tuujours,", "toujours,", LEXICON, Counter()))

    def test_a_real_word_is_never_turned_into_another(self):
        self.assertFalse(_worth_changing("indem", "inden", LEXICON, Counter()))

    def test_a_word_the_book_prints_often_counts_as_real(self):
        self.assertFalse(_worth_changing("yous", "vous", LEXICON, Counter({"yous": 3})))

    def test_changes_the_word_lists_cannot_see_are_left_alone(self):
        self.assertFalse(_worth_changing("Ausſchuß", "Ausschuß", LEXICON, Counter()))

    def test_garbled_words_are_left_alone(self):
        self.assertFalse(_worth_changing("gewe>t", "gehe>t", LEXICON, Counter()))
        self.assertFalse(_worth_changing("yous", "vous-même", LEXICON, Counter()))


class DiscreteGpuTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        _fake_gpu(self.root, 0, 0, 0, None)  # the CPU node
        _fake_gpu(self.root, 1, 160, 0x300, 16 << 30)  # a discrete GPU, 16 GB
        _fake_gpu(self.root, 2, 4, 0x1200, 512 << 20)  # integrated graphics, 512 MB carve-out
        patch = mock.patch.multiple(gpu, TOPOLOGY=self.root / "nodes", PCI=self.root / "pci")
        patch.start()
        self.addCleanup(patch.stop)

    def test_only_gpus_with_their_own_memory_are_used(self):
        self.assertEqual(gpu.discrete_gpus(), [0])
        device, env = gpu.gpu_env("cuda:0", {})
        self.assertEqual((device, env["ROCR_VISIBLE_DEVICES"]), ("cuda:0", "0"))

    def test_no_discrete_gpu_means_the_cpu(self):
        with mock.patch.object(gpu, "MIN_VRAM", 64 << 30):
            self.assertEqual(gpu.gpu_env("cuda:0", {}), ("cpu", {}))

    def test_cpu_work_is_left_alone(self):
        self.assertEqual(gpu.gpu_env("cpu", {"A": "1"}), ("cpu", {"A": "1"}))


class NeighbourSearchTest(unittest.TestCase):
    def setUp(self):
        z = np.random.default_rng(1).normal(size=(300, 8)).astype(np.float32)
        self.z = z / np.linalg.norm(z, axis=1, keepdims=True)

    def brute(self) -> list[set[int]]:
        sim = self.z @ self.z.T
        np.fill_diagonal(sim, -2.0)
        return [set(np.argsort(-row)[:glyphs.NEIGHBOURS]) for row in sim]

    def test_blocks_of_one_row_find_the_same_neighbours(self):
        with mock.patch.object(glyphs, "SEARCH_BYTES", 1):
            near = _neighbours(self.z)
        self.assertEqual([set(r) for r in near], self.brute())
        self.assertEqual([set(r) for r in _neighbours(self.z, workers=4)], self.brute())

    def test_never_its_own_neighbour_among_sampled_peers(self):
        peers = np.arange(0, 300, 2)
        near = _neighbours(self.z, peers)
        self.assertTrue(all(i not in row and set(row) <= set(peers) for i, row in enumerate(near)))

    def test_asking_for_some_rows_gives_their_rows_of_the_full_search(self):
        peers, asked = np.arange(0, 300, 2), np.array([3, 4, 250])
        some, full = _neighbours(self.z, peers, asked=asked), _neighbours(self.z, peers)
        self.assertEqual([set(r) for r in some], [set(full[i]) for i in asked])
        self.assertEqual(_neighbours(self.z, peers, asked=np.zeros(0, np.int64)).shape, (0, glyphs.NEIGHBOURS))

    def test_peers_keep_rare_labels_whole_and_cap_common_ones(self):
        labels = np.array(["e"] * 50 + ["ſ"] * 3)
        with mock.patch.object(glyphs, "PEERS_PER_LABEL", 10):
            peers = _peers(labels)
        self.assertEqual(Counter(labels[peers]), Counter({"e": 10, "ſ": 3}))


class MemoryGuardTest(unittest.TestCase):
    def test_floor_is_a_share_of_memory_but_never_under_the_minimum(self):
        self.assertEqual(memguard.floor_bytes(64 * 2**30), int(6.4 * 2**30))
        self.assertEqual(memguard.floor_bytes(8 * 2**30), 2 * 2**30)

    def test_descendants_include_grandchildren(self):
        child = subprocess.Popen(["sh", "-c", "sleep 30 & wait"])
        try:
            for _ in range(50):
                found = memguard._descendants(os.getpid())
                if len(found) >= 2:
                    break
                subprocess.run(["sleep", "0.05"])
            self.assertIn(child.pid, found)
            self.assertGreaterEqual(len(found), 2)
        finally:
            for pid in memguard._descendants(child.pid):
                os.kill(pid, 9)
            child.kill()
            child.wait()


class KrakenPoolTest(unittest.TestCase):
    def test_one_reader_per_model_and_device_closed_with_the_run(self):
        from cassiodorus.tools import open_resources

        with open_resources() as resources:
            pool = resources.kraken
            first = pool.reader("a.mlmodel", "cpu")
            self.assertIs(pool.reader("a.mlmodel", "cpu"), first)
            self.assertIsNot(pool.reader("a.mlmodel", "cuda:0"), first)
        self.assertEqual(pool._readers, {})  # closed: no worker outlives the run


if __name__ == "__main__":
    unittest.main()
