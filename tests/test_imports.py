"""The import rule: shared packages import only shared packages; a stage package imports shared packages
and earlier stages' packages, never a later stage's, nor the wiring (tools.py, pipeline.py, cli.py).
The per-stage cache keys rely on it (core/fingerprint.py)."""

from __future__ import annotations

import unittest

from cassiodorus.core.fingerprint import SHARED, STAGE_PACKAGES, imported_packages


class ImportRuleTest(unittest.TestCase):
    def test_shared_packages_import_only_shared_ones(self):
        for package in SHARED:
            self.assertLessEqual(imported_packages(package), set(SHARED), package)

    def test_stages_import_shared_packages_and_earlier_stages_only(self):
        for i, package in enumerate(STAGE_PACKAGES):
            allowed = set(SHARED) | set(STAGE_PACKAGES[:i]) | {"__init__"}
            self.assertLessEqual(imported_packages(package), allowed, package)

    def test_stage_packages_are_the_pipelines_stages_in_order(self):
        from cassiodorus.pipeline import STAGES

        self.assertEqual([s.__module__.split(".")[1] for s in STAGES], list(STAGE_PACKAGES))
