"""The import rule: shared packages import only shared packages; a stage package imports shared packages
and earlier stages' packages, never a later stage's, nor the wiring (toolkit.py, pipeline.py, cli.py);
the pipeline never imports the offline packages (benchmarks, training). The per-stage cache keys rely
on it (shared/core/code_fingerprint.py)."""

from __future__ import annotations

import unittest

from cassiodorus.shared.core.code_fingerprint import (
    OFFLINE_PACKAGES,
    PACKAGE_ROOT,
    SHARED_PACKAGES,
    STAGE_PACKAGES,
    find_imported_packages,
)


class ImportRuleTest(unittest.TestCase):
    def test_shared_packages_import_only_shared_ones(self):
        for package in SHARED_PACKAGES:
            self.assertLessEqual(find_imported_packages(package), set(SHARED_PACKAGES), package)

    def test_stages_import_shared_packages_and_earlier_stages_only(self):
        for i, package in enumerate(STAGE_PACKAGES):
            allowed = set(SHARED_PACKAGES) | set(STAGE_PACKAGES[:i]) | {"__init__"}
            self.assertLessEqual(find_imported_packages(package), allowed, package)

    def test_stage_packages_are_the_pipelines_stages_in_order(self):
        from cassiodorus.pipeline import STAGES

        self.assertEqual([s.__module__.split(".")[2] for s in STAGES], list(STAGE_PACKAGES))

    def test_every_package_is_in_a_group(self):
        for group, names in (("shared", SHARED_PACKAGES), ("stages", STAGE_PACKAGES), ("offline", OFFLINE_PACKAGES)):
            found = {d.name for d in (PACKAGE_ROOT / group).iterdir() if (d / "__init__.py").exists()}
            self.assertEqual(found, set(names), group)
        self.assertTrue(set(SHARED_PACKAGES) and set(OFFLINE_PACKAGES))

    def test_pipeline_wiring_never_imports_offline_packages(self):
        import ast

        for module in ("pipeline.py", "toolkit.py"):
            tree = ast.parse((PACKAGE_ROOT / module).read_text())
            names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
            self.assertFalse({m for m in names if "offline" in m.split(".")}, module)
