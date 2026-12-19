"""One package per pipeline stage. A stage imports shared packages and earlier stages only.

In pipeline order (pipeline.STAGES is the authority; tests/test_imports.py checks this list against it):
0 ingest, 1 preprocess, 2 layout, 3 recognize, 4 typography, 5 structure, 6 assets, 7 emit.
"""
