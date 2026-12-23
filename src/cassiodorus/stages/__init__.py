"""One package per pipeline stage. A stage imports shared packages and earlier stages only.

In pipeline order (pipeline.STAGES is the authority; tests/test_imports.py checks this list against it):
0 ingest, 1 preprocess, 2 layout, 3 first_read, 4 font_loop, 5 structure, 6 assets, 7 emit.
"""
