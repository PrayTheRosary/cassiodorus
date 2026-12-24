"""Cassiodorus: scanned book PDFs to page-for-page LaTeX, extracted images and rebuilt fonts."""

import os as _os


def _import_numpy_single_threaded() -> None:
    # The pipeline runs pages in threads of its own; NumPy's OpenBLAS starting a thread per core inside
    # each of them made small matrix products several times slower (stage 6 on a 12-page book: 72 s
    # against 320 s). OpenBLAS reads OPENBLAS_NUM_THREADS once, when it is loaded; the variable is put
    # back so that programs started later keep theirs.
    before = _os.environ.get("OPENBLAS_NUM_THREADS")
    _os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        import numpy  # noqa: F401
    finally:
        if before is None:
            _os.environ.pop("OPENBLAS_NUM_THREADS", None)
        else:
            _os.environ["OPENBLAS_NUM_THREADS"] = before


_import_numpy_single_threaded()
__version__ = "0.0.1"
