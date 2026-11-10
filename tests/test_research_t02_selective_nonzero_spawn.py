"""Regression reproducer for concurrent Windows spawn imports of ExactReader."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import sys

import pytest


def _spawn_import_exact_reader(_worker: int) -> str:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    from alpha_connectome.research_scale_compare import ExactReader

    return ExactReader.__name__


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="reported failure is Windows spawn/DLL initialization specific",
)
def test_four_spawned_exact_reader_imports_do_not_fail_torch_dll_initialization():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=context) as executor:
        futures = [
            executor.submit(_spawn_import_exact_reader, worker)
            for worker in range(4)
        ]
        assert [future.result(timeout=60) for future in futures] == [
            "ExactReader",
            "ExactReader",
            "ExactReader",
            "ExactReader",
        ]
