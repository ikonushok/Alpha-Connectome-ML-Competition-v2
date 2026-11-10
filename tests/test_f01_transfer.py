from __future__ import annotations

import json

import numpy as np
import pytest

from alpha_connectome.f01_transfer import (
    DualScalerContract, FoldTransferRouter, a14_simplex, a16_grid,
    blend_a14, blend_a16, inspect_recipe, require_cuda_selection,
)
from alpha_connectome.data import WARMUP_STEPS


def _recipe():
    from alpha_connectome.f01_transfer import RECIPE
    return json.loads(RECIPE.read_text(encoding="utf-8"))


def test_recipe_keeps_u512_partitioned_and_all_execution_closed():
    result = inspect_recipe(verify_files=False)
    assert result == {
        "status": "PASS",
        "base_sequences": 9920,
        "meta_sequences": 2048,
        "u512_sequences": 512,
        "u512_membership_sha256": "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d",
        "verified_file_bindings": 0,
        "execution_permissions": "closed",
    }


def test_dual_scaler_never_feeds_new_scaling_to_residual_raw_block():
    zeros, ones = np.zeros(112, np.float32), np.ones(112, np.float32)
    contract = DualScalerContract(zeros, ones, np.full(112, 10, np.float32),
                                  np.full(112, 2, np.float32))
    raw = np.full((WARMUP_STEPS + 2, 112), 12, np.float32)
    scaled = contract.transform(raw)
    np.testing.assert_array_equal(scaled.ge, raw)
    np.testing.assert_array_equal(scaled.residual, np.ones_like(raw))
    g = np.zeros((len(raw), 2), np.float32)
    e = np.ones((len(raw), 2), np.float32)
    residual = contract.compose_residual(raw, 2, g, e)
    np.testing.assert_array_equal(residual[:, :112], np.ones_like(raw))
    assert np.count_nonzero(residual[:WARMUP_STEPS, 112:116]) == 0
    assert np.count_nonzero(residual[:WARMUP_STEPS, -2:]) == 0
    np.testing.assert_array_equal(residual[WARMUP_STEPS:, 114], 1)


def test_fold_router_never_returns_final_models():
    recipe = _recipe()
    router = FoldTransferRouter(recipe)
    final_paths = {
        value["path"] for family in ("A10C", "A10L")
        for value in recipe["frozen_transfer_models"][family]["final"]["models"].values()
    }
    for fold in range(4):
        selected = router.oof_models(fold)
        assert set(selected) == {"A10C", "A10L", "LIN"}
        paths = {
            value["path"] for family in ("A10C", "A10L")
            for value in selected[family]["models"].values()
        }
        assert not paths & final_paths


def test_grids_and_float32_targetwise_blends_match_frozen_rules():
    simplex = a14_simplex()
    assert len(simplex) == 66
    assert simplex[0] == (np.float32(0), np.float32(0), np.float32(1))
    assert simplex[-1] == (np.float32(1), np.float32(0), np.float32(0))
    np.testing.assert_array_equal(a16_grid(), np.arange(101, dtype=np.float32) / np.float32(100))
    source = np.asarray([[[1, 10], [2, 20], [3, 30]]], np.float32)
    weights = np.asarray([[1, 0, 0], [0, .5, .5]], np.float32)
    a14 = blend_a14(source, weights)
    np.testing.assert_array_equal(a14, [[1, 25]])
    np.testing.assert_array_equal(
        blend_a16(a14, np.asarray([[5, 5]], np.float32), np.asarray([.25, .5], np.float32)),
        [[2, 15]],
    )


def test_learned_selection_has_no_cpu_fallback():
    with pytest.raises(RuntimeError, match="requires CUDA"):
        require_cuda_selection("cpu")
