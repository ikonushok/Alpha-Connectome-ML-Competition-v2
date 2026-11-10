from __future__ import annotations

import numpy as np
import pytest

from alpha_connectome.f01_runner import (
    _apply_nested_gpu, _required_authorization, _select_nested_gpu,
    inspect_execution_candidate, require_authorization,
)


def test_execution_candidate_is_closed_and_preserves_exact_memberships():
    candidate = inspect_execution_candidate(verify_files=False)
    assert len(candidate["memberships"]["base"]) == 9920
    assert len(candidate["memberships"]["meta"]) == 2048
    assert candidate["run_permission"] is False
    assert candidate["u512_permission"] is False


def test_authorization_cannot_be_inferred_from_recipe_or_preflight():
    candidate = inspect_execution_candidate(verify_files=False)
    with pytest.raises(PermissionError):
        require_authorization(_required_authorization(candidate), candidate)


def test_cpu_learned_selection_is_rejected_before_array_access():
    target = np.zeros((1, 2, 2), np.float32)
    mask = np.ones((1, 2), np.bool_)
    sources = tuple(np.zeros((1, 2, 2), np.float32) for _ in range(3))
    with pytest.raises(RuntimeError, match="requires CUDA"):
        _select_nested_gpu(target, mask, sources, sources[0], [0], device="cpu")


def test_nested_gpu_selector_and_inference_choose_the_informative_source():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA-only F01 contract")
    rows = 20000
    y = np.linspace(-1, 1, rows, dtype=np.float32)
    targets = np.zeros((1, rows, 2), np.float32)
    targets[0, :, 0] = y; targets[0, :, 1] = y[::-1]
    masks = np.ones((1, rows), np.bool_)
    good = targets.copy()
    noise1 = np.zeros_like(good); noise2 = np.zeros_like(good)
    noise1[0, :, 0] = np.sin(np.arange(rows, dtype=np.float32) / 13)
    noise1[0, :, 1] = np.cos(np.arange(rows, dtype=np.float32) / 17)
    noise2[0, :, 0] = np.cos(np.arange(rows, dtype=np.float32) / 19)
    noise2[0, :, 1] = np.sin(np.arange(rows, dtype=np.float32) / 23)
    sources = (good, noise1, noise2)
    weights = _select_nested_gpu(targets, masks, sources, noise1, [0])
    np.testing.assert_array_equal(weights["a14"], [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(weights["a16"], [0, 0])
    prediction = _apply_nested_gpu(sources, noise1, 0, weights)
    np.testing.assert_allclose(prediction, targets[0], rtol=0, atol=0)
