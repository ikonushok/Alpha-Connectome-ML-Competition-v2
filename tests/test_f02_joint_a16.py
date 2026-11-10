from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.f02_joint_a16 import (
    RECIPE, _apply_joint_gpu, _required_authorization, empty_moments,
    inspect_execution_candidate, inspect_recipe, joint_grid, nested_to_joint,
    require_authorization, select_grid_gpu, update_moments,
)
from alpha_connectome.research import canonical_hash


def test_joint_grid_is_unique_historical_nested_space() -> None:
    grid = joint_grid()
    assert grid.shape == (6601, 4)
    assert grid.dtype == np.float32
    np.testing.assert_allclose(grid.sum(axis=1), 1, rtol=0, atol=2e-7)
    assert np.all(grid >= 0)
    assert len(np.unique(grid, axis=0)) == len(grid)
    np.testing.assert_array_equal(grid[-1], [0, 0, 0, 1])


def test_nested_control_anchor_maps_into_joint_grid() -> None:
    anchor = nested_to_joint([0.1, 0.6, 0.3], 0.48)
    assert np.any(np.all(joint_grid() == anchor, axis=1))


def test_cpu_joint_selection_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="requires CUDA"):
        empty_moments(device="cpu")


def test_gpu_moment_selector_and_replay_choose_informative_source() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA-only F02 contract")
    rows = 20_000
    target = np.linspace(-1, 1, rows, dtype=np.float32)
    sources = np.column_stack((
        target,
        np.sin(np.arange(rows, dtype=np.float32) / 13),
        np.cos(np.arange(rows, dtype=np.float32) / 17),
        np.sin(np.arange(rows, dtype=np.float32) / 23 + np.float32(0.37)),
    )).astype(np.float32)
    moments = empty_moments()
    update_moments(moments, target, sources, np.ones(rows, np.bool_))
    weights, score = select_grid_gpu(moments)
    np.testing.assert_array_equal(weights, [1, 0, 0, 0])
    assert score > 0.999999

    new_sources = np.zeros((1, rows, 3, 2), np.float32)
    a11l = np.zeros((1, rows, 2), np.float32)
    new_sources[0, :, 0, 0] = target
    new_sources[0, :, 0, 1] = target[::-1]
    replay = _apply_joint_gpu(
        new_sources, a11l, 0,
        np.asarray([[1, 0, 0, 0], [1, 0, 0, 0]], np.float32),
    )
    np.testing.assert_array_equal(replay[:, 0], target)
    np.testing.assert_array_equal(replay[:, 1], target[::-1])


def test_materialized_recipe_is_closed_and_payload_valid() -> None:
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    payload = dict(recipe)
    digest = payload.pop("payload_sha256")
    assert digest == canonical_hash(payload)
    assert recipe["run_permission"] is False
    assert recipe["u512_permission"] is False
    assert inspect_recipe(verify_files=False)["status"] == "PASS"


def test_authorization_cannot_be_inferred_from_recipe_or_preflight() -> None:
    candidate = inspect_execution_candidate(verify_files=False)
    with pytest.raises(PermissionError):
        require_authorization(_required_authorization(candidate), candidate)
