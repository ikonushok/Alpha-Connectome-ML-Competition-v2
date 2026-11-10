from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.f03_fixed_half import RECIPE, fixed_half_gpu, inspect_recipe
from alpha_connectome.research import canonical_hash


def test_materialized_recipe_is_closed_and_payload_valid() -> None:
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    payload = dict(recipe)
    digest = payload.pop("payload_sha256")
    assert digest == canonical_hash(payload)
    assert recipe["run_permission"] is False
    assert recipe["u512_permission"] is False
    assert recipe["artifact_lifecycle"]["evidence_root"] is None
    assert inspect_recipe(verify_files=False)["status"] == "PASS"


def test_recipe_has_one_fixed_point_and_structural_cost() -> None:
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    assert recipe["defined_method"]["parent_coefficients"] == {
        "A16_CONTROL_REPLAY": 0.5,
        "F02_JOINT_A16": 0.5,
    }
    assert recipe["defined_method"]["coefficient_selection"].startswith("none")
    cost = recipe["resource_cost"]
    assert cost["combined_ge_checkpoint_bytes"] == (
        cost["old_ge_checkpoint_bytes"] + cost["new_ge_checkpoint_bytes"]
    )
    assert cost["execution_multipliers"]["ge_branch"] == 2
    assert cost["execution_multipliers"]["independent_A11L_branch"] == 1


def test_cpu_research_inference_is_rejected() -> None:
    values = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        fixed_half_gpu(values, values, device="cpu")


def test_gpu_fixed_half_replay_is_exact() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA-only F03 contract")
    left = np.asarray([[2, -2], [1, -1], [0.25, -0.25]], dtype=np.float32)
    right = np.asarray([[0, 0], [-1, 1], [0.75, -0.75]], dtype=np.float32)
    actual = fixed_half_gpu(left, right)
    expected = np.asarray([[1, -1], [0, 0], [0.5, -0.5]], dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)
