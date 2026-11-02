from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_half_residual as half


def test_half_uses_exact_float32_raw_correction_before_clipping():
    global_prediction = np.array([[1.8, -1.8], [3.0, -0.25]], np.float32)
    correction = np.array([1.0, -2.0], np.float32)
    result = half.half_prediction(global_prediction, correction, 0)
    expected = np.array([[2.0, -1.8], [1.0, -0.25]], np.float32)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(global_prediction,
                                  np.array([[1.8, -1.8], [3.0, -0.25]], np.float32))


def test_half_rejects_non_float32_or_wrong_beta_inputs():
    with pytest.raises(ValueError, match="float32"):
        half.half_prediction(np.zeros((2, 2), np.float64), np.zeros(2, np.float32), 0)
    with pytest.raises(ValueError, match="float32"):
        half.half_prediction(np.zeros((2, 2), np.float32), np.zeros(2, np.float64), 0)


def test_inspection_is_static_and_waits_for_sha_prerequisites():
    existed = half.EVIDENCE.exists()
    candidate = half.inspect_candidate(require_sources=False)
    assert candidate["data_opened"] is False
    assert candidate["config"]["recipe"]["beta_t0"] == .5
    assert candidate["config"]["recipe"]["beta_t1"] == .5
    assert candidate["config"]["recipe"]["oof_fits"] == 0
    assert candidate["config"]["recipe"]["final_fits"] == 0
    assert half.EVIDENCE.exists() is existed


def test_scope_and_resource_policy_forbid_fit_a05f_and_gpu():
    candidate = half.inspect_candidate(require_sources=False)
    scope, policy = candidate["config"]["scope"], candidate["policy"]
    assert scope["fit_permission"] is False
    assert scope["a05f_permission"] is False
    assert policy["contracts"]["allowed_new_fits"] == []
    assert policy["contracts"]["fixed_beta"] == [.5, .5]
    assert policy["workers"]["half"]["max_vram_bytes"] == 0
    assert all(stage["max_gpu_seconds"] == 0
               for stage in policy["workers"]["half"]["stages"].values())
    assert set(policy["workers"]["half"]["stages"]) == {"meta", "u512"}


def test_exact_u512_is_disjoint_and_fixed():
    candidate = half.inspect_candidate(require_sources=False)
    ordered = candidate["comparison"]["ordered_seq_ix"]
    assert half.canonical_hash(ordered) == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert not set(ordered).intersection(candidate["memberships"]["base"])
    assert not set(ordered).intersection(candidate["memberships"]["meta"])


def test_meta_gate_is_prespecified_and_does_not_open_screen():
    control = {"wp_t0": .4, "wp_t1": .4, "wp": .4}
    passed = half._gate({"wp_t0": .401, "wp_t1": .401, "wp": .401}, control)
    failed = half._gate({"wp_t0": .4001, "wp_t1": .4001, "wp": .4001}, control)
    assert passed["status"] == "pass" and passed["screen_permission"] is False
    assert failed["status"] == "fail" and failed["u512_permission"] is True


def test_historical_oof_is_audit_not_native_parity_gate():
    native = np.zeros((3, 2), np.float32)
    historical = native.copy()
    historical[1, 0] = np.float32(1.4e-4)
    audit = half._source_replay_audit(native, historical)
    assert audit["outside_native_tolerance"] == 1
    assert audit["elements"] == 6
    assert audit["max_abs_error"] == pytest.approx(1.4e-4)
    assert "not CPU native parity gate" in audit["reference_role"]


def test_model_results_has_both_planned_rows():
    text = (half.ROOT / "docs/model_results.md").read_text(encoding="utf-8")
    assert "| A04: HALF, beta=0,5 | U512 · план |" in text
    assert "| A04-NOE: HALF без специалистов | U512 · план |" in text
