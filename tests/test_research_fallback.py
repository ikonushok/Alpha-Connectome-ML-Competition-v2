import numpy as np
import pytest

from alpha_connectome import research_fallback as fallback


def test_confidence_alpha_has_exact_frozen_edges_and_float32():
    assert fallback.confidence_alpha(np.array([.70, .10, .10, .10], np.float64)) == np.float32(0)
    assert fallback.confidence_alpha(np.array([.80, .10, .05, .05], np.float64)) == np.float32(.5)
    assert fallback.confidence_alpha(np.array([.90, .04, .03, .03], np.float64)) == np.float32(1)
    assert fallback.confidence_alpha(np.array([1., 0., 0., 0.], np.float64)) == np.float32(1)


def test_fallback_uses_same_float32_alpha_and_raw_correction_before_clipping():
    global_prediction = np.array([[1.8, -1.8], [3.0, -0.25]], np.float32)
    correction = np.array([1.0, -2.0], np.float32)
    result = fallback.fallback_prediction(global_prediction, correction, np.float32(.5), 0)
    np.testing.assert_array_equal(result,
                                  np.array([[2.0, -1.8], [2.0, -0.25]], np.float32))
    np.testing.assert_array_equal(global_prediction,
                                  np.array([[1.8, -1.8], [3.0, -0.25]], np.float32))


def test_fallback_rejects_non_float32_inputs_or_alpha():
    with pytest.raises(ValueError, match="float32"):
        fallback.fallback_prediction(np.zeros((2, 2), np.float64),
                                     np.zeros(2, np.float32), np.float32(.5), 0)
    with pytest.raises(ValueError, match="float32"):
        fallback.fallback_prediction(np.zeros((2, 2), np.float32),
                                     np.zeros(2, np.float32), .5, 0)


def test_meta_backend_drift_is_diagnostic_after_sha_bound_native_parity():
    cpu = np.array([[0.25, -0.5], [0.75, 1.0]], np.float32)
    native = cpu.copy()
    native[0, 0] += np.float32(1e-5)
    saved_gpu = cpu.copy()
    saved_gpu[1, 1] += np.float32(1.5e-4)
    diagnostics = fallback._meta_parity_diagnostics(native, cpu, saved_gpu)
    assert diagnostics["native_cpu_max_absolute_error"] < 2e-5
    assert diagnostics["cpu_saved_gpu_max_absolute_error"] > 1e-4
    assert diagnostics["native_cpu_allclose"] is True
    broken_native = native.copy()
    broken_native[0, 0] += np.float32(1e-3)
    drift = fallback._meta_parity_diagnostics(broken_native, cpu, saved_gpu)
    assert drift["native_cpu_allclose"] is False
    assert drift["native_cpu_max_absolute_error"] > 1e-3
    with pytest.raises(ValueError, match="finite float32"):
        fallback._meta_parity_diagnostics(
            broken_native.astype(np.float64), cpu, saved_gpu
        )


def test_meta_control_is_scored_from_matched_native_alpha1_moments():
    targets = np.array([[-1., -1.], [-.5, .5], [.5, -.5], [1., 1.]], np.float32)
    mask = np.ones(len(targets), dtype=bool)
    candidate_prediction = targets.copy()
    alpha1_prediction = targets[::-1].copy()
    candidate_moments, candidate_rows = fallback._sequence_moments(
        targets, candidate_prediction, mask
    )
    alpha1_moments, alpha1_rows = fallback._sequence_moments(
        targets, alpha1_prediction, mask
    )
    metric, control = fallback._matched_meta_metrics(
        candidate_moments[None], alpha1_moments[None],
        np.array([candidate_rows], np.int64),
    )
    assert candidate_rows == alpha1_rows == 4
    assert metric["wp"] == pytest.approx(1.0)
    assert control["wp"] < metric["wp"]


def test_inspection_is_static_and_waits_for_sha_prerequisites():
    existed = fallback.EVIDENCE.exists()
    candidate = fallback.inspect_candidate(require_sources=False)
    recipe = candidate["config"]["recipe"]
    assert candidate["data_opened"] is False
    assert recipe["lower_confidence"] == .70 and recipe["upper_confidence"] == .90
    assert recipe["same_alpha_both_targets"] is True
    assert recipe["oof_fits"] == 0 and recipe["final_fits"] == 0
    assert recipe["threshold_search"] is False
    assert recipe["meta_control"] == "matched native alpha=1 replay on identical Meta rows"
    assert recipe["backend_drift_role"] == (
        "diagnostic_only_after_sha_bound_synthetic_parity"
    )
    assert fallback.EVIDENCE.exists() is existed


def test_scope_and_resource_policy_forbid_fit_tuning_and_gpu():
    candidate = fallback.inspect_candidate(require_sources=False)
    scope, policy = candidate["config"]["scope"], candidate["policy"]
    recipe = candidate["config"]["recipe"]
    assert scope["fit_permission"] is False
    assert scope["threshold_tuning_permission"] is False
    assert policy["contracts"]["allowed_new_fits"] == []
    assert policy["contracts"]["fixed_thresholds"] == [.70, .90]
    assert policy["contracts"]["same_alpha_both_targets"] is True
    assert policy["contracts"]["meta_control"] == recipe["meta_control"]
    assert policy["contracts"]["backend_drift_role"] == recipe["backend_drift_role"]
    assert policy["cumulative_budget"]["reserve_cpu_seconds"] >= (
        .5 * policy["cumulative_budget"]["expected_cpu_seconds"])
    assert all(stage["reserve_cpu_seconds"] >= .5 * stage["expected_cpu_seconds"]
               for stage in policy["workers"]["fallback"]["stages"].values())
    assert policy["workers"]["fallback"]["max_vram_bytes"] == 0
    assert policy["limits"]["max_owned_disk_bytes"] > policy["workers"]["fallback"]["max_disk_bytes"]
    assert all(stage["max_gpu_seconds"] == 0
               for stage in policy["workers"]["fallback"]["stages"].values())
    assert set(policy["workers"]["fallback"]["stages"]) == {"meta", "u512"}


def test_exact_u512_is_disjoint_and_fixed():
    candidate = fallback.inspect_candidate(require_sources=False)
    ordered = candidate["comparison"]["ordered_seq_ix"]
    assert fallback.canonical_hash(ordered) == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d")
    assert not set(ordered).intersection(candidate["memberships"]["base"])
    assert not set(ordered).intersection(candidate["memberships"]["meta"])


def test_meta_gate_is_prespecified_and_does_not_open_screen_or_skip_u512():
    control = {"wp_t0": .4, "wp_t1": .4, "wp": .4}
    passed = fallback._gate({"wp_t0": .401, "wp_t1": .401, "wp": .401}, control)
    failed = fallback._gate({"wp_t0": .4001, "wp_t1": .4001, "wp": .4001}, control)
    assert passed["status"] == "pass" and passed["screen_permission"] is False
    assert failed["status"] == "fail" and failed["u512_permission"] is True


def test_model_results_links_completed_rows_to_current_evidence():
    text = (fallback.ROOT / "docs/model_results.md").read_text(encoding="utf-8")
    relative_result = (
        fallback.EVIDENCE.relative_to(fallback.ROOT) / "u512/result.json"
    ).as_posix()
    link = f"(../{relative_result})"
    assert f"| [A05F: FALLBACK]{link} | U512 |" in text
    assert f"| [A05F-NOE: FALLBACK без специалистов]{link} | U512 |" in text
