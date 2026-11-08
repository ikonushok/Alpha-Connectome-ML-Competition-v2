import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.research_t05 import (
    CANDIDATE_LAYOUTS,
    CONTROL_LAYOUTS,
    LAYOUTS,
    SELECTED_CHANNEL_NAMES,
    T05FeatureStream,
    feature_count,
    feature_names,
    resource_projection,
    transform_chunks,
    transform_sequence,
    validate_candidate,
    weighted_error_diversity,
)


ROOT = Path(__file__).resolve().parents[1]


def _raw(rows=400, seed=5105):
    return np.random.default_rng(seed).normal(size=(rows, 112)).astype(np.float32)


def test_layouts_are_exact_single_block_ablations_with_unique_columns():
    expected = {
        "RAW": 112,
        "RAW-DIFF": 224,
        "RAW-DIFF-EMA16": 336,
        "X1": 448,
        "X1+REL-LINEAR": 552,
        "X1+REL-NONLINEAR": 604,
        "X1+LAGS": 520,
        "X1+ROLLING-EW": 640,
        "X1+STATE-A": 512,
        "X1+PREFIX": 480,
    }
    assert list(LAYOUTS) == list(CONTROL_LAYOUTS) + list(CANDIDATE_LAYOUTS)
    assert {layout: feature_count(layout) for layout in LAYOUTS} == expected
    for layout, names in ((layout, feature_names(layout)) for layout in LAYOUTS):
        assert len(names) == expected[layout]
        assert len(set(names)) == len(names)
    for layout, components in CANDIDATE_LAYOUTS.items():
        assert components[:4] == CONTROL_LAYOUTS["X1"]
        assert len(components) == 5, layout
    assert len(SELECTED_CHANNEL_NAMES) == 8


def test_x1_is_bit_exact_with_existing_raw_diff_ema_implementation():
    pytest.importorskip("scipy")
    from alpha_connectome.research import expanded_features

    raw = _raw()
    actual = transform_sequence(raw, "X1")
    expected = expanded_features(raw, "X1")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("layout", list(CANDIDATE_LAYOUTS))
def test_every_candidate_is_causal_under_future_perturbation(layout):
    raw = _raw(350)
    changed = raw.copy()
    changed[181:] = np.random.default_rng(917).normal(size=changed[181:].shape).astype(np.float32)
    baseline = transform_sequence(raw, layout)
    perturbed = transform_sequence(changed, layout)
    np.testing.assert_array_equal(baseline[:181], perturbed[:181])


def test_chunk_boundaries_do_not_change_state_and_sequence_reset_is_explicit():
    raw = _raw(521)
    whole = transform_sequence(raw, "X1+ROLLING-EW")
    chunked = transform_chunks((raw[:1], raw[1:99], raw[99:257], raw[257:]), "X1+ROLLING-EW")
    np.testing.assert_array_equal(whole, chunked)

    second = _raw(173, seed=6201)
    reset = transform_sequence(second, "X1")
    not_reset = transform_chunks((raw, second), "X1")[-len(second):]
    assert not np.array_equal(reset[0], not_reset[0])
    np.testing.assert_array_equal(reset[:, :112], second)


def test_lags_use_zero_history_then_only_prior_rows():
    raw = np.zeros((300, 112), dtype=np.float32)
    channel = 0
    raw[:, channel] = np.arange(1, len(raw) + 1, dtype=np.float32)
    values = transform_sequence(raw, "X1+LAGS")
    names = feature_names("X1+LAGS")
    lag1 = names.index("lag1:i0_p0")
    lag256 = names.index("lag256:i0_p0")
    assert values[0, lag1] == 0
    assert values[17, lag1] == 17
    assert values[255, lag256] == 0
    assert values[256, lag256] == 1
    assert values[299, lag256] == 44


def test_prefix_regime_freezes_after_row98_and_ignores_future():
    raw = _raw(220)
    values = transform_sequence(raw, "X1+PREFIX")
    prefix_start = feature_names("X1+PREFIX").index("prefix_mean:i0_p0")
    prefix = values[:, prefix_start:]
    np.testing.assert_array_equal(prefix[:98], np.zeros_like(prefix[:98]))
    assert np.any(prefix[98] != 0)
    np.testing.assert_array_equal(prefix[98:], np.repeat(prefix[98][None], len(prefix) - 98, axis=0))


def test_stream_rejects_wrong_dtype_shape_and_nonfinite_values():
    stream = T05FeatureStream("X1")
    with pytest.raises(ValueError, match="float32"):
        stream.step(np.zeros(112, dtype=np.float64))
    with pytest.raises(ValueError, match="112"):
        stream.step(np.zeros(111, dtype=np.float32))
    row = np.zeros(112, dtype=np.float32); row[7] = np.nan
    with pytest.raises(ValueError, match="finite"):
        stream.step(row)


def test_error_diversity_uses_official_weights_and_clipping():
    targets = np.array([[1.0, -2.5], [0.5, 1.0], [-1.0, 0.25], [0.0, -0.5]], np.float32)
    candidate = targets + np.array([[0.2, 0.1], [-0.1, 0.2], [0.3, -0.1], [1.0, 0.4]], np.float32)
    control = targets + np.array([[-0.3, 0.2], [0.2, -0.1], [-0.2, 0.3], [-1.0, -0.2]], np.float32)
    result = weighted_error_diversity(targets, candidate, control, np.ones(4, dtype=bool))
    assert result["rows"] == 4
    assert [entry["target"] for entry in result["targets"]] == ["t0", "t1"]
    assert all(-1 <= entry["weighted_error_correlation"] <= 1 for entry in result["targets"])
    assert all(entry["weighted_mean_absolute_disagreement"] > 0 for entry in result["targets"])


def test_resource_projection_fits_candidate_caps_but_remains_a_projection():
    largest = resource_projection("X1+ROLLING-EW")
    assert largest["features"] == 640
    assert largest["scratch_spool_bytes"] == 32_605_798_400
    assert largest["estimated_binned_ram_upper_bytes"] < 12 * 1024**3
    assert largest["stream_state_numeric_payload_bytes"] < 64 * 1024
    assert largest["assumptions"]["python_object_overhead_in_state"] is False


def test_repository_candidate_is_static_valid_but_hold_before_data_or_fit():
    result = validate_candidate(ROOT)
    assert result["status"] == "candidate_valid_hold"
    assert result["membership_counts"] == {"fit": 512, "tune": 128, "compare": 256}
    assert result["q_distribution"] == {
        "fit": [67, 50, 186, 209],
        "tune": [13, 21, 41, 53],
        "compare": [34, 31, 78, 113],
    }
    assert result["u512_overlap_count"] == 0
    assert result["external_data_read"] is False
    assert result["artifact_read"] is False
    assert result["fit_started"] is False
    assert not any("q distribution" in blocker for blocker in result["blockers"])
    assert not any("A16 control artifact SHA" in blocker for blocker in result["blockers"])
    assert any("user acceptance" in blocker for blocker in result["blockers"])
    assert any("run permission" in blocker for blocker in result["blockers"])


def test_runner_read_only_cli_contract_does_not_need_freeze(monkeypatch, capsys):
    from alpha_connectome import research_t05_runner as runner

    runner.main(["--root", str(ROOT), "validate-candidate"])
    value = json.loads(capsys.readouterr().out)
    assert value["status"] == "candidate_valid_hold"
    assert value["fit_started"] is False


def test_gpu_recipe_is_fixed_checkpoint_and_forbids_cpu_fallback():
    from copy import deepcopy
    from alpha_connectome.research_t05_gpu import (
        MAX_LAYOUTS,
        _catboost_recipe,
        load_config,
    )

    config = load_config()
    recipe, params = _catboost_recipe(config, threads=2)
    assert tuple(config["features"]["layouts"]) == MAX_LAYOUTS
    assert params["task_type"] == "GPU"
    assert params["devices"] == "0"
    assert params["iterations"] == 300
    assert params["thread_count"] == 2
    assert params["use_best_model"] is False
    assert recipe["research_prediction_task_type"] == "GPU"
    assert recipe["checkpoint_policy"].startswith("fixed iteration300")
    assert config["catboost"]["cpu_fallback"] is False
    assert config["execution"]["run_permission"] is False

    changed = deepcopy(config)
    changed["catboost"]["task_type"] = "CPU"
    with pytest.raises(ValueError, match="GPU-only"):
        _catboost_recipe(changed, threads=2)


def test_gpu_prediction_path_passes_task_type_gpu():
    from alpha_connectome.research_t05_gpu import _predict

    class FakeModel:
        def __init__(self, offset):
            self.offset = offset
            self.calls = []

        def predict(self, values, **kwargs):
            self.calls.append(kwargs)
            return np.arange(len(values), dtype=np.float32) + self.offset

    models = [FakeModel(0), FakeModel(10)]
    values = np.zeros((7, 3), dtype=np.float32)
    prediction = _predict(models, values, threads=2)
    assert prediction.dtype == np.float32
    assert prediction.shape == (7, 2)
    np.testing.assert_array_equal(prediction[:, 1] - prediction[:, 0], np.full(7, 10, np.float32))
    assert all(model.calls == [{"task_type": "GPU", "thread_count": 2}] for model in models)


def test_gpu_finalist_selection_is_compare_only_and_deterministic():
    from alpha_connectome.research_t05_gpu import select_finalist

    rows = []
    for index, layout in enumerate(CANDIDATE_LAYOUTS):
        delta = -0.002 + index * 0.0002
        if layout == "X1+LAGS":
            delta = 0.001
        rows.append({
            "layout": layout,
            "delta_t0_vs_x1": delta,
            "delta_t1_vs_x1": delta,
            "delta_mean_vs_x1": delta,
            "error_diversity_vs_x1": {
                "targets": [
                    {"weighted_error_correlation": 0.99},
                    {"weighted_error_correlation": 0.97},
                ]
            },
        })
    selected = select_finalist(rows)
    assert selected["layout"] == "X1+LAGS"
    assert selected["primary_gate_pass"] is True
    assert selected["mean_weighted_error_correlation"] == pytest.approx(0.98)


def test_cpu_branch_stop_audit_blocks_compare_and_u512():
    audit = json.loads((
        ROOT / "artifacts/runs/research_v2/T05/"
        "t05_relational_boosting_v1_20261106/device_policy_stop_audit.json"
    ).read_text(encoding="utf-8"))
    assert audit["status"] == "stopped_non_compliant_with_gpu_only_policy"
    assert len(audit["completed_cpu_layouts"]) == 7
    assert audit["policy_effect"]["cpu_models_eligible_for_compare256"] is False
    assert audit["policy_effect"]["cpu_models_eligible_for_u512"] is False
    assert audit["interrupted_layout"]["durable_model_result"] is False
    assert audit["spool_cleanup"]["scratch_root_exists_after_cleanup"] is False

