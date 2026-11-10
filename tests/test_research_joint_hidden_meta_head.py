from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_joint_hidden_meta_head as h
from alpha_connectome import research_joint_hidden_u512 as u512


def test_gpu_cli_preloads_torch_before_experiment_import():
    source = (h.ROOT / "scripts/run_joint_hidden_meta_head.py").read_text(encoding="utf-8")
    torch_position = source.find("import torch")
    experiment_position = source.find(
        "from alpha_connectome import research_joint_hidden_meta_head as experiment"
    )
    assert torch_position >= 0, "GPU CLI must preload Torch on this Windows runtime"
    assert experiment_position >= 0, "experiment import disappeared from the GPU CLI"
    assert torch_position < experiment_position, (
        "Torch must load before the experiment module can transitively load PyArrow; "
        "the reverse order reproduces c10.dll WinError 1114"
    )


def _synthetic(rows=64, seed=7):
    rng = np.random.default_rng(seed)
    fast = rng.normal(0, 0.2, (rows, 2)).astype(np.float32)
    e10 = rng.normal(0, 0.2, (rows, 2)).astype(np.float32)
    upper = rng.normal(0, 0.2, (rows, 64)).astype(np.float32)
    lower = rng.normal(0, 0.2, (rows, 64)).astype(np.float32)
    targets = rng.normal(0, 0.5, (rows, 2)).astype(np.float32)
    mask = np.arange(rows) >= min(5, rows)
    features = h.build_head_features(fast, e10, upper, lower, warmup=min(5, rows))
    return fast, e10, upper, lower, targets, mask, features


def test_recipe_is_static_and_execution_closed():
    recipe = h.verify_recipe()
    assert recipe["status"] == "recipe_r4_frozen_run_closed"
    assert recipe["split"]["fold_counts"] == [512] * 4
    assert len(recipe["upstream_oof_contract"]["membership_validation"]["checks"]) == 24
    assert recipe["permissions"]["model_fit"] is False
    assert recipe["permissions"]["u512_read_or_score"] is False


def test_authorization_is_required_before_any_real_run():
    with pytest.raises(PermissionError, match="separate Meta"):
        h.verify_authorization(None)
    with pytest.raises(PermissionError):
        h.verify_authorization(Path("missing-authorization.json"))


def test_exact_feature_order_warmup_and_float32_square():
    fast, e10, upper, lower, _, _, features = _synthetic(rows=12)
    for target, values in enumerate(features):
        assert values.shape == (12, 195)
        assert values.dtype == np.float32
        np.testing.assert_array_equal(values[:, 0], fast[:, target])
        np.testing.assert_array_equal(values[:, 1:3], e10)
        np.testing.assert_array_equal(values[:5, 3:], 0)
        np.testing.assert_array_equal(values[5:, 3:67], upper[5:])
        np.testing.assert_array_equal(values[5:, 67:131], lower[5:])
        np.testing.assert_array_equal(values[5:, 131:], np.square(upper[5:], dtype=np.float32))


def test_sequence_moment_merge_matches_direct_concatenation():
    first = _synthetic(rows=41, seed=1)
    second = _synthetic(rows=53, seed=2)
    states = [h.sequence_feature_moments(value[4], value[6], value[5]) for value in (first, second)]
    merged = h.merge_feature_moments(states)
    targets = np.concatenate((first[4], second[4]))
    mask = np.concatenate((first[5], second[5]))
    features = tuple(np.concatenate((first[6][target], second[6][target])) for target in (0, 1))
    direct = h.sequence_feature_moments(targets, features, mask)
    np.testing.assert_allclose(merged["weight"], direct["weight"], rtol=2e-14, atol=1e-12)
    np.testing.assert_allclose(merged["mean"], direct["mean"], rtol=2e-13, atol=1e-12)
    np.testing.assert_allclose(merged["packed_scatter"], direct["packed_scatter"],
                               rtol=2e-12, atol=2e-11)


def test_cuda_ridge_improves_over_constant_and_keeps_zero_variance_inactive():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required by the scientific contract")
    rng = np.random.default_rng(41)
    rows = 900
    features = []
    targets = np.empty((rows, 2), np.float32)
    for target in (0, 1):
        x = rng.normal(0, 0.25, (rows, h.FEATURES)).astype(np.float32)
        x[:, -1] = np.float32(0.125)
        y = (0.15 - 0.05 * target + 0.9 * x[:, 2] - 0.7 * x[:, 11]
             + 0.4 * x[:, 70]).astype(np.float32)
        features.append(x); targets[:, target] = y
    mask = np.ones(rows, np.bool_)
    state = h.sequence_feature_moments(targets, tuple(features), mask)
    model = h.fit_ridge_gpu(state, device="cuda:0")
    prediction = h.predict_head_gpu(tuple(features), model, device="cuda:0")
    baseline = np.broadcast_to(targets.mean(axis=0), targets.shape)
    assert np.mean((prediction - targets) ** 2) < 0.03 * np.mean((baseline - targets) ** 2)
    assert model["device"] == "cuda:0"
    assert not model["active"][:, -1].any()
    assert all(item["normal_equation_max_abs_residual"] < 1e-10 for item in model["audit"])
    with pytest.raises(RuntimeError, match="requires CUDA"):
        h.fit_ridge_gpu(state, device="cpu")


def test_gate_requires_all_three_frozen_conditions():
    control = {"wp_t0": 0.43, "wp_t1": 0.44, "wp": 0.435}
    candidate = {"wp_t0": 0.44, "wp_t1": 0.45, "wp": 0.445}
    passed = h.gate_decision(candidate, control, np.full(2000, 0.01))
    assert passed["decision"] == "GO_FINAL_FIT"
    failed = h.gate_decision({**candidate, "wp_t1": 0.43}, control, np.full(2000, 0.01))
    assert failed["decision"] == "STOP"
    assert failed["gates"]["both_target_deltas_strictly_above_zero"] is False


def test_u512_gate_keeps_045_and_paired_fast_conditions_independent():
    fast = {"wp_t0": 0.435, "wp_t1": 0.445, "wp": 0.440}
    candidate = {"wp_t0": 0.441, "wp_t1": 0.461, "wp": 0.451}
    paired = {"ci95_delta_mean": [0.002, 0.018]}
    passed = u512.u512_gate_decision(candidate, fast, paired)
    assert passed["decision"] == "PASS"
    below_target = u512.u512_gate_decision({**candidate, "wp": 0.449}, fast, paired)
    assert below_target["decision"] == "STOP"
    uncertain = u512.u512_gate_decision(candidate, fast, {"ci95_delta_mean": [-0.001, 0.02]})
    assert uncertain["decision"] == "STOP"


def test_e10_layer_extractor_runs_only_on_cuda_synthetic_rows():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required by the scientific contract")
    extractor = h.E10StateExtractor(device="cuda:0")
    raw = np.random.default_rng(9).normal(size=(17, 112)).astype(np.float32)
    lower, upper, prediction = extractor.extract(raw)
    changed = raw.copy(); changed[11:] *= np.float32(-3.0)
    changed_lower, changed_upper, changed_prediction = extractor.extract(changed)
    assert lower.shape == upper.shape == (17, 64)
    assert prediction.shape == (17, 2)
    assert lower.dtype == upper.dtype == prediction.dtype == np.float32
    assert np.isfinite(lower).all() and np.isfinite(upper).all() and np.isfinite(prediction).all()
    np.testing.assert_array_equal(lower[:11], changed_lower[:11])
    np.testing.assert_array_equal(upper[:11], changed_upper[:11])
    np.testing.assert_array_equal(prediction[:11], changed_prediction[:11])


def test_fold0_fast_graph_processes_one_full_synthetic_sequence_on_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required by the scientific contract")
    recipe = h.verify_recipe()
    raw = np.random.default_rng(19).normal(0, 0.05, (20_000, 112)).astype(np.float32)
    extractor = h.E10StateExtractor(device="cuda:0")
    lower, upper, e10 = extractor.extract(raw)
    predictor = h.FoldFastPredictor(0, recipe, device="cuda:0")
    try:
        fast = predictor.predict(raw, e10)
    finally:
        predictor.close()
    features = h.build_head_features(fast, e10, upper, lower)
    targets = np.tanh(0.7 * fast + 0.2 * e10).astype(np.float32)
    mask = np.arange(20_000) >= 99
    moments = h.sequence_feature_moments(targets, features, mask)
    assert fast.shape == (20_000, 2) and fast.dtype == np.float32
    assert np.isfinite(fast).all()
    assert moments["rows"] == 19_901
    assert moments["packed_scatter"].shape == (2, h.PACKED)
