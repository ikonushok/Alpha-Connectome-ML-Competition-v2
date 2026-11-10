from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_h2_t1_hidden_head as h2
from alpha_connectome import research_joint_hidden_meta_head as h1


def _synthetic(rows=80, seed=17):
    rng = np.random.default_rng(seed)
    fast = rng.normal(0, 0.2, (rows, 2)).astype(np.float32)
    e10 = rng.normal(0, 0.2, (rows, 2)).astype(np.float32)
    upper = rng.normal(0, 0.2, (rows, 64)).astype(np.float32)
    lower = rng.normal(0, 0.2, (rows, 64)).astype(np.float32)
    targets = rng.normal(0, 0.5, (rows, 2)).astype(np.float32)
    mask = np.arange(rows) >= 5
    features = h1.build_head_features(fast, e10, upper, lower, warmup=5)
    state = h1.sequence_feature_moments(targets, features, mask)
    return fast, e10, upper, lower, targets, mask, features, state


def _target_state(state):
    return {"weight": state["weight"][1], "mean": state["mean"][1],
            "packed_scatter": state["packed_scatter"][1]}


def test_cli_preloads_torch_and_exposes_no_evaluation_action():
    source = (h2.ROOT / "scripts/run_h2_t1_hidden_head.py").read_text(encoding="utf-8")
    assert source.find("import torch") < source.find(
        "from alpha_connectome import research_h2_t1_hidden_head as experiment")
    assert 'choices=("inspect", "fit-t1")' in source
    assert "U512" not in source.split("choices=", 1)[1].split(")", 1)[0]


def test_recipe_route_and_implementation_are_execution_closed():
    recipe = h2.verify_recipe()
    route = h2.verify_route_acceptance(recipe)
    invariant = h2.verify_u512_invariant(recipe)
    implementation = h2.verify_implementation(recipe, route)
    assert recipe["model"]["trained_target_indices"] == [1]
    assert recipe["model"]["fit_count"] == 1
    assert route["accepted_route"]["independent_confirmation"] is False
    assert invariant["invariant"]["membership"] == "exact ordered U512"
    assert invariant["invariant"]["replace_membership"] is False
    assert invariant["invariant"]["alternative_common_control_membership"] is False
    assert not any(recipe["permissions"].values())
    assert not any(implementation["permissions"].values())


def test_authorization_fails_before_cache_or_output_access(monkeypatch, tmp_path):
    touched = []
    monkeypatch.setattr(h2, "_load_cached_moments", lambda recipe: touched.append("cache"))
    monkeypatch.setattr(h2, "ATTEMPT", tmp_path / "must-not-exist")
    with pytest.raises(PermissionError, match="separate H2"):
        h2.run_fit(None)
    with pytest.raises(PermissionError):
        h2.run_fit(Path("missing-h2-authorization.json"))
    assert touched == []
    assert not h2.ATTEMPT.exists()


def test_t1_feature_order_is_exact_h1_target_axis_one():
    fast, e10, upper, lower, _, _, features, _ = _synthetic(rows=12)
    actual = h2.build_t1_features(fast, e10, upper, lower, warmup=5)
    np.testing.assert_array_equal(actual, features[1])
    np.testing.assert_array_equal(actual[:, 0], fast[:, 1])
    np.testing.assert_array_equal(actual[:, 1:3], e10)
    np.testing.assert_array_equal(actual[:5, 3:], 0)
    np.testing.assert_array_equal(actual[5:, 131:], np.square(upper[5:], dtype=np.float32))


def test_single_target_merge_matches_h1_two_target_algebra():
    first = _synthetic(rows=61, seed=1)[-1]
    second = _synthetic(rows=73, seed=2)[-1]
    merged = h2.merge_t1_moments([_target_state(first), _target_state(second)])
    control = h1.merge_feature_moments([first, second])
    assert merged["states"] == 2
    np.testing.assert_allclose(merged["weight"], control["weight"][1], rtol=2e-15)
    np.testing.assert_allclose(merged["mean"], control["mean"][1], rtol=2e-14, atol=1e-14)
    np.testing.assert_allclose(merged["packed_scatter"], control["packed_scatter"][1],
                               rtol=2e-13, atol=2e-12)


def test_asymmetric_composition_preserves_every_t0_bit():
    fast = _synthetic(rows=91)[0]
    t1 = np.linspace(-2, 2, len(fast), dtype=np.float32)
    candidate = h2.compose_asymmetric_predictions(fast, t1)
    np.testing.assert_array_equal(candidate[:, 0].view(np.uint32), fast[:, 0].view(np.uint32))
    np.testing.assert_array_equal(candidate[:, 1], t1)


def test_development_gate_uses_t1_mean_ci_and_t0_identity():
    control = {"wp_t0": 0.42, "wp_t1": 0.44, "wp": 0.43}
    candidate = {"wp_t0": 0.42, "wp_t1": 0.444, "wp": 0.432}
    passed = h2.development_gate(candidate, control, np.full(2000, 0.002),
                                 t0_bitwise_identity=True)
    assert passed["decision"] == "DEVELOPMENT_PASS"
    assert passed["independent_holdout_claim"] is False
    failed = h2.development_gate(candidate, control, np.full(2000, 0.002),
                                 t0_bitwise_identity=False)
    assert failed["decision"] == "STOP"


def test_single_target_fit_and_inference_reject_cpu():
    state = _target_state(_synthetic(rows=90)[-1])
    with pytest.raises(RuntimeError, match="requires CUDA"):
        h2.fit_t1_ridge_gpu(state, device="cpu")
    model = {"coefficients": np.zeros(h2.FEATURES, np.float64), "intercept": 0.0}
    with pytest.raises(RuntimeError, match="requires CUDA"):
        h2.predict_t1_gpu(np.zeros((3, h2.FEATURES), np.float32), model, device="cpu")


def test_cuda_single_target_fit_has_no_t0_artifact():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required by the H2 scientific contract")
    rng = np.random.default_rng(41)
    rows = 900
    x = rng.normal(0, 0.25, (rows, h2.FEATURES)).astype(np.float32)
    x[:, -1] = np.float32(0.125)
    y1 = (0.15 + 0.9 * x[:, 2] - 0.7 * x[:, 11] + 0.4 * x[:, 70]).astype(np.float32)
    targets = np.column_stack((rng.normal(size=rows).astype(np.float32), y1))
    state = h1.sequence_feature_moments(
        targets, (rng.normal(size=x.shape).astype(np.float32), x), np.ones(rows, np.bool_))
    model = h2.fit_t1_ridge_gpu(_target_state(state), device="cuda:0")
    prediction = h2.predict_t1_gpu(x, model, device="cuda:0")
    baseline = np.full(rows, y1.mean(), np.float32)
    assert np.mean((prediction - y1) ** 2) < 0.03 * np.mean((baseline - y1) ** 2)
    assert model["target"] == 1
    assert model["coefficients"].shape == (h2.FEATURES,)
    assert model["normal_equation_max_abs_residual"] < 1e-10
    assert not model["active"][-1]
    assert "t0" not in model

