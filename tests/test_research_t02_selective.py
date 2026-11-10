import json

import numpy as np
import pytest

from alpha_connectome.research_t02_q_lattice import VariantAccumulator
from alpha_connectome.research_t02_selective import (
    ALPHAS,
    analyze_loaded,
    apply_policy,
    require_authorization,
    select_policy,
)


def _synthetic_inputs():
    rng = np.random.default_rng(707)
    sequence_count = 16
    routes = np.asarray([index % 4 for index in range(sequence_count)], np.int8)
    seq_ix = np.arange(100, 100 + sequence_count, dtype=np.int64)
    names = tuple(f"a{alpha}" for alpha in ALPHAS)
    accumulator = VariantAccumulator(names, sequence_count)
    for index, route in enumerate(routes):
        target = rng.normal(size=(80, 2)).astype(np.float32)
        mask = np.ones(80, dtype=np.bool_)
        predictions = {}
        for alpha, name in zip(ALPHAS, names):
            if alpha == 0.0:
                prediction = -target if route == 0 else target
            elif alpha == 0.25:
                prediction = target if route == 0 else -target
            else:
                prediction = -target
            predictions[name] = prediction
        accumulator.update(index, target, mask, predictions)
    moments = {
        alpha: accumulator.moments[name].copy()
        for alpha, name in zip(ALPHAS, names)
    }
    folds = [seq_ix[index * 4:(index + 1) * 4].tolist() for index in range(4)]
    return {
        "seq_ix": seq_ix,
        "folds": folds,
        "moments_by_alpha": moments,
        "rows": accumulator.rows.copy(),
        "predicted_routes": routes,
        "true_q": routes.copy(),
    }


def test_policy_applies_alpha_by_predicted_route():
    inputs = _synthetic_inputs()
    selected = apply_policy(
        inputs["moments_by_alpha"], inputs["predicted_routes"],
        (0.25, 0.0, 0.0, 0.0),
    )
    for index, route in enumerate(inputs["predicted_routes"]):
        alpha = 0.25 if route == 0 else 0.0
        np.testing.assert_array_equal(
            selected[index], inputs["moments_by_alpha"][alpha][index]
        )


def test_selector_finds_route_selective_policy_and_uses_simple_tie_break():
    inputs = _synthetic_inputs()
    indices = np.arange(len(inputs["seq_ix"]))
    selected = select_policy(
        inputs["moments_by_alpha"], inputs["predicted_routes"], indices
    )
    assert selected["policy_q1_q4"] == [0.25, 0.0, 0.0, 0.0]

    tied = {alpha: inputs["moments_by_alpha"][0.0] for alpha in ALPHAS}
    selected_tie = select_policy(tied, inputs["predicted_routes"], indices)
    assert selected_tie["policy_q1_q4"] == [0.0, 0.0, 0.0, 0.0]


def test_cross_fitted_analysis_uses_whole_folds_and_passes_strict_gate():
    result = analyze_loaded(_synthetic_inputs())
    arrays = result.pop("_arrays")
    assert result["candidate_family"]["candidate_count"] == 256
    assert len(result["folds"]) == 4
    assert all(fold["heldout_sequence_count"] == 4 for fold in result["folds"])
    assert result["cross_fitted_delta_to_raw"]["wp"] > 0
    assert result["acceptance_gate"]["passed"] is True
    assert result["u512_read"] is False
    assert arrays["oof_moments"].shape == (16, 6, 2)


def test_authorization_fails_closed_for_external_or_u512_permissions(tmp_path):
    candidate = {"sha256": "a" * 64}
    value = {
        "schema": "research_v2_t02_selective_shrink_authorization_v1",
        "task_id": "T02-selective-shrink-v2",
        "freeze_sha256": "a" * 64,
        "split_accepted": True,
        "recipe_accepted": True,
        "budget_accepted": True,
        "run_permission": True,
        "saved_artifact_read_permission": True,
        "external_data_read_permission": False,
        "fit_permission": False,
        "new_prediction_inference_permission": False,
        "u512_scoring_permission": False,
        "screen_permission": False,
        "submission_permission": False,
        "commit_push_permission": False,
        "user_command": "го",
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    assert require_authorization(path, candidate)["run_permission"] is True
    path.write_text(json.dumps({**value, "u512_scoring_permission": True}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_authorization(path, candidate)
    path.write_text(json.dumps({**value, "external_data_read_permission": True}),
                    encoding="utf-8")
    with pytest.raises(PermissionError):
        require_authorization(path, candidate)


def test_policy_rejects_missing_variants_and_invalid_routes():
    inputs = _synthetic_inputs()
    with pytest.raises(ValueError):
        apply_policy({0.0: inputs["moments_by_alpha"][0.0]},
                     inputs["predicted_routes"], (0.0, 0.0, 0.0, 0.0))
    bad_routes = inputs["predicted_routes"].copy()
    bad_routes[0] = 4
    with pytest.raises(ValueError):
        apply_policy(inputs["moments_by_alpha"], bad_routes,
                     (0.0, 0.0, 0.0, 0.0))
