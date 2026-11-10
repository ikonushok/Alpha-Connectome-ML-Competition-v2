import json

import numpy as np
import pytest

from alpha_connectome.research_t02_q_lattice import VariantAccumulator
from alpha_connectome.research_t02_selective import ALPHAS
from alpha_connectome.research_t02_selective_nonzero import (
    candidate_prediction,
    require_evaluation_authorization,
    select_best_nonzero,
)


def _synthetic_moments():
    rng = np.random.default_rng(818)
    routes = np.asarray([index % 4 for index in range(16)], np.int8)
    names = tuple(f"a{alpha}" for alpha in ALPHAS)
    accumulator = VariantAccumulator(names, len(routes))
    for index, route in enumerate(routes):
        target = rng.normal(size=(80, 2)).astype(np.float32)
        predictions = {}
        for alpha, name in zip(ALPHAS, names):
            if route == 0 and alpha == 0.25:
                prediction = target
            elif alpha == 0.0:
                prediction = -target if route == 0 else target
            else:
                prediction = -target
            predictions[name] = prediction
        accumulator.update(
            index, target, np.ones(80, np.bool_), predictions
        )
    return (
        {alpha: accumulator.moments[name]
         for alpha, name in zip(ALPHAS, names)},
        routes,
    )


def test_forced_selector_excludes_all_zero_and_checks_all_255_maps():
    moments, routes = _synthetic_moments()
    selected = select_best_nonzero(
        moments, routes, np.arange(len(routes), dtype=np.int64)
    )
    assert selected["candidate_count"] == 255
    assert selected["policy_q1_q4"] == [0.25, 0.0, 0.0, 0.0]


def test_candidate_prediction_applies_selected_route_alpha():
    raw = np.linspace(-1.8, 1.8, 40_000, dtype=np.float32).reshape(20_000, 2)
    identity = candidate_prediction(raw, 1, [0.25, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(identity, raw)
    changed = candidate_prediction(raw, 0, [0.25, 0.0, 0.0, 0.0])
    assert changed.dtype == np.float32
    assert changed.shape == raw.shape
    assert np.count_nonzero(changed != raw) > 0


def test_evaluation_authorization_requires_four_cpu_frozen_scope(tmp_path):
    candidate = {
        "sha256": "a" * 64,
        "value": {
            "data_binding": {
                "source_binding": {"fixture": True},
                "path_config_sha256": "b" * 64,
            }
        },
    }
    value = {
        "schema": "research_v2_t02_selective_nonzero_evaluation_authorization_v1",
        "task_id": "T02-selective-nonzero-u512-v1",
        "evaluation_freeze_sha256": "a" * 64,
        "split_accepted": True,
        "recipe_accepted": True,
        "budget_accepted": True,
        "run_permission": True,
        "data_access_permission": True,
        "u512_scoring_permission": True,
        "meta_gate_override_permission": True,
        "fit_permission": False,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
        "commit_push_permission": False,
        "source_binding": {"fixture": True},
        "path_config_sha256": "b" * 64,
        "resource_scope": {
            "cpu_threads": 4,
            "ram_bytes": 8 * 1024**3,
            "worker_processes": 4,
        },
        "user_command": "сделай T02-v на U512 быстрее",
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    assert require_evaluation_authorization(path, candidate)["run_permission"] is True
    path.write_text(json.dumps({**value, "screen_permission": True}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_evaluation_authorization(path, candidate)
