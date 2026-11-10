import json
from pathlib import Path

import numpy as np

from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome import research_a14_scale_blend as blend


def _moment(seed: int, sequences: int = 120):
    rng = np.random.default_rng(seed)
    target = rng.normal(size=500).astype(np.float32)
    sources = np.column_stack([
        target + rng.normal(scale=scale, size=len(target))
        for scale in (0.8, 0.5, 0.7)
    ]).astype(np.float32)
    item = blend.BlendMoments()
    item.update(target, sources, np.ones(len(target), np.bool_))
    item.sequences = sequences
    return item, target, sources


def test_inspect_binds_exact_meta_routes_without_u512():
    inspected = blend.inspect_sources()
    assert len(inspected["meta"]) == 2048
    assert inspected["route_counts_by_fold"] == [
        [63, 61, 173, 215],
        [63, 63, 168, 218],
        [63, 63, 169, 217],
        [64, 59, 168, 221],
    ]
    assert "u512" not in inspected["bindings"]
    assert blend.recipe_contract()["minimum_route_sequences"] == 96


def test_pooled_source_moments_match_direct_unclipped_convex_score():
    weights = np.asarray([[0.1, 0.6, 0.3], [0.0, 0.7, 0.3],
                          [0.2, 0.5, 0.3], [0.3, 0.4, 0.3]], np.float64)
    stats, targets, sources = [], [], []
    for route in range(4):
        item, target, prediction = _moment(100 + route)
        stats.append(item); targets.append(target); sources.append(prediction)
    observed = blend._pooled_score(stats, weights)
    direct = GlobalWeightedPearson()
    for route in range(4):
        prediction = (np.clip(sources[route], -2, 2).astype(np.float64)
                      @ weights[route]).astype(np.float32)
        target2 = np.column_stack([targets[route], targets[route]])
        prediction2 = np.column_stack([prediction, prediction])
        direct.update(target2, prediction2, np.ones(len(prediction), np.bool_))
    assert abs(observed - direct.result()["wp_t0"]) < 2e-7


def test_conditional_search_falls_back_for_rare_route():
    stats = [_moment(200 + route)[0] for route in range(4)]
    stats[1].sequences = 95
    global_weight = np.asarray([0.0, 0.7, 0.3])
    weights, score = blend._conditional_weights(stats, global_weight, 1.0)
    assert np.array_equal(weights[1], global_weight)
    assert np.isfinite(score)
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_nested_selection_is_deterministic_and_meta_only():
    fold_stats = []
    for fold in range(4):
        targets = []
        for target in range(2):
            targets.append([_moment(1000 + 100 * fold + 10 * target + route)[0]
                            for route in range(4)])
        fold_stats.append(targets)
    first = blend.select_nested(fold_stats)
    second = blend.select_nested(fold_stats)
    first.pop("created_utc"); second.pop("created_utc")
    assert first == second
    assert first["u512_opened"] is False
    assert len(first["outer"]) == 4 and len(first["final"]) == 2
    for outer in first["outer"]:
        assert outer["held_fold"] not in outer["train_folds"]
        for target in outer["targets"]:
            assert target["rho"] in blend.RHO_GRID
            assert np.asarray(target["weights"]).shape == (4, 3)


def test_config_keeps_fit_and_u512_closed():
    config = blend._config()
    assert config["permissions"]["new_fit"] is False
    assert config["permissions"]["u512"] is False
    assert config["permissions"]["meta_target_read"] is False
    assert config["acceptance"]["minimum_crossfit_mean_delta"] == 0.0005
    policy = json.loads(blend.RESOURCE_POLICY.read_text(encoding="utf-8"))
    assert policy["contracts"]["gpu_required"] is False
    assert policy["worker"]["cpu_threads"] == 4


def test_runtime_bindings_cover_transitive_execution_graph():
    paths = blend._source_paths()
    required = {
        "runtime_data", "runtime_research", "runtime_residual_ensemble",
        "runtime_residual_ensemble_resources", "runtime_parallel",
        "runtime_scale_io", "runtime_catboost_residual",
        "runtime_scale_compare", "runtime_catboost_resources",
        "runtime_queue_resources", "runtime_scale_resources",
        "runtime_scale_experiment",
        "runtime_scale", "runtime_residual", "runtime_features",
        "runtime_paths", "runtime_catboost_policy",
        "runtime_catboost_resource_freeze", "runtime_catboost_config",
        "runtime_catboost_freeze",
    }
    assert required <= paths.keys()
    assert all(paths[name].is_file() for name in required)


def test_preflight_admission_precedes_freeze_envelope(monkeypatch):
    calls = []

    class Pool:
        def preflight(self):
            calls.append("admission")
            return {"status": "admissible", "host": {
                        "host_visibility_confirmed": True, "logical_cpus": 20,
                        "ram_total_bytes": 64, "ram_available_bytes": 48,
                        "disk_free_bytes": 100, "gpu_available": True,
                        "gpu_total_bytes": 16, "gpu_free_bytes": 14,
                    },
                    "foreign_reservations": {}, "requested": {}}

    monkeypatch.setattr(blend, "_pool", lambda: Pool())
    monkeypatch.setattr(
        blend, "_verify_freeze_envelope",
        lambda **kwargs: (calls.append("freeze") or ({}, "abc")),
    )
    result = blend.preflight()
    assert calls == ["admission", "freeze"]
    assert result["freeze_sha256"] == "abc"
    assert result["contracts"][
        "execution_lease_precedes_prediction_or_target_source_open"] is True


def test_route_moment_checkpoint_round_trip_and_bound_completion(tmp_path):
    stats = blend._empty_fold_stats()
    stats[2][1][3].sw = 7.5
    stats[2][1][3].sp[:] = [1.0, 2.0, 3.0]
    binding = {"freeze": "abc", "membership": "def"}
    checkpoint = tmp_path / "moments.npz"
    blend._save_fold_stats(checkpoint, stats, binding)
    loaded = blend._load_fold_stats(checkpoint, binding)
    assert loaded[2][1][3].sw == 7.5
    assert loaded[2][1][3].sp.tolist() == [1.0, 2.0, 3.0]

    complete = tmp_path / "complete.json"
    complete.write_text(json.dumps({"schema": "example_v1", "status": "complete"}),
                        encoding="utf-8")
    assert blend._verified_json(complete, "example_v1")["status"] == "complete"
    complete.write_text(json.dumps({"schema": "example_v1", "status": "partial"}),
                        encoding="utf-8")
    try:
        blend._verified_json(complete, "example_v1")
    except ValueError:
        pass
    else:
        raise AssertionError("partial checkpoint must fail closed")


def test_cli_bootstraps_torch_before_experiment_import():
    source = (blend.ROOT / "scripts/prepare_a14_scale_blend.py").read_text(encoding="utf-8")
    torch_position = source.index("import torch")
    experiment_position = source.index("from alpha_connectome import research_a14_scale_blend")
    assert torch_position < experiment_position


def test_exact_float32_control_replay_satisfies_frozen_guard():
    """The saved exact replay must not be rejected by its frozen baseline guard."""
    observed = json.loads(
        (blend.OUTPUT / "meta_control/metrics.json").read_text(encoding="utf-8")
    )
    config = blend._config()
    expected = config["comparison_binding"]
    tolerance = float(config["acceptance"]["baseline_replay_absolute_tolerance"])
    errors = {
        name: abs(observed[key] - float(expected[f"expected_control_crossfit_{name}"]))
        for name, key in (("t0", "wp_t0"), ("t1", "wp_t1"), ("mean", "wp"))
    }
    assert max(errors.values()) <= tolerance, (
        f"exact float32 control replay rejected by frozen guard: "
        f"errors={errors}, tolerance={tolerance}"
    )
