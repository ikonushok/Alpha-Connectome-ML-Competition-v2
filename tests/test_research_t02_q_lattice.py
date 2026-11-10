import json

import numpy as np
import pytest

from alpha_connectome.metric import global_weighted_pearson
from alpha_connectome.research_t02_q_lattice import (
    ALPHA_GRID,
    VariantAccumulator,
    choose_alpha,
    clipping_diagnostic,
    inspect_t02_candidate,
    lattice_variants,
    live_resource_snapshot,
    paired_interval,
    require_evaluation_authorization,
    require_selection_authorization,
    shrink_to_lattice,
    snap_to_lattice,
)
from alpha_connectome.research_scale import Q_VALUES


def test_hard_snap_uses_frozen_q_ties_to_even_and_clips_edges():
    q = Q_VALUES[0]
    raw = np.asarray([
        [0.49 * q, 0.50 * q],
        [1.50 * q, -1.50 * q],
        [np.float32(2.0), np.float32(-2.0)],
    ], dtype=np.float32)
    actual = snap_to_lattice(raw, 0)
    expected = np.clip(q * np.rint(raw.astype(np.float64) / q), -2, 2).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)
    assert actual[0, 0] == 0
    assert actual[0, 1] == 0
    diagnostic = clipping_diagnostic(raw, 0)
    assert diagnostic["values"] == raw.size
    assert diagnostic["raw_at_upper_edge"] == 1
    assert diagnostic["raw_at_lower_edge"] == 1


def test_snap_rejects_non_float32_out_of_range_and_invalid_route():
    with pytest.raises(ValueError):
        snap_to_lattice(np.zeros((2, 2), np.float64), 0)
    with pytest.raises(ValueError):
        snap_to_lattice(np.full((2, 2), 2.1, np.float32), 0)
    with pytest.raises(ValueError):
        snap_to_lattice(np.zeros((2, 2), np.float32), 4)


def test_shrink_family_is_exact_float32_convex_path_and_frozen():
    raw = np.asarray([[0.1, -0.3], [0.8, -1.1]], np.float32)
    snapped = snap_to_lattice(raw, 2)
    actual = shrink_to_lattice(raw, snapped, 0.5)
    expected = (np.float32(0.5) * raw + np.float32(0.5) * snapped).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        shrink_to_lattice(raw, snapped, 0.6)


def test_lattice_variants_keep_predicted_and_oracle_names_separate():
    raw = np.asarray([[0.2, -0.4], [0.7, -1.2]], np.float32)
    variants = lattice_variants(raw, predicted_route=0, true_route=3)
    assert set(variants) == {
        "raw", "predicted_hard", "oracle_hard",
        "predicted_shrink_025", "predicted_shrink_050", "predicted_shrink_075",
        "oracle_shrink_025", "oracle_shrink_050", "oracle_shrink_075",
    }
    np.testing.assert_array_equal(variants["raw"], raw)
    assert not np.array_equal(variants["predicted_hard"], variants["oracle_hard"])


def test_alpha_selection_uses_predicted_family_only_and_ties_to_smaller():
    metrics = {
        "predicted_shrink_025": {"wp": 0.3},
        "predicted_shrink_050": {"wp": 0.4},
        "predicted_shrink_075": {"wp": 0.4},
        "oracle_shrink_075": {"wp": 0.99},
    }
    assert choose_alpha(metrics) == 0.5
    assert ALPHA_GRID.tolist() == [0.25, 0.5, 0.75]


def test_variant_accumulator_matches_one_pooled_global_metric():
    names = ("raw", "candidate")
    accumulator = VariantAccumulator(names, 2)
    y0 = np.asarray([[1.0, -1.0], [0.5, -0.5], [-0.5, 0.5]], np.float32)
    y1 = np.asarray([[0.2, -0.2], [-0.8, 0.8], [1.2, -1.2]], np.float32)
    mask = np.ones(3, dtype=np.bool_)
    p0 = y0 * np.float32(0.8)
    p1 = y1 * np.float32(0.8)
    accumulator.update(0, y0, mask, {"raw": -p0, "candidate": p0})
    accumulator.update(1, y1, mask, {"raw": -p1, "candidate": p1})
    expected = global_weighted_pearson(
        np.concatenate((y0, y1)), np.concatenate((p0, p1)),
        np.ones(6, dtype=np.bool_),
    )
    assert accumulator.metrics()["candidate"]["wp"] == pytest.approx(expected["wp"])
    assert accumulator.metrics()["candidate"]["wp"] == pytest.approx(1.0)
    assert accumulator.metrics()["raw"]["wp"] == pytest.approx(-1.0)


def test_paired_interval_is_deterministic_and_whole_sequence():
    rng = np.random.default_rng(202)
    candidate = np.empty((8, 6, 2), np.float64)
    control = np.empty_like(candidate)
    for index in range(8):
        target = rng.normal(size=(50, 2)).astype(np.float32)
        mask = np.ones(50, np.bool_)
        acc = VariantAccumulator(("candidate", "control"), 1)
        acc.update(0, target, mask, {
            "candidate": target,
            "control": -target + rng.normal(0, 0.01, target.shape).astype(np.float32),
        })
        candidate[index] = acc.moments["candidate"][0]
        control[index] = acc.moments["control"][0]
    first = paired_interval(candidate, control)
    second = paired_interval(candidate, control)
    assert first == second
    assert first["paired_sequences"] == 8
    assert first["repetitions"] == 1000


def test_resource_caps_fail_before_telemetry_probe():
    with pytest.raises(ValueError, match="four threads"):
        live_resource_snapshot("synthetic", {"cpu_threads": 5, "ram_bytes": 1, "disk_bytes": 0})
    with pytest.raises(ValueError, match="8 GiB"):
        live_resource_snapshot("synthetic", {"cpu_threads": 1, "ram_bytes": 9 * 2**30, "disk_bytes": 0})


def test_selection_authorization_fails_closed_and_cannot_open_u512(tmp_path):
    candidate = {
        "freeze_sha256": "a" * 64,
        "freeze": {"data_binding": {"source_binding": {"fixture": True},
                                      "path_config_sha256": "b" * 64}},
    }
    base = {
        "schema": "research_v2_t02_selection_authorization_v1",
        "task_id": "T02",
        "freeze_sha256": "a" * 64,
        "split_accepted": True,
        "recipe_accepted": True,
        "budget_accepted": True,
        "run_permission": True,
        "data_access_permission": True,
        "meta_scoring_permission": True,
        "u512_scoring_permission": False,
        "screen_permission": False,
        "submission_permission": False,
        "source_binding": {"fixture": True},
        "path_config_sha256": "b" * 64,
        "user_command": "synthetic explicit T02 Meta permission",
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps({**base, "run_permission": False}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_selection_authorization(path, candidate)
    path.write_text(json.dumps(base), encoding="utf-8")
    assert require_selection_authorization(path, candidate)["u512_scoring_permission"] is False
    path.write_text(json.dumps({**base, "u512_scoring_permission": True}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_selection_authorization(path, candidate)


def test_evaluation_authorization_requires_exact_post_selection_freeze(tmp_path):
    candidate = {
        "sha256": "c" * 64,
        "base": {"freeze": {"data_binding": {"source_binding": {"fixture": True},
                                                "path_config_sha256": "d" * 64}}},
    }
    value = {
        "schema": "research_v2_t02_evaluation_authorization_v1",
        "task_id": "T02",
        "evaluation_freeze_sha256": "c" * 64,
        "split_accepted": True,
        "recipe_accepted": True,
        "budget_accepted": True,
        "run_permission": True,
        "data_access_permission": True,
        "u512_scoring_permission": True,
        "screen_permission": False,
        "submission_permission": False,
        "source_binding": {"fixture": True},
        "path_config_sha256": "d" * 64,
        "user_command": "synthetic explicit T02 U512 permission",
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    assert require_evaluation_authorization(path, candidate)["u512_scoring_permission"] is True
    path.write_text(json.dumps({**value, "evaluation_freeze_sha256": "e" * 64}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_evaluation_authorization(path, candidate)


def test_frozen_candidate_inspection_is_static_and_keeps_scoring_closed(monkeypatch):
    import pyarrow.parquet as pq
    from alpha_connectome import paths

    monkeypatch.setattr(paths, "load_data_paths", lambda: pytest.fail("external data resolved"))
    monkeypatch.setattr(pq, "ParquetFile", lambda *args, **kwargs: pytest.fail("external data opened"))
    candidate = inspect_t02_candidate("configs/research_v2_t02_q_lattice_v1.freeze.json")
    assert len(candidate["selection_seq_ix"]) == 2048
    assert len(candidate["evaluation_seq_ix"]) == 512
    assert candidate["run_permission"] is False
    assert candidate["external_data_read"] is False

