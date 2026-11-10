import json

import numpy as np
import pytest

from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS
from alpha_connectome.research_q_gate_v2 import (
    BASELINE_DIMENSIONS,
    GROUP_STAT_NAMES,
    QGateV2,
    RoutingImpact,
    V2_DIMENSIONS,
    V2_FEATURE_NAMES,
    build_t03_split_document,
    cross_fit_gate_comparison,
    fit_q_gate_v2,
    inspect_t03_candidate,
    load_q_gate_v2,
    prefix_features_v2,
    require_run_authorization,
    run_t03,
    save_q_gate_v2,
    stratified_whole_sequence_folds,
    _validate_data_authorization,
)
from alpha_connectome.research_scale import balanced_accuracy


def test_prefix_features_v2_are_fixed_prefix_only_and_canonically_grouped():
    rng = np.random.default_rng(303)
    raw = rng.normal(size=(257, 112)).astype(np.float32)
    expected = prefix_features_v2(raw)
    raw[WARMUP_STEPS:] = np.float32(1e20)
    np.testing.assert_array_equal(prefix_features_v2(raw), expected)
    assert expected.shape == (266,)
    assert V2_DIMENSIONS == BASELINE_DIMENSIONS + 3 * len(GROUP_STAT_NAMES)
    assert len(V2_FEATURE_NAMES) == len(set(V2_FEATURE_NAMES)) == V2_DIMENSIONS
    assert V2_FEATURE_NAMES[0] == "prefix_mean:i0_p0"
    assert V2_FEATURE_NAMES[-1] == "group_a:delta_mean"


def test_q_gate_v2_route_ignores_future_rows():
    mean = np.zeros(V2_DIMENSIONS, np.float64)
    scale = np.ones(V2_DIMENSIONS, np.float64)
    coefficients = np.zeros((V2_DIMENSIONS, 4), np.float64)
    coefficients[0] = [-3, -1, 1, 3]
    gate = QGateV2(mean, scale, coefficients, np.zeros(4, np.float64))
    raw = np.ones((SEQUENCE_LENGTH, 112), np.float32)
    route = gate.route(raw)
    raw[WARMUP_STEPS:] = -1000
    assert gate.route(raw) == route == 3


def test_q_gate_v2_balanced_softmax_fits_expanded_signal_and_roundtrips(tmp_path):
    rng = np.random.default_rng(311)
    labels = np.repeat(np.arange(4), 16).astype(np.int64)
    features = rng.normal(0, 0.02, (len(labels), V2_DIMENSIONS))
    features[:, BASELINE_DIMENSIONS] += labels * 3.0
    gate, info = fit_q_gate_v2(features, labels)
    predictions = np.argmax(gate.probabilities_from_features(features), axis=1)
    assert balanced_accuracy(labels, predictions) > 0.98
    assert info["status"] == 0 and info["train_rows"] == len(labels)
    path = tmp_path / "gate.npz"
    save_q_gate_v2(path, gate)
    restored = load_q_gate_v2(path)
    np.testing.assert_array_equal(
        restored.probabilities_from_features(features),
        gate.probabilities_from_features(features),
    )


def test_stratified_folds_are_deterministic_whole_sequence_partition():
    ids = list(range(80))
    labels = {str(seq): seq % 4 for seq in ids}
    first = stratified_whole_sequence_folds(ids, labels)
    second = stratified_whole_sequence_folds(ids, labels)
    assert first == second
    assert [len(fold) for fold in first] == [20] * 4
    assert sorted(seq for fold in first for seq in fold) == ids
    assert [[sum(labels[str(seq)] == q for seq in fold) for q in range(4)] for fold in first] == [[5] * 4] * 4


def test_cross_fit_uses_same_folds_and_expanded_candidate_signal(tmp_path):
    rng = np.random.default_rng(313)
    ids = list(range(96))
    labels = {str(seq): seq % 4 for seq in ids}
    y = np.asarray([labels[str(seq)] for seq in ids])
    features = np.zeros((len(ids), V2_DIMENSIONS), dtype=np.float64)
    features[:, BASELINE_DIMENSIONS] = y * 5.0 + rng.normal(0, 0.01, len(ids))
    folds = stratified_whole_sequence_folds(ids, labels)
    result = cross_fit_gate_comparison(
        ids, labels, features, folds, model_directory=tmp_path / "models"
    )
    assert result["candidate_balanced_accuracy"] > 0.98
    assert result["candidate_balanced_accuracy"] > result["baseline_balanced_accuracy"]
    assert len(result["candidate_predictions"]) == len(ids)
    assert len(list((tmp_path / "models").glob("*.npz"))) == 8
    assert all(set(fold) == {"fold", "train_seq_ix", "holdout_seq_ix",
                            "train_membership_sha256", "holdout_membership_sha256",
                            "candidate_fit", "models_sha256"}
               for fold in result["folds"])


def test_routing_impact_reports_pooled_wp_change_not_sequence_average():
    rows = SEQUENCE_LENGTH
    signal = np.linspace(-1.0, 1.0, rows, dtype=np.float32)
    targets = np.column_stack((signal, signal[::-1])).astype(np.float32)
    mask = np.arange(rows) >= WARMUP_STEPS
    zeros = np.zeros_like(targets)
    baseline = -targets
    candidate = targets.copy()
    impact = RoutingImpact()
    impact.update(
        targets,
        mask,
        zeros,
        baseline,
        candidate,
        candidate,
        true_route=2,
        baseline_route=1,
        candidate_route=2,
    )
    result = impact.result()
    assert result["candidate_minus_baseline_AVG"]["wp"] == pytest.approx(2.0)
    assert result["route_counts"] == {"baseline_correct": 0, "candidate_correct": 1, "changed": 1}
    assert result["metrics"]["candidate_AVG"]["rows"] == rows - WARMUP_STEPS


def test_split_builder_does_not_resolve_external_dataset(monkeypatch):
    import pyarrow.parquet as pq
    from alpha_connectome import paths
    from alpha_connectome.research_scale_experiment import inspect_candidate

    monkeypatch.setattr(paths, "load_data_paths", lambda: pytest.fail("external data resolved"))
    monkeypatch.setattr(pq, "ParquetFile", lambda *args, **kwargs: pytest.fail("external data opened"))
    document = build_t03_split_document(inspect_candidate())
    assert document["counts"] == {
        "fit_base": 6144,
        "evaluation_meta": 2048,
        "excluded_screen": 256,
        "folds": [1536] * 4,
    }
    assert document["u512"]["overlap_fit_meta"] == 0
    assert document["u512"]["role"] == "closed; not evaluated by T03"


def test_frozen_candidate_inspection_is_static_and_keeps_run_closed(monkeypatch):
    import pyarrow.parquet as pq
    from alpha_connectome import paths

    monkeypatch.setattr(paths, "load_data_paths", lambda: pytest.fail("external data resolved"))
    monkeypatch.setattr(pq, "ParquetFile", lambda *args, **kwargs: pytest.fail("external data opened"))
    candidate = inspect_t03_candidate("configs/research_v2_t03_q_gate_v2_r2.freeze.json")
    assert candidate["run_permission"] is False
    assert candidate["external_data_read"] is False
    assert [len(fold) for fold in candidate["folds"]] == [1536] * 4


def test_run_authorization_fails_closed_and_never_grants_u512(tmp_path):
    candidate = {"freeze_sha256": "a" * 64}
    path = tmp_path / "authorization.json"
    base = {
        "schema": "research_v2_t03_q_gate_authorization_v1",
        "task_id": "T03",
        "freeze_sha256": "a" * 64,
        "split_accepted": True,
        "recipe_accepted": True,
        "budget_accepted": True,
        "run_permission": True,
        "data_access_permission": True,
        "meta_prediction_permission": True,
        "u512_permission": False,
        "screen_permission": False,
        "submission_permission": False,
        "user_command": "synthetic explicit T03 permission",
    }
    path.write_text(json.dumps({**base, "run_permission": False}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_run_authorization(path, candidate)
    path.write_text(json.dumps(base), encoding="utf-8")
    assert require_run_authorization(path, candidate)["u512_permission"] is False


def test_direct_run_requires_official_torch_first_cli(monkeypatch):
    import sys

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with pytest.raises(RuntimeError, match="use scripts/prepare_q_gate_v2.py run"):
        run_t03("not-used.json")


def test_data_binding_is_rejected_before_any_run_write():
    candidate = inspect_t03_candidate("configs/research_v2_t03_q_gate_v2_r2.freeze.json")
    with pytest.raises(PermissionError, match="data authorization binding differs"):
        _validate_data_authorization(candidate, {})


def test_open_reader_passes_explicit_closed_non_base_permissions(monkeypatch):
    from alpha_connectome import research_q_gate_v2, research_scale_io

    expected_binding = {
        "source_binding": {"fixture": True},
        "path_config_sha256": "0" * 64,
        "train_path": "fixture/train.parquet",
        "base_meta_membership_sha256": "1" * 64,
    }
    candidate = {
        "split": {
            "fit_seq_ix": [101],
            "evaluation_seq_ix": [202],
        }
    }
    captured = {}

    class ContractReader:
        def __init__(self, memberships, authorization, admission):
            captured.update(
                memberships=memberships,
                authorization=authorization,
                admission=admission,
            )
            if (authorization.get("screen_permission") is not False
                    or authorization.get("confirm_permission") is not False):
                raise PermissionError("non-Base/Meta roles must be explicitly closed")

    monkeypatch.setattr(
        research_q_gate_v2,
        "_validate_data_authorization",
        lambda _candidate, _authorization: expected_binding,
    )
    monkeypatch.setattr(research_scale_io, "BaseMetaReader", ContractReader)

    reader = research_q_gate_v2._open_reader(candidate, {"authorized": True}, lambda: None)

    assert isinstance(reader, ContractReader)
    assert captured["memberships"] == {"base": [101], "meta": [202]}
    assert captured["authorization"] == {
        **expected_binding,
        "data_access_permission": True,
        "run_permission": True,
        "screen_permission": False,
        "confirm_permission": False,
    }
