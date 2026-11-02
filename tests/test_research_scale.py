import numpy as np
import pytest

from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS
from alpha_connectome.research_scale import (
    Q_VALUES, ScaleGate, balanced_accuracy, fit_scale_gate, prefix_statistics,
    routed_specialist_predictions, true_scale_label,
)


def test_true_scale_label_requires_known_full_lattice():
    targets = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
    targets[WARMUP_STEPS:, 0] = (
        np.arange(SEQUENCE_LENGTH - WARMUP_STEPS, dtype=np.float32) % 5
    ) * np.float32(Q_VALUES[2])
    targets[WARMUP_STEPS, 0] = np.float32(Q_VALUES[2])
    assert true_scale_label(targets) == 2
    targets[WARMUP_STEPS, 0] = np.float32(0.333)
    with pytest.raises(ValueError, match="unknown scale quantum"):
        true_scale_label(targets)


def test_prefix_statistics_ignores_future_rows():
    rng = np.random.default_rng(11)
    raw = rng.normal(size=(257, 112)).astype(np.float32)
    expected = prefix_statistics(raw)
    raw[WARMUP_STEPS:] = np.float32(1e6)
    np.testing.assert_array_equal(prefix_statistics(raw), expected)


def test_fixed_gate_learns_separable_balanced_classes():
    rng = np.random.default_rng(13)
    labels = np.repeat(np.arange(4), [5, 9, 17, 31])
    statistics = rng.normal(0, 0.01, (len(labels), 224))
    statistics[:, 0] += labels * 4
    statistics[:, 1] += (labels == 3) * 3
    gate = fit_scale_gate(statistics, labels)
    predictions = np.argmax(gate.probabilities_from_statistics(statistics), axis=1)
    assert balanced_accuracy(labels, predictions) > 0.95
    assert isinstance(gate, ScaleGate)


def test_gate_route_uses_only_prefix_statistics():
    mean = np.zeros(224, np.float64)
    scale = np.ones(224, np.float64)
    coefficients = np.zeros((224, 4), np.float64)
    coefficients[0] = [-3, -1, 1, 3]
    gate = ScaleGate(mean, scale, coefficients, np.zeros(4, np.float64))
    raw = np.ones((20000, 112), np.float32)
    route = gate.route(raw)
    raw[99:] *= -1000
    assert gate.route(raw) == route == 3


def test_routed_specialists_all_warm_then_only_selected_continues():
    class Probe:
        def __init__(self, value):
            self.value = np.float32(value)
            self.calls = []

        def forward_chunk(self, values, state=None):
            self.calls.append((len(values), state))
            previous = 0 if state is None else state
            next_state = previous + len(values)
            output = np.full((len(values), 2), self.value + next_state, np.float32)
            return output, next_state

    mean = np.zeros(224, np.float64)
    scale = np.ones(224, np.float64)
    coefficients = np.zeros((224, 4), np.float64)
    coefficients[0] = [-3, -1, 1, 3]
    gate = ScaleGate(mean, scale, coefficients, np.zeros(4, np.float64))
    raw = np.ones((SEQUENCE_LENGTH, 112), np.float32)
    scaled = np.full_like(raw, 0.25)
    specialists = [Probe(index) for index in range(4)]

    route, predictions = routed_specialist_predictions(raw, scaled, gate, specialists)

    assert route == 3
    assert [probe.calls for probe in specialists[:3]] == [[(99, None)]] * 3
    assert specialists[3].calls == [(99, None), (SEQUENCE_LENGTH - 99, 99)]
    np.testing.assert_array_equal(predictions[:99], 0)
    np.testing.assert_array_equal(predictions[99:], np.float32(20_003))


def test_routing_resets_every_sequence_and_preserves_prefix():
    class Probe:
        def forward_chunk(self, x, state=None):
            state = np.float32(0) if state is None else state
            values = state + np.cumsum(x[:, 0], dtype=np.float32)
            return np.column_stack((values, -values)), values[-1]

    gate = ScaleGate(np.zeros(224), np.ones(224), np.zeros((224, 4)), np.array([0., 1., 0., 0.]))
    raw = np.full((20000, 112), .001, np.float32)
    probes = [Probe() for _ in range(4)]
    _, expected = routed_specialist_predictions(raw, raw, gate, probes)
    mutated = raw.copy()
    mutated[125:] = 10
    _, changed = routed_specialist_predictions(mutated, mutated, gate, probes)
    np.testing.assert_array_equal(changed[:125], expected[:125])
    _, repeat = routed_specialist_predictions(raw, raw, gate, probes)
    np.testing.assert_array_equal(repeat, expected)
    assert expected[99, 0] == pytest.approx(.1, abs=1e-6)


def test_candidate_inspection_never_opens_external_data(monkeypatch):
    import pyarrow.parquet as pq
    from alpha_connectome import paths
    from alpha_connectome.research_scale_experiment import inspect_candidate

    def forbidden(*args, **kwargs):
        pytest.fail("metadata inspection must not open external data")

    monkeypatch.setattr(paths, "load_data_paths", forbidden)
    monkeypatch.setattr(pq, "ParquetFile", forbidden)
    candidate = inspect_candidate()
    assert not candidate["run_permission"]
    assert len(candidate["memberships"]["base"]) == 6144
    assert [len(f) for f in candidate["folds"]] == [512] * 4
    compatibility = candidate["gate_compatibility"]
    assert compatibility["status"] == "compatible_saved_artifact_inference"
    assert len(compatibility["source_drift"]) == 3
    assert all(item["changed"] for item in compatibility["source_drift"].values())
    assert compatibility["historical_protocol_modified"] is False


def test_historical_gate_incompatible_loader_fails_closed(monkeypatch):
    from alpha_connectome.research_scale_experiment import inspect_candidate
    original = ScaleGate.route
    monkeypatch.setattr(ScaleGate, "route", lambda self, raw: (original(self, raw) + 1) % 4)
    with pytest.raises(ValueError, match="route drift"):
        inspect_candidate()


def test_membership_and_fold_access_reject_overlap():
    from alpha_connectome.research_scale_experiment import (
        validate_memberships, fold_training_ids, base_training_ids, SequenceView,
    )
    members = {"base": [0, 1, 2, 3], "meta": [4, 5, 6, 7], "screen": [8]}
    labels = {str(s): s % 4 for s in range(9)}
    folds = [[4], [5], [6], [7]]
    validate_memberships(members, folds, labels)
    assert fold_training_ids(members["meta"], folds, 2) == [4, 5, 7]
    assert base_training_ids(members["base"], labels, "G") == [0, 1, 2, 3]
    assert [base_training_ids(members["base"], labels, f"E{q + 1}") for q in range(4)] == [[0], [1], [2], [3]]
    with pytest.raises(ValueError, match="partition"):
        validate_memberships(members, [[4], [5], [6], [6]], labels)
    with pytest.raises(ValueError, match="disjoint"):
        validate_memberships({**members, "screen": [4]}, folds, labels)
    view = SequenceView(lambda _: pytest.fail("reader invoked before access check"), members["base"])
    for seq in [4, 8, 100]:
        with pytest.raises(PermissionError):
            view.get(seq)
