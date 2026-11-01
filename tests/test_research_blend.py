"""Synthetic contracts for offline frozen R1/GRU blends (no external data)."""
import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome import research
from alpha_connectome import research_blend as blend


class SyntheticStore:
    def __init__(self, root, ids, arrays):
        self.root, self.ordered, self.arrays = root, ids, arrays
        self.visited = []

    def ids(self, role):
        assert role == "tune", "test must not open any other pool"
        return self.ordered.copy()

    def iter_sequences(self, role, representation):
        assert role == "tune" and representation == "X0"
        for seq in self.ordered:
            self.visited.append(seq)
            yield seq, *self.arrays[seq]


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    steps, ids = 137, [103, 17, 801]
    monkeypatch.setattr(research, "SEQUENCE_LENGTH", steps)
    monkeypatch.setattr(blend, "SEQUENCE_LENGTH", steps)
    rng = np.random.default_rng(1863)
    ridge = rng.normal(size=(3, steps, 2)).astype(np.float32)
    gru = rng.normal(size=(3, steps, 2)).astype(np.float32)
    # Deliberately out-of-range predictions test clip-before-mix.
    ridge[:, 21:35] *= 7
    gru[:, 7:12] *= 5
    targets = blend.blend_predictions(ridge.reshape(-1, 2), gru.reshape(-1, 2), [0.25, 0.8]).reshape(3, steps, 2)
    arrays = {}
    for number, seq in enumerate(ids):
        x = rng.normal(size=(steps, 112)).astype(np.float32)
        mask = np.arange(steps) >= 19
        mask[42:44] = False
        y = targets[number].copy()
        y[~mask] = np.nan  # Unscored rows do not enter metric.
        arrays[seq] = x, y, mask
    store = SyntheticStore(tmp_path, ids, arrays)
    directories = [tmp_path / "ridge", tmp_path / "gru"]
    for directory, predictions in zip(directories, [ridge, gru]):
        iterator = iter(predictions)
        research.evaluate(store, "tune", lambda x: next(iterator), directory)
    store.visited.clear()
    return store, directories, ridge, gru


def test_clip_before_mix_float32_endpoints_and_causal_prefix():
    r = np.array([[20, -10], [1.2, -0.7], [-0.5, 0.1]], np.float64)
    g = np.array([[-1, 0.3], [0.2, 1.8], [0.9, -0.3]], np.float64)
    p = blend.blend_predictions(r, g, [0.5, 0.25])
    assert p.dtype == np.float32
    expected = np.float32([0.5, 0.25]) * np.clip(r.astype(np.float32), -2, 2)
    expected += np.float32([0.5, 0.75]) * np.clip(g.astype(np.float32), -2, 2)
    np.testing.assert_array_equal(p, expected)
    np.testing.assert_array_equal(blend.blend_predictions(r, g, [1, 1]), np.clip(r, -2, 2).astype(np.float32))
    np.testing.assert_array_equal(blend.blend_predictions(r, g, [0, 0]), np.clip(g, -2, 2).astype(np.float32))
    r[2:] = 500
    g[2:] = -500
    np.testing.assert_array_equal(blend.blend_predictions(r, g, [0.5, 0.25])[:2], p[:2])


@pytest.mark.parametrize("weights", [[-0.1, 0.5], [0, 1.01], [np.nan, 0], [0.5], [0.5, np.inf]])
def test_invalid_alpha_rejected(weights):
    with pytest.raises(ValueError, match="weights"):
        blend.blend_predictions(np.zeros((3, 2)), np.zeros((3, 2)), weights)


def test_nonfinite_and_shape_rejected():
    with pytest.raises(ValueError, match="nonfinite"):
        blend.blend_predictions([[np.inf, 1]], [[0, 0]], [0, 0])
    with pytest.raises(ValueError, match="matching"):
        blend.blend_predictions(np.zeros((2, 3)), np.zeros((2, 3)), [0, 0])


def test_grid_separate_targets_global_wp_and_shared_evaluation(scenario, tmp_path):
    store, directories, ridge, gru = scenario
    alpha, grid = blend.fit_grid(store, directories)
    assert alpha == [0.25, 0.8]
    assert len(grid) == 21
    assert store.visited == store.ordered
    y = np.concatenate([store.arrays[i][1] for i in store.ordered])
    mask = np.concatenate([store.arrays[i][2] for i in store.ordered])
    for entry in grid:
        prediction = blend.blend_predictions(ridge.reshape(-1, 2), gru.reshape(-1, 2), [entry["alpha"]] * 2)
        direct = GlobalWeightedPearson()
        direct.update(y, prediction, mask)
        for key in ("wp", "wp_t0", "wp_t1"):
            assert entry[key] == pytest.approx(direct.result()[key], abs=2e-15)
    out = tmp_path / "C1"
    metrics = blend.evaluate_blend(store, "tune", directories, alpha, out)
    assert metrics["wp"] == pytest.approx(1.0, abs=2e-15)
    persisted = np.load(out / "predictions.npy")
    expected = blend.blend_predictions(ridge.reshape(-1, 2), gru.reshape(-1, 2), alpha)
    np.testing.assert_array_equal(persisted.reshape(-1, 2), expected)
    with np.load(out / "moments.npz") as data:
        np.testing.assert_array_equal(data["seq_ix"], store.ordered)
        for number, seq in enumerate(store.ordered):
            scorer = GlobalWeightedPearson()
            scorer.update(store.arrays[seq][1], persisted[number], store.arrays[seq][2])
            np.testing.assert_array_equal(data["moments"][number], np.stack([getattr(scorer, n) for n in research.MOMENT_NAMES]))
    assert metrics["predictions_sha256"] == research.file_hash(out / "predictions.npy")
    with pytest.raises(FileExistsError):
        blend.evaluate_blend(store, "tune", directories, alpha, out)


def test_exact_ties_choose_smallest_alpha_per_target():
    grid = [{"alpha": a, "wp_t0": 0.3, "wp_t1": 0.4 if a >= 0.35 else 0.1,
             "undefined_targets": []} for a in blend.SPEC["recipes"]["C1"]["grid"]]
    assert blend.select_weights(grid) == [0, 0.35]
    with pytest.raises(ValueError, match="frozen ascending"):
        blend.select_weights(grid[::-1])


@pytest.mark.parametrize("name", ["predictions.npy", "moments.npz"])
def test_tampered_artifact_sha_stops_before_targets(scenario, name):
    store, directories, _, _ = scenario
    with (directories[0] / name).open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="SHA mismatch"):
        blend.fit_grid(store, directories)
    assert store.visited == []


def test_rehashed_wrong_seq_order_stops(scenario):
    store, directories, _, _ = scenario
    path = directories[1] / "moments.npz"
    with np.load(path) as data:
        content = {name: data[name] for name in data.files}
    content["seq_ix"] = content["seq_ix"][::-1]
    np.savez(path, **content)
    metrics = json.loads((directories[1] / "metrics.json").read_text())
    metrics["moments_sha256"] = research.file_hash(path)
    research.write_json(directories[1] / "metrics.json", metrics)
    with pytest.raises(ValueError, match="sequence order"):
        blend.fit_grid(store, directories)
    assert store.visited == []


def test_targets_disagree_with_saved_moments(scenario):
    store, directories, _, _ = scenario
    store.arrays[store.ordered[0]][1][30, 0] += 0.1
    with pytest.raises(ValueError, match="moments disagree"):
        blend.fit_grid(store, directories)


def test_iteration_order_is_checked_without_feature_substitution(scenario, tmp_path):
    store, directories, _, _ = scenario
    original = store.iter_sequences

    def reversed_iteration(role, representation):
        yield from reversed(list(original(role, representation)))

    store.iter_sequences = reversed_iteration
    with pytest.raises(ValueError, match="iteration order"):
        blend.evaluate_blend(store, "tune", directories, [0.5, 0.5], tmp_path / "bad")


def test_closed_roles_rejected_before_reading_any_predictions(scenario, tmp_path):
    store, _, _, _ = scenario
    for role in ("compare", "meta", "confirm", "valid", "fit"):
        with pytest.raises(PermissionError):
            blend.evaluate_blend(store, role, [Path("missing"), Path("missing2")], [0.5, 0.5], tmp_path / role)
    assert store.visited == []
