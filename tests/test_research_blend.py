"""Synthetic contracts for offline frozen R1/GRU blends (no external data)."""

import numpy as np
import pytest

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


def test_tampered_artifact_sha_stops_before_targets(scenario):
    name = 'predictions.npy'
    store, directories, _, _ = scenario
    with (directories[0] / name).open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="SHA mismatch"):
        blend.fit_grid(store, directories)
    assert store.visited == []
