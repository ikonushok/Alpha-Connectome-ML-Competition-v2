"""Synthetic ridge contracts; no real dataset, scorer or shared cache access."""

import json
import hashlib
from pathlib import Path
import tomllib

import numpy as np
import pytest

from alpha_connectome.research_ridge import (
    RidgeModel,
    WeightedMoments,
    fit_ridge,
    load_ridge,
)


def synthetic(rows=173, features=7):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(rows, features)).astype(np.float32)
    x += np.float32(0.7)
    x[:, 0] = np.float32(1.5)  # Constant feature must not replace the intercept.
    y = np.column_stack((1.8 * x[:, 1] + 0.9, -0.6 * x[:, 2] - 0.4))
    y = y.astype(np.float32)
    y[::11, 0] = 0
    y[::13, 1] = 0
    mask = np.arange(rows) % 4 != 0
    y[~mask] = np.nan
    return x, y, mask


def independent_solution(x, targets, mask, ridge_lambda):
    """Weighted augmented least squares, independent of centered normal equations."""
    x = x[mask].astype(np.float64)
    y = np.clip(targets.astype(np.float32)[mask], -2, 2).astype(np.float64)
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.zeros((x.shape[1], x.shape[1] + 1))
    penalty[:, 1:] = np.sqrt(ridge_lambda) * np.eye(x.shape[1])
    result = []
    for target in range(2):
        w = np.abs(y[:, target])
        sqrt_w = np.sqrt(w / w.sum())
        augmented = np.vstack((design * sqrt_w[:, None], penalty))
        response = np.concatenate((y[:, target] * sqrt_w, np.zeros(x.shape[1])))
        result.append(np.linalg.lstsq(augmented, response, rcond=None)[0])
    return np.column_stack(result)


def test_weighted_centered_solution_matches_augmented_least_squares():
    x, y, mask = synthetic()
    moments = WeightedMoments(x.shape[1])
    moments.update(x, y, mask)
    coefficients, intercept = moments.solve(0.001)
    expected = independent_solution(x, y, mask, 0.001)
    np.testing.assert_allclose(coefficients, expected[1:], rtol=2e-10, atol=2e-11)
    np.testing.assert_allclose(intercept, expected[0], rtol=2e-10, atol=2e-11)
    np.testing.assert_allclose(coefficients[0], 0, atol=2e-11)
    assert coefficients.dtype == intercept.dtype == np.float64


def test_chunk_invariance_and_global_penalty_normalization():
    x, y, mask = synthetic()
    full = WeightedMoments(x.shape[1])
    chunks = WeightedMoments(x.shape[1])
    duplicate = WeightedMoments(x.shape[1])
    full.update(x, y, mask)
    for begin in range(0, len(x), 11):
        chunks.update(x[begin:begin + 11], y[begin:begin + 11], mask[begin:begin + 11])
    duplicate.update(x, y, mask)
    duplicate.update(x, y, mask)
    for key, value in full.arrays().items():
        np.testing.assert_allclose(chunks.arrays()[key], value, rtol=2e-14, atol=2e-12)
    for expected, chunked, repeated in zip(full.solve(0.001), chunks.solve(0.001), duplicate.solve(0.001)):
        np.testing.assert_allclose(chunked, expected, rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(repeated, expected, rtol=2e-10, atol=2e-11)
    assert full.rows == int(mask.sum())
    assert full.input_rows == len(x)


def test_mask_clip_and_separate_target_weights():
    x = np.array([[1, 2], [2, 3], [3, 5], [4, 7]], dtype=np.float32)
    y = np.array([[99, -0.25], [0, -99], [np.nan, np.nan], [-0.125, 0]], dtype=np.float64)
    mask = np.array([True, True, False, True])
    moments = WeightedMoments(2)
    moments.update(x, y, mask)
    np.testing.assert_array_equal(moments.sum_w, [2.125, 2.25])
    np.testing.assert_array_equal(moments.sum_wy, [3.984375, -4.0625])
    assert moments.rows == 3
    # An empty mask contributes no targets while still checking every input row.
    moments.update(x, np.full((4, 2), np.nan), np.zeros(4, dtype=bool))
    assert moments.input_rows == 8
    assert moments.rows == 3


def test_nonfinite_inputs_and_scored_targets_fail_before_clipping():
    x, y, mask = synthetic()
    moments = WeightedMoments(x.shape[1])
    invalid_x = x.copy()
    invalid_x[0, 0] = np.inf  # Even an unscored input is invalid.
    with pytest.raises(ValueError, match="inputs contain"):
        moments.update(invalid_x, y, mask)
    invalid_y = y.copy()
    invalid_y[1, 0] = np.inf
    with pytest.raises(ValueError, match="scored targets"):
        moments.update(x, invalid_y, mask)
    with pytest.raises(ValueError, match="boolean"):
        moments.update(x, y, mask.astype(np.int32))
    with pytest.raises(ValueError, match="scaled float32"):
        moments.update(x.astype(np.float64), y, mask)


def test_empty_or_zero_target_weight_is_invalid():
    moments = WeightedMoments(3)
    with pytest.raises(ValueError, match="positive total Fit weight"):
        moments.solve(0.001)
    moments.update(np.ones((3, 3), dtype=np.float32),
                   np.array([[1, 0], [-1, 0], [2, 0]], dtype=np.float32),
                   np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="positive total Fit weight"):
        moments.solve(0.001)


def test_cholesky_failure_is_not_retried_or_jittered():
    moments = WeightedMoments(2)
    moments.update(np.ones((3, 2), dtype=np.float32),
                   np.array([[1, -1], [-1, 2], [2, -2]], dtype=np.float32),
                   np.ones(3, dtype=bool))
    with pytest.raises(np.linalg.LinAlgError):
        moments.solve(0.0)
    coefficients, intercept = moments.solve(0.001)
    np.testing.assert_array_equal(coefficients, np.zeros((2, 2)))
    np.testing.assert_allclose(intercept, [1.0, -0.2])


class SyntheticStore:
    stage = "synthetic-contract-test"

    def __init__(self, representation, output_dir):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "pilot_wave1.toml"
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        self.features = config["features"][representation]["dimension"]
        self.representation = representation
        self.x, self.y, self.mask = synthetic(rows=117, features=self.features)
        clipped = np.clip(self.y[self.mask], -2, 2).astype(np.float64)
        self.weight_mean = np.abs(clipped).mean(axis=0).astype(np.float32)
        self.output_dir = output_dir
        self.iter_calls = 0
        self.visited = []

    def ids(self, role):
        assert role == "fit", "Only Fit may be opened by this adapter"
        return [100_007, 8]

    def iter_sequences(self, role, representation):
        assert role == "fit", "Tune/Compare are coordinator-owned"
        assert representation == self.representation
        self.iter_calls += 1
        assert self.iter_calls == 1, "Only one pass may read Fit"
        assert (self.output_dir / "fit_manifest.json").is_file()
        for seq_ix, part in [(100_007, slice(0, 53)), (8, slice(53, None))]:
            self.visited.append(seq_ix)
            yield seq_ix, self.x[part], self.y[part], self.mask[part]


@pytest.fixture
def four_threads(monkeypatch):
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "4")


@pytest.mark.parametrize("representation", ["X0", "X1"])
def test_fit_store_roundtrip_and_raw_moments(tmp_path, four_threads, representation):
    store = SyntheticStore(representation, tmp_path)
    model = fit_ridge(store, representation, tmp_path)
    restored = load_ridge(tmp_path)
    assert store.iter_calls == 1
    assert store.visited == store.ids("fit")
    assert model.coefficients.shape == (store.features, 2)
    expected = store.x @ model.coefficients + model.intercept
    assert expected.dtype == np.float32
    np.testing.assert_array_equal(model.predict_sequence(store.x), expected)
    np.testing.assert_array_equal(restored.predict_sequence(store.x), expected)
    assert model.predict_sequence(store.x[:0]).shape == (0, 2)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    prefit = json.loads((tmp_path / "fit_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["fit_rows"] == int(store.mask.sum())
    assert prefit["fit_seq_ix"] == [100_007, 8]
    assert prefit["thread_environment"]["OPENBLAS_NUM_THREADS"] == "4"
    assert manifest["input_rows"] == len(store.x)
    with np.load(tmp_path / "moments.npz", allow_pickle=False) as arrays:
        moments = WeightedMoments(store.features)
        moments.update(store.x, store.y, store.mask)
        for key, value in moments.arrays().items():
            np.testing.assert_allclose(arrays[key], value, rtol=2e-13, atol=2e-12)
    with np.load(tmp_path / "weights.npz", allow_pickle=False) as weights:
        coefficients, intercept = moments.solve(0.001)
        np.testing.assert_allclose(weights["coefficients_float64"], coefficients, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(weights["intercept_float64"], intercept, rtol=1e-9, atol=1e-10)
    with pytest.raises(FileExistsError, match="evidence already exists"):
        fit_ridge(store, representation, tmp_path)
    # Failed integrity checks must stop loading, not silently accept new weights.
    with (tmp_path / "weights.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_ridge(tmp_path)


def test_store_order_and_weight_binding_are_checked(tmp_path, four_threads):
    store = SyntheticStore("X0", tmp_path / "order")
    store.ids = lambda role: [8, 100_007]
    with pytest.raises(ValueError, match="order differs"):
        fit_ridge(store, "X0", store.output_dir)
    assert not (store.output_dir / "manifest.json").exists()
    store = SyntheticStore("X0", tmp_path / "weights")
    store.weight_mean *= np.float32(1.1)
    with pytest.raises(ValueError, match="weights disagree"):
        fit_ridge(store, "X0", store.output_dir)
    assert not (store.output_dir / "weights.npz").exists()


def test_thread_environment_is_required_before_fit(tmp_path, monkeypatch):
    store = SyntheticStore("X0", tmp_path)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    with pytest.raises(RuntimeError, match="before importing NumPy"):
        fit_ridge(store, "X0", tmp_path)
    assert not (tmp_path / "fit_manifest.json").exists()


def test_common_frozen_binding_is_recorded_and_stale_scaler_rejected(tmp_path, four_threads):
    store = SyntheticStore("X0", tmp_path / "fit")
    store.root = tmp_path / "shared"
    store.root.mkdir()
    config_path = Path(__file__).resolve().parents[1] / "configs" / "pilot_wave1.toml"
    store.protocol = {
        "status": "frozen", "run_permission": True,
        "source_recipe_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "memberships": {"fit": store.ids("fit")},
    }
    (store.root / "protocol.json").write_text(json.dumps(store.protocol))
    np.savez(store.root / "scaler_X0.npz", mean=np.zeros(112, np.float32), scale=np.ones(112, np.float32))
    np.save(store.root / "weight_mean.npy", store.weight_mean)
    ready = {
        "status": "ready",
        "protocol_sha256": hashlib.sha256((store.root / "protocol.json").read_bytes()).hexdigest(),
        "scaler_sha256": {"X0": hashlib.sha256((store.root / "scaler_X0.npz").read_bytes()).hexdigest()},
    }
    (store.root / "ready.json").write_text(json.dumps(ready))
    fit_ridge(store, "X0", store.output_dir)
    prefit = json.loads((store.output_dir / "fit_manifest.json").read_text())
    binding = prefit["shared_scaler_and_source_binding"]
    assert binding["available"] is True
    assert binding["files"]["protocol.json"] == ready["protocol_sha256"]
    with (store.root / "scaler_X0.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="preprocessing evidence changed"):
        fit_ridge(store, "X0", tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_float32_prediction_is_unclipped_and_stateless():
    model = RidgeModel("X0", np.array([[2, -3]], dtype=np.float32),
                       np.array([0.5, -0.25], dtype=np.float32))
    x = np.array([[1], [2], [-2]], dtype=np.float32)
    expected = np.array([[2.5, -3.25], [4.5, -6.25], [-3.5, 5.75]], dtype=np.float32)
    np.testing.assert_array_equal(model.predict_sequence(x), expected)
    np.testing.assert_array_equal(model.predict_sequence(x[1:]), expected[1:])
    with pytest.raises(ValueError, match="scaled float32"):
        model.predict_sequence(x.astype(np.float64))
