"""Small CPU-only F10 contracts; no real data, common cache or score access."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.research_kernel import (
    SPEC,
    KernelModel,
    estimate_cost,
    fit_kernel,
    load_kernel,
    make_random_map,
    spec_sha256,
)
from alpha_connectome.research_ridge import WeightedMoments


def blank_model():
    w, b = make_random_map()
    return KernelModel(w, b, np.zeros((368, 2), np.float32), np.zeros(2, np.float32))


class SyntheticStore:
    stage = "synthetic-contract-test"

    def __init__(self, output_dir):
        rng = np.random.default_rng(904)
        self.x = rng.normal(size=(262, 448)).astype(np.float32)
        self.y = np.column_stack((0.8 * self.x[:, 0] + 0.3,
                                  -0.6 * self.x[:, 111] - 0.4)).astype(np.float32)
        self.mask = np.arange(262) % 131 >= 99
        self.mask[::11] = False
        self.y[~self.mask] = np.nan  # Unscored targets must not enter readout fit.
        self.y[100] = [9, -11]  # Clipping order and separate target weights.
        self.y[101] = [0, 0.3]
        self.weight_mean = np.abs(np.clip(self.y[self.mask], -2, 2).astype(np.float64)).mean(0).astype(np.float32)
        self.output_dir = output_dir
        self.visited = []

    def ids(self, role):
        assert role == "fit"
        return [83, 4]

    def iter_sequences(self, role, representation):
        assert (role, representation) == ("fit", "X1")
        assert not self.visited, "only one Fit pass is allowed"
        prefit = json.loads((self.output_dir / "fit_manifest.json").read_text())
        assert prefit["spec"] == SPEC, "recipe must be recorded before Fit values"
        for seq_ix, part in [(83, slice(0, 131)), (4, slice(131, None))]:
            self.visited.append(seq_ix)
            yield seq_ix, self.x[part], self.y[part], self.mask[part]


@pytest.fixture
def four_threads(monkeypatch):
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(name, "4")


def independent_augmented_solution(z, y, mask):
    """Weighted augmented least squares, independently of centered moments."""
    z = z[mask].astype(np.float64)
    y = np.clip(y.astype(np.float32)[mask], -2, 2).astype(np.float64)
    design = np.column_stack((np.ones(len(z)), z))
    penalty = np.zeros((368, 369))
    penalty[:, 1:] = np.eye(368) * np.sqrt(0.001)
    answers = []
    for target in range(2):
        w = np.abs(y[:, target])
        root_w = np.sqrt(w / w.sum())
        a = np.vstack((design * root_w[:, None], penalty))
        b = np.concatenate((y[:, target] * root_w, np.zeros(368)))
        answers.append(np.linalg.lstsq(a, b, rcond=None)[0])
    return np.column_stack(answers)


def test_fixed_map_matches_formula_and_approximates_rbf():
    model = blank_model()
    rng = np.random.Generator(np.random.PCG64(17))
    w = rng.normal(0, np.sqrt(2 / 448), (448, 256)).astype(np.float32)
    b = rng.uniform(0, 2 * np.pi, 256).astype(np.float32)
    np.testing.assert_array_equal(model.frequencies, w)
    np.testing.assert_array_equal(model.phases, b)
    x = np.random.default_rng(82).normal(size=(96, 448)).astype(np.float32)
    x[:24] *= 0.2
    x[0] = 0
    z = model.transform(x)
    np.testing.assert_array_equal(z[:, :112], x[:, :112])
    oracle = np.sqrt(2 / 256) * np.cos(x.astype(np.float64) @ w.astype(np.float64) + b)
    np.testing.assert_allclose(z[:, 112:], oracle, rtol=1e-4, atol=3e-7)
    true_rbf = np.exp(-np.square(x[:, None].astype(np.float64) - x[None, :]).sum(-1) / 448)
    approximate = z[:, 112:] @ z[:, 112:].T
    error = approximate - true_rbf
    assert np.sqrt(np.mean(error**2)) < 0.10  # Fixed-seed approximation, not exact equality.
    assert abs(np.diag(approximate).mean() - 1) < 0.05
    # The full readout kernel is additive RBF + raw-X0 linear, not pure RBF.
    np.testing.assert_allclose(z @ z.T, approximate + x[:, :112] @ x[:, :112].T,
                               rtol=2e-5, atol=6e-5)
    assert z.dtype == np.float32


def test_weighted_fit_reload_and_unpenalized_intercept(tmp_path, four_threads):
    store = SyntheticStore(tmp_path)
    model = fit_kernel(store, tmp_path)
    assert store.visited == [83, 4]
    z = model.transform(store.x)
    oracle = independent_augmented_solution(z, store.y, store.mask)
    with np.load(tmp_path / "weights.npz", allow_pickle=False) as weights:
        np.testing.assert_allclose(weights["coefficients_float64"], oracle[1:], atol=2e-7, rtol=2e-5)
        np.testing.assert_allclose(weights["intercept_float64"], oracle[0], atol=2e-7, rtol=2e-5)
    # Moment evidence counts every input row, with targets only on the mask.
    moments = WeightedMoments(368)
    moments.update(z, store.y, store.mask)
    with np.load(tmp_path / "moments.npz", allow_pickle=False) as arrays:
        for key, value in moments.arrays().items():
            np.testing.assert_allclose(arrays[key], value, rtol=3e-6, atol=3e-5)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["input_rows"] == 262
    assert manifest["fit_rows"] == int(store.mask.sum())
    assert manifest["spec_sha256"] == spec_sha256()
    restored = load_kernel(tmp_path)
    p = model.predict_sequence(store.x)
    np.testing.assert_array_equal(restored.predict_sequence(store.x), p)
    np.testing.assert_allclose(p, z @ oracle[1:] + oracle[0], atol=3e-6, rtol=1e-5)
    assert p.dtype == np.float32
    with pytest.raises(FileExistsError, match="already exists"):
        fit_kernel(store, tmp_path)
    with (tmp_path / "weights.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_kernel(tmp_path)


def test_constant_targets_remain_in_intercept(tmp_path, four_threads):
    store = SyntheticStore(tmp_path)
    store.y[store.mask] = [0.75, -1.25]
    store.weight_mean = np.array([0.75, 1.25], np.float32)
    model = fit_kernel(store, tmp_path)
    np.testing.assert_allclose(model.coefficients, 0, atol=2e-11)
    np.testing.assert_array_equal(model.intercept, [0.75, -1.25])


def test_chunk_prefix_and_sequence_independence():
    rng = np.random.default_rng(59)
    model = blank_model()
    model.coefficients[:] = rng.normal(scale=0.1, size=(368, 2)).astype(np.float32)
    model.intercept[:] = [3, -3]  # Predictions remain unclipped until shared scoring.
    x = rng.normal(size=(139, 448)).astype(np.float32)
    reference = model.predict_sequence(x)
    for chunk in (1, 7, 64):
        np.testing.assert_allclose(model.predict_sequence(x, chunk_rows=chunk), reference, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(model.predict_sequence(x[:53]), reference[:53], atol=2e-6, rtol=2e-6)
    changed = x.copy()
    changed[53:] *= -19
    np.testing.assert_array_equal(model.predict_sequence(changed)[:53], reference[:53])
    model.predict_sequence(-x)  # A different sequence cannot affect a later call.
    np.testing.assert_array_equal(model.predict_sequence(x), reference)
    assert model.predict_sequence(x[:0]).shape == (0, 2)
    assert np.max(np.abs(reference)) > 2
    with pytest.raises(ValueError, match="positive integer"):
        model.predict_sequence(x, chunk_rows=0)


def test_invalid_inputs_and_fit_order_stop(tmp_path, four_threads):
    model = blank_model()
    with pytest.raises(ValueError, match="scaled float32"):
        model.predict_sequence(np.zeros((2, 448), np.float64))
    store = SyntheticStore(tmp_path / "nonfinite")
    store.x[0, 0] = np.inf  # Even warm-up/unscored inputs are checked.
    with pytest.raises(ValueError, match="including unscored"):
        fit_kernel(store, store.output_dir)
    assert not (store.output_dir / "manifest.json").exists()
    store = SyntheticStore(tmp_path / "order")
    store.ids = lambda role: [4, 83]
    with pytest.raises(ValueError, match="order differs"):
        fit_kernel(store, store.output_dir)
    store = SyntheticStore(tmp_path / "weight")
    store.weight_mean *= 1.1
    with pytest.raises(ValueError, match="weights disagree"):
        fit_kernel(store, store.output_dir)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_shared_evidence(store, root):
    """Only local synthetic metadata; does not instantiate ResearchStore."""
    store.root = root
    root.mkdir()
    source = Path(__file__).resolve().parents[1] / "src" / "alpha_connectome"
    store.protocol = {
        "status": "frozen", "run_permission": True, "memberships": {"fit": store.ids("fit")},
        "preprocessing_code_sha256": file_hash(source / "research.py"),
    }
    (root / "protocol.json").write_text(json.dumps(store.protocol))
    np.savez(root / "scaler_X1.npz", mean=np.zeros(448, np.float32), scale=np.ones(448, np.float32))
    np.save(root / "weight_mean.npy", store.weight_mean)
    (root / "ready.json").write_text(json.dumps({
        "status": "ready", "protocol_sha256": file_hash(root / "protocol.json"),
        "scaler_sha256": {"X1": file_hash(root / "scaler_X1.npz")},
    }))
    store.stage = "P1"
    return {
        "status": "frozen", "run_permission": True, "recipe_id": SPEC["recipe_id"],
        "spec_sha256": spec_sha256(), "protocol_sha256": file_hash(root / "protocol.json"),
        "scaler_sha256": {"X1": file_hash(root / "scaler_X1.npz")},
        "fit_weight_mean_sha256": file_hash(root / "weight_mean.npy"),
        "code_sha256": {f"src/alpha_connectome/{name}": file_hash(source / name)
                        for name in ("research_kernel.py", "research_ridge.py")},
    }


def test_real_stage_requires_separate_binding_before_any_fit_values(tmp_path, four_threads):
    store = SyntheticStore(tmp_path / "fit")
    binding = fake_shared_evidence(store, tmp_path / "shared")
    with pytest.raises(ValueError, match="freeze extension binding"):
        fit_kernel(store, store.output_dir)
    assert store.visited == []
    assert not store.output_dir.exists()
    store.output_dir.mkdir()
    binding_path = store.output_dir / "binding.json"
    binding_path.write_text(json.dumps({**binding, "spec_sha256": "stale"}))
    with pytest.raises(ValueError, match="binding disagrees"):
        fit_kernel(store, store.output_dir)
    assert not (store.output_dir / "fit_manifest.json").exists()
    binding_path.write_text(json.dumps(binding))
    fit_kernel(store, store.output_dir)
    prefit = json.loads((store.output_dir / "fit_manifest.json").read_text())
    assert prefit["shared_binding"]["synthetic_only"] is False
    # A changed common scaler cannot be reused by a fresh attempt.
    with (store.root / "scaler_X1.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="preprocessing evidence changed"):
        fit_kernel(store, tmp_path / "fresh")


def test_missing_protocol_and_thread_limit_stop_before_output(tmp_path, four_threads, monkeypatch):
    store = SyntheticStore(tmp_path)
    store.stage = "P1"
    with pytest.raises(ValueError, match="frozen shared protocol"):
        fit_kernel(store, tmp_path)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS")
    with pytest.raises(RuntimeError, match="before importing NumPy"):
        fit_kernel(store, tmp_path)
    assert not (tmp_path / "fit_manifest.json").exists()


def test_cost_counts_all_rows_and_bounds_storage():
    cost = estimate_cost(128)
    assert cost["rows"] == 128 * 20_000
    assert cost["projection_float32_flops"] == 128 * 20_000 * 2 * 448 * 256
    assert cost["inference_array_bytes"] == 462728
    assert cost["moment_array_bytes"] < 3 * 1024**2
    assert estimate_cost(256)["moment_array_bytes"] == cost["moment_array_bytes"]
