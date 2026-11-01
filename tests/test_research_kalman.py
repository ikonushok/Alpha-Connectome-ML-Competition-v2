"""Synthetic F08 contracts only: no ResearchStore, real data or shared cache."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.research_kalman import (
    SPEC, KalmanMemory, KalmanModel, PCAProjection, _PopulationMoments, _binding,
    _pca, _solve_gain, _solve_transition, fit_kalman, load_kalman, spec_sha256,
)


@pytest.fixture(scope="module", autouse=True)
def thread_environment():
    # API requires admission by its caller. This is only an environment contract;
    # it does not claim to reconfigure a BLAS already imported by another test.
    with pytest.MonkeyPatch.context() as patch:
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            patch.setenv(name, "4")
        yield


class SyntheticStore:
    stage = "synthetic-contract-test"

    def __init__(self, lengths=(4321, 213)):
        rng = np.random.default_rng(519)
        self.sequences = []
        self.visits = []
        self.ids_override = None
        self.change_on_pass = None
        for seq_ix, rows in zip((100_007, 8), lengths):
            x = rng.normal(0, 0.04, size=(rows, 112)).astype(np.float32)
            latent = rng.normal(size=(rows, 32))
            for step in range(1, rows):
                latent[step] = np.linspace(0.65, 0.92, 32) * latent[step - 1] + latent[step] * 0.3
            x[:, :32] = latent * np.linspace(0.8, 2.8, 32)
            # A deliberate discontinuity would create a spurious cross-sequence transition.
            x[0, 0], x[-1, 1] = 13, -11
            y = np.column_stack((x[:, 0] + 0.8 * x[:, 2] + 0.7,
                                 -1.2 * x[:, 1] + 0.5 * x[:, 3] - 0.4)).astype(np.float32)
            mask = (np.arange(rows) >= 99) & (np.arange(rows) % 7 != 0)
            y[~mask] = np.nan
            self.sequences.append((seq_ix, x, y, mask))
        self.update_weight_mean()

    def update_weight_mean(self):
        y = np.concatenate([y[mask] for _, _, y, mask in self.sequences])
        self.weight_mean = np.abs(np.clip(y, -2, 2).astype(np.float64)).mean(0).astype(np.float32)

    def ids(self, role):
        assert role == "fit", "No Tune/Compare/Meta/Confirm/valid access"
        return [100_007, 8] if self.ids_override is None else self.ids_override

    def iter_sequences(self, role, representation):
        assert role == "fit" and representation == "X0"
        self.visits.append((role, representation))
        if self.change_on_pass == len(self.visits):
            self.sequences[0][1][0, 1] += 1
        yield from self.sequences


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    store = SyntheticStore()
    directory = tmp_path_factory.mktemp("fit")
    model = fit_kalman(store, directory)
    return store, directory, model


def test_pca_population_mean_whitening_sign_and_floor():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(257, 112)).astype(np.float32)
    x *= np.linspace(0.2, 3, 112).astype(np.float32)
    x += np.float32(2)
    moments = _PopulationMoments(112)
    for block in np.array_split(x, 7):
        moments.update(block)
    pca, eigenvalues = _pca(moments)
    centered = x.astype(np.float64) - x.astype(np.float64).mean(0)
    covariance = centered.T @ centered / len(x)
    np.testing.assert_allclose(moments.mean, x.astype(np.float64).mean(0), atol=2e-15)
    np.testing.assert_allclose(moments.m2 / moments.n, covariance, atol=1e-14)
    np.testing.assert_allclose(eigenvalues, np.linalg.eigvalsh(covariance)[::-1][:32], atol=2e-14)
    z = pca.transform(x)
    np.testing.assert_allclose(z.astype(np.float64).T @ z / len(z), np.eye(32), atol=6e-7)
    assert np.all(pca.components[np.argmax(np.abs(pca.components), axis=0), np.arange(32)] > 0)
    assert pca.center.dtype == pca.components.dtype == pca.scale.dtype == z.dtype == np.float32
    constant = _PopulationMoments(112)
    constant.update(np.ones((8, 112), dtype=np.float32))
    floored, _ = _pca(constant)
    np.testing.assert_array_equal(floored.scale, np.full(32, 0.001, dtype=np.float32))
    np.testing.assert_array_equal(floored.transform(np.ones((2, 112), dtype=np.float32)), np.zeros((2, 32)))


def test_learned_transition_recovers_latent_ar_and_stabilization():
    rng = np.random.default_rng(174)
    truth = np.diag(np.linspace(0.65, 0.93, 32))
    z = np.zeros((14_000, 32), dtype=np.float64)
    innovations = rng.normal(0, 0.25, size=z.shape)
    for step in range(1, len(z)):
        z[step] = truth @ z[step - 1] + innovations[step]
    previous, current = z[:-1], z[1:]
    a, checks = _solve_transition(previous.T @ previous, current.T @ previous, len(previous))
    assert np.linalg.norm(a - truth) / np.linalg.norm(truth) < 0.04
    assert checks["stabilization_factor"] == 1
    error = current - previous @ a.T
    assert np.mean(error**2) < 0.065
    unstable, checks = _solve_transition(np.eye(32), 1.4 * np.eye(32), 1)
    assert checks["stabilization_factor"] < 1
    np.testing.assert_allclose(unstable, 0.99 * np.eye(32), atol=2e-8)


def test_riccati_scalar_oracle_and_known_noisy_latent_filter():
    a = np.eye(32, dtype=np.float32) * np.float32(0.92)
    q = np.full(32, 0.008)
    p, k, checks = _solve_gain(a, q)
    # Scalar DARE: P^2 + [R*(1-a^2)-Q]*P - Q*R = 0.
    b = 0.1 * (1 - float(a[0, 0])**2) - q[0]
    expected = (-b + np.sqrt(b * b + 4 * q[0] * 0.1)) / 2
    np.testing.assert_allclose(p, expected * np.eye(32), atol=1e-14)
    np.testing.assert_allclose(k, expected / (expected + 0.1) * np.eye(32), atol=1e-8)
    assert checks["dare_relative_residual"] < 1e-12
    assert checks["p_min_eigenvalue"] > 0 and checks["float32_error_radius"] < 1
    rng = np.random.default_rng(328)
    truth = np.zeros((1600, 32), dtype=np.float32)
    for row in range(1, len(truth)):
        truth[row] = a @ truth[row - 1] + rng.normal(0, np.sqrt(q[0]), 32)
    x = np.zeros((len(truth), 112), dtype=np.float32)
    x[:, :32] = truth + rng.normal(0, np.sqrt(0.1), truth.shape)
    projection = PCAProjection(np.zeros(112, dtype=np.float32), np.eye(112, 32, dtype=np.float32), np.ones(32, dtype=np.float32))
    memory = KalmanMemory(projection, a, k)
    features, _ = memory.forward_chunk(x)
    assert np.mean((features[99:, 112:] - truth[99:])**2) < 0.35 * np.mean((x[99:, :32] - truth[99:])**2)


def test_four_fit_passes_no_cross_sequence_transition_and_q_oracle(fitted):
    store, directory, model = fitted
    assert store.visits == [("fit", "X0")] * 4
    zs = [model.memory.projection.transform(x).astype(np.float64) for _, x, _, _ in store.sequences]
    previous = np.concatenate([z[:-1] for z in zs])
    current = np.concatenate([z[1:] for z in zs])
    # Independent augmented least squares, no intercept and no boundary pairs.
    augmented = np.vstack((previous / np.sqrt(len(previous)), np.sqrt(0.001) * np.eye(32)))
    rhs = np.vstack((current / np.sqrt(len(previous)), np.zeros((32, 32))))
    expected = np.linalg.lstsq(augmented, rhs, rcond=None)[0].T
    rho = np.max(np.abs(np.linalg.eigvals(expected)))
    expected *= min(1, 0.99 / rho)
    np.testing.assert_allclose(model.memory.transition, expected, atol=1e-7, rtol=3e-5)
    residual = current - previous @ model.memory.transition.astype(np.float64).T
    with np.load(directory / "weights.npz") as saved:
        np.testing.assert_allclose(saved["q_diag"], np.maximum(residual.var(0), 1e-5), atol=1e-8, rtol=1e-6)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["transition_count"] == sum(len(z) - 1 for z in zs)
    # Naively concatenating sequences adds a demonstrably different pair statistic.
    combined = np.concatenate(zs)
    gram_bad = combined[:-1].T @ combined[:-1]
    assert np.linalg.norm(gram_bad - previous.T @ previous) > 1
    assert manifest["input_rows"] == sum(len(z) for z in zs)
    assert manifest["spec_sha256"] == spec_sha256()


def test_float32_readout_training_matches_runtime_and_independent_ridge(fitted):
    store, directory, model = fitted
    features, ys, masks = [], [], []
    for _, x, y, mask in store.sequences:
        part = np.concatenate([chunk for _, chunk in model.memory.iter_features(x)])
        features.append(part)
        ys.append(y)
        masks.append(mask)
        assert part.dtype == np.float32
        # Same frozen runtime arithmetic used for fitting; chunked readout multiplication.
        expected = np.concatenate([chunk @ model.coefficients + model.intercept for _, chunk in model.memory.iter_features(x)])
        np.testing.assert_array_equal(model.predict_sequence(x), expected)
    mask = np.concatenate(masks)
    x = np.concatenate(features)[mask].astype(np.float64)
    y = np.clip(np.concatenate(ys)[mask], -2, 2).astype(np.float64)
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.column_stack((np.zeros(144), np.eye(144) * np.sqrt(0.001)))
    with np.load(directory / "weights.npz") as weights:
        for target in range(2):
            w = np.abs(y[:, target])
            root = np.sqrt(w / w.sum())
            expected = np.linalg.lstsq(np.vstack((design * root[:, None], penalty)),
                                       np.r_[y[:, target] * root, np.zeros(144)], rcond=None)[0]
            np.testing.assert_allclose(weights["coefficients_float64"][:, target], expected[1:], rtol=2e-8, atol=2e-10)
            np.testing.assert_allclose(weights["intercept_float64"][target], expected[0], atol=2e-10)
        np.testing.assert_array_equal(model.coefficients, weights["coefficients_float64"].astype(np.float32))
    with np.load(directory / "moments.npz") as moments:
        np.testing.assert_allclose(moments["sum_w"], np.abs(y).sum(0), atol=1e-11)
        np.testing.assert_allclose(moments["sum_wx"], x.T @ np.abs(y), atol=5e-11)


def test_all_20000_rows_full_chunk_future_reset_and_warmup(fitted):
    _, _, model = fitted
    rng = np.random.default_rng(32)
    x = rng.normal(0, 0.7, (20_000, 112)).astype(np.float32)
    original = x.copy()
    full, final = model.memory.forward_chunk(x)
    state, chunks = None, []
    boundaries = [0, 1, 99, 100, 256, 4096, 8193, 19_998, 20_000]
    for start, stop in zip(boundaries, boundaries[1:]):
        old_state = None if state is None else state.copy()
        part, new_state = model.memory.forward_chunk(x[start:stop], state)
        if state is not None:
            np.testing.assert_array_equal(state, old_state)
        chunks.append(part)
        state = new_state
    # Batched float32 GEMM uses shape-dependent reductions; arbitrary chunks
    # permit 3e-6 absolute roundoff, while canonical fit/inference is exact above.
    np.testing.assert_allclose(np.concatenate(chunks), full, atol=3e-6, rtol=2e-5)
    np.testing.assert_allclose(state, final, atol=3e-6, rtol=2e-5)
    np.testing.assert_array_equal(x, original)
    # Independent rowwise equation (matrix-vector projection, not batched projection).
    h = np.zeros(32, dtype=np.float32)
    for row in range(222):
        pca = model.memory.projection
        z = ((x[row] - pca.center) @ pca.components) / pca.scale
        prior = model.memory.transition @ h
        h = prior + model.memory.gain @ (z - prior)
        np.testing.assert_allclose(full[row, 112:], h, atol=3e-6, rtol=2e-5)
    prediction = model.predict_sequence(x)
    changed = x.copy()
    changed[11_111:] += 20
    np.testing.assert_array_equal(model.predict_sequence(changed)[:11_111], prediction[:11_111])
    model.predict_sequence(x[:333] * 5)
    np.testing.assert_array_equal(model.predict_sequence(x), prediction)
    for previous in (98, 110):  # Warmup and an arbitrary masked row both influence the next row.
        changed = x.copy()
        changed[previous] += 2
        output, _ = model.memory.forward_chunk(changed[:222])
        assert np.linalg.norm(output[previous + 1, 112:] - full[previous + 1, 112:]) > 0.01
    assert not np.allclose(model.predict_sequence(x[99:])[0], prediction[99])
    assert prediction.shape == (20_000, 2) and prediction.dtype == np.float32


def test_save_load_empty_state_and_unclipped_predictions(fitted):
    store, directory, model = fitted
    restored = load_kalman(directory)
    x = store.sequences[0][1]
    np.testing.assert_array_equal(restored.predict_sequence(x), model.predict_sequence(x))
    assert restored.recipe_id == SPEC["recipe_id"] == "W2-KALMAN32"
    for value in restored.arrays().values():
        assert value.dtype == np.float32 and not value.flags.writeable
    empty = model.predict_sequence(x[:0])
    assert empty.shape == (0, 2)
    state = np.ones(32, dtype=np.float32)
    features, next_state = model.memory.forward_chunk(x[:0], state)
    assert features.shape == (0, 144) and not np.shares_memory(state, next_state)
    np.testing.assert_array_equal(state, next_state)
    extreme = KalmanModel(model.memory, np.zeros((144, 2), dtype=np.float32), np.array([4, -4], dtype=np.float32))
    np.testing.assert_array_equal(extreme.predict_sequence(x)[:1], [[4, -4]])


def test_targets_and_ids_do_not_enter_projection_or_memory(tmp_path):
    first, second = SyntheticStore((151, 143)), SyntheticStore((151, 143))
    second.ids_override = [999_999, -21]
    second.sequences = [(key, x, -y + np.float32(0.8), mask) for key, (_, x, y, mask) in zip(second.ids_override, second.sequences)]
    second.update_weight_mean()
    a, b = fit_kalman(first, tmp_path / "a"), fit_kalman(second, tmp_path / "b")
    for name in ("center", "components", "scale", "transition", "gain"):
        np.testing.assert_array_equal(a.arrays()[name], b.arrays()[name])
    assert not np.allclose(a.coefficients, b.coefficients)


@pytest.mark.parametrize("problem,match", [
    ("order", "order differs"), ("missing", "complete ordered"),
    ("duplicate", "unique integer"), ("float_id", "unique integer"),
    ("nonfinite", "nonfinite inputs"), ("changed", "changed between passes"),
    ("weights", "weights disagree"), ("warmup", "warmup"),
    ("mask", "boolean"), ("target", "scored targets"),
    ("real_without_protocol", "real fit requires"),
])
def test_rejects_inconsistent_or_unauthorized_store(tmp_path, problem, match):
    store = SyntheticStore((151, 143))
    if problem == "order":
        store.ids_override = [8, 100_007]
    elif problem == "missing":
        store.sequences.pop()
    elif problem == "duplicate":
        store.ids_override = [8, 8]
    elif problem == "float_id":
        store.ids_override = [100_007.1, 8]
    elif problem == "nonfinite":
        store.sequences[0][1][0, 0] = np.inf
    elif problem == "changed":
        store.change_on_pass = 2
    elif problem == "weights":
        store.weight_mean *= 2
    elif problem == "warmup":
        store.sequences[0][3][98] = True
    elif problem == "mask":
        key, x, y, mask = store.sequences[0]
        store.sequences[0] = key, x, y, mask.astype(int)
    elif problem == "target":
        store.sequences[0][2][99, 0] = np.nan
    elif problem == "real_without_protocol":
        store.stage = "P1"
    with pytest.raises(ValueError, match=match):
        fit_kalman(store, tmp_path)
    if problem in ("duplicate", "float_id", "real_without_protocol"):
        assert not store.visits


def test_serialized_tampering_overwrite_and_invalid_runtime_are_rejected(tmp_path, fitted):
    _, directory, model = fitted
    with pytest.raises(FileExistsError):
        fit_kalman(SyntheticStore((151, 143)), directory)
    for name in ("manifest.json", "fit_manifest.json", "moments.npz", "weights.npz"):
        (tmp_path / name).write_bytes((directory / name).read_bytes())
    with (tmp_path / "weights.npz").open("ab") as handle:
        handle.write(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        load_kalman(tmp_path)
    x = np.zeros((1, 112), dtype=np.float32)
    with pytest.raises(ValueError, match="float32"):
        model.predict_sequence(x.astype(np.float64))
    with pytest.raises(ValueError, match="state must"):
        model.memory.forward_chunk(x, np.zeros(32, dtype=np.float64))
    with pytest.raises(ValueError, match="positive diagonal"):
        _solve_gain(np.eye(32), np.zeros(32))


def test_coordinator_binding_required_before_real_data_and_hashes_checked(tmp_path):
    # A synthetic protocol directory exercises the gate without ResearchStore.
    store = SyntheticStore((151, 143))
    store.stage, store.root = "P1", tmp_path / "common"
    store.root.mkdir()
    output = tmp_path / "attempt"
    output.mkdir()
    root = Path(__file__).resolve().parents[1]
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    store.protocol = {"status": "frozen", "run_permission": True,
                      "memberships": {"fit": store.ids("fit")},
                      "preprocessing_code_sha256": sha(root / "src/alpha_connectome/research.py")}
    (store.root / "protocol.json").write_text(json.dumps(store.protocol), encoding="utf-8")
    store.scalers = {"X0": (np.zeros(112, dtype=np.float32), np.ones(112, dtype=np.float32))}
    np.savez(store.root / "scaler_X0.npz", mean=store.scalers["X0"][0], scale=store.scalers["X0"][1])
    np.save(store.root / "weight_mean.npy", store.weight_mean)
    ready = {"status": "ready", "protocol_sha256": sha(store.root / "protocol.json"),
             "scaler_sha256": {"X0": sha(store.root / "scaler_X0.npz")}}
    (store.root / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
    with pytest.raises(ValueError, match="freeze extension binding"):
        fit_kalman(store, output)
    assert not store.visits and not (output / "fit_manifest.json").exists()
    binding = {"status": "frozen", "run_permission": True, "recipe_id": SPEC["recipe_id"],
               "spec_sha256": spec_sha256(), "protocol_sha256": ready["protocol_sha256"],
               "scaler_sha256": ready["scaler_sha256"], "fit_weight_mean_sha256": sha(store.root / "weight_mean.npy"),
               "code_sha256": {name: sha(root / name) for name in (
                   "src/alpha_connectome/research_kalman.py", "src/alpha_connectome/research_ridge.py")}}
    (output / "binding.json").write_text(json.dumps(binding), encoding="utf-8")
    assert _binding(store, output, store.ids("fit"))["synthetic_only"] is False
    binding["spec_sha256"] = "unapproved-change"
    (output / "binding.json").write_text(json.dumps(binding), encoding="utf-8")
    with pytest.raises(ValueError, match="binding disagrees"):
        fit_kalman(store, output)
    assert not store.visits
