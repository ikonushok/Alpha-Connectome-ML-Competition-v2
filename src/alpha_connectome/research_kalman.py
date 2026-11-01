"""F08 trained latent linear memory with a constant Kalman-form gain.

This statistical PCA/OLS recipe is not Kalman-EM or physical identification.
Only the caller's Fit role is consumed; no reader, scorer or CLI lives here.
Real fits require the coordinator's frozen extension binding before data access.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.linalg import solve_discrete_are

from .research_ridge import WeightedMoments


SPEC = {
    "recipe_id": "W2-KALMAN32",
    "family": "F08 learned latent linear memory with constant Kalman-form gain",
    "representation": "X0",
    "input_features": 112,
    "latent_features": 32,
    "readout_features": 144,
    "pca": "all Fit rows including warmup; population centered covariance/mean float64; top 32 descending eigenvalues",
    "pca_sign": "max-abs element of each eigenvector positive; first index breaks max-abs ties",
    "pca_scale": "sqrt(max(eigenvalue,1e-6)); center/components/scale serialized float32",
    "projection": "z=((X0-center)@components)/scale, float32",
    "transition": "min_A sum(||z[t]-A@z[t-1]||^2)/N_transitions + 0.001*||A||_F^2; no intercept",
    "transition_pairs": "adjacent rows within each Fit sequence only, including warmup",
    "transition_stabilization": "if rho(A)>0.99 multiply A by 0.99/rho(A), then serialize float32",
    "transition_ridge_lambda": 0.001,
    "q": "diagonal population centered residual variance of z[t]-A_float32@z[t-1], float64; floor 1e-5",
    "r": "0.1*I, predefined noise hypothesis, not estimated",
    "dare": "P=A@P@A.T - A@P@inv(P+R)@P@A.T + Q; scipy.solve_discrete_are(A.T,I,Q,R,balanced=True)",
    "gain": "P is prediction covariance; K=P@inv(P+R), serialize float32",
    "checks": "Q positive diagonal, R positive definite, P PSD, DARE relative residual<=1e-8, rho(A_float32)<1, rho((I-K_float32)@A_float32)<1",
    "state": "h[-1]=0; prior=A@h; h=prior+K@(z-prior), float32; all 20000 rows including 0..98",
    "readout": "concat(X0,h), no hidden-state scaler, unpenalized intercept",
    "ridge_lambda": 0.001,
    "objective": "per target sum(abs(y_clip)*(prediction-y_clip)^2)/sum(abs(y_clip)) + 0.001*||coef||^2; y_clip=clip(float32(original y),-2,2)",
    "fit": "four ordered Fit passes: PCA, A, Q, readout; same float32 feature runtime recomputed for readout",
    "readout_solver": "unchanged WeightedMoments float64 Cholesky; float32 coefficients and prediction",
    "prediction": "unclipped, all rows; shared evaluator owns mask/clipping/global WP",
    "checkpoint": "one analytical fit; no Tune choice, no seed, no retries or parameter search",
    "chunk_rows": 4096,
    "cpu_threads": 4,
    "controls": ["W1-R0", "W1-R1", "W2-ESN128", "W2-LINRES128", "W1-GRU"],
    "limitations": [
        "A is learned from Fit observations, unlike fixed reservoir recurrence; dimensions also differ.",
        "PCA coordinates are statistical, not identified physical latent states.",
        "OLS uses noisy projected observations; Q/R need not equal true process/measurement noise.",
        "Constant diagonal Q and fixed R assume stationary noise; no nonstationarity adaptation or switching.",
        "No EM, likelihood optimization, physical system identification or target feedback.",
        "Repeated/near-equal PCA eigenvalues may rotate across LAPACK builds; serialize and hash the fitted basis.",
        "One 32-state recipe does not test the original eight-state EM proposal or reject the family.",
        "Research NumPy inference does not establish production/native runtime parity.",
    ],
}

_INPUT, _LATENT, _READOUT, _CHUNK = 112, 32, 144, 4096
_ROOT = Path(__file__).resolve().parents[2]
_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
_ARTIFACTS = ("fit_manifest.json", "moments.npz", "weights.npz", "manifest.json")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def spec_sha256() -> str:
    return _digest(SPEC)


def _file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _save_arrays(path, **arrays):
    with Path(path).open("xb") as handle:
        np.savez(handle, **arrays)


def _inputs(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != _INPUT or x.dtype != np.float32:
        raise ValueError("inputs must be shared scaled float32 (rows, 112)")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite inputs, including unscored rows")
    return x


def _radius(a):
    return float(np.max(np.abs(np.linalg.eigvals(a.astype(np.float64)))))


def _frozen_array(value, shape, name):
    value = np.asarray(value)
    if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite float32 {shape}")
    value = value.copy()
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class PCAProjection:
    center: np.ndarray
    components: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        for name, shape in (("center", (_INPUT,)), ("components", (_INPUT, _LATENT)), ("scale", (_LATENT,))):
            object.__setattr__(self, name, _frozen_array(getattr(self, name), shape, name))
        if np.any(self.scale <= 0):
            raise ValueError("PCA scales must be positive")

    def transform(self, x):
        z = ((_inputs(x) - self.center) @ self.components) / self.scale
        if not np.isfinite(z).all():
            raise ValueError("nonfinite PCA projection")
        return z


class _PopulationMoments:
    """Chunk-merge centered float64 moments, independent of total row count."""

    def __init__(self, features, *, diagonal=False):
        self.n = 0
        self.mean = np.zeros(features, dtype=np.float64)
        self.m2 = np.zeros(features if diagonal else (features, features), dtype=np.float64)
        self.diagonal = diagonal

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not len(values):
            return
        mean = values.mean(axis=0)
        centered = values - mean
        m2 = np.square(centered).sum(0) if self.diagonal else centered.T @ centered
        delta = mean - self.mean
        total = self.n + len(values)
        correction = delta * delta if self.diagonal else np.outer(delta, delta)
        self.m2 += m2 + correction * (self.n * len(values) / total)
        self.mean += delta * (len(values) / total)
        self.n = total


def _pca(moments):
    if moments.n < 2:
        raise ValueError("PCA needs at least two Fit rows")
    covariance = moments.m2 / moments.n
    eigenvalues, vectors = np.linalg.eigh((covariance + covariance.T) * 0.5)
    order = np.argsort(eigenvalues, kind="stable")[::-1][:_LATENT]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    anchors = vectors[np.argmax(np.abs(vectors), axis=0), np.arange(_LATENT)]
    vectors *= np.where(anchors < 0, -1.0, 1.0)
    projection = PCAProjection(moments.mean.astype(np.float32), vectors.astype(np.float32),
                               np.sqrt(np.maximum(eigenvalues, 1e-6)).astype(np.float32))
    return projection, eigenvalues


def _pairs(projection, x):
    """Carry one row across chunks, never across sequences."""
    previous = None
    for begin in range(0, len(x), _CHUNK):
        z = projection.transform(x[begin:begin + _CHUNK]).astype(np.float64)
        if previous is not None:
            yield previous[None, :], z[:1]
        if len(z) > 1:
            yield z[:-1], z[1:]
        previous = z[-1].copy()


def _solve_transition(gram, cross, count):
    if count <= 0:
        raise ValueError("transition fit needs within-sequence pairs")
    lhs = (gram + gram.T) * (0.5 / count) + np.eye(_LATENT) * 0.001
    lower = np.linalg.cholesky(lhs)
    a = np.linalg.solve(lower.T, np.linalg.solve(lower, cross.T / count)).T
    raw_radius = _radius(a)
    factor = min(1.0, 0.99 / raw_radius) if raw_radius > 0 else 1.0
    a *= factor
    a32 = a.astype(np.float32)
    if not np.isfinite(a32).all() or _radius(a32) >= 1:
        raise ValueError("serialized transition is nonfinite or unstable")
    return a32, {"unscaled_radius": raw_radius, "stabilization_factor": factor,
                 "float32_radius": _radius(a32)}


def _solve_gain(a, q_diag):
    a = np.asarray(a, dtype=np.float64)
    q_diag = np.asarray(q_diag, dtype=np.float64)
    if (a.shape != (_LATENT, _LATENT) or not np.isfinite(a).all()
            or q_diag.shape != (_LATENT,) or not np.isfinite(q_diag).all() or np.any(q_diag <= 0)):
        raise ValueError("gain requires finite A and positive diagonal Q")
    q, r = np.diag(q_diag), np.eye(_LATENT) * 0.1
    p = solve_discrete_are(a.T, np.eye(_LATENT), q, r, balanced=True)
    p = (p + p.T) * 0.5
    k = np.linalg.solve(p + r, p.T).T
    residual = a @ p @ a.T - a @ k @ p @ a.T + q - p
    relative = float(np.linalg.norm(residual) / max(np.linalg.norm(p), np.linalg.norm(q), 1e-30))
    min_eigenvalue = float(np.linalg.eigvalsh(p).min())
    k32 = k.astype(np.float32)
    closed_radius = _radius((np.eye(_LATENT) - k32.astype(np.float64)) @ a)
    if (not np.isfinite(p).all() or not np.isfinite(k32).all()
            or min_eigenvalue < -1e-10 * max(1.0, float(np.linalg.norm(p)))
            or relative > 1e-8 or closed_radius >= 1):
        raise ValueError("Riccati PSD, residual or serialized gain stability check failed")
    return p, k32, {"dare_relative_residual": relative, "p_min_eigenvalue": min_eigenvalue,
                     "float32_error_radius": closed_radius}


@dataclass(frozen=True)
class KalmanMemory:
    projection: PCAProjection
    transition: np.ndarray
    gain: np.ndarray

    def __post_init__(self):
        for name in ("transition", "gain"):
            object.__setattr__(self, name, _frozen_array(getattr(self, name), (_LATENT, _LATENT), name))
        if (_radius(self.transition) >= 1
                or _radius((np.eye(_LATENT) - self.gain.astype(np.float64)) @ self.transition.astype(np.float64)) >= 1):
            raise ValueError("unstable serialized memory")

    def initial_state(self):
        return np.zeros(_LATENT, dtype=np.float32)

    def forward_chunk(self, x, state=None):
        """Float32 [X0,h] and owned final state; every row advances the recurrence."""
        x = _inputs(x)
        h = self.initial_state() if state is None else np.asarray(state)
        if h.shape != (_LATENT,) or h.dtype != np.float32 or not np.isfinite(h).all():
            raise ValueError("state must be finite float32 (32,)")
        h = h.copy()
        z = self.projection.transform(x)
        features = np.empty((len(x), _READOUT), dtype=np.float32)
        features[:, :_INPUT] = x
        for row in range(len(x)):
            prior = self.transition @ h
            h = prior + self.gain @ (z[row] - prior)
            features[row, _INPUT:] = h
        if not np.isfinite(features).all():
            raise ValueError("nonfinite memory features")
        return features, h

    def iter_features(self, x):
        x = _inputs(x)
        state = self.initial_state()
        for begin in range(0, len(x), _CHUNK):
            features, state = self.forward_chunk(x[begin:begin + _CHUNK], state)
            yield begin, features


@dataclass(frozen=True)
class KalmanModel:
    memory: KalmanMemory
    coefficients: np.ndarray
    intercept: np.ndarray

    def __post_init__(self):
        for name, shape in (("coefficients", (_READOUT, 2)), ("intercept", (2,))):
            object.__setattr__(self, name, _frozen_array(getattr(self, name), shape, name))

    @property
    def recipe_id(self):
        return SPEC["recipe_id"]

    def predict_chunk(self, x, state=None):
        features, state = self.memory.forward_chunk(x, state)
        prediction = features @ self.coefficients + self.intercept
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite predictions")
        return prediction, state

    def predict_sequence(self, x):
        x = _inputs(x)
        prediction = np.empty((len(x), 2), dtype=np.float32)
        # Identical chunk sizes and feature routine to the readout fit.
        for begin, features in self.memory.iter_features(x):
            prediction[begin:begin + len(features)] = features @ self.coefficients + self.intercept
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite predictions")
        return prediction

    def arrays(self):
        return {"center": self.memory.projection.center, "components": self.memory.projection.components,
                "scale": self.memory.projection.scale, "transition": self.memory.transition,
                "gain": self.memory.gain, "coefficients": self.coefficients, "intercept": self.intercept}


def _binding(store, directory, ids):
    protocol = getattr(store, "protocol", None)
    if protocol is None:
        if getattr(store, "stage", None) != "synthetic-contract-test":
            raise ValueError("real fit requires frozen shared protocol and extension binding")
        return {"synthetic_only": True}
    if (getattr(store, "stage", None) != "P1" or protocol.get("status") != "frozen"
            or protocol.get("run_permission") is not True or protocol.get("memberships", {}).get("fit") != ids):
        raise ValueError("shared frozen P1 protocol disagrees with Fit membership")
    root = Path(store.root)
    files = {name: _file_hash(root / name) for name in ("protocol.json", "ready.json", "scaler_X0.npz", "weight_mean.npy")}
    ready = json.loads((root / "ready.json").read_text(encoding="utf-8"))
    if (ready.get("status") != "ready" or ready["protocol_sha256"] != files["protocol.json"]
            or ready["scaler_sha256"]["X0"] != files["scaler_X0.npz"]
            or json.loads((root / "protocol.json").read_text(encoding="utf-8")) != protocol
            or protocol["preprocessing_code_sha256"] != _file_hash(Path(__file__).with_name("research.py"))
            or not np.array_equal(np.load(root / "weight_mean.npy", allow_pickle=False), store.weight_mean)):
        raise ValueError("shared preprocessing evidence changed")
    with np.load(root / "scaler_X0.npz", allow_pickle=False) as scaler:
        if any(not np.array_equal(actual, scaler[name]) for actual, name in zip(store.scalers["X0"], ("mean", "scale"))):
            raise ValueError("loaded X0 scaler disagrees with frozen evidence")
    code = {path.relative_to(_ROOT).as_posix(): _file_hash(path) for path in (
        Path(__file__).resolve(), Path(__file__).with_name("research_ridge.py").resolve())}
    expected = {"status": "frozen", "run_permission": True, "recipe_id": SPEC["recipe_id"],
                "spec_sha256": spec_sha256(), "protocol_sha256": files["protocol.json"],
                "scaler_sha256": {"X0": files["scaler_X0.npz"]},
                "fit_weight_mean_sha256": files["weight_mean.npy"], "code_sha256": code}
    path = directory / "binding.json"
    if not path.is_file():
        raise ValueError("coordinator must freeze extension binding.json before real fit")
    binding = json.loads(path.read_text(encoding="utf-8"))
    if any(binding.get(key) != value for key, value in expected.items()):
        raise ValueError("extension binding disagrees with recipe, code or shared evidence")
    return {"synthetic_only": False, "directory": str(root), "files": files,
            "extension": binding, "extension_sha256": _file_hash(path)}


def _fit_sequences(store, ids, fingerprints, synthetic):
    seen = []
    for seq_ix, x, y, mask in store.iter_sequences("fit", "X0"):
        if len(seen) >= len(ids) or seq_ix != ids[len(seen)]:
            raise ValueError("store order differs from ordered Fit membership")
        x = _inputs(x)
        if len(x) == 0 or (not synthetic and len(x) != 20_000):
            raise ValueError("expected complete nonempty sequences (20000 real rows)")
        fingerprint = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        if seq_ix in fingerprints and fingerprints[seq_ix] != fingerprint:
            raise ValueError("Fit inputs changed between passes")
        fingerprints[seq_ix] = fingerprint
        seen.append(int(seq_ix))
        yield x, y, mask
    if seen != ids:
        raise ValueError("store did not yield complete ordered Fit membership")


def fit_kalman(store, output_dir) -> KalmanModel:
    """Four bounded-memory Fit passes; launch with all three BLAS thread envs=4.

    Synthetic stores explicitly declare stage='synthetic-contract-test'. Real
    P1 stores need a coordinator-created binding.json, as checked by _binding.
    Existing evidence is never overwritten; failures require a new attempt.
    """
    if any(os.environ.get(name) != "4" for name in _THREADS):
        raise RuntimeError("set OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=4 before importing NumPy")
    raw_ids = list(store.ids("fit"))
    if (not raw_ids or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in raw_ids)
            or len(set(raw_ids)) != len(raw_ids)):
        raise ValueError("Fit membership must contain unique integer sequence IDs")
    ids = [int(i) for i in raw_ids]
    expected_mean = np.asarray(store.weight_mean, dtype=np.float32)
    if expected_mean.shape != (2,) or not np.isfinite(expected_mean).all() or np.any(expected_mean <= 0):
        raise ValueError("shared weight_mean must be finite and positive")
    directory = Path(output_dir)
    if any((directory / name).exists() for name in _ARTIFACTS):
        raise FileExistsError("Kalman evidence already exists; use a new attempt directory")
    binding = _binding(store, directory, ids)
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "fit_manifest.json", {
        "schema": "research_kalman_v1", "spec": SPEC, "spec_sha256": spec_sha256(),
        "stage": store.stage, "fit_seq_ix": ids, "fit_membership_sha256": _digest(ids),
        "code_sha256": _file_hash(__file__), "weighted_moments_code_sha256": _file_hash(Path(__file__).with_name("research_ridge.py")),
        "shared_binding": binding, "python_version": platform.python_version(),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "numpy_build": np.show_config(mode="dicts"), "thread_environment": {k: os.environ[k] for k in _THREADS},
        "thread_count_observed": False,
    })
    start, cpu_start = time.perf_counter(), time.process_time()
    fingerprints = {}
    def sequences():
        return _fit_sequences(store, ids, fingerprints, binding["synthetic_only"])
    covariance = _PopulationMoments(_INPUT)
    for x, _, _ in sequences():
        for begin in range(0, len(x), _CHUNK):
            covariance.update(x[begin:begin + _CHUNK])
    projection, eigenvalues = _pca(covariance)
    gram = np.zeros((_LATENT, _LATENT), dtype=np.float64)
    cross = np.zeros_like(gram)
    transitions = 0
    for x, _, _ in sequences():
        for previous, current in _pairs(projection, x):
            gram += previous.T @ previous
            cross += current.T @ previous
            transitions += len(previous)
    if transitions != covariance.n - len(ids):
        raise ValueError("invalid number of within-sequence transitions")
    a, transition_checks = _solve_transition(gram, cross, transitions)
    residuals = _PopulationMoments(_LATENT, diagonal=True)
    for x, _, _ in sequences():
        for previous, current in _pairs(projection, x):
            residuals.update(current - previous @ a.astype(np.float64).T)
    q = np.maximum(residuals.m2 / residuals.n, 1e-5)
    p, k, gain_checks = _solve_gain(a, q)
    memory = KalmanMemory(projection, a, k)
    moments = WeightedMoments(_READOUT)
    for x, y, mask in sequences():
        y, mask = np.asarray(y), np.asarray(mask)
        if y.shape != (len(x), 2) or y.dtype != np.float32:
            raise ValueError("targets must be original float32 (rows, 2)")
        if mask.shape != (len(x),) or mask.dtype != np.bool_:
            raise ValueError("mask must be matching boolean vector")
        if mask[:99].any():
            raise ValueError("warmup rows 0..98 cannot be scored")
        for begin, features in memory.iter_features(x):
            moments.update(features, y[begin:begin + len(features)], mask[begin:begin + len(features)])
    if moments.input_rows != covariance.n or not np.allclose(moments.sum_w / max(moments.rows, 1), expected_mean, rtol=2e-7, atol=0):
        raise ValueError("Fit rows or weights disagree with shared store")
    _save_arrays(directory / "moments.npz", **moments.arrays(), pca_mean=covariance.mean,
                 pca_scatter=covariance.m2, pca_eigenvalues=eigenvalues,
                 transition_gram=gram, transition_cross=cross,
                 transition_count=np.asarray(transitions), residual_mean=residuals.mean, residual_m2=residuals.m2)
    coef64, bias64 = moments.solve(0.001)
    model = KalmanModel(memory, coef64.astype(np.float32), bias64.astype(np.float32))
    _save_arrays(directory / "weights.npz", **model.arrays(), q_diag=q, p_prediction=p,
                 coefficients_float64=coef64, intercept_float64=bias64)
    _write_json(directory / "manifest.json", {
        "schema": "research_kalman_v1", "status": "complete", "recipe_id": model.recipe_id,
        "spec_sha256": spec_sha256(), "fit_sequences": len(ids), "input_rows": covariance.n,
        "fit_rows": moments.rows, "transition_count": transitions, "fit_weight_sum": moments.sum_w.tolist(),
        "fit_input_sha256": fingerprints, "transition_checks": transition_checks, "gain_checks": gain_checks,
        "wall_seconds": time.perf_counter() - start, "process_cpu_seconds": time.process_time() - cpu_start,
        "files": {name: _file_hash(directory / name) for name in _ARTIFACTS[:-1]},
    })
    return model


def load_kalman(output_dir) -> KalmanModel:
    directory = Path(output_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != "research_kalman_v1" or manifest.get("status") != "complete"
            or manifest.get("recipe_id") != SPEC["recipe_id"] or manifest.get("spec_sha256") != spec_sha256()):
        raise ValueError("Kalman fit incomplete or recipe differs")
    for name in _ARTIFACTS[:-1]:
        if _file_hash(directory / name) != manifest["files"][name]:
            raise ValueError(f"Kalman artifact checksum mismatch: {name}")
    prefit = json.loads((directory / "fit_manifest.json").read_text(encoding="utf-8"))
    if prefit["spec"] != SPEC or prefit["spec_sha256"] != spec_sha256():
        raise ValueError("pre-fit recipe differs")
    with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
        projection = PCAProjection(arrays["center"], arrays["components"], arrays["scale"])
        memory = KalmanMemory(projection, arrays["transition"], arrays["gain"])
        model = KalmanModel(memory, arrays["coefficients"], arrays["intercept"])
    return model
