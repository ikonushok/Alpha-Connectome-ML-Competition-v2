"""Fixed F09 reservoir recipes; coordinator-owned protocol binding precedes fit.

No dataset reader, CLI, scorer, Tune selection or Compare access lives here.
The CPU recurrence uses SciPy BLAS and bounded chunks; it needs no GPU or new
dependency. These research predictors are not a submission/runtime claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.linalg.blas import sgemv

from .research_ridge import WeightedMoments


# Canonical extension recipe, fixed before viewing any extension Compare result.
SPEC = {
    "recipe_id": "W2-ESN128",
    "family": "F09",
    "status": "design_only_pending_coordinator_protocol_binding",
    "representation": "X0",
    "input_features": 112,
    "state_features": 128,
    "readout_features": 240,
    "seed": 17,
    "rng": "numpy.random.Generator(PCG64(17)); input draw then recurrent draw",
    "input_matrix": "shape(128,112); float64 uniform(-1,1) * 0.1, cast float32",
    "input_scale": 0.1,
    "recurrent_matrix": (
        "shape(128,128); float64 standard_normal; multiply by "
        "0.9/max(abs(eigvals(float64 matrix))), cast float32"
    ),
    "spectral_radius": 0.9,
    "activation": "tanh",
    "leak": 0.2,
    "update": "h[t] = float32(0.8)*h[t-1] + float32(0.2)*tanh(Win*x[t]+Wrec*h[t-1])",
    "initial_state": "zero per sequence, no bias and no target feedback",
    "readout": "concat(scaled X0[t], updated h[t]); no extra scaler",
    "ridge_lambda": 0.001,
    "objective": "per target: sum(w*(prediction-clip(float32(y),-2,2))**2)/sum(w) + 0.001*||coef||**2",
    "weights": "abs(clip(float32(y),-2,2)), separate t0/t1; scored Fit rows only",
    "intercept": "unpenalized",
    "fit": "single ordered Fit pass; WeightedMoments float64, Cholesky without retries/jitter",
    "fit_weight_mean": "checked against shared Fit-only store.weight_mean",
    "checkpoint": "one closed-form solution; no Tune choice",
    "state_dtype": "float32",
    "prediction_dtype": "float32, unclipped; shared evaluate owns clipping and WP",
    "all_rows": "all 20000 rows including warmup 0..98 and other unscored rows update state",
    "chunk_rows": 4096,
    "device": "CPU; coordinator records BLAS versions and thread admission",
    "controls": ["W1-R0", "W1-R1", "W1-GRU"],
    "comparison": "same memberships, X0 scaler and global WP; paired sequence uncertainty",
    "limitations": [
        "One fixed reservoir cannot reject the F09 family or trained recurrence.",
        "Spectral radius 0.9 is a recipe property, not proof of nonlinear echo-state contraction.",
        "ESN vs Ridge X1 changes memory representation and feature dimension together.",
        "Training, quality, full-Fit resource cost and production streaming parity are untested.",
    ],
}

# Optional *separate* experiment; never silently run alongside ESN or call it Kalman.
LINEAR_CONTROL_SPEC = {
    **SPEC,
    "recipe_id": "W2-LINRES128",
    "family": "F09_linear_dynamic_control_not_F08",
    "activation": "identity",
    "update": "h[t] = float32(0.8)*h[t-1] + float32(0.2)*(Win*x[t]+Wrec*h[t-1])",
    "controls": ["W1-R0", "W1-R1", "W2-ESN128"],
    "limitations": [
        "Fixed deterministic linear reservoir; no probabilistic latent-process fit.",
        "F08 still needs a specified latent/observation model, initial distribution, "
        "process/observation noise covariances and Fit-only parameter estimation.",
        "No Kalman covariance or observation-innovation update is implemented.",
        "Switching additionally needs regime count, transition probabilities, "
        "regime-specific models and causal posterior inference; no y observation at inference.",
        "This control cannot establish or reject the eight-state F08 proposal.",
    ],
}

_INPUT = SPEC["input_features"]
_STATE = SPEC["state_features"]
_READOUT = SPEC["readout_features"]
_CHUNK_ROWS = SPEC["chunk_rows"]
_LEAK = np.float32(SPEC["leak"])
_KEEP = np.float32(1.0 - SPEC["leak"])


def _inputs(x) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != _INPUT or x.dtype != np.float32:
        raise ValueError("inputs must be shared scaled float32 (rows, 112)")
    if not np.isfinite(x).all():
        raise ValueError("inputs contain NaN or Inf, including unscored rows")
    return x


@dataclass(frozen=True)
class FixedReservoir:
    input_matrix: np.ndarray
    recurrent_matrix: np.ndarray
    linear: bool = False

    def __post_init__(self) -> None:
        if type(self.linear) is not bool:
            raise ValueError("linear must be a boolean recipe choice")
        for name, shape in (("input_matrix", (_STATE, _INPUT)),
                            ("recurrent_matrix", (_STATE, _STATE))):
            value = np.asarray(getattr(self, name))
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid {name}: expected finite float32 {shape}")
            # Fortran layout lets sgemv reuse Wrec at every step without a copy.
            value = np.array(value, order="F", copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def recipe_id(self) -> str:
        return (LINEAR_CONTROL_SPEC if self.linear else SPEC)["recipe_id"]

    def initial_state(self) -> np.ndarray:
        return np.zeros(_STATE, dtype=np.float32)

    def forward_chunk(self, x, state=None) -> tuple[np.ndarray, np.ndarray]:
        """Return [X0, h] for every row and owned final state; never mutate inputs.

        The current input is projected in one BLAS call, then each state update
        uses sgemv. Chunk boundaries may change BLAS float32 reduction rounding.
        Caller-supplied state is copied, including for an empty chunk.
        """
        x = _inputs(x)
        h = self.initial_state() if state is None else np.asarray(state)
        if h.shape != (_STATE,) or h.dtype != np.float32 or not np.isfinite(h).all():
            raise ValueError("state must be finite float32 (128,)")
        h = h.copy()
        drive = np.ascontiguousarray(x @ self.input_matrix.T)
        if not np.isfinite(drive).all():
            raise ValueError("nonfinite input projection")
        readout = np.empty((len(x), _READOUT), dtype=np.float32)
        readout[:, :_INPUT] = x
        for row in range(len(x)):
            update = sgemv(1.0, self.recurrent_matrix, h, beta=1.0,
                           y=drive[row], overwrite_y=1)
            if not self.linear:
                np.tanh(update, out=update)
            update *= _LEAK
            h *= _KEEP
            h += update
            readout[row, _INPUT:] = h
        if not np.isfinite(readout).all():
            raise ValueError("nonfinite reservoir state")
        return readout, h

    def iter_features(self, x) -> Iterator[tuple[int, np.ndarray]]:
        """Reset at sequence start and retain at most one 4096-row feature chunk."""
        x = _inputs(x)
        state = self.initial_state()
        for begin in range(0, len(x), _CHUNK_ROWS):
            features, state = self.forward_chunk(x[begin:begin + _CHUNK_ROWS], state)
            yield begin, features


def build_reservoir(*, linear: bool = False) -> FixedReservoir:
    """Build only seed-17 recipes, using private RNG and no data-dependent choices."""
    rng = np.random.Generator(np.random.PCG64(SPEC["seed"]))
    input_matrix = (rng.uniform(-1.0, 1.0, (_STATE, _INPUT)) * SPEC["input_scale"]).astype(np.float32)
    recurrent = rng.standard_normal((_STATE, _STATE))
    radius = float(np.max(np.abs(np.linalg.eigvals(recurrent))))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("invalid initial reservoir spectral radius; no retry permitted")
    recurrent = (recurrent * (SPEC["spectral_radius"] / radius)).astype(np.float32)
    return FixedReservoir(input_matrix, recurrent, linear=linear)


@dataclass(frozen=True)
class ReservoirModel:
    reservoir: FixedReservoir
    coefficients: np.ndarray
    intercept: np.ndarray

    def __post_init__(self) -> None:
        for name, shape in (("coefficients", (_READOUT, 2)), ("intercept", (2,))):
            value = np.asarray(getattr(self, name))
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid {name}: expected finite float32 {shape}")
            value = value.copy()
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def recipe_id(self) -> str:
        return self.reservoir.recipe_id

    def predict_sequence(self, x) -> np.ndarray:
        """Shared evaluate-compatible callable: reset and return all float32 rows."""
        x = _inputs(x)
        prediction = np.empty((len(x), 2), dtype=np.float32)
        for begin, features in self.reservoir.iter_features(x):
            prediction[begin:begin + len(features)] = features @ self.coefficients + self.intercept
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite reservoir predictions")
        return prediction

    def arrays(self) -> dict[str, np.ndarray]:
        """Numeric payload for coordinator's hash-bound weights.npz; no pickle."""
        return {"input_matrix": self.reservoir.input_matrix,
                "recurrent_matrix": self.reservoir.recurrent_matrix,
                "linear": np.asarray(self.reservoir.linear, dtype=np.bool_),
                "coefficients": self.coefficients, "intercept": self.intercept}

    @classmethod
    def from_arrays(cls, arrays) -> ReservoirModel:
        """Caller checks artifact hashes first; preserve saved matrices exactly."""
        linear = np.asarray(arrays["linear"])
        if linear.shape != () or linear.dtype != np.bool_:
            raise ValueError("saved linear flag must be scalar boolean")
        reservoir = FixedReservoir(arrays["input_matrix"], arrays["recurrent_matrix"], bool(linear))
        return cls(reservoir, arrays["coefficients"], arrays["intercept"])


@dataclass
class ReservoirFit:
    model: ReservoirModel
    moments: WeightedMoments
    coefficients_float64: np.ndarray
    intercept_float64: np.ndarray
    fit_seq_ix: tuple[int, ...]


def fit_reservoir(store, *, linear: bool = False) -> ReservoirFit:
    """Fit readout once, using only ordered store.iter_sequences('fit', 'X0').

    The coordinator must first bind SPEC (or LINEAR_CONTROL_SPEC), this source,
    research_ridge.py, shared scaler/memberships and resource admission. This
    low-level function does not grant permission or write experiment evidence.
    Its returned moments, float64 solution and model arrays must be persisted
    by that integration; changing lambda or seed is a new recipe, not a retry.
    """
    ids = tuple(store.ids("fit"))
    if not ids or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                      for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Fit membership must contain unique integer sequence IDs")
    expected_mean = np.asarray(store.weight_mean, dtype=np.float32)
    if (expected_mean.shape != (2,) or not np.isfinite(expected_mean).all()
            or np.any(expected_mean <= 0)):
        raise ValueError("shared Fit weight_mean must be finite and positive")
    reservoir = build_reservoir(linear=linear)
    moments = WeightedMoments(_READOUT)
    seen = []
    for seq_ix, x, y, mask in store.iter_sequences("fit", "X0"):
        if len(seen) >= len(ids) or seq_ix != ids[len(seen)]:
            raise ValueError("store order differs from ordered Fit membership")
        x, y, mask = _inputs(x), np.asarray(y), np.asarray(mask)
        if y.shape != (len(x), 2) or y.dtype != np.float32:
            raise ValueError("raw targets must be float32 (rows, 2)")
        if mask.shape != (len(x),) or mask.dtype != np.bool_:
            raise ValueError("mask must be matching one-dimensional boolean")
        if mask[:99].any():
            raise ValueError("warmup rows 0..98 cannot be scored")
        # The store owns the 20000-row source contract; short synthetic stores
        # use the same algorithm. Never mask before advancing recurrent state.
        for begin, features in reservoir.iter_features(x):
            end = begin + len(features)
            moments.update(features, y[begin:end], mask[begin:end])
        seen.append(int(seq_ix))
    if tuple(seen) != ids:
        raise ValueError("store did not yield complete ordered Fit membership")
    if moments.rows == 0 or not np.allclose(
        moments.sum_w / max(moments.rows, 1), expected_mean, rtol=2e-7, atol=0
    ):
        raise ValueError("accumulated Fit weights disagree with shared weight_mean")
    coefficients64, intercept64 = moments.solve(SPEC["ridge_lambda"])
    model = ReservoirModel(reservoir, coefficients64.astype(np.float32), intercept64.astype(np.float32))
    return ReservoirFit(model, moments, coefficients64, intercept64, tuple(seen))
