"""Scale labels and the causal four-class gate for the 5+2 experiment.

The target-derived label is training metadata only.  Runtime routing uses the
first 99 raw input rows and never receives targets, ``seq_ix`` or future rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .features import FEATURE_NAMES


Q_VALUES = np.asarray(
    [0.12543313205242157, 0.24132972955703735,
     0.4685360789299011, 0.6568676829338074],
    dtype=np.float64,
)
Q_MATCH_ATOL = 1e-7
LATTICE_INTEGER_ATOL = 1e-4
PREFIX_ROWS = WARMUP_STEPS
GATE_DIMENSIONS = 2 * len(FEATURE_NAMES)
GATE_L2 = 0.01
GATE_LEARNING_RATE = 0.05
GATE_UPDATES = 1000


def true_scale_label(targets: np.ndarray) -> int:
    """Return q1..q4 as zero-based class from one complete train sequence."""
    y = np.asarray(targets)
    if y.shape != (SEQUENCE_LENGTH, 2) or y.dtype != np.float32:
        raise ValueError("targets must be float32 [20000,2]")
    if not np.isfinite(y).all():
        raise ValueError("targets must be finite")
    values = np.abs(y[WARMUP_STEPS:].astype(np.float64, copy=False)).reshape(-1)
    nonzero = values[values > 0]
    if not len(nonzero):
        raise ValueError("scale is undefined for an all-zero scored target")
    observed = float(nonzero.min())
    distances = np.abs(Q_VALUES - observed)
    label = int(np.argmin(distances))
    if distances[label] > Q_MATCH_ATOL:
        raise ValueError(f"unknown scale quantum: {observed:.17g}")
    lattice_error = np.max(np.abs(nonzero / Q_VALUES[label] - np.rint(nonzero / Q_VALUES[label])))
    if not np.isfinite(lattice_error) or lattice_error > LATTICE_INTEGER_ATOL:
        raise ValueError(f"target values are off the q{label + 1} lattice: {lattice_error:.6g}")
    return label


def prefix_statistics(raw: np.ndarray) -> np.ndarray:
    """Mean and log1p(population std) of raw112 over causal rows 0..98."""
    x = np.asarray(raw)
    if x.ndim != 2 or x.shape[0] < PREFIX_ROWS or x.shape[1] != len(FEATURE_NAMES):
        raise ValueError("raw inputs must have at least 99 rows and 112 columns")
    if x.dtype != np.float32 or not np.isfinite(x[:PREFIX_ROWS]).all():
        raise ValueError("prefix inputs must be finite float32")
    prefix = x[:PREFIX_ROWS].astype(np.float64, copy=False)
    result = np.concatenate((prefix.mean(axis=0), np.log1p(prefix.std(axis=0, ddof=0))))
    if result.shape != (GATE_DIMENSIONS,) or not np.isfinite(result).all():
        raise ValueError("invalid prefix statistics")
    return result


def balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.ndim != 1 or predictions.shape != labels.shape:
        raise ValueError("labels and predictions must be matching vectors")
    recalls = []
    for label in range(len(Q_VALUES)):
        selected = labels == label
        if not selected.any():
            raise ValueError("balanced accuracy requires every scale")
        recalls.append(float(np.mean(predictions[selected] == label)))
    return float(np.mean(recalls))


@dataclass(frozen=True)
class ScaleGate:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray

    def __post_init__(self):
        expected = ((GATE_DIMENSIONS,), (GATE_DIMENSIONS,),
                    (GATE_DIMENSIONS, len(Q_VALUES)), (len(Q_VALUES),))
        for value, shape in zip((self.mean, self.scale, self.coefficients, self.intercept), expected):
            if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
                raise ValueError("invalid scale-gate parameters")
        if np.any(self.scale <= 0):
            raise ValueError("gate scale must be positive")

    def probabilities_from_statistics(self, statistics: np.ndarray) -> np.ndarray:
        values = np.asarray(statistics, dtype=np.float64)
        if values.shape[-1:] != (GATE_DIMENSIONS,) or not np.isfinite(values).all():
            raise ValueError("invalid gate statistics")
        z = np.clip((values - self.mean) / self.scale, -8.0, 8.0)
        logits = z @ self.coefficients + self.intercept
        logits -= np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        return probabilities

    def route(self, raw: np.ndarray) -> int:
        return int(np.argmax(self.probabilities_from_statistics(prefix_statistics(raw))))


def fit_scale_gate(statistics: np.ndarray, labels: np.ndarray) -> ScaleGate:
    """Fit the fixed balanced linear softmax recipe on Base sequences only."""
    values = np.asarray(statistics, dtype=np.float64)
    labels = np.asarray(labels)
    if values.ndim != 2 or values.shape[1] != GATE_DIMENSIONS:
        raise ValueError("statistics must be [sequences,224]")
    if labels.shape != (len(values),) or labels.dtype.kind not in "iu":
        raise ValueError("labels must be one integer per sequence")
    counts = np.bincount(labels, minlength=len(Q_VALUES))
    if len(counts) != len(Q_VALUES) or np.any(counts == 0):
        raise ValueError("all four scales are required")
    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale[scale < 1e-6] = 1e-6
    z = np.clip((values - mean) / scale, -8.0, 8.0)
    coefficients = np.zeros((GATE_DIMENSIONS, len(Q_VALUES)), dtype=np.float64)
    intercept = np.zeros(len(Q_VALUES), dtype=np.float64)
    sample_weight = 1.0 / (len(Q_VALUES) * counts[labels])
    target = np.eye(len(Q_VALUES), dtype=np.float64)[labels]
    for _ in range(GATE_UPDATES):
        logits = z @ coefficients + intercept
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        residual = (probabilities - target) * sample_weight[:, None]
        coefficients -= GATE_LEARNING_RATE * (z.T @ residual + GATE_L2 * coefficients)
        intercept -= GATE_LEARNING_RATE * residual.sum(axis=0)
    return ScaleGate(mean, scale, coefficients, intercept)


def routed_specialist_predictions(
    raw: np.ndarray,
    scaled_raw: np.ndarray,
    gate: ScaleGate,
    specialists: Sequence,
) -> tuple[int, np.ndarray]:
    """Run the frozen causal E1--E4 transition for one complete sequence.

    Routing sees only raw rows 0..98.  Every specialist consumes those rows,
    then only the selected specialist consumes rows 99..end.  Warmup outputs
    are deliberately zero because no route is exposed before the prefix ends.
    """
    raw_values = np.asarray(raw)
    scaled_values = np.asarray(scaled_raw)
    expected_shape = (SEQUENCE_LENGTH, len(FEATURE_NAMES))
    if raw_values.shape != expected_shape or scaled_values.shape != expected_shape:
        raise ValueError("raw and scaled inputs must be complete [20000,112] sequences")
    if raw_values.dtype != np.float32 or scaled_values.dtype != np.float32:
        raise ValueError("raw and scaled inputs must be float32")
    if not (np.isfinite(raw_values).all() and np.isfinite(scaled_values).all()):
        raise ValueError("raw and scaled inputs must be finite")
    if len(specialists) != len(Q_VALUES):
        raise ValueError("exactly four specialists are required")

    route = gate.route(raw_values)
    states = []
    for specialist in specialists:
        warmup, state = specialist.forward_chunk(scaled_values[:PREFIX_ROWS])
        warmup = np.asarray(warmup)
        if warmup.shape != (PREFIX_ROWS, 2) or warmup.dtype != np.float32:
            raise ValueError("specialist warmup output must be float32 [99,2]")
        if not np.isfinite(warmup).all():
            raise ValueError("specialist warmup output must be finite")
        states.append(state)

    tail, _ = specialists[route].forward_chunk(scaled_values[PREFIX_ROWS:], states[route])
    tail = np.asarray(tail)
    if tail.shape != (SEQUENCE_LENGTH - PREFIX_ROWS, 2) or tail.dtype != np.float32:
        raise ValueError("selected specialist output must be float32 [19901,2]")
    if not np.isfinite(tail).all():
        raise ValueError("selected specialist output must be finite")
    result = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
    result[PREFIX_ROWS:] = tail
    return route, result


def gate_inference_compatibility(protocol, gate, source_paths):
    """Explicit historical-source drift plus synthetic saved-model compatibility.

    This proves consumption of the immutable gate artifact under its documented
    inference formula. It does NOT revalidate historical training or refit a gate.
    Unknown protocols or any mismatch require new gate evidence; no fallback.
    """
    from .research import file_hash, canonical_hash

    expected = {
        "input": "raw112 rows0..98 mean + log1p(population std)",
        "training": "384 Base sequences, exactly 96 per true q",
        "validation": "Meta fold0, 512 whole sequences",
        "normalization": "training mean/population std, floor1e-6, clip[-8,8]",
        "model": "balanced linear softmax, L2=.01, zero init, GD1000x.05",
        "gate": "balanced accuracy >= .40",
    }
    if protocol.get("recipe") != expected:
        raise ValueError("unrecognized historical gate semantics; new evidence required")
    drift = {}
    for name, path in source_paths.items():
        historical = protocol["source_sha256"][name]
        current = file_hash(path)
        drift[name] = {"historical_sha256": historical, "current_sha256": current,
                       "changed": historical != current}
    rng = np.random.default_rng(61101)
    max_error = 0.
    routes = []
    for magnitude in (0., .001, 1., 100., 1e10):
        raw = (rng.normal(size=(257, 112)) * magnitude).astype(np.float32)
        prefix = raw[:99].astype(np.float64)
        mean = np.sum(prefix, axis=0) / 99
        std = np.sqrt(np.sum((prefix - mean) ** 2, axis=0) / 99)
        statistics = np.concatenate((mean, np.log1p(std)))
        normalized = np.minimum(8., np.maximum(-8., (statistics - gate.mean) / gate.scale))
        logits = np.sum(normalized[:, None] * gate.coefficients, axis=0) + gate.intercept
        expected_probability = np.exp(logits - max(logits))
        expected_probability /= sum(expected_probability)
        actual_statistics = prefix_statistics(raw)
        actual = gate.probabilities_from_statistics(actual_statistics)
        np.testing.assert_allclose(actual_statistics, statistics, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual, expected_probability, rtol=1e-11, atol=1e-12)
        route = gate.route(raw)
        if route != int(np.argmax(expected_probability)):
            raise ValueError("gate route drift; new evidence required")
        raw[99:] = np.float32(-1e20)
        if gate.route(raw) != route:
            raise ValueError("gate reads future rows; new evidence required")
        max_error = max(max_error, float(np.max(np.abs(actual - expected_probability))))
        routes.append(route)
    return {"status": "compatible_saved_artifact_inference", "source_drift": drift,
            "synthetic_cases": 5, "seed": 61101, "maximum_probability_error": max_error,
            "routes_sha256": canonical_hash(routes),
            "scope": "saved-model loader + raw prefix/statistics/normalization/softmax/route only; historical fit not rerun",
            "historical_protocol_modified": False, "new_gate_fit": False}
