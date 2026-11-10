"""T03 causal q-gate v2: prefix-only features and frozen routing diagnostics.

The module has two deliberately separate surfaces:

* pure feature/model/cross-fit helpers used by synthetic tests;
* an explicitly authorized runner that streams only the frozen Base6144 and
  Meta2048 memberships.  Importing or inspecting this module never resolves or
  opens the external Parquet dataset.

The working gate sees raw rows 0..98 only.  Target-derived q labels are frozen
training metadata; Meta targets are used only by the downstream Global WP
diagnostic after the gate has been fit on Base.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tomllib
from types import SimpleNamespace
from typing import Callable, Mapping, Sequence

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .features import FEATURE_NAMES
from .metric import GlobalWeightedPearson
from .research import canonical_hash, file_hash, utc_now, write_json
from .research_scale import (
    Q_VALUES,
    ScaleGate,
    balanced_accuracy,
    fit_scale_gate,
    prefix_statistics,
)


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T03"
SEED = 17
PREFIX_ROWS = WARMUP_STEPS
BASELINE_DIMENSIONS = 2 * len(FEATURE_NAMES)
GROUPS = (
    ("i0", slice(0, 52)),
    ("i1", slice(52, 104)),
    ("a", slice(104, 112)),
)
GROUP_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
GROUP_STAT_NAMES = (
    "mean",
    "log1p_std",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "min",
    "max",
    "range",
    "rms",
    "first_mean",
    "last_mean",
    "delta_mean",
)
V2_FEATURE_NAMES = tuple(
    [f"prefix_mean:{name}" for name in FEATURE_NAMES]
    + [f"prefix_log1p_std:{name}" for name in FEATURE_NAMES]
    + [f"group_{group}:{stat}" for group, _ in GROUPS for stat in GROUP_STAT_NAMES]
)
V2_DIMENSIONS = len(V2_FEATURE_NAMES)

DEFAULT_FREEZE = ROOT / "configs/research_v2_t03_q_gate_v2.freeze.json"
DEFAULT_SPLIT = ROOT / "configs/research_v2_t03_q_gate_v2.split.json"
BASE_META = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
BASE_META_PREDICTIONS = BASE_META / "meta_predictions"
CURRENT_GATE = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz"
CURRENT_SPLIT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json"
CURRENT_FOLDS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json"
CURRENT_LABELS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/scale_labels.json"
U512_BINDING = ROOT / "configs/universal_compare_u512.json"


def _json(path: Path | str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _local(path: Path | str) -> Path:
    value = Path(path)
    resolved = (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError("T03 binding leaves repository")
    return resolved


def _sha_rank(namespace: str, seed: int, seq_ix: int) -> tuple[str, int]:
    payload = f"{namespace}\n{seed}\n{seq_ix}\n".encode("ascii")
    return hashlib.sha256(payload).hexdigest(), seq_ix


def stratified_whole_sequence_folds(
    seq_ix: Sequence[int], labels: Mapping[str, int], *, folds: int = 4, seed: int = SEED,
) -> list[list[int]]:
    """Create deterministic q-stratified folds from exact whole sequences."""
    ids = list(seq_ix)
    if folds < 2 or not ids or len(set(ids)) != len(ids) or any(type(seq) is not int for seq in ids):
        raise ValueError("fold input must be unique integer sequence IDs")
    result = [[] for _ in range(folds)]
    for label in range(len(Q_VALUES)):
        pool = [seq for seq in ids if labels.get(str(seq)) == label]
        if len(pool) < folds:
            raise ValueError("each q class must populate every fold")
        pool.sort(key=lambda seq: _sha_rank(f"research_v2/T03/base-fold/q{label + 1}", seed, seq))
        quotient, remainder = divmod(len(pool), folds)
        counts = [quotient] * folds
        # Give class remainders to the currently smallest folds.  This retains
        # per-class balance while making the aggregate 6144-way partition exact.
        for fold in sorted(range(folds), key=lambda number: (len(result[number]), number))[:remainder]:
            counts[fold] += 1
        offset = 0
        for fold, count in enumerate(counts):
            result[fold].extend(pool[offset:offset + count])
            offset += count
    for number, values in enumerate(result):
        values.sort(key=lambda seq: _sha_rank(f"research_v2/T03/base-fold/{number}/order", seed, seq))
    flattened = [seq for values in result for seq in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(ids):
        raise ValueError("T03 folds do not partition Base exactly")
    return result


def build_t03_split_document(base_candidate: Mapping) -> dict:
    """Materialize exact T03 Base-fit folds and untouched Meta evaluation."""
    memberships = base_candidate["memberships"]
    labels = base_candidate["labels"]
    fit_ids = list(memberships["base"])
    evaluation_ids = list(memberships["meta"])
    screen_ids = list(memberships["screen"])
    folds = stratified_whole_sequence_folds(fit_ids, labels)
    u512 = _json(U512_BINDING)
    ordered_u512 = u512.get("ordered_seq_ix")
    if not isinstance(ordered_u512, list) or len(ordered_u512) != 512:
        raise ValueError("invalid exact U512 binding")
    if set(fit_ids + evaluation_ids) & set(ordered_u512):
        raise ValueError("T03 Fit/Meta overlaps exact U512")
    class_counts = {
        role: [sum(labels[str(seq)] == q for seq in ids) for q in range(4)]
        for role, ids in (("fit_base", fit_ids), ("evaluation_meta", evaluation_ids))
    }
    fold_counts = [
        [sum(labels[str(seq)] == q for seq in ids) for q in range(4)] for ids in folds
    ]
    payload = {
        "schema": "research_v2_t03_q_gate_split_v1",
        "status": "frozen_candidate_pending_user_acceptance",
        "seed": SEED,
        "fit_seq_ix": fit_ids,
        "evaluation_seq_ix": evaluation_ids,
        "excluded_screen_seq_ix": screen_ids,
        "fit_folds": {str(index): values for index, values in enumerate(folds)},
        "counts": {
            "fit_base": len(fit_ids),
            "evaluation_meta": len(evaluation_ids),
            "excluded_screen": len(screen_ids),
            "folds": [len(values) for values in folds],
        },
        "class_counts_q1_q4": class_counts,
        "fold_class_counts_q1_q4": fold_counts,
        "fit_evaluation_membership_sha256": canonical_hash(
            {"fit": fit_ids, "evaluation": evaluation_ids}
        ),
        "fit_folds_sha256": canonical_hash(folds),
        "source": {
            "split_path": CURRENT_SPLIT.relative_to(ROOT).as_posix(),
            "split_sha256": file_hash(CURRENT_SPLIT),
            "folds_path": CURRENT_FOLDS.relative_to(ROOT).as_posix(),
            "folds_sha256": file_hash(CURRENT_FOLDS),
            "labels_path": CURRENT_LABELS.relative_to(ROOT).as_posix(),
            "labels_file_sha256": file_hash(CURRENT_LABELS),
            "labels_payload_sha256": canonical_hash(labels),
        },
        "u512": {
            "path": U512_BINDING.relative_to(ROOT).as_posix(),
            "file_sha256": file_hash(U512_BINDING),
            "membership_sha256": canonical_hash(ordered_u512),
            "overlap_fit_meta": 0,
            "role": "closed; not evaluated by T03",
        },
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def prefix_features_v2(raw: np.ndarray) -> np.ndarray:
    """Return fixed 266-d causal features from raw rows 0..98 only."""
    values = np.asarray(raw)
    if values.ndim != 2 or values.shape[0] < PREFIX_ROWS or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("raw inputs must have at least 99 rows and 112 columns")
    if values.dtype != np.float32 or not np.isfinite(values[:PREFIX_ROWS]).all():
        raise ValueError("prefix inputs must be finite float32")
    prefix = values[:PREFIX_ROWS].astype(np.float64, copy=False)
    features = [prefix_statistics(values)]
    for _, columns in GROUPS:
        group = prefix[:, columns]
        flat = group.reshape(-1)
        quantiles = np.quantile(flat, GROUP_QUANTILES, method="linear")
        minimum, maximum = float(flat.min()), float(flat.max())
        first_mean = float(group[0].mean())
        last_mean = float(group[-1].mean())
        features.append(np.asarray(
            [
                float(flat.mean()),
                float(np.log1p(flat.std(ddof=0))),
                *quantiles.tolist(),
                minimum,
                maximum,
                maximum - minimum,
                float(np.sqrt(np.mean(np.square(flat)))),
                first_mean,
                last_mean,
                last_mean - first_mean,
            ],
            dtype=np.float64,
        ))
    result = np.concatenate(features)
    if result.shape != (V2_DIMENSIONS,) or not np.isfinite(result).all():
        raise ValueError("invalid q-gate v2 prefix features")
    return result


@dataclass(frozen=True)
class QGateV2:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray

    def __post_init__(self) -> None:
        expected = (
            (V2_DIMENSIONS,),
            (V2_DIMENSIONS,),
            (V2_DIMENSIONS, len(Q_VALUES)),
            (len(Q_VALUES),),
        )
        for value, shape in zip(
            (self.mean, self.scale, self.coefficients, self.intercept), expected
        ):
            if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
                raise ValueError("invalid q-gate v2 parameters")
        if np.any(self.scale <= 0):
            raise ValueError("q-gate v2 scale must be positive")

    def probabilities_from_features(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.shape[-1:] != (V2_DIMENSIONS,) or not np.isfinite(values).all():
            raise ValueError("invalid q-gate v2 features")
        z = np.clip((values - self.mean) / self.scale, -8.0, 8.0)
        logits = z @ self.coefficients + self.intercept
        logits -= np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        return probabilities

    def route(self, raw: np.ndarray) -> int:
        return int(np.argmax(self.probabilities_from_features(prefix_features_v2(raw))))


def fit_q_gate_v2(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float = 0.01,
    max_iterations: int = 500,
) -> tuple[QGateV2, dict]:
    """Fit one deterministic class-balanced linear softmax with L-BFGS."""
    from scipy.optimize import minimize

    values = np.asarray(features, dtype=np.float64)
    target_labels = np.asarray(labels)
    if values.ndim != 2 or values.shape[1] != V2_DIMENSIONS or not np.isfinite(values).all():
        raise ValueError(f"features must be finite [sequences,{V2_DIMENSIONS}]")
    if target_labels.shape != (len(values),) or target_labels.dtype.kind not in "iu":
        raise ValueError("labels must be one integer per sequence")
    if not np.isfinite(l2) or l2 <= 0 or type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("invalid fixed optimizer recipe")
    counts = np.bincount(target_labels, minlength=len(Q_VALUES))
    if len(counts) != len(Q_VALUES) or np.any(counts == 0):
        raise ValueError("all four q classes are required")
    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale[scale < 1e-6] = 1e-6
    z = np.clip((values - mean) / scale, -8.0, 8.0)
    sample_weight = 1.0 / (len(Q_VALUES) * counts[target_labels])
    targets = np.eye(len(Q_VALUES), dtype=np.float64)[target_labels]
    shape = (V2_DIMENSIONS + 1, len(Q_VALUES))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        parameters = flat.reshape(shape)
        coefficients, intercept = parameters[:-1], parameters[-1]
        logits = z @ coefficients + intercept
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        log_normalizer = np.log(exp_logits.sum(axis=1))
        log_probability = logits[np.arange(len(values)), target_labels] - log_normalizer
        loss = -float(sample_weight @ log_probability) + 0.5 * l2 * float(
            np.square(coefficients).sum()
        )
        residual = (probabilities - targets) * sample_weight[:, None]
        gradient = np.empty(shape, dtype=np.float64)
        gradient[:-1] = z.T @ residual + l2 * coefficients
        gradient[-1] = residual.sum(axis=0)
        return loss, gradient.reshape(-1)

    result = minimize(
        objective,
        np.zeros(np.prod(shape), dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iterations, "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
    )
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"q-gate v2 optimizer failed: {result.status} {result.message}")
    parameters = result.x.reshape(shape)
    model = QGateV2(
        mean.astype(np.float64, copy=False),
        scale.astype(np.float64, copy=False),
        parameters[:-1].copy(),
        parameters[-1].copy(),
    )
    info = {
        "optimizer": "scipy L-BFGS-B",
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "objective": float(result.fun),
        "gradient_inf_norm": float(np.max(np.abs(result.jac))),
        "l2": l2,
        "max_iterations": max_iterations,
        "train_rows": len(values),
        "class_counts": counts.tolist(),
    }
    return model, info


def save_q_gate_v2(path: Path | str, gate: QGateV2) -> None:
    destination = Path(path)
    with destination.open("xb") as stream:
        np.savez(
            stream,
            mean=gate.mean,
            scale=gate.scale,
            coefficients=gate.coefficients,
            intercept=gate.intercept,
        )


def load_q_gate_v2(path: Path | str) -> QGateV2:
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "scale", "coefficients", "intercept"}:
            raise ValueError("unexpected q-gate v2 inventory")
        return QGateV2(*(arrays[name].copy() for name in ("mean", "scale", "coefficients", "intercept")))


def _confusion(labels: np.ndarray, predictions: np.ndarray) -> list[list[int]]:
    matrix = np.zeros((len(Q_VALUES), len(Q_VALUES)), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix.tolist()


def cross_fit_gate_comparison(
    seq_ix: Sequence[int],
    labels_by_seq: Mapping[str, int],
    features: np.ndarray,
    folds: Sequence[Sequence[int]],
    *,
    model_directory: Path | str | None = None,
) -> dict:
    """Fair Base OOF: old and v2 recipes use identical held-out sequences."""
    ids = list(seq_ix)
    values = np.asarray(features, dtype=np.float64)
    if values.shape != (len(ids), V2_DIMENSIONS) or len(set(ids)) != len(ids):
        raise ValueError("invalid ordered Base feature matrix")
    flattened = [seq for fold in folds for seq in fold]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(ids):
        raise ValueError("cross-fit folds must partition Base exactly")
    index = {seq: position for position, seq in enumerate(ids)}
    labels = np.asarray([labels_by_seq[str(seq)] for seq in ids], dtype=np.int64)
    old_predictions = np.full(len(ids), -1, dtype=np.int8)
    new_predictions = np.full(len(ids), -1, dtype=np.int8)
    fold_records = []
    model_root = Path(model_directory) if model_directory is not None else None
    if model_root is not None:
        model_root.mkdir(exist_ok=False)
    for number, held_ids in enumerate(folds):
        held = np.asarray([index[seq] for seq in held_ids], dtype=np.int64)
        held_set = set(held_ids)
        train_ids = [seq for seq in ids if seq not in held_set]
        train = np.asarray([index[seq] for seq in train_ids], dtype=np.int64)
        if len(train) + len(held) != len(ids) or set(labels[train]) != set(range(4)):
            raise ValueError("invalid q-gate fold train/holdout")
        baseline = fit_scale_gate(values[train, :BASELINE_DIMENSIONS], labels[train])
        candidate, fit_info = fit_q_gate_v2(values[train], labels[train])
        old_predictions[held] = np.argmax(
            baseline.probabilities_from_statistics(values[held, :BASELINE_DIMENSIONS]), axis=1
        )
        new_predictions[held] = np.argmax(candidate.probabilities_from_features(values[held]), axis=1)
        record = {
            "fold": number,
            "train_seq_ix": train_ids,
            "holdout_seq_ix": list(held_ids),
            "train_membership_sha256": canonical_hash(train_ids),
            "holdout_membership_sha256": canonical_hash(list(held_ids)),
            "candidate_fit": fit_info,
        }
        if model_root is not None:
            baseline_path = model_root / f"fold{number}_baseline.npz"
            candidate_path = model_root / f"fold{number}_candidate.npz"
            _save_gate(baseline_path, baseline)
            _save_gate(candidate_path, candidate)
            record["models_sha256"] = {
                baseline_path.name: file_hash(baseline_path),
                candidate_path.name: file_hash(candidate_path),
            }
        fold_records.append(record)
    if np.any(old_predictions < 0) or np.any(new_predictions < 0):
        raise ValueError("incomplete OOF q-gate predictions")
    return {
        "ordered_seq_ix": ids,
        "labels": labels.tolist(),
        "baseline_predictions": old_predictions.tolist(),
        "candidate_predictions": new_predictions.tolist(),
        "baseline_balanced_accuracy": balanced_accuracy(labels, old_predictions),
        "candidate_balanced_accuracy": balanced_accuracy(labels, new_predictions),
        "balanced_accuracy_delta": (
            balanced_accuracy(labels, new_predictions)
            - balanced_accuracy(labels, old_predictions)
        ),
        "baseline_confusion": _confusion(labels, old_predictions),
        "candidate_confusion": _confusion(labels, new_predictions),
        "folds": fold_records,
    }


class RoutingImpact:
    """Pooled exact Global WP for a routing-only substitution."""

    NAMES = (
        "baseline_E",
        "candidate_E",
        "oracle_E",
        "baseline_AVG",
        "candidate_AVG",
        "oracle_AVG",
    )

    def __init__(self) -> None:
        self.metrics = {name: GlobalWeightedPearson() for name in self.NAMES}
        self.sequences = 0
        self.route_counts = {name: 0 for name in ("baseline_correct", "candidate_correct", "changed")}

    def update(
        self,
        targets: np.ndarray,
        mask: np.ndarray,
        global_prediction: np.ndarray,
        baseline_specialist: np.ndarray,
        candidate_specialist: np.ndarray,
        oracle_specialist: np.ndarray,
        *,
        true_route: int,
        baseline_route: int,
        candidate_route: int,
    ) -> None:
        arrays = [global_prediction, baseline_specialist, candidate_specialist, oracle_specialist]
        if any(np.asarray(value).shape != (SEQUENCE_LENGTH, 2) for value in arrays):
            raise ValueError("routing predictions must be complete sequences")
        if any(np.asarray(value).dtype != np.float32 or not np.isfinite(value).all() for value in arrays):
            raise ValueError("routing predictions must be finite float32")
        if true_route not in range(4) or baseline_route not in range(4) or candidate_route not in range(4):
            raise ValueError("invalid q route")
        predictions = {
            "baseline_E": baseline_specialist,
            "candidate_E": candidate_specialist,
            "oracle_E": oracle_specialist,
            "baseline_AVG": np.float32(0.5) * (global_prediction + baseline_specialist),
            "candidate_AVG": np.float32(0.5) * (global_prediction + candidate_specialist),
            "oracle_AVG": np.float32(0.5) * (global_prediction + oracle_specialist),
        }
        for name, prediction in predictions.items():
            self.metrics[name].update(targets, prediction, mask)
        self.sequences += 1
        self.route_counts["baseline_correct"] += int(baseline_route == true_route)
        self.route_counts["candidate_correct"] += int(candidate_route == true_route)
        self.route_counts["changed"] += int(candidate_route != baseline_route)

    def result(self) -> dict:
        if not self.sequences:
            raise ValueError("routing impact has no sequences")
        metrics = {name: metric.result() for name, metric in self.metrics.items()}
        baseline, candidate, oracle = (
            metrics["baseline_AVG"], metrics["candidate_AVG"], metrics["oracle_AVG"]
        )
        return {
            "sequence_count": self.sequences,
            "route_counts": self.route_counts,
            "metrics": metrics,
            "candidate_minus_baseline_AVG": {
                key: candidate[key] - baseline[key] for key in ("wp_t0", "wp_t1", "wp")
            },
            "oracle_minus_baseline_AVG": {
                key: oracle[key] - baseline[key] for key in ("wp_t0", "wp_t1", "wp")
            },
            "oracle_minus_candidate_AVG": {
                key: oracle[key] - candidate[key] for key in ("wp_t0", "wp_t1", "wp")
            },
        }


def _get_system_times() -> tuple[int, int, int]:
    class FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

    idle, kernel, user = FileTime(), FileTime(), FileTime()
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        raise OSError("CPU telemetry unavailable")
    convert = lambda value: (int(value.high) << 32) | int(value.low)
    return convert(idle), convert(kernel), convert(user)


def _cpu_load_percent(interval: float = 0.25) -> float:
    before = _get_system_times()
    time.sleep(interval)
    after = _get_system_times()
    idle = after[0] - before[0]
    total = (after[1] - before[1]) + (after[2] - before[2])
    if total <= 0 or not 0 <= idle <= total:
        raise OSError("invalid CPU telemetry")
    return 100.0 * (1.0 - idle / total)


def live_resource_snapshot(directory: Path | str, stage: str, request: Mapping) -> dict:
    """Read-only work-conserving telemetry; foreign processes never veto T03."""
    from .research_scale_resources import windows_health_snapshot

    snapshot = windows_health_snapshot(Path(directory))
    cpu = _cpu_load_percent()
    result = {
        **snapshot,
        "stage": stage,
        "cpu_load_percent": cpu,
        "logical_cpu": os.cpu_count(),
        "request": dict(request),
        "thread_cap": int(os.environ.get("OMP_NUM_THREADS", "2")),
        "gpu_requested": False,
        "foreign_processes_policy": "telemetry_only",
        "captured_utc": utc_now(),
    }
    cpu_threads = request.get("cpu_threads")
    ram_bytes = request.get("ram_bytes")
    disk_bytes = request.get("disk_bytes")
    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 6:
        raise ValueError("stage CPU request exceeds T03 cap")
    if type(ram_bytes) is not int or not 0 < ram_bytes <= 12 * 1024**3:
        raise ValueError("stage RAM request exceeds T03 cap")
    if type(disk_bytes) is not int or disk_bytes < 0:
        raise ValueError("invalid stage disk request")
    if snapshot["ram_available_bytes"] < ram_bytes or snapshot["disk_free_bytes"] < disk_bytes:
        raise RuntimeError("current stage resources unavailable")
    return result


def _validate_split_document(document: Mapping, base_candidate: Mapping) -> list[list[int]]:
    if document.get("schema") != "research_v2_t03_q_gate_split_v1":
        raise ValueError("unexpected T03 split schema")
    payload = {key: value for key, value in document.items() if key != "payload_sha256"}
    if canonical_hash(payload) != document.get("payload_sha256"):
        raise ValueError("T03 split payload SHA mismatch")
    fit_ids = document.get("fit_seq_ix")
    evaluation_ids = document.get("evaluation_seq_ix")
    screen_ids = document.get("excluded_screen_seq_ix")
    memberships = base_candidate["memberships"]
    if fit_ids != memberships["base"] or evaluation_ids != memberships["meta"] or screen_ids != memberships["screen"]:
        raise ValueError("T03 split differs from frozen Base/Meta/Screen")
    folds = [document["fit_folds"][str(index)] for index in range(4)]
    if canonical_hash(folds) != document.get("fit_folds_sha256"):
        raise ValueError("T03 Base folds SHA mismatch")
    if folds != stratified_whole_sequence_folds(fit_ids, base_candidate["labels"]):
        raise ValueError("T03 Base folds differ from deterministic recipe")
    return folds


def inspect_t03_candidate(freeze_path: Path | str = DEFAULT_FREEZE) -> dict:
    """Static SHA/contract inspection; never resolves or opens external data."""
    from importlib.metadata import version
    import platform

    from .research_scale_experiment import inspect_candidate as inspect_base

    freeze_path = _local(freeze_path)
    freeze = _json(freeze_path)
    if freeze.get("schema") != "research_v2_t03_q_gate_freeze_v1":
        raise ValueError("unexpected T03 freeze schema")
    if freeze.get("status") != "frozen_candidate_pending_user_authorization":
        raise ValueError("T03 freeze is not a pending immutable candidate")
    if freeze.get("permissions", {}).get("run_permission") is not False:
        raise ValueError("freeze cannot grant T03 run permission")
    base = inspect_base()
    split_path = _local(freeze["split"]["path"])
    if file_hash(split_path) != freeze["split"]["file_sha256"]:
        raise ValueError("T03 split file changed")
    split = _json(split_path)
    folds = _validate_split_document(split, base)
    for relative, digest in freeze["source_files_sha256"].items():
        if file_hash(_local(relative)) != digest:
            raise ValueError(f"T03 source changed after freeze: {relative}")
    comparison = freeze["comparison_binding"]
    control_path = _local(comparison["u512_control"]["metrics_path"])
    control = _json(control_path)
    if (file_hash(control_path) != comparison["u512_control"]["metrics_sha256"]
            or control.get("membership_sha256") != comparison["u512_control"]["membership_sha256"]
            or abs(control.get("wp", 0.0) - comparison["u512_control"]["wp_mean_exact"]) > 1e-15):
        raise ValueError("A16 U512 control binding changed")
    manifest_path = _local(comparison["meta_routing_control"]["manifest_path"])
    if file_hash(manifest_path) != comparison["meta_routing_control"]["manifest_sha256"]:
        raise ValueError("Meta routing control manifest changed")
    manifest = _json(manifest_path)
    if manifest.get("seq_ix") != split["evaluation_seq_ix"]:
        raise ValueError("Meta routing control membership/order changed")
    if file_hash(CURRENT_GATE) != comparison["meta_routing_control"]["gate_model_sha256"]:
        raise ValueError("current linear q-gate artifact changed")
    recipe = freeze["recipe"]
    if (recipe.get("prefix_rows") != [0, 98]
            or recipe.get("feature_dimensions") != V2_DIMENSIONS
            or recipe.get("feature_names_sha256") != canonical_hash(list(V2_FEATURE_NAMES))
            or recipe.get("fit_membership") != "Base6144 only"
            or recipe.get("evaluation_membership") != "Meta2048 only"):
        raise ValueError("T03 recipe differs from implementation")
    versions = freeze.get("runtime_versions", {})
    expected_versions = {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "torch_distribution": version("torch"),
    }
    if any(versions.get(name) != value for name, value in expected_versions.items()):
        raise ValueError(f"T03 runtime version differs: {expected_versions}")
    output = _local(freeze["artifacts"]["output"])
    scratch = _local(freeze["artifacts"]["scratch"])
    if output.exists() or scratch.exists():
        raise FileExistsError("T03 frozen attempt path is no longer unused")
    return {
        "freeze": freeze,
        "freeze_path": freeze_path,
        "freeze_sha256": file_hash(freeze_path),
        "split": split,
        "folds": folds,
        "base": base,
        "run_permission": False,
        "external_data_read": False,
    }


def require_run_authorization(path: Path | str, candidate: Mapping) -> dict:
    authorization_path = _local(path)
    authorization = _json(authorization_path)
    required_true = (
        "split_accepted",
        "recipe_accepted",
        "budget_accepted",
        "run_permission",
        "data_access_permission",
        "meta_prediction_permission",
    )
    if (authorization.get("schema") != "research_v2_t03_q_gate_authorization_v1"
            or authorization.get("task_id") != TASK_ID
            or authorization.get("freeze_sha256") != candidate["freeze_sha256"]
            or any(authorization.get(key) is not True for key in required_true)
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()
            or authorization.get("u512_permission") is not False
            or authorization.get("screen_permission") is not False
            or authorization.get("submission_permission") is not False):
        raise PermissionError("exact T03 split/recipe/budget/run/data authorization required")
    return authorization


def _save_gate(path: Path, gate: ScaleGate | QGateV2) -> None:
    with path.open("xb") as stream:
        np.savez(
            stream,
            mean=gate.mean,
            scale=gate.scale,
            coefficients=gate.coefficients,
            intercept=gate.intercept,
        )


def _metric_gate(base_oof: Mapping, meta_gate: Mapping, downstream: Mapping) -> dict:
    delta = downstream["candidate_minus_baseline_AVG"]
    checks = {
        "base_oof_balanced_accuracy_strictly_better": (
            base_oof["candidate_balanced_accuracy"] > base_oof["baseline_balanced_accuracy"]
        ),
        "meta_balanced_accuracy_strictly_better": (
            meta_gate["candidate_balanced_accuracy"] > meta_gate["baseline_balanced_accuracy"]
        ),
        "downstream_avg_wp_strictly_better": delta["wp"] > 0.0,
        "each_target_delta_ge_minus_001": delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "u512_permission": False,
        "screen_permission": False,
        "t04_escalation_signal": all(checks.values()),
    }


def _stage_requests(freeze: Mapping) -> Mapping[str, Mapping]:
    requests = freeze.get("resources", {}).get("stages")
    if not isinstance(requests, dict):
        raise ValueError("T03 stage resource requests missing")
    return requests


@contextmanager
def _stage(output: Path, freeze: Mapping, name: str):
    request = _stage_requests(freeze)[name]
    before = live_resource_snapshot(ROOT, name, request)
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        yield before
    finally:
        after = live_resource_snapshot(ROOT, name, request)
        write_json(
            output / f"resources_{name}.json",
            {
                "stage": name,
                "request": request,
                "before": before,
                "after": after,
                "wall_seconds": time.monotonic() - started,
                "process_cpu_seconds": time.process_time() - cpu_started,
                "lease": "process-local stage cap; released at context exit",
            },
            exclusive=True,
        )


def _configured_train_path() -> tuple[Path, str]:
    from .paths import DEFAULT_CONFIG

    config = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    root = Path(os.path.expanduser(config["data"]["root"]))
    if not root.is_absolute():
        root = DEFAULT_CONFIG.parent / root
    return DEFAULT_CONFIG, str(Path(os.path.abspath(root)) / "train.parquet")


def _data_authorization_binding(candidate: Mapping) -> dict:
    from .research_scale_io import source_binding

    config_path, train_path = _configured_train_path()
    return {
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(config_path),
        "train_path": train_path,
        "base_meta_membership_sha256": canonical_hash({
            "base": candidate["split"]["fit_seq_ix"],
            "meta": candidate["split"]["evaluation_seq_ix"],
        }),
    }


def _validate_data_authorization(candidate: Mapping, authorization: Mapping) -> dict:
    expected = _data_authorization_binding(candidate)
    if any(authorization.get(key) != value for key, value in expected.items()):
        raise PermissionError(f"T03 data authorization binding differs: {expected}")
    return expected


def _open_reader(candidate: Mapping, authorization: Mapping, check: Callable[[], None]):
    from .research_scale_io import BaseMetaReader

    expected = _validate_data_authorization(candidate, authorization)
    reader_authorization = {
        **expected,
        "data_access_permission": True,
        "run_permission": True,
        "screen_permission": False,
        "confirm_permission": False,
    }
    admission = SimpleNamespace(authorized=True, check=check)
    return BaseMetaReader(
        {"base": candidate["split"]["fit_seq_ix"], "meta": candidate["split"]["evaluation_seq_ix"]},
        reader_authorization,
        admission,
    )


def _write_feature_cache(candidate: Mapping, reader, destination: Path, check: Callable[[], None]) -> dict:
    fit_ids = candidate["split"]["fit_seq_ix"]
    evaluation_ids = candidate["split"]["evaluation_seq_ix"]
    ids = fit_ids + evaluation_ids
    features = np.empty((len(ids), V2_DIMENSIONS), dtype=np.float64)
    for index, seq in enumerate(ids):
        check()
        raw, _, _ = reader(seq)
        features[index] = prefix_features_v2(raw)
    with destination.open("xb") as stream:
        np.savez(
            stream,
            fit_seq_ix=np.asarray(fit_ids, dtype=np.int64),
            evaluation_seq_ix=np.asarray(evaluation_ids, dtype=np.int64),
            features=features,
        )
    return {
        "path": destination.name,
        "sha256": file_hash(destination),
        "bytes": destination.stat().st_size,
        "feature_dimensions": V2_DIMENSIONS,
        "fit_sequences": len(fit_ids),
        "evaluation_sequences": len(evaluation_ids),
        "prefix_rows": [0, 98],
    }


def _read_feature_cache(candidate: Mapping, path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"fit_seq_ix", "evaluation_seq_ix", "features"}:
            raise ValueError("unexpected T03 feature cache inventory")
        fit_ids = arrays["fit_seq_ix"]
        evaluation_ids = arrays["evaluation_seq_ix"]
        features = arrays["features"]
        if (fit_ids.tolist() != candidate["split"]["fit_seq_ix"]
                or evaluation_ids.tolist() != candidate["split"]["evaluation_seq_ix"]
                or features.shape != (len(fit_ids) + len(evaluation_ids), V2_DIMENSIONS)
                or features.dtype != np.float64
                or not np.isfinite(features).all()):
            raise ValueError("T03 feature cache binding differs")
        return features[:len(fit_ids)].copy(), features[len(fit_ids):].copy()


def _fit_gate_stage(candidate: Mapping, feature_path: Path, output: Path) -> dict:
    base_features, meta_features = _read_feature_cache(candidate, feature_path)
    fit_ids = candidate["split"]["fit_seq_ix"]
    meta_ids = candidate["split"]["evaluation_seq_ix"]
    labels_by_seq = candidate["base"]["labels"]
    models = output / "models"
    models.mkdir(exist_ok=False)
    oof = cross_fit_gate_comparison(
        fit_ids,
        labels_by_seq,
        base_features,
        candidate["folds"],
        model_directory=models / "folds",
    )
    final_gate, final_fit = fit_q_gate_v2(
        base_features,
        np.asarray([labels_by_seq[str(seq)] for seq in fit_ids], dtype=np.int64),
    )
    final_path = models / "final_candidate.npz"
    _save_gate(final_path, final_gate)
    current_gate = candidate["base"]["gate"]
    meta_labels = np.asarray([labels_by_seq[str(seq)] for seq in meta_ids], dtype=np.int64)
    baseline_routes = np.argmax(
        current_gate.probabilities_from_statistics(meta_features[:, :BASELINE_DIMENSIONS]), axis=1
    ).astype(np.int8)
    candidate_routes = np.argmax(final_gate.probabilities_from_features(meta_features), axis=1).astype(np.int8)
    routes_path = output / "meta_routes.npz"
    with routes_path.open("xb") as stream:
        np.savez(
            stream,
            seq_ix=np.asarray(meta_ids, dtype=np.int64),
            labels=meta_labels,
            baseline=baseline_routes,
            candidate=candidate_routes,
        )
    meta_gate = {
        "ordered_seq_ix": meta_ids,
        "membership_sha256": canonical_hash(meta_ids),
        "baseline_balanced_accuracy": balanced_accuracy(meta_labels, baseline_routes),
        "candidate_balanced_accuracy": balanced_accuracy(meta_labels, candidate_routes),
        "balanced_accuracy_delta": (
            balanced_accuracy(meta_labels, candidate_routes)
            - balanced_accuracy(meta_labels, baseline_routes)
        ),
        "baseline_confusion": _confusion(meta_labels, baseline_routes),
        "candidate_confusion": _confusion(meta_labels, candidate_routes),
        "changed_routes": int(np.count_nonzero(baseline_routes != candidate_routes)),
        "working_result_uses_predicted_q": True,
        "oracle_is_diagnostic_only": True,
    }
    result = {
        "base_oof": oof,
        "final_base_fit": final_fit,
        "meta_gate": meta_gate,
        "files_sha256": {
            final_path.relative_to(output).as_posix(): file_hash(final_path),
            routes_path.relative_to(output).as_posix(): file_hash(routes_path),
        },
        "created_utc": utc_now(),
    }
    path = output / "gate_fit_result.json"
    write_json(path, result, exclusive=True)
    result["files_sha256"][path.relative_to(output).as_posix()] = file_hash(path)
    return result


def _load_legacy_specialists() -> list:
    import torch
    from .research_gru import NativeGRUPredictor, ResearchGRU

    predictors = []
    try:
        for q in range(1, 5):
            checkpoint_path = BASE_META / f"E{q}.pt"
            record_path = BASE_META / f"E{q}.json"
            record = _json(record_path)
            if record.get("checkpoint_sha256") != file_hash(checkpoint_path):
                raise ValueError(f"frozen E{q} checkpoint binding changed")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if set(checkpoint) < {"model", "epoch"} or checkpoint["epoch"] != 3:
                raise ValueError(f"unexpected frozen E{q} checkpoint")
            model = ResearchGRU(SEED)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            predictors.append(NativeGRUPredictor(model))
    except Exception:
        for predictor in predictors:
            predictor.close()
        raise
    return predictors


def _specialist_prediction(predictor, scaled_raw: np.ndarray) -> np.ndarray:
    values = np.asarray(predictor(scaled_raw))
    if (values.shape != (SEQUENCE_LENGTH, 2) or values.dtype != np.float32
            or not np.isfinite(values).all()):
        raise ValueError("invalid frozen specialist prediction")
    result = np.clip(values, -2.0, 2.0).astype(np.float32, copy=False)
    result = result.copy()
    result[:PREFIX_ROWS] = 0.0
    return result


def _downstream_stage(
    candidate: Mapping,
    authorization: Mapping,
    reader,
    output: Path,
    check: Callable[[], None],
) -> dict:
    from .research_shared import load_base_scaler

    manifest_path = BASE_META_PREDICTIONS / "manifest.json"
    manifest = _json(manifest_path)
    meta_ids = candidate["split"]["evaluation_seq_ix"]
    if manifest.get("seq_ix") != meta_ids:
        raise ValueError("frozen Meta prediction membership/order changed")
    expected_names = {f"{index}.npz" for index in range(len(meta_ids))}
    if set(manifest.get("files_sha256", {})) != expected_names:
        raise ValueError("frozen Meta prediction inventory changed")
    with np.load(output / "meta_routes.npz", allow_pickle=False) as routes:
        if (set(routes.files) != {"seq_ix", "labels", "baseline", "candidate"}
                or routes["seq_ix"].tolist() != meta_ids):
            raise ValueError("Meta route evidence differs")
        labels = routes["labels"].copy()
        baseline_routes = routes["baseline"].copy()
        candidate_routes = routes["candidate"].copy()
    scaler, _ = load_base_scaler(candidate["base"])
    predictors = _load_legacy_specialists()
    impact = RoutingImpact()
    try:
        for index, seq in enumerate(meta_ids):
            check()
            raw, targets, mask = reader(seq)
            scaled = ((raw - scaler[0]) / scaler[1]).astype(np.float32, copy=False)
            if not np.isfinite(scaled).all():
                raise FloatingPointError("nonfinite frozen Base scaling")
            saved_path = BASE_META_PREDICTIONS / f"{index}.npz"
            if file_hash(saved_path) != manifest["files_sha256"][saved_path.name]:
                raise ValueError("frozen Meta prediction file changed")
            with np.load(saved_path, allow_pickle=False) as saved:
                if (set(saved.files) != {"seq_ix", "route", "global_prediction", "specialist"}
                        or int(saved["seq_ix"]) != seq):
                    raise ValueError("frozen Meta prediction content changed")
                baseline_route = int(saved["route"])
                global_prediction = np.clip(
                    saved["global_prediction"], -2.0, 2.0
                ).astype(np.float32, copy=False)
                baseline_specialist = np.clip(
                    saved["specialist"], -2.0, 2.0
                ).astype(np.float32, copy=False)
            baseline_specialist = baseline_specialist.copy()
            baseline_specialist[:PREFIX_ROWS] = 0.0
            if baseline_route != int(baseline_routes[index]):
                raise ValueError("saved current route differs from frozen linear gate")
            candidate_route = int(candidate_routes[index])
            true_route = int(labels[index])
            cache = {baseline_route: baseline_specialist}

            def prediction(route: int) -> np.ndarray:
                if route not in cache:
                    cache[route] = _specialist_prediction(predictors[route], scaled)
                return cache[route]

            impact.update(
                targets,
                mask,
                global_prediction,
                baseline_specialist,
                prediction(candidate_route),
                prediction(true_route),
                true_route=true_route,
                baseline_route=baseline_route,
                candidate_route=candidate_route,
            )
    finally:
        for predictor in predictors:
            predictor.close()
    result = impact.result()
    result.update({
        "meta_prediction_manifest_sha256": file_hash(manifest_path),
        "scorer": (
            "one pooled Global Weighted Pearson; need_prediction mask; float32; "
            "clip[-2,2]; abs(clipped target) separately t0/t1 then mean"
        ),
        "routing_substitution": (
            "same frozen G and E1-E4; only predicted hard q route changes; "
            "oracle q is diagnostic only"
        ),
        "authorization_sha256": file_hash(_local(authorization["authorization_path"])),
        "created_utc": utc_now(),
    })
    write_json(output / "downstream_result.json", result, exclusive=True)
    return result


def _cleanup_owned_scratch(scratch: Path, expected: Path, output: Path) -> dict:
    resolved = scratch.resolve()
    if resolved != expected.resolve() or not resolved.is_relative_to((ROOT / "artifacts/scratch/research_v2/T03").resolve()):
        raise ValueError("refuse cleanup outside exact T03 scratch path")
    owner_path = resolved / "owner.json"
    owner = _json(owner_path)
    if owner != {"task_id": TASK_ID, "scratch": str(resolved)}:
        raise ValueError("T03 scratch ownership not proven")
    allowed = {owner_path.resolve(), (resolved / "features.npz").resolve()}
    present = {path.resolve() for path in resolved.iterdir()}
    if present != allowed or any(path.is_symlink() for path in resolved.iterdir()):
        raise ValueError("unexpected T03 scratch inventory; refuse cleanup")
    before = shutil.disk_usage(ROOT).free
    deleted = []
    for path in sorted(allowed, key=lambda item: item.name):
        deleted.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size})
        path.unlink()
    resolved.rmdir()
    after = shutil.disk_usage(ROOT).free
    result = {
        "status": "complete",
        "deleted": deleted,
        "free_bytes_before": before,
        "free_bytes_after": after,
        "durable_evidence_deleted": False,
        "shared_cache_deleted": False,
        "created_utc": utc_now(),
    }
    write_json(output / "cleanup.json", result, exclusive=True)
    return result


def _artifact_inventory(output: Path) -> dict:
    excluded = {"artifact_manifest.json", "completion.json"}
    files = {
        path.relative_to(output).as_posix(): {
            "sha256": file_hash(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in excluded
    }
    return {
        "schema": "research_v2_t03_q_gate_artifact_manifest_v1",
        "status": "completed",
        "files": files,
        "created_utc": utc_now(),
    }


def run_t03(
    authorization_path: Path | str,
    *,
    freeze_path: Path | str = DEFAULT_FREEZE,
) -> dict:
    """Run exact frozen T03 after a separate authorization document exists."""
    if "torch" not in sys.modules:
        raise RuntimeError(
            "preload torch before project/PyArrow modules; use scripts/prepare_q_gate_v2.py run"
        )
    candidate = inspect_t03_candidate(freeze_path)
    authorization = require_run_authorization(authorization_path, candidate)
    _validate_data_authorization(candidate, authorization)
    authorization = {**authorization, "authorization_path": _local(authorization_path).relative_to(ROOT).as_posix()}
    freeze = candidate["freeze"]
    output = _local(freeze["artifacts"]["output"])
    scratch = _local(freeze["artifacts"]["scratch"])
    if output.exists() or scratch.exists():
        raise FileExistsError("T03 attempt path already exists; preserve it and freeze a new attempt")
    if int(os.environ.get("OMP_NUM_THREADS", "2")) > freeze["resources"]["max_cpu_threads"]:
        raise PermissionError("process thread cap exceeds frozen T03 maximum")

    freeze_sha = candidate["freeze_sha256"]
    authorization_file = _local(authorization_path)
    authorization_sha = file_hash(authorization_file)

    def check() -> None:
        if file_hash(candidate["freeze_path"]) != freeze_sha:
            raise ValueError("T03 freeze changed during execution")
        if file_hash(authorization_file) != authorization_sha:
            raise ValueError("T03 authorization changed during execution")

    # First live admission happens before any task directory is created.
    live_resource_snapshot(ROOT, "build_prefix_features", _stage_requests(freeze)["build_prefix_features"])
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    write_json(scratch / "owner.json", {"task_id": TASK_ID, "scratch": str(scratch.resolve())}, exclusive=True)
    write_json(output / "protocol.json", freeze, exclusive=True)
    write_json(output / "authorization.json", authorization, exclusive=True)
    feature_path = scratch / "features.npz"

    reader = None
    with _stage(output, freeze, "build_prefix_features"):
        check()
        reader = _open_reader(candidate, authorization, check)
        try:
            feature_manifest = _write_feature_cache(candidate, reader, feature_path, check)
        finally:
            reader.close()
            reader = None
        write_json(output / "feature_manifest.json", feature_manifest, exclusive=True)

    with _stage(output, freeze, "fit_cross_fitted_gate"):
        check()
        if file_hash(feature_path) != feature_manifest["sha256"]:
            raise ValueError("T03 feature cache changed before fit")
        gate_result = _fit_gate_stage(candidate, feature_path, output)

    with _stage(output, freeze, "downstream_misroute_diagnostic"):
        check()
        reader = _open_reader(candidate, authorization, check)
        try:
            downstream = _downstream_stage(candidate, authorization, reader, output, check)
        finally:
            reader.close()
            reader = None

    with _stage(output, freeze, "seal"):
        check()
        gate = _metric_gate(gate_result["base_oof"], gate_result["meta_gate"], downstream)
        result = {
            "schema": "research_v2_t03_q_gate_result_v1",
            "task_id": TASK_ID,
            "status": "complete",
            "gate": gate,
            "base_oof": {
                key: gate_result["base_oof"][key]
                for key in (
                    "baseline_balanced_accuracy",
                    "candidate_balanced_accuracy",
                    "balanced_accuracy_delta",
                    "baseline_confusion",
                    "candidate_confusion",
                )
            },
            "meta_gate": gate_result["meta_gate"],
            "downstream": downstream,
            "u512_scored": False,
            "screen_read": False,
            "working_result_uses_predicted_q": True,
            "oracle_is_diagnostic_only": True,
            "created_utc": utc_now(),
        }
        write_json(output / "result.json", result, exclusive=True)
        write_json(
            output / "scratch_manifest.json",
            {
                "scratch_root": scratch.relative_to(ROOT).as_posix(),
                "owned_files": [
                    {
                        "path": feature_path.relative_to(ROOT).as_posix(),
                        "sha256": file_hash(feature_path),
                        "bytes": feature_path.stat().st_size,
                        "remaining_consumers": 0,
                    },
                    {
                        "path": (scratch / "owner.json").relative_to(ROOT).as_posix(),
                        "sha256": file_hash(scratch / "owner.json"),
                        "bytes": (scratch / "owner.json").stat().st_size,
                        "remaining_consumers": 0,
                    },
                ],
                "durable_evidence": False,
                "shared_cache": False,
                "cleanup_authorized_by_protocol": True,
            },
            exclusive=True,
        )

    with _stage(output, freeze, "cleanup"):
        check()
        _cleanup_owned_scratch(scratch, _local(freeze["artifacts"]["scratch"]), output)

    manifest = _artifact_inventory(output)
    write_json(output / "artifact_manifest.json", manifest, exclusive=True)
    completion = {
        "schema": "research_v2_t03_q_gate_completion_v1",
        "status": "complete",
        "result_sha256": file_hash(output / "result.json"),
        "artifact_manifest_sha256": file_hash(output / "artifact_manifest.json"),
        "freeze_sha256": freeze_sha,
        "authorization_sha256": authorization_sha,
        "scratch_removed": not scratch.exists(),
        "created_utc": utc_now(),
    }
    write_json(output / "completion.json", completion, exclusive=True)
    return result


def verify_t03_evidence(path: Path | str) -> dict:
    directory = _local(path)
    manifest_path = directory / "artifact_manifest.json"
    completion_path = directory / "completion.json"
    manifest, completion = _json(manifest_path), _json(completion_path)
    if (manifest.get("schema") != "research_v2_t03_q_gate_artifact_manifest_v1"
            or manifest.get("status") != "completed"
            or completion.get("status") != "complete"
            or completion.get("artifact_manifest_sha256") != file_hash(manifest_path)
            or completion.get("result_sha256") != file_hash(directory / "result.json")
            or completion.get("scratch_removed") is not True):
        raise ValueError("invalid T03 completion binding")
    expected = set(manifest.get("files", {})) | {"artifact_manifest.json", "completion.json"}
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    if expected != actual:
        raise ValueError("T03 evidence inventory differs")
    for relative, binding in manifest["files"].items():
        path = directory / relative
        if file_hash(path) != binding.get("sha256") or path.stat().st_size != binding.get("bytes"):
            raise ValueError(f"T03 evidence file changed: {relative}")
    return {
        "status": "complete",
        "files": len(actual),
        "result": _json(directory / "result.json"),
    }

