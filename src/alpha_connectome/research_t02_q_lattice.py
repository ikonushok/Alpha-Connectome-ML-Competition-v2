"""Frozen T02 q-lattice post-processing of existing A16 predictions.

Static inspection and synthetic transforms never resolve the external dataset.
Meta selection and U512 evaluation are separate fail-closed stages.  Evaluation
also requires a post-selection freeze so that U512 cannot choose ``alpha``.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import (MOMENT_NAMES, bootstrap_scores, canonical_hash, file_hash,
                       utc_now, write_json)
from .research_scale import Q_VALUES, ScaleGate


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T02"
CONFIG = ROOT / "configs/research_v2_t02_q_lattice_v1.toml"
DEFAULT_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.freeze.json"
OUTPUT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1"

SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
SPLIT = SCALE_RUN / "split.json"
LABELS = SCALE_RUN / "scale_labels.json"
GATE_MODEL = SCALE_RUN / "gate/model.npz"
GATE_PROTOCOL = SCALE_RUN / "gate/protocol.json"
GATE_RESULT = SCALE_RUN / "gate/result.json"
GATE_REVIEW = SCALE_RUN / "gate/review.json"
META_ROUTE_MANIFEST = SCALE_RUN / "base_meta/meta_predictions/manifest.json"
META_ROUTE_ROOT = META_ROUTE_MANIFEST.parent

A16_ROOT = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16"
META_PREDICTIONS = A16_ROOT / "meta/predictions.npy"
META_METRICS = A16_ROOT / "meta/metrics.json"
META_LEADER = A16_ROOT / "meta/leader.json"
U512_PREDICTIONS = A16_ROOT / "u512/predictions.npy"
U512_METRICS = A16_ROOT / "u512/metrics.json"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"

ALPHA_GRID = np.asarray([0.25, 0.50, 0.75], dtype=np.float32)
ORACLE_GAP_THRESHOLD = 0.001
EXPECTED_CONTROL = {
    "name": "A16-ENS: A14 + A11L-LIN",
    "membership_sha256": "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d",
    "wp_t0": 0.42192935003564674,
    "wp_t1": 0.4379693664127852,
    "wp": 0.429949358224216,
    "processed_rows": 10_240_000,
    "scored_rows": 10_189_312,
}
STAGE_REQUESTS = {
    "selection": {"cpu_threads": 1, "ram_bytes": 2 * 1024**3, "disk_bytes": 64 * 1024**2},
    "evaluation": {"cpu_threads": 1, "ram_bytes": 2 * 1024**3, "disk_bytes": 64 * 1024**2},
    "seal": {"cpu_threads": 1, "ram_bytes": 1024**3, "disk_bytes": 16 * 1024**2},
}


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _metric_moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def _validate_prediction(prediction: np.ndarray) -> np.ndarray:
    value = np.asarray(prediction)
    if (value.dtype != np.float32 or value.ndim != 2 or value.shape[1] != 2
            or not np.isfinite(value).all()):
        raise ValueError("prediction must be finite float32 [rows,2]")
    if np.any((value < np.float32(-2.0)) | (value > np.float32(2.0))):
        raise ValueError("frozen A16 raw prediction must already be inside [-2,2]")
    return value


def snap_to_lattice(prediction: np.ndarray, route: int) -> np.ndarray:
    """Hard snap using the frozen float64 q and NumPy ties-to-even rounding."""
    value = _validate_prediction(prediction)
    if not isinstance(route, (int, np.integer)) or int(route) not in range(len(Q_VALUES)):
        raise ValueError("route must encode q1..q4 as 0..3")
    q = Q_VALUES[int(route)]
    snapped = q * np.rint(value.astype(np.float64) / q)
    return np.clip(snapped, -2.0, 2.0).astype(np.float32)


def shrink_to_lattice(prediction: np.ndarray, snapped: np.ndarray, alpha: float) -> np.ndarray:
    """Convex float32 shrink from raw prediction to its already-clipped snap."""
    raw = _validate_prediction(prediction)
    grid = _validate_prediction(snapped)
    if grid.shape != raw.shape:
        raise ValueError("raw and snapped predictions must align")
    coefficient = np.float32(alpha)
    if not np.isfinite(coefficient) or not np.any(ALPHA_GRID == coefficient):
        raise ValueError("alpha must be one of the frozen T02 grid values")
    result = ((np.float32(1.0) - coefficient) * raw + coefficient * grid).astype(np.float32)
    return np.clip(result, -2.0, 2.0).astype(np.float32, copy=False)


def lattice_variants(prediction: np.ndarray, predicted_route: int, true_route: int,
                     alphas: Sequence[float] = ALPHA_GRID) -> dict[str, np.ndarray]:
    """Return all selection variants; oracle values never influence selection."""
    raw = _validate_prediction(prediction)
    predicted = snap_to_lattice(raw, predicted_route)
    oracle = snap_to_lattice(raw, true_route)
    result = {"raw": raw, "predicted_hard": predicted, "oracle_hard": oracle}
    for alpha in alphas:
        value = np.float32(alpha)
        suffix = f"{int(round(float(value) * 100)):03d}"
        result[f"predicted_shrink_{suffix}"] = shrink_to_lattice(raw, predicted, value)
        result[f"oracle_shrink_{suffix}"] = shrink_to_lattice(raw, oracle, value)
    return result


def choose_alpha(metrics: Mapping[str, Mapping]) -> float:
    """Choose maximum predicted-q mean WP; exact ties keep the smaller alpha."""
    ranked = []
    for alpha in ALPHA_GRID:
        suffix = f"{int(round(float(alpha) * 100)):03d}"
        name = f"predicted_shrink_{suffix}"
        metric = metrics.get(name)
        if not isinstance(metric, Mapping) or not np.isfinite(metric.get("wp", np.nan)):
            raise ValueError(f"missing finite selection metric for {name}")
        ranked.append((-float(metric["wp"]), float(alpha)))
    return min(ranked)[1]


def clipping_diagnostic(prediction: np.ndarray, route: int) -> dict:
    """Count source edges, pre-clip snap overflow and values changed by snapping."""
    raw = _validate_prediction(prediction)
    if not isinstance(route, (int, np.integer)) or int(route) not in range(len(Q_VALUES)):
        raise ValueError("route must encode q1..q4 as 0..3")
    q = Q_VALUES[int(route)]
    preclip = q * np.rint(raw.astype(np.float64) / q)
    snapped = np.clip(preclip, -2.0, 2.0).astype(np.float32)
    return {
        "values": int(raw.size),
        "raw_at_lower_edge": int(np.count_nonzero(raw == np.float32(-2.0))),
        "raw_at_upper_edge": int(np.count_nonzero(raw == np.float32(2.0))),
        "snap_preclip_below": int(np.count_nonzero(preclip < -2.0)),
        "snap_preclip_above": int(np.count_nonzero(preclip > 2.0)),
        "snapped_at_lower_edge": int(np.count_nonzero(snapped == np.float32(-2.0))),
        "snapped_at_upper_edge": int(np.count_nonzero(snapped == np.float32(2.0))),
        "changed": int(np.count_nonzero(snapped != raw)),
    }


def _merge_counts(total: dict, value: Mapping) -> None:
    for key, count in value.items():
        total[key] = int(total.get(key, 0)) + int(count)


class VariantAccumulator:
    """Pooled canonical metrics plus per-sequence sufficient moments."""
    def __init__(self, names: Sequence[str], sequence_count: int):
        self.names = tuple(names)
        if not self.names or len(self.names) != len(set(self.names)) or sequence_count <= 0:
            raise ValueError("invalid variant accumulator")
        self.totals = {name: GlobalWeightedPearson() for name in self.names}
        self.moments = {
            name: np.empty((sequence_count, len(MOMENT_NAMES), 2), dtype=np.float64)
            for name in self.names
        }
        self.rows = np.empty(sequence_count, dtype=np.int64)

    def update(self, index: int, targets: np.ndarray, mask: np.ndarray,
               predictions: Mapping[str, np.ndarray]) -> None:
        if set(predictions) != set(self.names):
            raise ValueError("variant set changed during scoring")
        row_count = None
        for name in self.names:
            one = GlobalWeightedPearson()
            one.update(targets, predictions[name], mask)
            self.totals[name].update(targets, predictions[name], mask)
            self.moments[name][index] = _metric_moments(one)
            row_count = one.rows if row_count is None else row_count
            if one.rows != row_count:
                raise ValueError("variant masks differ")
        self.rows[index] = int(row_count)

    def metrics(self) -> dict[str, dict]:
        return {name: metric.result() for name, metric in self.totals.items()}


def paired_interval(candidate: np.ndarray, control: np.ndarray) -> dict:
    """Deterministic whole-sequence paired bootstrap from sufficient moments."""
    candidate = np.asarray(candidate, np.float64)
    control = np.asarray(control, np.float64)
    if candidate.shape != control.shape or candidate.ndim != 3 or candidate.shape[1:] != (6, 2):
        raise ValueError("paired moments must align as [sequences,6,2]")
    indices = np.random.default_rng(17).integers(
        0, len(candidate), size=(1000, len(candidate))
    )
    difference = bootstrap_scores(candidate, indices) - bootstrap_scores(control, indices)
    target_ci = np.quantile(difference, [0.025, 0.975], axis=0)
    mean_ci = np.quantile(difference.mean(axis=1), [0.025, 0.975])
    return {
        "paired_sequences": len(candidate),
        "repetitions": 1000,
        "seed": 17,
        "ci95_delta_t0": target_ci[:, 0].tolist(),
        "ci95_delta_t1": target_ci[:, 1].tolist(),
        "ci95_delta_mean": mean_ci.tolist(),
        "interpretation": "exploratory paired whole-sequence interval; reused development cohorts",
    }


def _load_gate() -> ScaleGate:
    with np.load(GATE_MODEL, allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "scale", "coefficients", "intercept"}:
            raise ValueError("unexpected current q-gate artifact")
        return ScaleGate(*(arrays[name].copy() for name in
                           ("mean", "scale", "coefficients", "intercept")))


def _current_control_check() -> dict:
    metrics = _json(U512_METRICS)
    for name in ("wp_t0", "wp_t1", "wp"):
        if abs(float(metrics.get(name, np.nan)) - EXPECTED_CONTROL[name]) > 1e-15:
            raise ValueError("A16 control metric changed")
    if (metrics.get("membership_sha256") != EXPECTED_CONTROL["membership_sha256"]
            or metrics.get("rows") != EXPECTED_CONTROL["scored_rows"]):
        raise ValueError("A16 control comparison binding changed")
    table = (ROOT / "docs/model_results.md").read_text(encoding="utf-8-sig")
    zero_rows = [line for line in table.splitlines()
                 if line.startswith("| [") and "**0,000000**" in line]
    if len(zero_rows) != 1 or "A16-ENS: A14 + A11L-LIN" not in zero_rows[0]:
        raise ValueError("docs/model_results.md current control is no longer A16")
    report = (ROOT / "docs/research_report_v2.md").read_text(encoding="utf-8-sig")
    if ("**Control:** `A16-ENS: A14 + A11L-LIN`" not in report
            or "| CONTROL | A16-ENS: A14 + A11L-LIN" not in report):
        raise ValueError("research_report_v2 control differs from current A16 binding")
    return {**EXPECTED_CONTROL, "metrics_sha256": file_hash(U512_METRICS),
            "predictions_sha256": metrics["predictions_sha256"]}


def inspect_t02_candidate(freeze_path: Path | str = DEFAULT_FREEZE,
                          *, require_unused_output: bool = True) -> dict:
    """Verify static T02 bindings without resolving or opening external data."""
    from .research_scale_experiment import inspect_candidate as inspect_base

    freeze_path = _local(freeze_path)
    freeze = _json(freeze_path)
    if (freeze.get("schema") != "research_v2_t02_q_lattice_freeze_v1"
            or freeze.get("task_id") != TASK_ID
            or freeze.get("status") != "frozen_candidate_pending_user_authorization"):
        raise ValueError("unexpected T02 freeze")
    permissions = freeze.get("permissions", {})
    if any(permissions.get(name) is not False for name in
           ("run_permission", "data_access_permission", "meta_scoring_permission",
            "u512_scoring_permission", "screen_permission", "submission_permission")):
        raise ValueError("T02 freeze cannot grant execution permission")
    for relative, digest in freeze["source_files_sha256"].items():
        if file_hash(_local(relative)) != digest:
            raise ValueError(f"T02 frozen source changed: {relative}")
    control = _current_control_check()
    if control["metrics_sha256"] != freeze["comparison_binding"]["control_metrics_sha256"]:
        raise ValueError("frozen A16 control artifact changed")

    base = inspect_base()
    split = _json(SPLIT)
    meta = split["memberships"]["meta"]
    u512 = _json(U512_CONFIG)["ordered_seq_ix"]
    manifest = _json(META_ROUTE_MANIFEST)
    if (len(meta) != 2048 or len(u512) != 512 or set(meta) & set(u512)
            or canonical_hash(meta) != freeze["memberships"]["selection_sha256"]
            or canonical_hash(u512) != freeze["memberships"]["evaluation_sha256"]
            or manifest.get("seq_ix") != meta
            or not set(map(str, meta + u512)) <= set(base["labels"])):
        raise ValueError("T02 selection/evaluation membership changed")
    static_bindings = {
        SPLIT: freeze["memberships"]["selection"]["source_file_sha256"],
        U512_CONFIG: freeze["memberships"]["evaluation"]["source_file_sha256"],
        LABELS: freeze["routing"]["labels_sha256"],
        GATE_PROTOCOL: freeze["routing"]["gate_protocol_sha256"],
        GATE_RESULT: freeze["routing"]["gate_result_sha256"],
        GATE_REVIEW: freeze["routing"]["gate_review_sha256"],
        META_METRICS: freeze["predictions"]["selection_metrics_sha256"],
        META_LEADER: freeze["predictions"]["selection_leader_sha256"],
    }
    for path, digest in static_bindings.items():
        if file_hash(path) != digest:
            raise ValueError(f"T02 frozen artifact changed: {path}")

    expected_arrays = (
        (META_PREDICTIONS, (2048, SEQUENCE_LENGTH, 2), freeze["predictions"]["selection_sha256"]),
        (U512_PREDICTIONS, (512, SEQUENCE_LENGTH, 2), freeze["predictions"]["evaluation_sha256"]),
    )
    for path, shape, digest in expected_arrays:
        if file_hash(path) != digest:
            raise ValueError(f"T02 source predictions changed: {path}")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if value.shape != shape or value.dtype != np.float32:
                raise ValueError(f"invalid T02 source predictions: {path}")
        finally:
            value._mmap.close()
    if (file_hash(META_ROUTE_MANIFEST) != freeze["routing"]["meta_manifest_sha256"]
            or file_hash(GATE_MODEL) != freeze["routing"]["gate_model_sha256"]):
        raise ValueError("T02 predicted-q binding changed")
    if ALPHA_GRID.tolist() != freeze["recipe"]["alpha_grid"]:
        raise ValueError("T02 alpha family differs from implementation")
    if require_unused_output and OUTPUT.exists():
        raise FileExistsError("T02 output path is no longer unused")
    return {
        "freeze": freeze,
        "freeze_path": freeze_path,
        "freeze_sha256": file_hash(freeze_path),
        "base": base,
        "selection_seq_ix": meta,
        "evaluation_seq_ix": u512,
        "route_manifest": manifest,
        "control": control,
        "run_permission": False,
        "external_data_read": False,
    }


def _get_system_times() -> tuple[int, int, int]:
    class FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]
    idle, kernel, user = FileTime(), FileTime(), FileTime()
    if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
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


def live_resource_snapshot(stage: str, request: Mapping) -> dict:
    """Read-only work-conserving preflight with the delegated T02 caps."""
    from .research_scale_resources import windows_health_snapshot

    cpu_threads = request.get("cpu_threads")
    ram_bytes = request.get("ram_bytes")
    disk_bytes = request.get("disk_bytes")
    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 4:
        raise ValueError("T02 stage CPU request exceeds four threads")
    if type(ram_bytes) is not int or not 0 < ram_bytes <= 8 * 1024**3:
        raise ValueError("T02 stage RAM request exceeds 8 GiB")
    if type(disk_bytes) is not int or disk_bytes < 0:
        raise ValueError("invalid T02 disk request")
    snapshot = windows_health_snapshot(ROOT)
    if snapshot["ram_available_bytes"] < ram_bytes or snapshot["disk_free_bytes"] < disk_bytes:
        raise RuntimeError("current T02 stage resources unavailable")
    return {
        **snapshot,
        "stage": stage,
        "cpu_load_percent": _cpu_load_percent(),
        "logical_cpu": os.cpu_count(),
        "request": dict(request),
        "gpu_requested": False,
        "foreign_processes_policy": "telemetry_only",
        "captured_utc": utc_now(),
    }


def require_selection_authorization(path: Path | str, candidate: Mapping) -> dict:
    authorization = _json(_local(path))
    required_true = (
        "split_accepted", "recipe_accepted", "budget_accepted", "run_permission",
        "data_access_permission", "meta_scoring_permission",
    )
    if (authorization.get("schema") != "research_v2_t02_selection_authorization_v1"
            or authorization.get("task_id") != TASK_ID
            or authorization.get("freeze_sha256") != candidate["freeze_sha256"]
            or any(authorization.get(name) is not True for name in required_true)
            or authorization.get("u512_scoring_permission") is not False
            or authorization.get("screen_permission") is not False
            or authorization.get("submission_permission") is not False
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()
            or authorization.get("source_binding") != candidate["freeze"]["data_binding"]["source_binding"]
            or authorization.get("path_config_sha256")
            != candidate["freeze"]["data_binding"]["path_config_sha256"]):
        raise PermissionError("exact T02 Meta selection authorization required")
    return authorization


def _open_reader(candidate: Mapping, authorization: Mapping, *, evaluation: bool):
    from .research_scale_compare import ExactReader

    evaluation_ids = candidate["evaluation_seq_ix"] if evaluation else []
    protocol = {
        "source_binding": authorization["source_binding"],
        "evaluation": {"seq_ix": evaluation_ids},
    }
    return ExactReader(protocol, candidate["selection_seq_ix"])


def _write_variant_evidence(directory: Path, seq_ix: Sequence[int],
                            accumulator: VariantAccumulator, metrics: Mapping) -> dict:
    result = {}
    for name in accumulator.names:
        variant = directory / "variants" / name
        variant.mkdir(parents=True, exist_ok=False)
        moment_path = variant / "moments.npz"
        np.savez(moment_path, seq_ix=np.asarray(seq_ix, np.int64),
                 moments=accumulator.moments[name], rows=accumulator.rows,
                 names=np.asarray(MOMENT_NAMES))
        value = {**metrics[name], "sequence_count": len(seq_ix),
                 "membership_sha256": canonical_hash(list(seq_ix)),
                 "moments_sha256": file_hash(moment_path)}
        write_json(variant / "metrics.json", value, exclusive=True)
        result[name] = {**value, "metrics_sha256": file_hash(variant / "metrics.json")}
    return result


def _route_and_clip_diagnostics() -> dict:
    return {
        "confusion_true_rows_predicted_columns": np.zeros((4, 4), np.int64),
        "misroute_seq_ix": [],
        "predicted_q_clipping": {},
        "oracle_q_clipping": {},
    }


def _update_route_diagnostics(diagnostics: dict, seq: int, predicted_route: int,
                              true_route: int, prediction: np.ndarray) -> None:
    diagnostics["confusion_true_rows_predicted_columns"][true_route, predicted_route] += 1
    if predicted_route != true_route:
        diagnostics["misroute_seq_ix"].append(int(seq))
    _merge_counts(diagnostics["predicted_q_clipping"],
                  clipping_diagnostic(prediction, predicted_route))
    _merge_counts(diagnostics["oracle_q_clipping"],
                  clipping_diagnostic(prediction, true_route))


def _finalize_diagnostics(diagnostics: dict) -> dict:
    value = dict(diagnostics)
    value["confusion_true_rows_predicted_columns"] = diagnostics[
        "confusion_true_rows_predicted_columns"
    ].tolist()
    value["misroute_count"] = len(diagnostics["misroute_seq_ix"])
    value["predicted_q_accuracy"] = float(
        np.trace(diagnostics["confusion_true_rows_predicted_columns"])
        / np.sum(diagnostics["confusion_true_rows_predicted_columns"])
    )
    return value


def _check_raw_replay(actual: Mapping, expected_path: Path) -> None:
    expected = _json(expected_path)
    for key in ("wp_t0", "wp_t1", "wp"):
        if abs(float(actual[key]) - float(expected[key])) > 5e-12:
            raise ValueError(f"T02 raw replay differs from frozen A16 {expected_path.parent.name}")
    if actual["rows"] != expected["rows"]:
        raise ValueError("T02 raw replay scored-row count differs")


def _ledger(event: str, **details) -> None:
    record = {"event": event, "created_utc": utc_now(), **details}
    with (OUTPUT / "ledger.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def run_selection(authorization_path: Path | str,
                  *, freeze_path: Path | str = DEFAULT_FREEZE) -> dict:
    """Score Meta2048 and freeze one alpha; never opens or scores U512."""
    candidate = inspect_t02_candidate(freeze_path, require_unused_output=True)
    authorization = require_selection_authorization(authorization_path, candidate)
    preflight = live_resource_snapshot("selection", STAGE_REQUESTS["selection"])
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "protocol.json", {
        "schema": "research_v2_t02_evidence_v1",
        "task_id": TASK_ID,
        "status": "selection_running",
        "freeze_sha256": candidate["freeze_sha256"],
        "selection_authorization_sha256": file_hash(_local(authorization_path)),
        "selection_membership_sha256": candidate["freeze"]["memberships"]["selection_sha256"],
        "evaluation_membership_sha256": candidate["freeze"]["memberships"]["evaluation_sha256"],
        "u512_open": False,
        "created_utc": utc_now(),
    }, exclusive=True)
    (OUTPUT / "ledger.jsonl").write_text("", encoding="utf-8", newline="\n")
    write_json(OUTPUT / "selection_preflight.json", preflight, exclusive=True)
    _ledger("stage_started", stage="selection", gpu_requested=False)

    seq_ix = candidate["selection_seq_ix"]
    variants = lattice_variants(np.zeros((1, 2), np.float32), 0, 0).keys()
    accumulator = VariantAccumulator(tuple(variants), len(seq_ix))
    diagnostics = _route_and_clip_diagnostics()
    gate = candidate["base"]["gate"]
    labels = candidate["base"]["labels"]
    manifest = candidate["route_manifest"]
    selection_dir = OUTPUT / "selection"
    selection_dir.mkdir(exist_ok=False)
    predictions = None
    reader = None
    try:
        predictions = np.load(META_PREDICTIONS, mmap_mode="r", allow_pickle=False)
        reader = _open_reader(candidate, authorization, evaluation=False)
        for index, seq in enumerate(seq_ix):
            raw, target, mask = reader(int(seq))
            route_path = META_ROUTE_ROOT / f"{index}.npz"
            if file_hash(route_path) != manifest["files_sha256"][route_path.name]:
                raise ValueError("saved Meta route file changed")
            with np.load(route_path, allow_pickle=False) as route_file:
                if set(route_file.files) != {"seq_ix", "route", "global_prediction", "specialist"}:
                    raise ValueError("unexpected saved Meta route payload")
                if int(route_file["seq_ix"]) != seq:
                    raise ValueError("saved Meta route order changed")
                predicted_route = int(route_file["route"])
            if predicted_route != gate.route(raw):
                raise ValueError("saved Meta route differs from frozen causal gate")
            true_route = int(labels[str(seq)])
            source = np.asarray(predictions[index])
            values = lattice_variants(source, predicted_route, true_route)
            accumulator.update(index, target, mask, values)
            _update_route_diagnostics(
                diagnostics, int(seq), predicted_route, true_route, source
            )
        metrics = accumulator.metrics()
        _check_raw_replay(metrics["raw"], META_METRICS)
        selected_alpha = choose_alpha(metrics)
        selected_suffix = f"{int(round(selected_alpha * 100)):03d}"

        # The data stage owns no future-stage reservation. Close the reader and
        # memmap before the independent lightweight sealing preflight.
        reader.close()
        reader = None
        predictions._mmap.close()
        predictions = None
        _ledger("stage_completed", stage="selection_scoring",
                selected_alpha=selected_alpha, u512_scored=False)
        seal_preflight = live_resource_snapshot("seal", STAGE_REQUESTS["seal"])
        write_json(selection_dir / "seal_preflight.json", seal_preflight, exclusive=True)
        _ledger("stage_started", stage="selection_seal", gpu_requested=False)

        evidence = _write_variant_evidence(selection_dir, seq_ix, accumulator, metrics)
        comparisons = {}
        for name in ("predicted_hard", f"predicted_shrink_{selected_suffix}",
                     "oracle_hard", f"oracle_shrink_{selected_suffix}"):
            comparisons[name] = paired_interval(
                accumulator.moments[name], accumulator.moments["raw"]
            )
        result = {
            "schema": "research_v2_t02_selection_result_v1",
            "status": "selected",
            "selection_membership": "exact ordered Meta2048",
            "membership_sha256": canonical_hash(seq_ix),
            "raw_control_replayed": True,
            "alpha_grid": ALPHA_GRID.tolist(),
            "selected_alpha": selected_alpha,
            "selection_rule": "maximum predicted-q pooled mean WP; tie smaller alpha",
            "oracle_influenced_selection": False,
            "metrics": evidence,
            "delta_to_raw": {
                name: {key: metrics[name][key] - metrics["raw"][key]
                       for key in ("wp_t0", "wp_t1", "wp")}
                for name in metrics if name != "raw"
            },
            "paired_to_raw": comparisons,
            "diagnostics": _finalize_diagnostics(diagnostics),
            "u512_read": False,
            "u512_scored": False,
            "created_utc": utc_now(),
        }
        write_json(selection_dir / "result.json", result, exclusive=True)
        complete = {
            "status": "complete",
            "selected_alpha": selected_alpha,
            "result_sha256": file_hash(selection_dir / "result.json"),
            "selection_preflight_sha256": file_hash(OUTPUT / "selection_preflight.json"),
            "seal_preflight_sha256": file_hash(selection_dir / "seal_preflight.json"),
            "u512_scored": False,
            "created_utc": utc_now(),
        }
        write_json(selection_dir / "complete.json", complete, exclusive=True)
        _ledger("stage_completed", stage="selection_seal", **complete)
        return complete
    except BaseException as error:
        write_json(OUTPUT / "selection_failure.json", {
            "status": "failed_technical",
            "error_type": type(error).__name__,
            "error": str(error),
            "u512_scored": False,
            "created_utc": utc_now(),
        }, exclusive=True)
        _ledger("stage_failed", stage="selection", error_type=type(error).__name__)
        raise
    finally:
        if reader is not None:
            reader.close()
        if predictions is not None:
            predictions._mmap.close()


def build_evaluation_freeze(freeze_path: Path | str = DEFAULT_FREEZE) -> dict:
    """Return, but do not write, the exact post-selection U512 freeze candidate."""
    candidate = inspect_t02_candidate(freeze_path, require_unused_output=False)
    verified_selection = verify_selection_evidence(freeze_path)
    selection_path = OUTPUT / "selection/result.json"
    complete_path = OUTPUT / "selection/complete.json"
    if not selection_path.is_file() or not complete_path.is_file():
        raise FileNotFoundError("completed T02 selection evidence required")
    selection = _json(selection_path)
    complete = _json(complete_path)
    if (selection.get("status") != "selected" or complete.get("status") != "complete"
            or complete.get("result_sha256") != file_hash(selection_path)
            or selection.get("u512_scored") is not False
            or selection.get("selected_alpha") not in ALPHA_GRID.tolist()
            or selection.get("selected_alpha") != verified_selection["selected_alpha"]):
        raise ValueError("invalid T02 selection evidence")
    return {
        "schema": "research_v2_t02_evaluation_freeze_v1",
        "task_id": TASK_ID,
        "status": "frozen_u512_pending_user_authorization",
        "base_freeze_path": _local(freeze_path).relative_to(ROOT).as_posix(),
        "base_freeze_sha256": candidate["freeze_sha256"],
        "selection_result_path": selection_path.relative_to(ROOT).as_posix(),
        "selection_result_sha256": file_hash(selection_path),
        "selected_alpha": selection["selected_alpha"],
        "evaluation_seq_ix": candidate["evaluation_seq_ix"],
        "evaluation_membership_sha256": candidate["freeze"]["memberships"]["evaluation_sha256"],
        "control": candidate["control"],
        "recipe": {
            "working_variants": ["raw", "predicted_hard", "predicted_selected_shrink"],
            "oracle_variants": ["oracle_hard", "oracle_selected_shrink"],
            "oracle_selects_nothing": True,
            "scorer": "src/alpha_connectome/metric.py GlobalWeightedPearson",
            "paired_interval": "1000 whole-sequence bootstrap replicates, seed17",
        },
        "resources": {"stages": {"evaluation": STAGE_REQUESTS["evaluation"],
                                   "seal": STAGE_REQUESTS["seal"]},
                      "cpu_threads_cap": 4, "ram_bytes_cap": 8 * 1024**3,
                      "gpu_requested": False},
        "permissions": {"run_permission": False, "data_access_permission": False,
                        "u512_scoring_permission": False, "screen_permission": False,
                        "submission_permission": False},
        "created_utc": utc_now(),
    }


def inspect_evaluation_freeze(path: Path | str, *, require_unused_output: bool = True) -> dict:
    freeze_path = _local(path)
    value = _json(freeze_path)
    if (value.get("schema") != "research_v2_t02_evaluation_freeze_v1"
            or value.get("status") != "frozen_u512_pending_user_authorization"
            or value.get("task_id") != TASK_ID):
        raise ValueError("unexpected T02 evaluation freeze")
    expected = build_evaluation_freeze(value["base_freeze_path"])
    stable = {key: item for key, item in value.items() if key != "created_utc"}
    expected_stable = {key: item for key, item in expected.items() if key != "created_utc"}
    if stable != expected_stable:
        raise ValueError("T02 evaluation freeze differs from sealed selection")
    if require_unused_output and (OUTPUT / "evaluation").exists():
        raise FileExistsError("T02 U512 evaluation path is no longer unused")
    return {"value": value, "path": freeze_path, "sha256": file_hash(freeze_path),
            "base": inspect_t02_candidate(value["base_freeze_path"], require_unused_output=False)}


def require_evaluation_authorization(path: Path | str, candidate: Mapping) -> dict:
    authorization = _json(_local(path))
    required_true = ("split_accepted", "recipe_accepted", "budget_accepted", "run_permission",
                     "data_access_permission", "u512_scoring_permission")
    if (authorization.get("schema") != "research_v2_t02_evaluation_authorization_v1"
            or authorization.get("task_id") != TASK_ID
            or authorization.get("evaluation_freeze_sha256") != candidate["sha256"]
            or any(authorization.get(name) is not True for name in required_true)
            or authorization.get("screen_permission") is not False
            or authorization.get("submission_permission") is not False
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()
            or authorization.get("source_binding")
            != candidate["base"]["freeze"]["data_binding"]["source_binding"]
            or authorization.get("path_config_sha256")
            != candidate["base"]["freeze"]["data_binding"]["path_config_sha256"]):
        raise PermissionError("exact T02 U512 evaluation authorization required")
    return authorization


def run_evaluation(authorization_path: Path | str, evaluation_freeze_path: Path | str) -> dict:
    """Evaluate only the already-selected alpha on exact ordered U512."""
    candidate = inspect_evaluation_freeze(evaluation_freeze_path)
    authorization = require_evaluation_authorization(authorization_path, candidate)
    preflight = live_resource_snapshot("evaluation", STAGE_REQUESTS["evaluation"])
    evaluation_dir = OUTPUT / "evaluation"
    evaluation_dir.mkdir(exist_ok=False)
    write_json(evaluation_dir / "preflight.json", preflight, exclusive=True)
    _ledger("stage_started", stage="evaluation", gpu_requested=False,
            selected_alpha=candidate["value"]["selected_alpha"])

    base = candidate["base"]
    seq_ix = base["evaluation_seq_ix"]
    selected_alpha = float(candidate["value"]["selected_alpha"])
    selected_suffix = f"{int(round(selected_alpha * 100)):03d}"
    names = ("raw", "predicted_hard", f"predicted_shrink_{selected_suffix}",
             "oracle_hard", f"oracle_shrink_{selected_suffix}")
    accumulator = VariantAccumulator(names, len(seq_ix))
    diagnostics = _route_and_clip_diagnostics()
    gate = base["base"]["gate"]
    labels = base["base"]["labels"]
    predictions = None
    reader = None
    try:
        predictions = np.load(U512_PREDICTIONS, mmap_mode="r", allow_pickle=False)
        reader = _open_reader(base, authorization, evaluation=True)
        for index, seq in enumerate(seq_ix):
            raw, target, mask = reader(int(seq))
            predicted_route = gate.route(raw)
            true_route = int(labels[str(seq)])
            source = np.asarray(predictions[index])
            all_values = lattice_variants(
                source, predicted_route, true_route, (selected_alpha,)
            )
            values = {name: all_values[name] for name in names}
            accumulator.update(index, target, mask, values)
            _update_route_diagnostics(
                diagnostics, int(seq), predicted_route, true_route, source
            )
        metrics = accumulator.metrics()
        _check_raw_replay(metrics["raw"], U512_METRICS)

        reader.close()
        reader = None
        predictions._mmap.close()
        predictions = None
        _ledger("stage_completed", stage="evaluation_scoring",
                selected_alpha=selected_alpha)
        seal_preflight = live_resource_snapshot("seal", STAGE_REQUESTS["seal"])
        write_json(evaluation_dir / "seal_preflight.json", seal_preflight, exclusive=True)
        _ledger("stage_started", stage="evaluation_seal", gpu_requested=False)

        evidence = _write_variant_evidence(evaluation_dir, seq_ix, accumulator, metrics)
        comparisons = {
            name: paired_interval(accumulator.moments[name], accumulator.moments["raw"])
            for name in names if name != "raw"
        }
        delta = {
            name: {key: metrics[name][key] - metrics["raw"][key]
                   for key in ("wp_t0", "wp_t1", "wp")}
            for name in names if name != "raw"
        }
        predicted_names = ("predicted_hard", f"predicted_shrink_{selected_suffix}")
        oracle_pairs = {
            "hard": ("predicted_hard", "oracle_hard"),
            "selected_shrink": (f"predicted_shrink_{selected_suffix}",
                                f"oracle_shrink_{selected_suffix}"),
        }
        oracle_gaps = {
            label: {key: metrics[oracle][key] - metrics[predicted][key]
                    for key in ("wp_t0", "wp_t1", "wp")}
            for label, (predicted, oracle) in oracle_pairs.items()
        }
        positive = [name for name in predicted_names if delta[name]["wp"] > 0]
        gate_limited = [label for label, (predicted, oracle) in oracle_pairs.items()
                        if (oracle_gaps[label]["wp"] >= ORACLE_GAP_THRESHOLD
                            and metrics[oracle]["wp"] > metrics["raw"]["wp"])]
        result = {
            "schema": "research_v2_t02_evaluation_result_v1",
            "status": "complete",
            "development_reused": True,
            "independent_holdout_claim": False,
            "membership_sha256": canonical_hash(seq_ix),
            "selected_alpha": selected_alpha,
            "raw_control_replayed": True,
            "predicted_q_metrics": {name: evidence[name] for name in predicted_names},
            "oracle_q_diagnostic_metrics": {
                name: evidence[name] for name in names if name.startswith("oracle_")
            },
            "raw_metric": evidence["raw"],
            "delta_to_raw": delta,
            "paired_to_raw": comparisons,
            "oracle_minus_predicted": oracle_gaps,
            "diagnostics": _finalize_diagnostics(diagnostics),
            "gate": {
                "positive_matched_predicted_variants": positive,
                "oracle_gap_threshold_wp": ORACLE_GAP_THRESHOLD,
                "gate_limited_variants": gate_limited,
                "escalate_to_t04": bool(positive or gate_limited),
            },
            "screen_read": False,
            "created_utc": utc_now(),
        }
        write_json(evaluation_dir / "result.json", result, exclusive=True)
        complete = {"status": "complete",
                    "result_sha256": file_hash(evaluation_dir / "result.json"),
                    "evaluation_preflight_sha256": file_hash(evaluation_dir / "preflight.json"),
                    "seal_preflight_sha256": file_hash(evaluation_dir / "seal_preflight.json"),
                    "created_utc": utc_now()}
        write_json(evaluation_dir / "complete.json", complete, exclusive=True)
        _ledger("stage_completed", stage="evaluation_seal", **complete)
        return complete
    except BaseException as error:
        write_json(evaluation_dir / "failure.json", {
            "status": "failed_technical", "error_type": type(error).__name__,
            "error": str(error), "created_utc": utc_now(),
        }, exclusive=True)
        _ledger("stage_failed", stage="evaluation", error_type=type(error).__name__)
        raise
    finally:
        if reader is not None:
            reader.close()
        if predictions is not None:
            predictions._mmap.close()


def verify_selection_evidence(freeze_path: Path | str = DEFAULT_FREEZE) -> dict:
    candidate = inspect_t02_candidate(freeze_path, require_unused_output=False)
    complete_path = OUTPUT / "selection/complete.json"
    result_path = OUTPUT / "selection/result.json"
    if not complete_path.is_file() or not result_path.is_file():
        raise FileNotFoundError("T02 selection evidence is incomplete")
    complete, result = _json(complete_path), _json(result_path)
    if (complete.get("result_sha256") != file_hash(result_path)
            or result.get("membership_sha256")
            != candidate["freeze"]["memberships"]["selection_sha256"]
            or result.get("u512_scored") is not False
            or result.get("oracle_influenced_selection") is not False
            or result.get("selected_alpha") != choose_alpha(result["metrics"])):
        raise ValueError("T02 selection evidence binding failed")
    for name, metric in result["metrics"].items():
        directory = OUTPUT / "selection/variants" / name
        if (file_hash(directory / "metrics.json") != metric["metrics_sha256"]
                or file_hash(directory / "moments.npz") != metric["moments_sha256"]):
            raise ValueError(f"T02 selection variant evidence changed: {name}")
    return {"status": "selection_evidence_pass", "selected_alpha": result["selected_alpha"],
            "result_sha256": file_hash(result_path), "u512_scored": False}


def verify_evaluation_evidence(evaluation_freeze_path: Path | str) -> dict:
    candidate = inspect_evaluation_freeze(
        evaluation_freeze_path, require_unused_output=False
    )
    complete_path = OUTPUT / "evaluation/complete.json"
    result_path = OUTPUT / "evaluation/result.json"
    if not complete_path.is_file() or not result_path.is_file():
        raise FileNotFoundError("T02 evaluation evidence is incomplete")
    complete, result = _json(complete_path), _json(result_path)
    if (complete.get("result_sha256") != file_hash(result_path)
            or result.get("membership_sha256")
            != candidate["value"]["evaluation_membership_sha256"]
            or result.get("selected_alpha") != candidate["value"]["selected_alpha"]
            or result.get("raw_control_replayed") is not True
            or result.get("screen_read") is not False
            or set(result["predicted_q_metrics"]) & set(result["oracle_q_diagnostic_metrics"])):
        raise ValueError("T02 evaluation evidence binding failed")
    metrics = {
        "raw": result["raw_metric"],
        **result["predicted_q_metrics"],
        **result["oracle_q_diagnostic_metrics"],
    }
    for name, metric in metrics.items():
        directory = OUTPUT / "evaluation/variants" / name
        if (file_hash(directory / "metrics.json") != metric["metrics_sha256"]
                or file_hash(directory / "moments.npz") != metric["moments_sha256"]):
            raise ValueError(f"T02 evaluation variant evidence changed: {name}")
    raw = result["raw_metric"]
    control = candidate["value"]["control"]
    if (raw.get("membership_sha256") != control["membership_sha256"]
            or any(abs(float(raw[key]) - float(control[key])) > 5e-12
                   for key in ("wp_t0", "wp_t1", "wp"))):
        raise ValueError("T02 evaluation raw replay no longer matches frozen control")
    return {"status": "evaluation_evidence_pass",
            "selected_alpha": result["selected_alpha"],
            "result_sha256": file_hash(result_path),
            "escalate_to_t04": result["gate"]["escalate_to_t04"]}

