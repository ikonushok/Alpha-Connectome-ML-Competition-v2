"""Forced-nonzero T02 route policy: Meta selection then exact U512 evaluation.

The unconstrained T02-v2 selector chose raw for all routes.  This experiment is
an explicitly post-hoc development check requested by the user: choose the best
of the remaining 255 nonzero maps on Meta2048, seal it, then generate and score
one exact U512 candidate.  U512 inference uses four independent CPU workers.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .metric import GlobalWeightedPearson
from .research import (MOMENT_NAMES, canonical_hash, file_hash, utc_now,
                       write_json)
from .research_t02_q_lattice import (live_resource_snapshot, paired_interval,
                                     shrink_to_lattice, snap_to_lattice)
from .research_t02_selective import (ALPHAS, _load_runtime_inputs, apply_policy,
                                     pooled_metric)


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T02-selective-nonzero-u512-v1"
CONFIG = ROOT / "configs/research_v2_t02_selective_nonzero_u512_v1.toml"
DEFAULT_SELECTION_FREEZE = (
    ROOT / "configs/research_v2_t02_selective_nonzero_u512_v1.selection.freeze.json"
)
DEFAULT_SELECTION_AUTHORIZATION = (
    ROOT
    / "configs/research_v2_t02_selective_nonzero_u512_v1.selection.authorization.json"
)
DEFAULT_EVALUATION_FREEZE = (
    ROOT
    / "configs/research_v2_t02_selective_nonzero_u512_v1.r2.evaluation.freeze.json"
)
DEFAULT_EVALUATION_AUTHORIZATION = (
    ROOT
    / "configs/research_v2_t02_selective_nonzero_u512_v1.r2.evaluation.authorization.json"
)
DEFAULT_PUBLICATION_FREEZE = (
    ROOT
    / "configs/research_v2_t02_selective_nonzero_u512_v1.r2.publication.freeze.json"
)
FAILED_EVALUATION_FREEZE = (
    ROOT
    / "configs/research_v2_t02_selective_nonzero_u512_v1.evaluation.freeze.json"
)

BASE_ANALYSIS_FREEZE = (
    ROOT / "configs/research_v2_t02_selective_shrink_v2.freeze.json"
)
BASE_ANALYSIS_RESULT = (
    ROOT / "artifacts/runs/research_v2/T02/selective_shrink_v2/result.json"
)
BASE_ANALYSIS_COMPLETE = (
    ROOT / "artifacts/runs/research_v2/T02/selective_shrink_v2/complete.json"
)
BASE_T02_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.freeze.json"
SCALE_ROOT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
SPLIT = SCALE_ROOT / "split.json"
LABELS = SCALE_ROOT / "scale_labels.json"
GATE_MODEL = SCALE_ROOT / "gate/model.npz"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
A16_U512_ROOT = (
    ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512"
)
RAW_PREDICTIONS = A16_U512_ROOT / "predictions.npy"
CONTROL_METRICS = A16_U512_ROOT / "metrics.json"
RAW_U512_MOMENTS = (
    ROOT
    / "artifacts/runs/research_v2/T02/q_lattice_v1/evaluation/variants/raw/moments.npz"
)
RESULTS_DOC = ROOT / "docs/model_results_v2.md"

OUTPUT = ROOT / "artifacts/runs/research_v2/T02/selective_nonzero_u512_v1"
SELECTION_OUTPUT = OUTPUT / "selection"
FAILED_EVALUATION_OUTPUT = OUTPUT / "evaluation"
EVALUATION_OUTPUT = OUTPUT / "evaluation_r2"
BUG_REPORT = ROOT / "reports/bug-reproducer/t02-selective-spawn-report.md"
EXPECTED_META_SHA = (
    "8b4f8818071aa6a851006c18df3f8a5a4f4dbec5ec307a3b5686c978ffed1fee"
)
EXPECTED_U512_SHA = (
    "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
)
SELECTION_REQUEST = {
    "cpu_threads": 1,
    "ram_bytes": 1024**3,
    "disk_bytes": 16 * 1024**2,
}
EVALUATION_REQUEST = {
    "cpu_threads": 4,
    "ram_bytes": 8 * 1024**3,
    "disk_bytes": 256 * 1024**2,
}
WORKERS = 4
SOURCE_FILES = (
    CONFIG,
    ROOT / "src/alpha_connectome/research_t02_selective_nonzero.py",
    ROOT / "scripts/run_t02_selective_nonzero.py",
    ROOT / "tests/test_research_t02_selective_nonzero.py",
    ROOT / "src/alpha_connectome/research_t02_selective.py",
    ROOT / "src/alpha_connectome/research_t02_q_lattice.py",
    ROOT / "src/alpha_connectome/research.py",
    ROOT / "src/alpha_connectome/metric.py",
    ROOT / "src/alpha_connectome/research_scale_compare.py",
    ROOT / "src/alpha_connectome/research_scale.py",
    ROOT / "src/alpha_connectome/research_scale_resources.py",
    ROOT / "src/alpha_connectome/data.py",
    ROOT / "src/alpha_connectome/features.py",
    ROOT / "src/alpha_connectome/paths.py",
)


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _stable(value: Mapping) -> dict:
    return {key: item for key, item in value.items() if key != "created_utc"}


def _local(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _source_hashes() -> dict:
    return {_relative(path): file_hash(path) for path in SOURCE_FILES}


def _base_analysis_check() -> dict:
    result = _json(BASE_ANALYSIS_RESULT)
    complete = _json(BASE_ANALYSIS_COMPLETE)
    if (complete.get("result_sha256") != file_hash(BASE_ANALYSIS_RESULT)
            or result.get("membership_sha256") != EXPECTED_META_SHA
            or result.get("final_full_meta_selection", {}).get("policy_q1_q4")
            != [0.0, 0.0, 0.0, 0.0]
            or result.get("acceptance_gate", {}).get("passed") is not False
            or result.get("u512_read") is not False
            or result.get("u512_scored") is not False):
        raise ValueError("sealed unconstrained T02-v2 analysis changed")
    return result


def build_selection_freeze_candidate() -> dict:
    _base_analysis_check()
    return {
        "schema": "research_v2_t02_selective_nonzero_selection_freeze_v1",
        "task_id": TASK_ID,
        "status": "frozen_meta_selection_pending_authorization",
        "created_utc": utc_now(),
        "authority": {
            "user_commands": [
                "так сделай T02-v на U512",
                "почему ты запускаешь на 1 cpu? ведь это же не валидация - нам предикт можно сделать и быстрее",
            ],
            "scope": "select one forced nonzero map on Meta before U512",
            "u512_open": False,
        },
        "inputs": {
            "base_analysis_freeze": _relative(BASE_ANALYSIS_FREEZE),
            "base_analysis_freeze_sha256": file_hash(BASE_ANALYSIS_FREEZE),
            "base_analysis_result": _relative(BASE_ANALYSIS_RESULT),
            "base_analysis_result_sha256": file_hash(BASE_ANALYSIS_RESULT),
            "base_analysis_complete_sha256": file_hash(BASE_ANALYSIS_COMPLETE),
            "membership": "exact ordered Meta2048",
            "membership_sha256": EXPECTED_META_SHA,
        },
        "recipe": {
            "alpha_grid": list(ALPHAS),
            "policy_order": "predicted q1..q4",
            "candidate_count": 255,
            "constraint": "at least one alpha > 0",
            "selection": "maximum pooled Meta2048 mean Global WP",
            "tie_break": (
                "smaller sum(alpha), then lexicographically smaller q1..q4"
            ),
            "true_q_influences_selection": False,
            "posthoc_forced_nonzero": True,
        },
        "resources": {**SELECTION_REQUEST, "gpu_requested": False},
        "permissions": {
            "run_permission": False,
            "saved_meta_artifact_read_permission": False,
            "u512_artifact_read_permission": False,
            "external_data_read_permission": False,
            "fit_permission": False,
            "screen_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "source_files_sha256": _source_hashes(),
        "output": {
            "path": _relative(SELECTION_OUTPUT),
            "must_be_absent_before_run": True,
        },
    }


def inspect_selection_freeze(path: Path | str = DEFAULT_SELECTION_FREEZE) -> dict:
    freeze_path = _local(path)
    value = _json(freeze_path)
    if (value.get("schema")
            != "research_v2_t02_selective_nonzero_selection_freeze_v1"
            or value.get("task_id") != TASK_ID
            or value.get("status") != "frozen_meta_selection_pending_authorization"
            or _stable(value) != _stable(build_selection_freeze_candidate())):
        raise ValueError("T02 nonzero selection freeze changed")
    return {"path": freeze_path, "value": value, "sha256": file_hash(freeze_path)}


def require_selection_authorization(path: Path | str, candidate: Mapping) -> dict:
    value = _json(_local(path))
    required_true = (
        "recipe_accepted", "budget_accepted", "run_permission",
        "saved_meta_artifact_read_permission",
    )
    required_false = (
        "u512_artifact_read_permission", "external_data_read_permission",
        "fit_permission", "screen_permission", "submission_permission",
        "commit_push_permission",
    )
    if (value.get("schema")
            != "research_v2_t02_selective_nonzero_selection_authorization_v1"
            or value.get("task_id") != TASK_ID
            or value.get("freeze_sha256") != candidate.get("sha256")
            or any(value.get(key) is not True for key in required_true)
            or any(value.get(key) is not False for key in required_false)
            or not isinstance(value.get("user_command"), str)
            or not value["user_command"].strip()):
        raise PermissionError("exact nonzero Meta selection authorization required")
    return value


def select_best_nonzero(moments_by_alpha: Mapping[float, np.ndarray],
                        routes: np.ndarray, indices: np.ndarray) -> dict:
    selected_indices = np.asarray(indices, dtype=np.int64)
    best = None
    evaluated = 0
    for policy in product(ALPHAS, repeat=4):
        if not any(alpha > 0.0 for alpha in policy):
            continue
        candidate = apply_policy(moments_by_alpha, routes, policy)
        metric = pooled_metric(candidate[selected_indices])
        rank = (-metric["wp"], float(sum(policy)), tuple(policy))
        if best is None or rank < best[0]:
            best = (rank, policy, metric)
        evaluated += 1
    if best is None or evaluated != 255:
        raise ValueError("forced nonzero policy family is incomplete")
    return {
        "policy_q1_q4": list(best[1]),
        "selection_metric": best[2],
        "candidate_count": evaluated,
    }


def _delta(candidate: Mapping, control: Mapping) -> dict:
    return {key: float(candidate[key]) - float(control[key])
            for key in ("wp_t0", "wp_t1", "wp")}


def _compute_selection() -> tuple[dict, np.ndarray, np.ndarray]:
    inputs = _load_runtime_inputs()
    seq_ix = np.asarray(inputs["seq_ix"], np.int64)
    routes = np.asarray(inputs["predicted_routes"], np.int8)
    moments = inputs["moments_by_alpha"]
    raw = pooled_metric(moments[0.0])
    selection = select_best_nonzero(moments, routes, np.arange(len(seq_ix)))
    selected_moments = apply_policy(moments, routes, selection["policy_q1_q4"])
    selected = pooled_metric(selected_moments)
    paired = paired_interval(selected_moments, moments[0.0])
    result = {
        "schema": "research_v2_t02_selective_nonzero_selection_result_v1",
        "task_id": TASK_ID,
        "status": "selected_forced_nonzero_pending_u512_freeze",
        "membership": "exact ordered Meta2048",
        "membership_sha256": canonical_hash(seq_ix.tolist()),
        "posthoc_forced_nonzero": True,
        "unconstrained_winner_q1_q4": [0.0, 0.0, 0.0, 0.0],
        **selection,
        "raw_metric": raw,
        "selected_metric": selected,
        "delta_to_raw": _delta(selected, raw),
        "paired_to_raw": paired,
        "true_q_influenced_selection": False,
        "u512_read": False,
        "u512_scored": False,
    }
    return result, seq_ix, selected_moments


def run_selection(
        authorization_path: Path | str = DEFAULT_SELECTION_AUTHORIZATION,
        freeze_path: Path | str = DEFAULT_SELECTION_FREEZE) -> dict:
    candidate = inspect_selection_freeze(freeze_path)
    authorization = require_selection_authorization(authorization_path, candidate)
    if SELECTION_OUTPUT.exists():
        raise FileExistsError("T02 nonzero selection output already exists")
    preflight = live_resource_snapshot("t02_nonzero_meta_selection", SELECTION_REQUEST)
    result, seq_ix, selected_moments = _compute_selection()
    result["selection_freeze_sha256"] = candidate["sha256"]
    result["created_utc"] = utc_now()
    SELECTION_OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(SELECTION_OUTPUT / "preflight.json", preflight, exclusive=True)
    write_json(SELECTION_OUTPUT / "protocol.json", {
        "selection_freeze_sha256": candidate["sha256"],
        "authorization_sha256": file_hash(_local(authorization_path)),
        "authorization": authorization,
        "created_utc": utc_now(),
    }, exclusive=True)
    np.savez(
        SELECTION_OUTPUT / "moments.npz",
        seq_ix=seq_ix,
        moments=selected_moments,
        names=np.asarray(MOMENT_NAMES),
    )
    result["evidence"] = {
        "moments_sha256": file_hash(SELECTION_OUTPUT / "moments.npz"),
        "preflight_sha256": file_hash(SELECTION_OUTPUT / "preflight.json"),
        "protocol_sha256": file_hash(SELECTION_OUTPUT / "protocol.json"),
    }
    write_json(SELECTION_OUTPUT / "result.json", result, exclusive=True)
    complete = {
        "status": "complete",
        "result_sha256": file_hash(SELECTION_OUTPUT / "result.json"),
        "moments_sha256": file_hash(SELECTION_OUTPUT / "moments.npz"),
        "policy_q1_q4": result["policy_q1_q4"],
        "u512_read": False,
        "created_utc": utc_now(),
    }
    write_json(SELECTION_OUTPUT / "complete.json", complete, exclusive=True)
    return complete


def verify_selection(
        freeze_path: Path | str = DEFAULT_SELECTION_FREEZE) -> dict:
    candidate = inspect_selection_freeze(freeze_path)
    result_path = SELECTION_OUTPUT / "result.json"
    complete_path = SELECTION_OUTPUT / "complete.json"
    if not result_path.is_file() or not complete_path.is_file():
        raise FileNotFoundError("T02 nonzero Meta selection is incomplete")
    result, complete = _json(result_path), _json(complete_path)
    if (complete.get("result_sha256") != file_hash(result_path)
            or result.get("selection_freeze_sha256") != candidate["sha256"]
            or result.get("u512_read") is not False
            or not any(float(alpha) > 0.0 for alpha in result["policy_q1_q4"])):
        raise ValueError("T02 nonzero selection seal failed")
    recomputed, seq_ix, moments = _compute_selection()
    comparable = {key: value for key, value in result.items()
                  if key not in {"created_utc", "evidence",
                                 "selection_freeze_sha256"}}
    if comparable != recomputed:
        raise ValueError("T02 nonzero selection does not replay")
    with np.load(SELECTION_OUTPUT / "moments.npz", allow_pickle=False) as saved:
        if (set(saved.files) != {"seq_ix", "moments", "names"}
                or not np.array_equal(saved["seq_ix"], seq_ix)
                or not np.array_equal(saved["moments"], moments)
                or saved["names"].tolist() != list(MOMENT_NAMES)):
            raise ValueError("T02 nonzero selected moments changed")
    return {
        "status": "nonzero_selection_evidence_pass",
        "result_sha256": file_hash(result_path),
        "policy_q1_q4": result["policy_q1_q4"],
        "meta_wp": result["selected_metric"]["wp"],
        "meta_delta_wp": result["delta_to_raw"]["wp"],
        "u512_read": False,
    }


def verify_selection_for_source_transfer() -> dict:
    """Replay sealed selection without pretending the old code freeze is current."""
    frozen_path = DEFAULT_SELECTION_FREEZE
    result_path = SELECTION_OUTPUT / "result.json"
    complete_path = SELECTION_OUTPUT / "complete.json"
    moments_path = SELECTION_OUTPUT / "moments.npz"
    if (file_hash(frozen_path)
            != "60e70ca7300c502bbbf8a5813decb1f4ce9ee89ea9d588ada3228e310232ba5c"
            or not all(path.is_file() for path in
                       (result_path, complete_path, moments_path))):
        raise ValueError("sealed nonzero selection provenance changed")
    result, complete = _json(result_path), _json(complete_path)
    if (complete.get("result_sha256") != file_hash(result_path)
            or complete.get("moments_sha256") != file_hash(moments_path)
            or result.get("u512_read") is not False
            or result.get("policy_q1_q4") != [0.25, 0.0, 0.0, 0.0]):
        raise ValueError("sealed nonzero selection result changed")
    recomputed, seq_ix, moments = _compute_selection()
    comparable = {key: value for key, value in result.items()
                  if key not in {"created_utc", "evidence",
                                 "selection_freeze_sha256"}}
    if comparable != recomputed:
        raise ValueError("nonzero selection no longer replays after source transfer")
    with np.load(moments_path, allow_pickle=False) as saved:
        if (not np.array_equal(saved["seq_ix"], seq_ix)
                or not np.array_equal(saved["moments"], moments)):
            raise ValueError("sealed selected moments changed")
    return {
        "status": "nonzero_selection_source_transfer_pass",
        "original_freeze_sha256": file_hash(frozen_path),
        "result_sha256": file_hash(result_path),
        "policy_q1_q4": result["policy_q1_q4"],
        "meta_wp": result["selected_metric"]["wp"],
        "meta_delta_wp": result["delta_to_raw"]["wp"],
        "u512_read": False,
    }


def _comparison_inputs() -> dict:
    selection = verify_selection_for_source_transfer()
    base_freeze = _json(BASE_T02_FREEZE)
    split = _json(SPLIT)
    u512 = _json(U512_CONFIG)
    control = _json(CONTROL_METRICS)
    labels = _json(LABELS)
    meta = split["memberships"]["meta"]
    evaluation = u512["ordered_seq_ix"]
    if (len(meta) != 2048 or len(evaluation) != 512 or set(meta) & set(evaluation)
            or canonical_hash(meta) != EXPECTED_META_SHA
            or canonical_hash(evaluation) != EXPECTED_U512_SHA
            or control.get("membership_sha256") != EXPECTED_U512_SHA
            or control.get("predictions_sha256") != file_hash(RAW_PREDICTIONS)
            or not set(map(str, evaluation)) <= set(labels["labels"])):
        raise ValueError("T02 nonzero comparison binding failed")
    return {
        "selection": selection,
        "base_freeze": base_freeze,
        "meta": meta,
        "u512": evaluation,
        "control": control,
        "labels": labels,
    }


def build_evaluation_freeze_candidate() -> dict:
    inputs = _comparison_inputs()
    selection_result = _json(SELECTION_OUTPUT / "result.json")
    data_binding = inputs["base_freeze"]["data_binding"]
    return {
        "schema": "research_v2_t02_selective_nonzero_evaluation_freeze_v2",
        "task_id": TASK_ID,
        "status": "frozen_exact_u512_pending_authorization",
        "created_utc": utc_now(),
        "authority": {
            "user_commands": [
                "так сделай T02-v на U512",
                "почему ты запускаешь на 1 cpu? ведь это же не валидация - нам предикт можно сделать и быстрее",
            ],
            "posthoc_meta_gate_override": True,
            "one_selected_nonzero_policy_only": True,
            "technical_retry_after_fix": True,
        },
        "technical_revision": {
            "previous_evaluation_freeze": _relative(FAILED_EVALUATION_FREEZE),
            "previous_evaluation_freeze_sha256": file_hash(
                FAILED_EVALUATION_FREEZE
            ),
            "previous_failure_path": _relative(
                FAILED_EVALUATION_OUTPUT / "failure.json"
            ),
            "previous_failure_sha256": file_hash(
                FAILED_EVALUATION_OUTPUT / "failure.json"
            ),
            "bug_report_path": _relative(BUG_REPORT),
            "bug_report_sha256": file_hash(BUG_REPORT),
            "fix": (
                "research_scale_compare residual imports moved from module scope "
                "to call sites; recipe, policy, membership and scorer unchanged"
            ),
        },
        "selection": {
            "result_path": _relative(SELECTION_OUTPUT / "result.json"),
            "result_sha256": file_hash(SELECTION_OUTPUT / "result.json"),
            "complete_sha256": file_hash(SELECTION_OUTPUT / "complete.json"),
            "policy_q1_q4": selection_result["policy_q1_q4"],
            "meta_wp": selection_result["selected_metric"]["wp"],
            "meta_delta_wp": selection_result["delta_to_raw"]["wp"],
            "posthoc_forced_nonzero": True,
        },
        "comparison_binding": {
            "membership": "exact ordered U512",
            "membership_path": _relative(U512_CONFIG),
            "membership_file_sha256": file_hash(U512_CONFIG),
            "membership_sha256": EXPECTED_U512_SHA,
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "control_name": "A16-ENS: A14 + A11L-LIN",
            "control_metrics_path": _relative(CONTROL_METRICS),
            "control_metrics_sha256": file_hash(CONTROL_METRICS),
            "control_predictions_path": _relative(RAW_PREDICTIONS),
            "control_predictions_sha256": file_hash(RAW_PREDICTIONS),
            "raw_u512_moments_path": _relative(RAW_U512_MOMENTS),
            "raw_u512_moments_sha256": file_hash(RAW_U512_MOMENTS),
            "wp_t0": inputs["control"]["wp_t0"],
            "wp_t1": inputs["control"]["wp_t1"],
            "wp": inputs["control"]["wp"],
            "mask": "need_prediction",
            "scorer": "src/alpha_connectome/metric.py:GlobalWeightedPearson",
            "dtype": "float32",
            "clip": [-2.0, 2.0],
            "weight": "abs(clipped target), separately t0/t1",
            "development_reused": True,
            "independent_holdout_claim": False,
        },
        "routing": {
            "gate_model_path": _relative(GATE_MODEL),
            "gate_model_sha256": file_hash(GATE_MODEL),
            "labels_path": _relative(LABELS),
            "labels_sha256": file_hash(LABELS),
            "causal_prefix": "rows 0..98 only",
        },
        "data_binding": data_binding,
        "recipe": {
            "worker_processes": WORKERS,
            "per_worker_arrow_threads": 1,
            "prediction_transform": (
                "float32 shrink-to-q-lattice using selected alpha for predicted route"
            ),
            "write_candidate_predictions": True,
            "score_candidate_and_raw_in_same source pass": True,
            "paired_interval": "1000 whole-sequence replicates, seed17",
            "fallback": None,
        },
        "resources": {**EVALUATION_REQUEST, "gpu_requested": False},
        "permissions": {
            "run_permission": False,
            "data_access_permission": False,
            "u512_scoring_permission": False,
            "meta_gate_override_permission": False,
            "fit_permission": False,
            "screen_permission": False,
            "confirm_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "source_files_sha256": _source_hashes(),
        "output": {
            "path": _relative(EVALUATION_OUTPUT),
            "must_be_absent_before_run": True,
        },
    }


def inspect_evaluation_freeze(
        path: Path | str = DEFAULT_EVALUATION_FREEZE) -> dict:
    freeze_path = _local(path)
    value = _json(freeze_path)
    if (value.get("schema")
            != "research_v2_t02_selective_nonzero_evaluation_freeze_v2"
            or value.get("task_id") != TASK_ID
            or value.get("status") != "frozen_exact_u512_pending_authorization"
            or _stable(value) != _stable(build_evaluation_freeze_candidate())):
        raise ValueError("T02 nonzero U512 evaluation freeze changed")
    return {"path": freeze_path, "value": value, "sha256": file_hash(freeze_path)}


def require_evaluation_authorization(path: Path | str,
                                     candidate: Mapping) -> dict:
    value = _json(_local(path))
    required_true = (
        "split_accepted", "recipe_accepted", "budget_accepted",
        "run_permission", "data_access_permission", "u512_scoring_permission",
        "meta_gate_override_permission",
    )
    required_false = (
        "fit_permission", "screen_permission", "confirm_permission",
        "submission_permission", "commit_push_permission",
    )
    frozen_binding = candidate["value"]["data_binding"]
    if (value.get("schema")
            != "research_v2_t02_selective_nonzero_evaluation_authorization_v1"
            or value.get("task_id") != TASK_ID
            or value.get("evaluation_freeze_sha256") != candidate.get("sha256")
            or any(value.get(key) is not True for key in required_true)
            or any(value.get(key) is not False for key in required_false)
            or value.get("source_binding") != frozen_binding["source_binding"]
            or value.get("path_config_sha256")
            != frozen_binding["path_config_sha256"]
            or value.get("resource_scope")
            != {"cpu_threads": 4, "ram_bytes": 8 * 1024**3,
                "worker_processes": 4}
            or not isinstance(value.get("user_command"), str)
            or not value["user_command"].strip()):
        raise PermissionError("exact T02 nonzero U512 authorization required")
    return value


def _metric_moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def _validate_raw_prediction(value: np.ndarray) -> np.ndarray:
    prediction = np.asarray(value)
    if (prediction.shape != (20_000, 2) or prediction.dtype != np.float32
            or not np.isfinite(prediction).all()
            or np.any((prediction < np.float32(-2.0))
                      | (prediction > np.float32(2.0)))):
        raise ValueError("frozen raw prediction payload changed")
    return prediction


def candidate_prediction(raw: np.ndarray, route: int,
                         policy: Sequence[float]) -> np.ndarray:
    source = _validate_raw_prediction(raw)
    alpha = float(policy[int(route)])
    if alpha == 0.0:
        return source.copy()
    snapped = snap_to_lattice(source, int(route))
    return shrink_to_lattice(source, snapped, alpha)


def _evaluation_worker(payload: Mapping) -> dict:
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    from .research_scale_compare import ExactReader
    from .research_t02_q_lattice import _load_gate

    protocol = {
        "source_binding": payload["source_binding"],
        "evaluation": {"seq_ix": payload["u512"]},
    }
    reader = ExactReader(protocol, payload["meta"])
    gate = _load_gate()
    raw_predictions = np.load(
        payload["raw_predictions"], mmap_mode="r", allow_pickle=False
    )
    output_predictions = np.load(
        payload["output_predictions"], mmap_mode="r+", allow_pickle=False
    )
    records = []
    try:
        for index in payload["indices"]:
            seq = int(payload["u512"][index])
            features, targets, mask = reader(seq)
            raw = _validate_raw_prediction(raw_predictions[index])
            route = int(gate.route(features))
            candidate = candidate_prediction(raw, route, payload["policy"])
            output_predictions[index] = candidate
            raw_metric = GlobalWeightedPearson()
            candidate_metric = GlobalWeightedPearson()
            raw_metric.update(targets, raw, mask)
            candidate_metric.update(targets, candidate, mask)
            if raw_metric.rows != candidate_metric.rows:
                raise ValueError("candidate and raw masks differ")
            records.append({
                "index": int(index),
                "seq_ix": seq,
                "route": route,
                "rows": int(raw_metric.rows),
                "raw_moments": _metric_moments(raw_metric),
                "candidate_moments": _metric_moments(candidate_metric),
            })
        output_predictions.flush()
        return {"worker": int(payload["worker"]), "records": records}
    finally:
        reader.close()
        del output_predictions
        if hasattr(raw_predictions, "_mmap") and raw_predictions._mmap is not None:
            raw_predictions._mmap.close()


def _run_workers(candidate: Mapping) -> dict:
    freeze = candidate["value"]
    policy = freeze["selection"]["policy_q1_q4"]
    u512 = _json(U512_CONFIG)["ordered_seq_ix"]
    meta = _json(SPLIT)["memberships"]["meta"]
    prediction_path = EVALUATION_OUTPUT / "predictions.npy"
    mapped = np.lib.format.open_memmap(
        prediction_path, mode="w+", dtype=np.float32, shape=(512, 20_000, 2)
    )
    mapped.flush()
    del mapped
    chunks = [list(range(worker, 512, WORKERS)) for worker in range(WORKERS)]
    payloads = [
        {
            "worker": worker,
            "indices": chunks[worker],
            "u512": u512,
            "meta": meta,
            "source_binding": freeze["data_binding"]["source_binding"],
            "policy": policy,
            "raw_predictions": str(RAW_PREDICTIONS),
            "output_predictions": str(prediction_path),
        }
        for worker in range(WORKERS)
    ]
    records = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as executor:
        futures = [executor.submit(_evaluation_worker, payload)
                   for payload in payloads]
        for future in as_completed(futures):
            records.extend(future.result()["records"])
    if len(records) != 512:
        raise ValueError("parallel U512 coverage is incomplete")
    records.sort(key=lambda value: value["index"])
    if ([record["seq_ix"] for record in records] != u512
            or [record["index"] for record in records] != list(range(512))):
        raise ValueError("parallel U512 order changed")
    return {
        "seq_ix": np.asarray(u512, np.int64),
        "routes": np.asarray([record["route"] for record in records], np.int8),
        "rows": np.asarray([record["rows"] for record in records], np.int64),
        "raw_moments": np.stack([record["raw_moments"] for record in records]),
        "candidate_moments": np.stack(
            [record["candidate_moments"] for record in records]
        ),
        "prediction_path": prediction_path,
    }


def _score_worker_output(candidate: Mapping, worker_output: Mapping) -> dict:
    freeze = candidate["value"]
    control = freeze["comparison_binding"]
    raw_metric = pooled_metric(worker_output["raw_moments"])
    candidate_metric = pooled_metric(worker_output["candidate_moments"])
    raw_metric["rows"] = int(worker_output["rows"].sum())
    candidate_metric["rows"] = int(worker_output["rows"].sum())
    with np.load(RAW_U512_MOMENTS, allow_pickle=False) as saved_raw:
        if (file_hash(RAW_U512_MOMENTS)
                != control["raw_u512_moments_sha256"]
                or not np.array_equal(
                    worker_output["raw_moments"], saved_raw["moments"]
                )
                or not np.array_equal(worker_output["rows"], saved_raw["rows"])):
            raise ValueError("parallel raw moments differ from sealed U512 replay")
    if (raw_metric["rows"] != control["scored_rows"]
            or any(abs(raw_metric[key] - float(control[key])) > 5e-12
                   for key in ("wp_t0", "wp_t1", "wp"))):
        raise ValueError("parallel raw U512 replay differs from control")
    labels = _json(LABELS)["labels"]
    true_q = np.asarray(
        [labels[str(int(seq))] for seq in worker_output["seq_ix"]], np.int8
    )
    confusion = np.zeros((4, 4), np.int64)
    for truth, predicted in zip(true_q, worker_output["routes"]):
        confusion[int(truth), int(predicted)] += 1
    delta = _delta(candidate_metric, raw_metric)
    paired = paired_interval(
        worker_output["candidate_moments"], worker_output["raw_moments"]
    )
    return {
        "schema": "research_v2_t02_selective_nonzero_evaluation_result_v1",
        "task_id": TASK_ID,
        "status": "complete",
        "development_reused": True,
        "independent_holdout_claim": False,
        "membership_sha256": canonical_hash(worker_output["seq_ix"].tolist()),
        "policy_q1_q4": freeze["selection"]["policy_q1_q4"],
        "posthoc_forced_nonzero": True,
        "worker_processes": WORKERS,
        "raw_metric": raw_metric,
        "candidate_metric": candidate_metric,
        "delta_to_control": delta,
        "paired_to_control": paired,
        "routing": {
            "confusion_true_rows_predicted_columns": confusion.tolist(),
            "accuracy": float(np.trace(confusion) / np.sum(confusion)),
            "route_counts_q1_q4": np.bincount(
                worker_output["routes"], minlength=4
            ).tolist(),
        },
        "external_data_read": True,
        "new_base_inference": False,
        "candidate_predictions_generated": True,
        "u512_scored": True,
        "screen_read": False,
    }


def run_evaluation(
        authorization_path: Path | str = DEFAULT_EVALUATION_AUTHORIZATION,
        freeze_path: Path | str = DEFAULT_EVALUATION_FREEZE) -> dict:
    candidate = inspect_evaluation_freeze(freeze_path)
    authorization = require_evaluation_authorization(
        authorization_path, candidate
    )
    if EVALUATION_OUTPUT.exists():
        raise FileExistsError("T02 nonzero U512 output already exists")
    preflight = live_resource_snapshot(
        "t02_nonzero_u512_evaluation", EVALUATION_REQUEST
    )
    EVALUATION_OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(EVALUATION_OUTPUT / "preflight.json", preflight, exclusive=True)
    write_json(EVALUATION_OUTPUT / "protocol.json", {
        "evaluation_freeze_sha256": candidate["sha256"],
        "authorization_sha256": file_hash(_local(authorization_path)),
        "authorization": authorization,
        "created_utc": utc_now(),
    }, exclusive=True)
    try:
        worker_output = _run_workers(candidate)
        result = _score_worker_output(candidate, worker_output)
        np.savez(
            EVALUATION_OUTPUT / "moments.npz",
            seq_ix=worker_output["seq_ix"],
            raw_moments=worker_output["raw_moments"],
            candidate_moments=worker_output["candidate_moments"],
            rows=worker_output["rows"],
            routes=worker_output["routes"],
            names=np.asarray(MOMENT_NAMES),
        )
        result["evidence"] = {
            "predictions_sha256": file_hash(worker_output["prediction_path"]),
            "moments_sha256": file_hash(EVALUATION_OUTPUT / "moments.npz"),
            "preflight_sha256": file_hash(EVALUATION_OUTPUT / "preflight.json"),
            "protocol_sha256": file_hash(EVALUATION_OUTPUT / "protocol.json"),
            "evaluation_freeze_sha256": candidate["sha256"],
        }
        result["created_utc"] = utc_now()
        write_json(EVALUATION_OUTPUT / "result.json", result, exclusive=True)
        complete = {
            "status": "complete",
            "result_sha256": file_hash(EVALUATION_OUTPUT / "result.json"),
            "predictions_sha256": result["evidence"]["predictions_sha256"],
            "moments_sha256": result["evidence"]["moments_sha256"],
            "wp": result["candidate_metric"]["wp"],
            "delta_wp": result["delta_to_control"]["wp"],
            "worker_processes": WORKERS,
            "created_utc": utc_now(),
        }
        write_json(EVALUATION_OUTPUT / "complete.json", complete, exclusive=True)
        return complete
    except BaseException as error:
        write_json(EVALUATION_OUTPUT / "failure.json", {
            "status": "failed_technical",
            "error_type": type(error).__name__,
            "error": str(error),
            "created_utc": utc_now(),
        }, exclusive=True)
        raise


def verify_evaluation(
        freeze_path: Path | str = DEFAULT_EVALUATION_FREEZE) -> dict:
    candidate = inspect_evaluation_freeze(freeze_path)
    result_path = EVALUATION_OUTPUT / "result.json"
    complete_path = EVALUATION_OUTPUT / "complete.json"
    moments_path = EVALUATION_OUTPUT / "moments.npz"
    predictions_path = EVALUATION_OUTPUT / "predictions.npy"
    if not all(path.is_file() for path in
               (result_path, complete_path, moments_path, predictions_path)):
        raise FileNotFoundError("T02 nonzero U512 evidence is incomplete")
    result, complete = _json(result_path), _json(complete_path)
    if (complete.get("result_sha256") != file_hash(result_path)
            or complete.get("predictions_sha256") != file_hash(predictions_path)
            or complete.get("moments_sha256") != file_hash(moments_path)
            or result.get("evidence", {}).get("evaluation_freeze_sha256")
            != candidate["sha256"]
            or result.get("u512_scored") is not True
            or result.get("worker_processes") != WORKERS):
        raise ValueError("T02 nonzero U512 result seal failed")
    with np.load(moments_path, allow_pickle=False) as arrays:
        if (set(arrays.files)
                != {"seq_ix", "raw_moments", "candidate_moments", "rows",
                    "routes", "names"}
                or arrays["names"].tolist() != list(MOMENT_NAMES)
                or canonical_hash(arrays["seq_ix"].tolist()) != EXPECTED_U512_SHA):
            raise ValueError("T02 nonzero U512 moments changed")
        replay = {
            "seq_ix": arrays["seq_ix"].copy(),
            "raw_moments": arrays["raw_moments"].copy(),
            "candidate_moments": arrays["candidate_moments"].copy(),
            "rows": arrays["rows"].copy(),
            "routes": arrays["routes"].copy(),
        }
    expected = _score_worker_output(candidate, replay)
    comparable = {key: value for key, value in result.items()
                  if key not in {"created_utc", "evidence"}}
    if comparable != expected:
        raise ValueError("T02 nonzero U512 metrics do not replay")
    predictions = np.load(predictions_path, mmap_mode="r", allow_pickle=False)
    raw_predictions = np.load(RAW_PREDICTIONS, mmap_mode="r", allow_pickle=False)
    try:
        if predictions.shape != (512, 20_000, 2) or predictions.dtype != np.float32:
            raise ValueError("T02 nonzero U512 predictions payload changed")
        policy = result["policy_q1_q4"]
        for index, route in enumerate(replay["routes"]):
            expected_prediction = candidate_prediction(
                raw_predictions[index], int(route), policy
            )
            if not np.array_equal(predictions[index], expected_prediction):
                raise ValueError(
                    f"T02 nonzero prediction replay differs at index {index}"
                )
    finally:
        predictions._mmap.close()
        raw_predictions._mmap.close()
    return {
        "status": "nonzero_u512_evidence_pass",
        "result_sha256": file_hash(result_path),
        "policy_q1_q4": result["policy_q1_q4"],
        "wp_t0": result["candidate_metric"]["wp_t0"],
        "wp_t1": result["candidate_metric"]["wp_t1"],
        "wp": result["candidate_metric"]["wp"],
        "delta_wp": result["delta_to_control"]["wp"],
        "worker_processes": WORKERS,
    }


def verify_documentation_row(result: Mapping, text: str) -> dict:
    rows = [line for line in text.splitlines()
            if line.startswith("| T02-v2-NZ |")]
    if len(rows) != 1:
        raise ValueError("model_results_v2 must contain one T02-v2-NZ row")
    row = rows[0]
    formatted = (
        f"{result['candidate_metric']['wp_t0']:.6f}".replace(".", ","),
        f"{result['candidate_metric']['wp_t1']:.6f}".replace(".", ","),
        f"{result['candidate_metric']['wp']:.6f}".replace(".", ","),
        f"{result['delta_to_control']['wp']:+.6f}"
        .replace("+", "+").replace("-", "−").replace(".", ","),
    )
    required = (*formatted, "post-hoc forced-nonzero", "4 CPU")
    if any(value not in row for value in required):
        raise ValueError("T02-v2-NZ documentation row differs from result")
    return {"status": "documentation_row_pass", "row": row}


def build_publication_freeze_candidate() -> dict:
    verified = verify_evaluation(DEFAULT_EVALUATION_FREEZE)
    result = _json(EVALUATION_OUTPUT / "result.json")
    row = verify_documentation_row(
        result, RESULTS_DOC.read_text(encoding="utf-8-sig")
    )
    return {
        "schema": "research_v2_t02_selective_nonzero_publication_freeze_v2",
        "task_id": TASK_ID,
        "status": "published_development_u512",
        "created_utc": utc_now(),
        "evaluation_freeze_sha256": file_hash(DEFAULT_EVALUATION_FREEZE),
        "evaluation_result_sha256": verified["result_sha256"],
        "document_path": _relative(RESULTS_DOC),
        "document_sha256": file_hash(RESULTS_DOC),
        "document_row": row["row"],
        "claims": {
            "policy_q1_q4": verified["policy_q1_q4"],
            "wp": verified["wp"],
            "delta_wp": verified["delta_wp"],
            "posthoc_forced_nonzero": True,
            "development_reused": True,
            "independent_holdout_claim": False,
        },
    }


def verify_publication(
        path: Path | str = DEFAULT_PUBLICATION_FREEZE) -> dict:
    publication_path = _local(path)
    value = _json(publication_path)
    expected = build_publication_freeze_candidate()
    if (value.get("schema")
            != "research_v2_t02_selective_nonzero_publication_freeze_v2"
            or _stable(value) != _stable(expected)):
        raise ValueError("T02 nonzero publication freeze changed")
    return {
        "status": "publication_evidence_pass",
        "publication_freeze_sha256": file_hash(publication_path),
        "evaluation_result_sha256": value["evaluation_result_sha256"],
        **value["claims"],
    }
