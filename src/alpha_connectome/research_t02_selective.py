"""Cross-fitted route-selective shrink analysis over sealed T02 Meta moments.

The module has no external-data or U512 input.  It chooses one alpha from the
frozen grid for each *predicted* q route, using the existing four whole-sequence
Meta folds.  A separate future freeze and explicit permission would be required
before evaluating an accepted map anywhere else.
"""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .research import (MOMENT_NAMES, bootstrap_scores, canonical_hash, file_hash,
                       utc_now, write_json)
from .research_t02_q_lattice import live_resource_snapshot, paired_interval


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T02-selective-shrink-v2"
CONFIG = ROOT / "configs/research_v2_t02_selective_shrink_v2.toml"
DEFAULT_FREEZE = ROOT / "configs/research_v2_t02_selective_shrink_v2.freeze.json"
DEFAULT_AUTHORIZATION = (
    ROOT / "configs/research_v2_t02_selective_shrink_v2.authorization.json"
)
OUTPUT = ROOT / "artifacts/runs/research_v2/T02/selective_shrink_v2"

T02_ROOT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1"
SELECTION_RESULT = T02_ROOT / "selection/result.json"
SELECTION_COMPLETE = T02_ROOT / "selection/complete.json"
VARIANT_ROOT = T02_ROOT / "selection/variants"
BASE_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.freeze.json"

SCALE_ROOT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
SPLIT = SCALE_ROOT / "split.json"
FOLDS = SCALE_ROOT / "folds.json"
LABELS = SCALE_ROOT / "scale_labels.json"
ROUTE_MANIFEST = SCALE_ROOT / "base_meta/meta_predictions/manifest.json"
ROUTE_ROOT = ROUTE_MANIFEST.parent

ALPHAS = (0.0, 0.25, 0.50, 0.75)
VARIANT_BY_ALPHA = {
    0.0: "raw",
    0.25: "predicted_shrink_025",
    0.50: "predicted_shrink_050",
    0.75: "predicted_shrink_075",
}
CANDIDATE_COUNT = len(ALPHAS) ** 4
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 17
STAGE_REQUEST = {
    "cpu_threads": 1,
    "ram_bytes": 1024**3,
    "disk_bytes": 64 * 1024**2,
}
SOURCE_FILES = (
    CONFIG,
    ROOT / "src/alpha_connectome/research_t02_selective.py",
    ROOT / "scripts/analyze_t02_selective.py",
    ROOT / "tests/test_research_t02_selective.py",
    ROOT / "src/alpha_connectome/research.py",
    ROOT / "src/alpha_connectome/research_t02_q_lattice.py",
)


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _stable(value: Mapping) -> dict:
    return {key: item for key, item in value.items() if key != "created_utc"}


def _validate_static_inputs() -> dict:
    split = _json(SPLIT)
    folds_doc = _json(FOLDS)
    result = _json(SELECTION_RESULT)
    complete = _json(SELECTION_COMPLETE)
    route_manifest = _json(ROUTE_MANIFEST)
    labels_doc = _json(LABELS)

    seq_ix = split.get("memberships", {}).get("meta")
    if (not isinstance(seq_ix, list) or len(seq_ix) != 2048
            or len(seq_ix) != len(set(seq_ix))
            or any(type(value) is not int for value in seq_ix)):
        raise ValueError("exact ordered Meta2048 membership is unavailable")
    membership_sha = canonical_hash(seq_ix)
    if (membership_sha != result.get("membership_sha256")
            or result.get("u512_read") is not False
            or result.get("u512_scored") is not False
            or result.get("status") != "selected"):
        raise ValueError("sealed T02 Meta selection binding failed")
    if complete.get("result_sha256") != file_hash(SELECTION_RESULT):
        raise ValueError("sealed T02 selection result hash changed")

    ordered_folds = [folds_doc.get("folds", {}).get(str(index)) for index in range(4)]
    if (any(not isinstance(fold, list) or len(fold) != 512 for fold in ordered_folds)
            or len({value for fold in ordered_folds for value in fold}) != 2048
            or {value for fold in ordered_folds for value in fold} != set(seq_ix)
            or canonical_hash(ordered_folds) != folds_doc.get("folds_sha256")):
        raise ValueError("frozen Meta folds do not exactly partition Meta2048")

    if (route_manifest.get("seq_ix") != seq_ix
            or set(route_manifest.get("files_sha256", {}))
            != {f"{index}.npz" for index in range(2048)}):
        raise ValueError("saved predicted-route manifest is not aligned to Meta2048")
    for name, expected in route_manifest["files_sha256"].items():
        if file_hash(ROUTE_ROOT / name) != expected:
            raise ValueError(f"saved predicted route changed: {name}")

    labels = labels_doc.get("labels")
    if (not isinstance(labels, dict)
            or any(str(value) not in labels for value in seq_ix)
            or canonical_hash(labels) != labels_doc.get("labels_sha256")):
        raise ValueError("frozen q labels changed")

    variant_hashes = {}
    for alpha, name in VARIANT_BY_ALPHA.items():
        metric = result.get("metrics", {}).get(name)
        path = VARIANT_ROOT / name / "moments.npz"
        if (not isinstance(metric, dict)
                or metric.get("membership_sha256") != membership_sha
                or file_hash(path) != metric.get("moments_sha256")):
            raise ValueError(f"sealed Meta moments changed: {name}")
        variant_hashes[name] = metric["moments_sha256"]

    return {
        "seq_ix": seq_ix,
        "ordered_folds": ordered_folds,
        "membership_sha256": membership_sha,
        "folds_sha256": folds_doc["folds_sha256"],
        "labels_sha256": labels_doc["labels_sha256"],
        "variant_hashes": variant_hashes,
    }


def build_freeze_candidate() -> dict:
    """Build the exact no-score freeze candidate from current sealed inputs."""
    inputs = _validate_static_inputs()
    return {
        "schema": "research_v2_t02_selective_shrink_freeze_v1",
        "task_id": TASK_ID,
        "status": "frozen_saved_moments_analysis_pending_run",
        "created_utc": utc_now(),
        "authority": {
            "user_command": "го",
            "scope": "analyze saved Meta2048 moments and design narrow T02-v2",
            "external_data_read_authorized": False,
            "new_prediction_inference_authorized": False,
            "u512_scoring_authorized": False,
        },
        "inputs": {
            "selection_result": _relative(SELECTION_RESULT),
            "selection_result_sha256": file_hash(SELECTION_RESULT),
            "selection_complete": _relative(SELECTION_COMPLETE),
            "selection_complete_sha256": file_hash(SELECTION_COMPLETE),
            "base_freeze": _relative(BASE_FREEZE),
            "base_freeze_sha256": file_hash(BASE_FREEZE),
            "split": _relative(SPLIT),
            "split_sha256": file_hash(SPLIT),
            "folds": _relative(FOLDS),
            "folds_file_sha256": file_hash(FOLDS),
            "folds_sha256": inputs["folds_sha256"],
            "labels": _relative(LABELS),
            "labels_file_sha256": file_hash(LABELS),
            "labels_sha256": inputs["labels_sha256"],
            "route_manifest": _relative(ROUTE_MANIFEST),
            "route_manifest_sha256": file_hash(ROUTE_MANIFEST),
            "membership": "exact ordered Meta2048",
            "membership_sha256": inputs["membership_sha256"],
            "variant_moments_sha256": inputs["variant_hashes"],
        },
        "recipe": {
            "alpha_grid": list(ALPHAS),
            "candidate_count": CANDIDATE_COUNT,
            "alpha_scope": "one alpha per predicted q route, shared by t0 and t1",
            "outer_folds": 4,
            "fold_selection": (
                "maximize pooled mean Global WP on the other three frozen folds"
            ),
            "tie_break": (
                "smaller sum(alpha), then lexicographically smaller q1..q4 tuple"
            ),
            "oof_score": (
                "stitch held-out per-sequence moments; one pooled Global WP"
            ),
            "final_map": "same selector on all Meta2048; U512 cannot select it",
            "bootstrap": {
                "repetitions": BOOTSTRAP_REPETITIONS,
                "seed": BOOTSTRAP_SEED,
                "unit": "whole sequence",
            },
            "true_q_role": "diagnostic grouping only",
        },
        "acceptance_gate": {
            "pooled_oof_delta_mean_gt": 0.0,
            "pooled_oof_delta_each_target_gt": 0.0,
            "paired_ci95_mean_lower_gt": 0.0,
            "minimum_positive_heldout_folds": 3,
            "final_map_must_change_at_least_one_route": True,
        },
        "resources": {**STAGE_REQUEST, "gpu_requested": False},
        "permissions": {
            "run_permission": False,
            "saved_artifact_read_permission": False,
            "external_data_read_permission": False,
            "fit_permission": False,
            "new_prediction_inference_permission": False,
            "u512_scoring_permission": False,
            "screen_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "source_files_sha256": {
            _relative(path): file_hash(path) for path in SOURCE_FILES
        },
        "output": {
            "path": _relative(OUTPUT),
            "must_be_absent_before_run": True,
            "write_mode": "exclusive",
        },
    }


def inspect_freeze(path: Path | str = DEFAULT_FREEZE) -> dict:
    freeze_path = Path(path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    value = _json(freeze_path)
    if (value.get("schema") != "research_v2_t02_selective_shrink_freeze_v1"
            or value.get("task_id") != TASK_ID
            or value.get("status") != "frozen_saved_moments_analysis_pending_run"):
        raise ValueError("unexpected T02-v2 freeze")
    expected = build_freeze_candidate()
    if _stable(value) != _stable(expected):
        raise ValueError("T02-v2 freeze differs from current sealed inputs or source")
    return {"path": freeze_path, "value": value, "sha256": file_hash(freeze_path)}


def require_authorization(path: Path | str, candidate: Mapping) -> dict:
    auth_path = Path(path)
    if not auth_path.is_absolute():
        auth_path = ROOT / auth_path
    value = _json(auth_path)
    required_true = (
        "split_accepted", "recipe_accepted", "budget_accepted",
        "run_permission", "saved_artifact_read_permission",
    )
    required_false = (
        "external_data_read_permission", "fit_permission",
        "new_prediction_inference_permission", "u512_scoring_permission",
        "screen_permission", "submission_permission", "commit_push_permission",
    )
    if (value.get("schema") != "research_v2_t02_selective_shrink_authorization_v1"
            or value.get("task_id") != TASK_ID
            or value.get("freeze_sha256") != candidate.get("sha256")
            or any(value.get(key) is not True for key in required_true)
            or any(value.get(key) is not False for key in required_false)
            or not isinstance(value.get("user_command"), str)
            or not value["user_command"].strip()):
        raise PermissionError("exact saved-moments analysis authorization required")
    return value


def pooled_metric(moments: np.ndarray) -> dict:
    value = np.asarray(moments, dtype=np.float64)
    if value.ndim != 3 or value.shape[1:] != (6, 2) or len(value) == 0:
        raise ValueError("moments must be non-empty [sequences,6,2]")
    score = bootstrap_scores(value, np.arange(len(value))[None, :])[0]
    if not np.isfinite(score).all():
        raise ValueError("pooled metric is undefined")
    return {
        "wp_t0": float(score[0]),
        "wp_t1": float(score[1]),
        "wp": float(score.mean()),
        "sequence_count": int(len(value)),
    }


def apply_policy(moments_by_alpha: Mapping[float, np.ndarray], routes: np.ndarray,
                 policy: Sequence[float]) -> np.ndarray:
    route_values = np.asarray(routes)
    if (route_values.ndim != 1 or not np.isin(route_values, np.arange(4)).all()):
        raise ValueError("routes must be one-dimensional values 0..3")
    policy_tuple = tuple(float(value) for value in policy)
    if len(policy_tuple) != 4 or any(value not in ALPHAS for value in policy_tuple):
        raise ValueError("policy must contain four frozen alpha values")
    arrays = {float(alpha): np.asarray(value, np.float64)
              for alpha, value in moments_by_alpha.items()}
    if set(arrays) != set(ALPHAS):
        raise ValueError("all frozen alpha moments are required")
    expected_shape = (len(route_values), 6, 2)
    if any(value.shape != expected_shape for value in arrays.values()):
        raise ValueError("alpha moments do not align with routes")
    selected = np.empty(expected_shape, np.float64)
    for route, alpha in enumerate(policy_tuple):
        mask = route_values == route
        selected[mask] = arrays[alpha][mask]
    return selected


def select_policy(moments_by_alpha: Mapping[float, np.ndarray], routes: np.ndarray,
                  indices: np.ndarray) -> dict:
    selected_indices = np.asarray(indices, dtype=np.int64)
    if (selected_indices.ndim != 1 or len(selected_indices) == 0
            or len(np.unique(selected_indices)) != len(selected_indices)
            or selected_indices.min() < 0 or selected_indices.max() >= len(routes)):
        raise ValueError("selection indices must be unique in-range positions")
    best = None
    for policy in product(ALPHAS, repeat=4):
        candidate = apply_policy(moments_by_alpha, routes, policy)
        metric = pooled_metric(candidate[selected_indices])
        rank = (-metric["wp"], float(sum(policy)), tuple(policy))
        if best is None or rank < best[0]:
            best = (rank, policy, metric)
    assert best is not None
    return {
        "policy_q1_q4": list(best[1]),
        "selection_metric": best[2],
        "candidate_count": CANDIDATE_COUNT,
    }


def _delta(candidate: Mapping, control: Mapping) -> dict:
    return {key: float(candidate[key]) - float(control[key])
            for key in ("wp_t0", "wp_t1", "wp")}


def _group_diagnostics(moments_by_alpha: Mapping[float, np.ndarray],
                       groups: np.ndarray) -> dict:
    output = {}
    for group in range(4):
        indices = np.flatnonzero(groups == group)
        raw = pooled_metric(moments_by_alpha[0.0][indices])
        variants = {}
        for alpha in ALPHAS:
            metric = pooled_metric(moments_by_alpha[alpha][indices])
            variants[f"{alpha:.2f}"] = {
                "metric": metric,
                "delta_to_raw": _delta(metric, raw),
            }
        output[f"q{group + 1}"] = {
            "sequence_count": int(len(indices)),
            "variants": variants,
        }
    return output


def _load_runtime_inputs() -> dict:
    static = _validate_static_inputs()
    seq_ix = np.asarray(static["seq_ix"], dtype=np.int64)
    result = _json(SELECTION_RESULT)
    moments_by_alpha = {}
    rows = None
    for alpha, name in VARIANT_BY_ALPHA.items():
        path = VARIANT_ROOT / name / "moments.npz"
        if file_hash(path) != result["metrics"][name]["moments_sha256"]:
            raise ValueError(f"variant changed after freeze: {name}")
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) != {"seq_ix", "moments", "rows", "names"}:
                raise ValueError(f"unexpected moments payload: {name}")
            if (not np.array_equal(arrays["seq_ix"], seq_ix)
                    or arrays["moments"].shape != (2048, 6, 2)
                    or arrays["moments"].dtype != np.float64
                    or arrays["names"].tolist() != list(MOMENT_NAMES)):
                raise ValueError(f"misaligned moments payload: {name}")
            current_rows = arrays["rows"].copy()
            if rows is None:
                rows = current_rows
            elif not np.array_equal(rows, current_rows):
                raise ValueError("variant row masks differ")
            moments_by_alpha[float(alpha)] = arrays["moments"].copy()

    manifest = _json(ROUTE_MANIFEST)
    routes = np.empty(len(seq_ix), dtype=np.int8)
    for index, seq in enumerate(seq_ix):
        path = ROUTE_ROOT / f"{index}.npz"
        if file_hash(path) != manifest["files_sha256"][path.name]:
            raise ValueError(f"saved route changed: {path.name}")
        with np.load(path, allow_pickle=False) as arrays:
            if (set(arrays.files)
                    != {"seq_ix", "route", "global_prediction", "specialist"}
                    or int(arrays["seq_ix"]) != int(seq)):
                raise ValueError(f"saved route payload changed: {path.name}")
            route = int(arrays["route"])
            if route not in range(4):
                raise ValueError(f"invalid saved route: {path.name}")
            routes[index] = route

    labels_doc = _json(LABELS)
    true_q = np.asarray([labels_doc["labels"][str(int(seq))] for seq in seq_ix],
                        dtype=np.int8)
    if not np.isin(true_q, np.arange(4)).all():
        raise ValueError("invalid frozen true-q diagnostics")
    return {
        "seq_ix": seq_ix,
        "folds": static["ordered_folds"],
        "moments_by_alpha": moments_by_alpha,
        "rows": rows,
        "predicted_routes": routes,
        "true_q": true_q,
    }


def analyze_loaded(inputs: Mapping) -> dict:
    seq_ix = np.asarray(inputs["seq_ix"], dtype=np.int64)
    moments_by_alpha = inputs["moments_by_alpha"]
    routes = np.asarray(inputs["predicted_routes"], dtype=np.int8)
    true_q = np.asarray(inputs["true_q"], dtype=np.int8)
    index_by_seq = {int(seq): index for index, seq in enumerate(seq_ix)}
    all_indices = np.arange(len(seq_ix), dtype=np.int64)
    raw_moments = moments_by_alpha[0.0]
    raw_metric = pooled_metric(raw_moments)
    oof_moments = np.empty_like(raw_moments)
    fold_index = np.empty(len(seq_ix), dtype=np.int8)
    fold_results = []

    for fold_id, fold_seq in enumerate(inputs["folds"]):
        heldout = np.asarray([index_by_seq[int(seq)] for seq in fold_seq], np.int64)
        train_mask = np.ones(len(seq_ix), dtype=np.bool_)
        train_mask[heldout] = False
        train = all_indices[train_mask]
        selection = select_policy(moments_by_alpha, routes, train)
        selected = apply_policy(
            moments_by_alpha, routes, selection["policy_q1_q4"]
        )
        oof_moments[heldout] = selected[heldout]
        fold_index[heldout] = fold_id
        control_metric = pooled_metric(raw_moments[heldout])
        candidate_metric = pooled_metric(selected[heldout])
        fold_results.append({
            "fold": fold_id,
            "train_sequence_count": int(len(train)),
            "heldout_sequence_count": int(len(heldout)),
            **selection,
            "heldout_raw_metric": control_metric,
            "heldout_candidate_metric": candidate_metric,
            "heldout_delta_to_raw": _delta(candidate_metric, control_metric),
        })

    oof_metric = pooled_metric(oof_moments)
    oof_delta = _delta(oof_metric, raw_metric)
    paired = paired_interval(oof_moments, raw_moments)
    final_selection = select_policy(moments_by_alpha, routes, all_indices)
    final_moments = apply_policy(
        moments_by_alpha, routes, final_selection["policy_q1_q4"]
    )
    final_metric = pooled_metric(final_moments)
    positive_folds = sum(
        fold["heldout_delta_to_raw"]["wp"] > 0.0 for fold in fold_results
    )
    checks = {
        "pooled_oof_delta_mean_positive": oof_delta["wp"] > 0.0,
        "pooled_oof_delta_t0_positive": oof_delta["wp_t0"] > 0.0,
        "pooled_oof_delta_t1_positive": oof_delta["wp_t1"] > 0.0,
        "paired_ci95_mean_lower_positive": paired["ci95_delta_mean"][0] > 0.0,
        "at_least_three_positive_heldout_folds": positive_folds >= 3,
        "final_map_changes_at_least_one_route": any(
            alpha > 0.0 for alpha in final_selection["policy_q1_q4"]
        ),
    }
    gate_passed = all(checks.values())
    return {
        "schema": "research_v2_t02_selective_shrink_result_v1",
        "task_id": TASK_ID,
        "status": (
            "meta_gate_pass_candidate_requires_new_evaluation_freeze"
            if gate_passed else "closed_no_stable_cross_fitted_meta_gain"
        ),
        "selection_membership": "exact ordered Meta2048",
        "membership_sha256": canonical_hash(seq_ix.tolist()),
        "candidate_family": {
            "alpha_grid": list(ALPHAS),
            "candidate_count": CANDIDATE_COUNT,
            "route_source": "saved predicted q",
            "true_q_influenced_selection": False,
        },
        "raw_metric": raw_metric,
        "cross_fitted_metric": oof_metric,
        "cross_fitted_delta_to_raw": oof_delta,
        "paired_to_raw": paired,
        "folds": fold_results,
        "positive_heldout_fold_count": int(positive_folds),
        "final_full_meta_selection": {
            **final_selection,
            "metric": final_metric,
            "delta_to_raw": _delta(final_metric, raw_metric),
        },
        "acceptance_gate": {
            "checks": checks,
            "passed": gate_passed,
            "u512_evaluation_permitted": False,
        },
        "diagnostics": {
            "by_predicted_q": _group_diagnostics(moments_by_alpha, routes),
            "by_true_q": _group_diagnostics(moments_by_alpha, true_q),
            "true_q_influenced_selection": False,
        },
        "external_data_read": False,
        "new_predictions_generated": False,
        "u512_read": False,
        "u512_scored": False,
        "_arrays": {
            "oof_moments": oof_moments,
            "raw_moments": raw_moments,
            "fold_index": fold_index,
            "final_moments": final_moments,
        },
    }


def run_analysis(authorization_path: Path | str = DEFAULT_AUTHORIZATION,
                 freeze_path: Path | str = DEFAULT_FREEZE) -> dict:
    candidate = inspect_freeze(freeze_path)
    authorization = require_authorization(authorization_path, candidate)
    if OUTPUT.exists():
        raise FileExistsError("T02-v2 output already exists")
    preflight = live_resource_snapshot("t02_selective_analysis", STAGE_REQUEST)
    inputs = _load_runtime_inputs()
    computed = analyze_loaded(inputs)
    arrays = computed.pop("_arrays")

    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "preflight.json", preflight, exclusive=True)
    write_json(OUTPUT / "protocol.json", {
        "freeze_path": _relative(candidate["path"]),
        "freeze_sha256": candidate["sha256"],
        "authorization_path": _relative(Path(authorization_path)
                                         if Path(authorization_path).is_absolute()
                                         else ROOT / authorization_path),
        "authorization_sha256": file_hash(
            Path(authorization_path) if Path(authorization_path).is_absolute()
            else ROOT / authorization_path
        ),
        "permissions": authorization,
        "created_utc": utc_now(),
    }, exclusive=True)
    np.savez(
        OUTPUT / "analysis_moments.npz",
        seq_ix=inputs["seq_ix"],
        oof_moments=arrays["oof_moments"],
        raw_moments=arrays["raw_moments"],
        final_moments=arrays["final_moments"],
        fold_index=arrays["fold_index"],
        predicted_route=inputs["predicted_routes"],
        true_q=inputs["true_q"],
        rows=inputs["rows"],
    )
    computed["evidence"] = {
        "freeze_sha256": candidate["sha256"],
        "authorization_sha256": file_hash(
            Path(authorization_path) if Path(authorization_path).is_absolute()
            else ROOT / authorization_path
        ),
        "preflight_sha256": file_hash(OUTPUT / "preflight.json"),
        "protocol_sha256": file_hash(OUTPUT / "protocol.json"),
        "analysis_moments_sha256": file_hash(OUTPUT / "analysis_moments.npz"),
    }
    computed["created_utc"] = utc_now()
    write_json(OUTPUT / "result.json", computed, exclusive=True)
    complete = {
        "status": "complete",
        "result_sha256": file_hash(OUTPUT / "result.json"),
        "analysis_moments_sha256": file_hash(OUTPUT / "analysis_moments.npz"),
        "gate_passed": computed["acceptance_gate"]["passed"],
        "u512_read": False,
        "u512_scored": False,
        "created_utc": utc_now(),
    }
    write_json(OUTPUT / "complete.json", complete, exclusive=True)
    return complete


def verify_analysis(freeze_path: Path | str = DEFAULT_FREEZE) -> dict:
    candidate = inspect_freeze(freeze_path)
    result_path = OUTPUT / "result.json"
    complete_path = OUTPUT / "complete.json"
    moments_path = OUTPUT / "analysis_moments.npz"
    if not all(path.is_file() for path in (result_path, complete_path, moments_path)):
        raise FileNotFoundError("T02-v2 analysis evidence is incomplete")
    result = _json(result_path)
    complete = _json(complete_path)
    if (complete.get("status") != "complete"
            or complete.get("result_sha256") != file_hash(result_path)
            or complete.get("analysis_moments_sha256") != file_hash(moments_path)
            or result.get("evidence", {}).get("freeze_sha256") != candidate["sha256"]
            or result.get("u512_read") is not False
            or result.get("u512_scored") is not False):
        raise ValueError("T02-v2 result seal failed")

    inputs = _load_runtime_inputs()
    recomputed = analyze_loaded(inputs)
    arrays = recomputed.pop("_arrays")
    comparable = {key: value for key, value in result.items()
                  if key not in {"created_utc", "evidence"}}
    if comparable != recomputed:
        raise ValueError("T02-v2 result does not replay from sealed inputs")
    with np.load(moments_path, allow_pickle=False) as saved:
        expected_keys = {
            "seq_ix", "oof_moments", "raw_moments", "final_moments",
            "fold_index", "predicted_route", "true_q", "rows",
        }
        if set(saved.files) != expected_keys:
            raise ValueError("unexpected T02-v2 analysis moments payload")
        checks = {
            "seq_ix": inputs["seq_ix"],
            "oof_moments": arrays["oof_moments"],
            "raw_moments": arrays["raw_moments"],
            "final_moments": arrays["final_moments"],
            "fold_index": arrays["fold_index"],
            "predicted_route": inputs["predicted_routes"],
            "true_q": inputs["true_q"],
            "rows": inputs["rows"],
        }
        if any(not np.array_equal(saved[name], expected)
               for name, expected in checks.items()):
            raise ValueError("T02-v2 analysis moments do not replay")
    return {
        "status": "analysis_evidence_pass",
        "result_sha256": file_hash(result_path),
        "gate_passed": result["acceptance_gate"]["passed"],
        "final_policy_q1_q4": result["final_full_meta_selection"]["policy_q1_q4"],
        "cross_fitted_delta_wp": result["cross_fitted_delta_to_raw"]["wp"],
        "u512_read": False,
        "u512_scored": False,
    }
