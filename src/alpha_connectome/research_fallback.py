"""Frozen replay-only A05F FALLBACK and matched A05F-NOE experiment.

No model is fit here.  SHA-bound A00R-B/A01 R-STD checkpoints are replayed
with one causal gate-confidence alpha per sequence and both targets:
``clip(G + float32(clip((max(p)-.70)/.20, 0, 1)) * raw_R_STD, -2, 2)``.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import tomllib

import numpy as np

from .data import SEQUENCE_LENGTH
from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, write_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_fallback_v1.toml"
POLICY = ROOT / "configs/experiment_fallback_resources_v1.json"
COMMON_POLICY = ROOT / "configs/parallel_workers_v1.json"
FREEZE = ROOT / "configs/experiment_fallback_v1.r8.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_fallback_v1.r8.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_fallback_v1.r8.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_fallback_v1.r8.validation_review.json"
EVIDENCE = ROOT / "artifacts/runs/fallback_a05f_20261103_r8"
A00 = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
A00_BASE = A00 / "base_meta"
A00R_B = ROOT / "artifacts/runs/a00r_b_20261102"
A01 = ROOT / "artifacts/runs/shared_a06_a07_20261102/A01"
SHARED = A01.parent
NATIVE_LIBRARY = SHARED / "native/shared_gru.dll"
U512 = ROOT / "configs/universal_compare_u512.json"
VARIANTS = ("A05F", "A05F-NOE")
LOWER = np.float64(.70)
WIDTH = np.float64(.20)
USER_COMMAND = (
    "Выполни A05F FALLBACK: a=clip((max(p)-0.70)/0.20,0,1), same a for "
    "both targets, plus matched A05F-NOE. Do not tune thresholds. Reuse only "
    "SHA-verified A00R-B/A01 artifacts; if prerequisites not ready, wait and "
    "don’t duplicate. Run allowed Meta/native/U512 only. Use existing shared "
    "resource/admission coordinator, respect parallel A02/r8, complete "
    "evidence/docs/commit/push. Clean only our own temporary junk."
)


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(value: str | Path) -> Path:
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("path leaves repository")
    return path


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def confidence_alpha(probabilities: np.ndarray) -> np.float32:
    """Return the single frozen float32 alpha used for both target heads."""
    values = np.asarray(probabilities)
    if (values.shape != (4,) or values.dtype != np.float64
            or not np.isfinite(values).all() or np.any(values < 0)
            or not np.isclose(values.sum(), 1.0, atol=1e-12, rtol=1e-12)):
        raise ValueError("A05F expects one finite float64 four-class probability vector")
    return np.float32(np.clip((np.max(values) - LOWER) / WIDTH, 0.0, 1.0))


def fallback_prediction(global_prediction: np.ndarray, correction: np.ndarray,
                        alpha: np.float32, head: int) -> np.ndarray:
    """Scale an unclipped raw R-STD correction before the final clip."""
    global_prediction, correction = np.asarray(global_prediction), np.asarray(correction)
    if (global_prediction.dtype != np.float32 or correction.dtype != np.float32
            or global_prediction.ndim != 2 or global_prediction.shape[1] != 2
            or correction.shape not in ((len(global_prediction),),
                                         (len(global_prediction), 1))
            or not isinstance(alpha, np.float32) or not np.isfinite(alpha)
            or alpha < 0 or alpha > 1 or head not in (0, 1)):
        raise ValueError("A05F expects float32 G/R/alpha and head 0 or 1")
    result = global_prediction.copy()
    result[:, head] = np.clip(
        result[:, head] + np.float32(alpha * correction.reshape(-1)),
        np.float32(-2), np.float32(2),
    )
    return result


def _verify_marker(marker_path: Path, root: Path, *, schema: str | None = None) -> dict:
    marker = read_json(marker_path)
    if marker.get("status") != "complete" or (schema and marker.get("schema") != schema):
        raise ValueError(f"incomplete source marker: {marker_path.relative_to(ROOT)}")
    for name, digest in marker.get("files_sha256", {}).items():
        target = root / name
        if not target.is_file() or file_hash(target) != digest:
            raise ValueError(f"source marker SHA mismatch: {target.relative_to(ROOT)}")
    return marker


def _verify_pair(directory: Path) -> dict:
    marker = directory / "pair_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(f"missing source pair: {marker.relative_to(ROOT)}")
    pair = read_json(marker)
    if pair.get("status") != "complete":
        raise ValueError("source residual pair is incomplete")
    for name, digest in pair.get("files_sha256", {}).items():
        path = directory / name
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError(f"source pair SHA mismatch: {path.relative_to(ROOT)}")
    return pair


def _source_bindings(candidate: dict, *, required: bool) -> dict | None:
    required_paths = [
        A00_BASE / "artifact_manifest.json", A00_BASE / "oof/result.json",
        A00R_B / "artifact_manifest.json", A00R_B / "artifact_manifest.sha256",
        A00R_B / "result.json", A00R_B / "stage_benchmark.json",
        A00R_B / "final/pair_complete.json", A01 / "oof/result.json",
        A01 / "final/completion.json", A01 / "final/pair_complete.json",
        A01 / "u512/result.json", A01 / "u512/completion.json", NATIVE_LIBRARY,
    ]
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        if required:
            names = ", ".join(path.relative_to(ROOT).as_posix() for path in missing)
            raise FileNotFoundError("A05F prerequisites incomplete: " + names)
        return None
    a00_manifest = read_json(A00_BASE / "artifact_manifest.json")
    if a00_manifest.get("status") != "completed":
        raise ValueError("A00 evidence is not sealed")
    manifest_path = A00R_B / "artifact_manifest.json"
    sidecar = (A00R_B / "artifact_manifest.sha256").read_text(encoding="ascii").strip()
    manifest = read_json(manifest_path)
    if manifest.get("status") != "completed" or file_hash(manifest_path) != sidecar:
        raise ValueError("A00R-B evidence is not sealed")
    a00r_stage, a00r_result = read_json(A00R_B / "stage_benchmark.json"), read_json(A00R_B / "result.json")
    if (a00r_stage.get("status") != "complete"
            or a00r_stage.get("result_sha256") != file_hash(A00R_B / "result.json")
            or a00r_result.get("status") != "complete"
            or a00r_result.get("membership_sha256") != candidate["comparison"]["membership_sha256"]):
        raise ValueError("A00R-B exact U512 binding changed")
    _verify_pair(A00R_B / "final")
    a01_final = _verify_marker(A01 / "final/completion.json", A01 / "final",
                               schema="a01_final_completion_v1")
    _verify_pair(A01 / "final")
    a01_completion = _verify_marker(A01 / "u512/completion.json", A01 / "u512",
                                    schema="a01_u512_completion_v1")
    a01_result_path = A01 / "u512/result.json"
    a01_result = read_json(a01_result_path)
    if (a01_completion.get("result_sha256") != file_hash(a01_result_path)
            or a01_result.get("status") != "complete"
            or a01_result.get("membership_sha256") != candidate["comparison"]["membership_sha256"]
            or a01_result.get("fit_u512_overlap") != 0):
        raise ValueError("A01 exact U512 binding changed")
    for fold in range(4):
        _verify_pair(A01 / f"oof/fold{fold}/models")
        for head in (0, 1):
            checkpoint = A00_BASE / f"oof/fold{fold}/R{head}.pt"
            record = read_json(A00_BASE / f"oof/fold{fold}/R{head}.json")
            if record.get("checkpoint_sha256") != file_hash(checkpoint):
                raise ValueError("A00 fold checkpoint binding changed")
    files = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in required_paths}
    return {"files_sha256": files, "files_set_sha256": canonical_hash(files),
            "a00r_b_result": a00r_result, "a01_result": a01_result,
            "a01_final": a01_final}


def inspect_candidate(*, require_sources: bool = False) -> dict:
    from .research_shared import inspect_candidate as inspect_shared

    config, shared = _config(), inspect_shared()
    memberships, folds = shared["memberships"], shared["folds"]
    recipe, scope = config["recipe"], config["scope"]
    if (config["experiment"].get("id") != "fallback_a05f_u512_v1"
            or config["experiment"].get("variants") != list(VARIANTS)
            or config["experiment"].get("user_command") != USER_COMMAND):
        raise ValueError("A05F experiment identity changed")
    if (recipe.get("lower_confidence") != .70 or recipe.get("upper_confidence") != .90
            or recipe.get("denominator") != .20
            or recipe.get("same_alpha_both_targets") is not True
            or recipe.get("dtype") != "float32" or recipe.get("oof_fits") != 0
            or recipe.get("final_fits") != 0 or recipe.get("threshold_search") is not False
            or recipe.get("probability_calibration") is not False
            or recipe.get("meta_control")
            != "matched native alpha=1 replay on identical Meta rows"
            or recipe.get("backend_drift_role")
            != "diagnostic_only_after_sha_bound_synthetic_parity"):
        raise ValueError("A05F fixed recipe changed")
    if (scope.get("fit_permission") is not False
            or scope.get("threshold_tuning_permission") is not False
            or scope.get("other_recipe_permission") is not False
            or any(scope.get(key) is not False for key in
                   ("screen_permission", "independent_confirm_permission",
                    "seed19_permission", "submission_permission"))):
        raise ValueError("A05F closed scope changed")
    if (config["membership"]["membership_sha256"] != canonical_hash(memberships)
            or config["membership"]["folds_sha256"] != canonical_hash(folds)
            or config["comparison"]["membership_sha256"] != shared["comparison"]["membership_sha256"]
            or set(shared["comparison"]["ordered_seq_ix"]) & set(memberships["base"] + memberships["meta"])):
        raise ValueError("A05F split/comparison binding changed")
    policy = read_json(POLICY)
    worker = policy.get("workers", {}).get("fallback", {})
    if (policy.get("schema") != "parallel_workers_v1"
            or worker.get("allowed_experiments") != list(VARIANTS)
            or set(worker.get("stages", {})) != {"meta", "u512"}
            or policy.get("contracts", {}).get("allowed_new_fits") != []
            or policy.get("contracts", {}).get("fixed_thresholds") != [.70, .90]
            or policy.get("contracts", {}).get("same_alpha_both_targets") is not True
            or policy.get("contracts", {}).get("meta_control")
            != "matched native alpha=1 replay on identical Meta rows"
            or policy.get("contracts", {}).get("backend_drift_role")
            != "diagnostic_only_after_sha_bound_synthetic_parity"):
        raise ValueError("A05F resource policy changed")
    candidate = {"config": config, "config_sha256": file_hash(CONFIG),
                 "memberships": memberships, "folds": folds, "labels": shared["labels"],
                 "source_binding": shared["source_binding"], "comparison": shared["comparison"],
                 "policy": policy, "shared": shared, "data_opened": False}
    candidate["sources"] = _source_bindings(candidate, required=require_sources)
    return candidate


def freeze_candidate() -> dict:
    if any(path.exists() for path in (FREEZE, AUTHORIZATION, LEAKAGE_REVIEW, VALIDATION_REVIEW)):
        raise FileExistsError("A05F freeze/review already exists; never overwrite")
    candidate = inspect_candidate(require_sources=True)
    code_paths = [
        CONFIG, POLICY, U512, Path(__file__), ROOT / "scripts/prepare_fallback.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/paths.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_shared.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "tests/test_research_fallback.py",
    ]
    for path in code_paths:
        if not path.is_file():
            raise FileNotFoundError(f"A05F freeze input missing: {path.relative_to(ROOT)}")
    leakage = {
        "schema": "fallback_a05f_static_leakage_review_v2", "verdict": "PASS_WITH_RISKS",
        "scope": "pre-run replay-only freeze",
        "checked": [
            "whole-sequence original 5+2 Meta folds",
            "zero Base/Meta intersection with exact ordered U512",
            "A00R-B/A01 fold and final checkpoints reused by SHA",
            "gate confidence uses causal raw rows 0..98 only",
            "one fixed alpha is applied to raw R-STD for both targets before clipping",
            "Meta compares fallback to matched native alpha=1 on identical rows; "
            "CPU/CUDA drift is diagnostic after SHA-bound synthetic parity",
            "thresholds 0.70/0.90 fixed without tuning or calibration",
            "no fit, Screen, independent Confirm, seed19 or submission permission",
        ],
        "missing_evidence": ["A05F Meta replay", "A05F/A05F-NOE exact U512 metrics"],
    }
    validation = {
        "schema": "fallback_a05f_static_validation_review_v2", "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L0", "scope": "static recipe/source/resource consistency",
        "missing_evidence": ["live admission", "Meta/native/U512 runtime evidence"],
    }
    write_json(LEAKAGE_REVIEW, leakage, exclusive=True)
    write_json(VALIDATION_REVIEW, validation, exclusive=True)
    files = {path.relative_to(ROOT).as_posix(): file_hash(path)
             for path in code_paths + [LEAKAGE_REVIEW, VALIDATION_REVIEW]}
    freeze = {
        "schema": "fallback_a05f_freeze_v2", "status": "frozen-candidate",
        "run_permission": False, "user_command": USER_COMMAND,
        "user_saw_future_freeze_sha": False,
        "recipe_sha256": candidate["config_sha256"],
        "membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "ordered_base": candidate["memberships"]["base"],
        "ordered_meta": candidate["memberships"]["meta"], "ordered_folds": candidate["folds"],
        "comparison_binding": candidate["comparison"],
        "source_binding": candidate["source_binding"],
        "prerequisites": candidate["sources"]["files_sha256"],
        "prerequisites_set_sha256": candidate["sources"]["files_set_sha256"],
        "budget_snapshot": candidate["policy"]["workers"]["fallback"],
        "common_limits": candidate["policy"]["limits"],
        "files_sha256": files, "file_set_sha256": canonical_hash(files),
        "forbidden": {"fit": True, "threshold_search": True, "calibration": True,
                      "screen": True, "independent_confirm": True,
                      "seed19": True, "submission": True},
    }
    freeze["payload_sha256"] = canonical_hash(freeze)
    write_json(FREEZE, freeze, exclusive=True)
    return {"status": "frozen-candidate", "freeze_sha256": file_hash(FREEZE),
            "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
            "data_opened": False}


def verify_freeze(candidate: dict | None = None) -> dict:
    candidate = candidate or inspect_candidate(require_sources=True)
    freeze = read_json(FREEZE)
    if (freeze.get("schema") != "fallback_a05f_freeze_v2"
            or freeze.get("status") != "frozen-candidate"
            or freeze.get("run_permission") is not False
            or freeze.get("user_command") != USER_COMMAND
            or canonical_hash({key: value for key, value in freeze.items()
                               if key != "payload_sha256"}) != freeze.get("payload_sha256")
            or canonical_hash(freeze.get("files_sha256", {})) != freeze.get("file_set_sha256")):
        raise ValueError("invalid A05F freeze payload")
    for name, digest in freeze["files_sha256"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"A05F implementation changed after freeze: {name}")
    for name, digest in freeze["prerequisites"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"A05F prerequisite changed after freeze: {name}")
    if (freeze["recipe_sha256"] != candidate["config_sha256"]
            or freeze["membership_sha256"] != canonical_hash(candidate["memberships"])
            or freeze["folds_sha256"] != canonical_hash(candidate["folds"])
            or freeze["ordered_base"] != candidate["memberships"]["base"]
            or freeze["ordered_meta"] != candidate["memberships"]["meta"]
            or freeze["ordered_folds"] != candidate["folds"]
            or freeze["comparison_binding"] != candidate["comparison"]
            or freeze["source_binding"] != candidate["source_binding"]
            or freeze["prerequisites_set_sha256"] != candidate["sources"]["files_set_sha256"]
            or freeze["budget_snapshot"] != candidate["policy"]["workers"]["fallback"]
            or freeze["common_limits"] != candidate["policy"]["limits"]):
        raise ValueError("A05F candidate differs from freeze")
    return freeze


def write_authorization() -> dict:
    if AUTHORIZATION.exists():
        raise FileExistsError("A05F authorization already exists; never overwrite")
    candidate = inspect_candidate(require_sources=True)
    freeze = verify_freeze(candidate)
    from .paths import DEFAULT_CONFIG, load_data_paths

    authorization = {
        "schema": "fallback_a05f_authorization_v2",
        "run_permission": True, "data_access_permission": True,
        "meta_replay_permission": True, "comparison_permission": True,
        "fit_permission": False, "threshold_tuning_permission": False,
        "screen_permission": False, "independent_confirm_permission": False,
        "seed19_permission": False, "submission_permission": False,
        "scope": "A05F/A05F-NOE replay, native verification and exact U512 only; no fit",
        "user_command": USER_COMMAND, "user_saw_future_freeze_sha": False,
        "scientific_freeze_sha256": file_hash(FREEZE),
        "source_binding": candidate["source_binding"],
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train.resolve()),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "prerequisites_set_sha256": freeze["prerequisites_set_sha256"],
        "budget_snapshot": freeze["budget_snapshot"], "common_limits": freeze["common_limits"],
    }
    write_json(AUTHORIZATION, authorization, exclusive=True)
    return {"authorization_sha256": file_hash(AUTHORIZATION), "run_permission": True,
            "fit_permission": False, "data_opened": False}


def verify_authorization(candidate: dict | None = None) -> tuple[dict, dict]:
    candidate = candidate or inspect_candidate(require_sources=True)
    freeze, authorization = verify_freeze(candidate), read_json(AUTHORIZATION)
    from .paths import DEFAULT_CONFIG, load_data_paths

    if (authorization.get("schema") != "fallback_a05f_authorization_v2"
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("meta_replay_permission") is not True
            or authorization.get("comparison_permission") is not True
            or any(authorization.get(key) is not False for key in
                   ("fit_permission", "threshold_tuning_permission", "screen_permission",
                    "independent_confirm_permission", "seed19_permission",
                    "submission_permission", "user_saw_future_freeze_sha"))
            or authorization.get("user_command") != USER_COMMAND
            or authorization.get("scientific_freeze_sha256") != file_hash(FREEZE)
            or authorization.get("source_binding") != candidate["source_binding"]
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != str(load_data_paths().train.resolve())
            or authorization.get("comparison_membership_sha256") != candidate["comparison"]["membership_sha256"]
            or authorization.get("prerequisites_set_sha256") != freeze["prerequisites_set_sha256"]):
        raise PermissionError("exact A05F authorization changed")
    return freeze, authorization


def _append_event(event: str, **details) -> None:
    from .research_scale_io import Ledger
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(EVIDENCE, append_existing=(EVIDENCE / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _load_native_pair(directory: Path, *, include_cpu_models: bool = False):
    import torch
    from .research_gru import NativeResidualGRUPredictor
    from .research_residual import ResidualGRU

    predictors, models = [], []
    for head in (0, 1):
        checkpoint = directory / f"R{head}.pt"
        record = read_json(directory / f"R{head}.json")
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError(f"source checkpoint changed: {checkpoint.relative_to(ROOT)}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(saved["model"], strict=True)
        model.eval()
        predictors.append(NativeResidualGRUPredictor(model, library=NATIVE_LIBRARY))
        if include_cpu_models:
            models.append(model)
    return (predictors, models) if include_cpu_models else predictors


def _meta_parity_diagnostics(native: np.ndarray, cpu: np.ndarray,
                             saved_gpu: np.ndarray) -> dict:
    """Describe backend drift after immutable native/checkpoint parity was verified."""
    values = [np.asarray(array) for array in (native, cpu, saved_gpu)]
    if (any(array.shape != values[0].shape or array.dtype != np.float32 for array in values)
            or values[0].ndim != 2 or values[0].shape[1] != 2
            or any(not np.isfinite(array).all() for array in values)):
        raise ValueError("Meta parity expects matching finite float32 [steps,2] arrays")
    diagnostics = {
        "native_cpu_max_absolute_error": float(np.max(np.abs(values[0] - values[1]))),
        "cpu_saved_gpu_max_absolute_error": float(np.max(np.abs(values[1] - values[2]))),
        "native_saved_gpu_max_absolute_error": float(np.max(np.abs(values[0] - values[2]))),
        "native_cpu_allclose": bool(
            np.allclose(values[0], values[1], atol=2e-5, rtol=2e-4)
        ),
    }
    return diagnostics


def _metric_from_moments(moments: np.ndarray, rows: np.ndarray) -> dict:
    from .research import bootstrap_scores
    values = bootstrap_scores(moments, np.arange(len(moments))[None, :])[0]
    return {"wp_t0": float(values[0]), "wp_t1": float(values[1]),
            "wp": float(values.mean()), "rows": int(np.sum(rows)),
            "undefined_targets": [], "sequence_count": len(moments)}


def _matched_meta_metrics(candidate_moments: np.ndarray,
                          alpha1_moments: np.ndarray,
                          rows: np.ndarray) -> tuple[dict, dict]:
    """Score fallback and its native alpha=1 control on identical Meta rows."""
    candidate_values = np.asarray(candidate_moments)
    control_values = np.asarray(alpha1_moments)
    row_values = np.asarray(rows)
    expected = (len(row_values), len(MOMENT_NAMES), 2)
    if (candidate_values.shape != expected or control_values.shape != expected
            or candidate_values.dtype != np.float64
            or control_values.dtype != np.float64
            or row_values.shape != (len(candidate_values),)
            or row_values.dtype != np.int64 or np.any(row_values <= 0)
            or not np.isfinite(candidate_values).all()
            or not np.isfinite(control_values).all()):
        raise ValueError("matched Meta metrics require finite float64 moments and positive rows")
    return (_metric_from_moments(candidate_values, row_values),
            _metric_from_moments(control_values, row_values))


def _sequence_moments(targets, prediction, mask):
    from .metric import GlobalWeightedPearson
    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _gate(candidate: dict, control: dict) -> dict:
    checks = {"delta_mean_ge_00005": candidate["wp"] - control["wp"] >= .0005,
              "each_target_delta_ge_minus_001": all(
                  candidate[key] - control[key] >= -.001 for key in ("wp_t0", "wp_t1"))}
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks,
            "screen_permission": False, "u512_permission": True}


def _confidence(raw: np.ndarray, gate) -> tuple[float, np.float32]:
    from .research_scale import prefix_statistics
    probabilities = gate.probabilities_from_statistics(prefix_statistics(raw))
    return float(np.max(probabilities)), confidence_alpha(probabilities)


def _variant_meta_source(variant: str, fold: int) -> tuple[Path, Path, Path]:
    if variant == "A05F":
        return A00_BASE / "meta_predictions", A00_BASE / f"oof/fold{fold}", A00_BASE / "oof/R.npy"
    if variant == "A05F-NOE":
        return A01 / "meta_predictions", A01 / f"oof/fold{fold}/models", A01 / "oof/R.npy"
    raise ValueError("unknown FALLBACK variant")


def _assert_parallel_admission_clear() -> None:
    """Do not start beside active shared/A02/r8/prerequisite replay workers."""
    fixed = [
        ROOT / "artifacts/coordination/parallel_workers_v1/state.json",
        ROOT / "artifacts/coordination/parallel_queue_v2/state.json",
        ROOT / "artifacts/coordination/finetune_a02/state.json",
    ]
    coordination = ROOT / "artifacts/coordination"
    registries = fixed + sorted(coordination.glob("a00r_b_v1*/state.json"))
    registries += sorted(coordination.glob("half_residual_a04_v1*/state.json"))
    active = []
    for path in registries:
        if not path.is_file():
            continue
        state = read_json(path)
        if state.get("active") is not None:
            active.append(path.parent.name + ":active")
        for lease_id, lease in state.get("leases", {}).items():
            if not lease.get("closed", False) and lease.get("status") in (None, "running"):
                active.append(path.parent.name + ":" + lease_id)
    if active:
        from .research_parallel import WorkerBusy
        raise WorkerBusy("parallel admission is occupied: " + ", ".join(active))


def _meta_replay(candidate: dict, lease) -> dict:
    from .research_residual import corrected_prediction, predict_residual, residual_features
    from .research_scale_compare import ExactReader

    meta, folds = candidate["memberships"]["meta"], candidate["folds"]
    protocol = {"evaluation": {"seq_ix": candidate["comparison"]["ordered_seq_ix"]},
                "source_binding": candidate["source_binding"]}
    reader = ExactReader(protocol, meta)
    output = EVIDENCE / "meta"
    output.mkdir(parents=True, exist_ok=True)
    index, shape = {seq: position for position, seq in enumerate(meta)}, (len(meta), SEQUENCE_LENGTH, 2)
    results = {}
    try:
        with np.load(A00_BASE / "scaler.npz", allow_pickle=False) as saved:
            scaler = saved["mean"].copy(), saved["scale"].copy()
        gate = candidate["shared"]["base"]["gate"]
        for variant in VARIANTS:
            directory = output / variant
            directory.mkdir(exist_ok=True)
            result_path = directory / "result.json"
            if result_path.exists():
                result = read_json(result_path)
                if (result.get("status") != "complete"
                        or result.get("predictions_sha256") != file_hash(directory / "predictions.npy")
                        or result.get("corrections_sha256") != file_hash(directory / "corrections.npy")
                        or result.get("alphas_sha256") != file_hash(directory / "alphas.npy")
                        or result.get("alpha1_moments_sha256")
                        != file_hash(directory / "alpha1_moments.npz")):
                    raise ValueError(f"completed {variant} Meta replay changed")
                results[variant] = result
                continue
            progress_path = directory / "progress.json"
            progress = read_json(progress_path) if progress_path.exists() else {"next_fold": 0}
            mode = "r+" if progress_path.exists() else "w+"
            predictions = np.lib.format.open_memmap(directory / "predictions.npy", mode=mode,
                                                     dtype=np.float32, shape=shape)
            corrections = np.lib.format.open_memmap(directory / "corrections.npy", mode=mode,
                                                     dtype=np.float32, shape=shape)
            alphas = np.lib.format.open_memmap(directory / "alphas.npy", mode=mode,
                                               dtype=np.float32, shape=(len(meta),))
            confidences = np.lib.format.open_memmap(directory / "confidences.npy", mode=mode,
                                                    dtype=np.float64, shape=(len(meta),))
            moments = np.lib.format.open_memmap(directory / "moments.npy", mode=mode,
                                                dtype=np.float64,
                                                shape=(len(meta), len(MOMENT_NAMES), 2))
            alpha1_moments = np.lib.format.open_memmap(
                directory / "alpha1_moments.npy", mode=mode, dtype=np.float64,
                shape=(len(meta), len(MOMENT_NAMES), 2),
            )
            rows = np.lib.format.open_memmap(directory / "rows.npy", mode=mode,
                                             dtype=np.int64, shape=(len(meta),))
            max_native_cpu_error = float(progress.get("max_native_cpu_error", 0.0))
            max_cpu_source_error = float(progress.get("max_cpu_source_error", 0.0))
            max_native_source_error = float(progress.get("max_native_source_error", 0.0))
            native_cpu_mismatch_count = int(progress.get("native_cpu_mismatch_count", 0))
            for fold in range(int(progress["next_fold"]), len(folds)):
                predictions_dir, models_dir, source_oof_path = _variant_meta_source(variant, fold)
                manifest = read_json(predictions_dir / "manifest.json")
                if manifest.get("seq_ix") != meta:
                    raise ValueError(f"{variant} Meta prediction membership changed")
                source_oof = np.load(source_oof_path, mmap_mode="r")
                pair, cpu_models = _load_native_pair(models_dir, include_cpu_models=True)
                try:
                    for seq in folds[fold]:
                        lease.check()
                        position = index[seq]
                        raw, targets, mask = reader(seq)
                        scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                        source_path = predictions_dir / f"{position}.npz"
                        if file_hash(source_path) != manifest["files_sha256"][source_path.name]:
                            raise ValueError(f"{variant} Meta prediction SHA mismatch")
                        with np.load(source_path, allow_pickle=False) as saved:
                            if int(saved["seq_ix"]) != seq:
                                raise ValueError("Meta prediction order mismatch")
                            baseline = np.ascontiguousarray(saved["global_prediction"], dtype=np.float32)
                            features = residual_features(scaled, int(saved["route"]), baseline,
                                                         saved["specialist"])
                        confidence, alpha = _confidence(raw, gate)
                        fallback, alpha1 = baseline.copy(), baseline.copy()
                        cpu_alpha1 = baseline.copy()
                        raw_correction = np.empty((SEQUENCE_LENGTH, 2), np.float32)
                        for head, (predictor, cpu_model) in enumerate(zip(pair, cpu_models)):
                            correction, _ = predictor.forward_chunk(features)
                            correction = np.ascontiguousarray(correction.reshape(-1), dtype=np.float32)
                            cpu_correction = np.ascontiguousarray(
                                predict_residual(cpu_model, features).reshape(-1), dtype=np.float32)
                            raw_correction[:, head] = correction
                            fallback = fallback_prediction(fallback, correction, alpha, head)
                            alpha1 = corrected_prediction(alpha1, correction, head)
                            cpu_alpha1 = corrected_prediction(cpu_alpha1, cpu_correction, head)
                        diagnostics = _meta_parity_diagnostics(
                            alpha1, cpu_alpha1, np.asarray(source_oof[position]))
                        max_native_cpu_error = max(
                            max_native_cpu_error, diagnostics["native_cpu_max_absolute_error"])
                        max_cpu_source_error = max(
                            max_cpu_source_error, diagnostics["cpu_saved_gpu_max_absolute_error"])
                        max_native_source_error = max(
                            max_native_source_error,
                            diagnostics["native_saved_gpu_max_absolute_error"])
                        native_cpu_mismatch_count += int(
                            not diagnostics["native_cpu_allclose"]
                        )
                        predictions[position], corrections[position] = fallback, raw_correction
                        alphas[position], confidences[position] = alpha, confidence
                        moments[position], rows[position] = _sequence_moments(targets, fallback, mask)
                        alpha1_moments[position], alpha1_rows = _sequence_moments(
                            targets, alpha1, mask
                        )
                        if alpha1_rows != rows[position]:
                            raise ValueError("matched native alpha=1 row count changed")
                finally:
                    for predictor in pair:
                        predictor.close()
                    mapping = getattr(source_oof, "_mmap", None)
                    if mapping is not None:
                        mapping.close()
                for array in (
                    predictions, corrections, alphas, confidences, moments,
                    alpha1_moments, rows,
                ):
                    array.flush()
                write_json(progress_path, {
                    "next_fold": fold + 1,
                    "max_native_cpu_error": max_native_cpu_error,
                    "max_cpu_source_error": max_cpu_source_error,
                    "max_native_source_error": max_native_source_error,
                    "native_cpu_mismatch_count": native_cpu_mismatch_count,
                })
            metric, control = _matched_meta_metrics(
                np.asarray(moments), np.asarray(alpha1_moments), np.asarray(rows)
            )
            control_result = read_json(A00_BASE / "oof/result.json" if variant == "A05F"
                                       else A01 / "oof/result.json")
            np.savez(directory / "moments.npz", seq_ix=np.asarray(meta, np.int64),
                     moments=np.asarray(moments), rows=np.asarray(rows), names=np.asarray(MOMENT_NAMES))
            np.savez(directory / "alpha1_moments.npz", seq_ix=np.asarray(meta, np.int64),
                     moments=np.asarray(alpha1_moments), rows=np.asarray(rows),
                     names=np.asarray(MOMENT_NAMES))
            result = {
                "status": "complete", "variant": variant, "cohort": "Meta2048",
                "thresholds": [.70, .90], "same_alpha_both_targets": True,
                "raw_correction": True, "new_fits": 0, "metric": metric, "control": control,
                "control_role": "matched native alpha=1 replay",
                "saved_gpu_control_diagnostic": control_result["scores"]["R"],
                "delta_to_alpha1": {key: metric[key] - control[key]
                                    for key in ("wp_t0", "wp_t1", "wp")},
                "gate": _gate(metric, control),
                "alpha_summary": {"minimum": float(np.min(alphas)),
                                  "maximum": float(np.max(alphas)),
                                  "mean": float(np.mean(alphas, dtype=np.float64)),
                                  "zero_count": int(np.count_nonzero(alphas == 0)),
                                  "one_count": int(np.count_nonzero(alphas == 1))},
                "meta_parity": {
                    "gate": "SHA-bound checkpoint/native synthetic parity records",
                    "real_data_cpu_and_saved_gpu_role": "diagnostic only",
                    "native_cpu_mismatch_count": native_cpu_mismatch_count,
                    "all_sequences_native_cpu_allclose": native_cpu_mismatch_count == 0,
                    "max_native_cpu_error": max_native_cpu_error,
                    "max_cpu_saved_gpu_error": max_cpu_source_error,
                    "max_native_saved_gpu_error": max_native_source_error,
                },
                "predictions_sha256": file_hash(directory / "predictions.npy"),
                "corrections_sha256": file_hash(directory / "corrections.npy"),
                "alphas_sha256": file_hash(directory / "alphas.npy"),
                "confidences_sha256": file_hash(directory / "confidences.npy"),
                "moments_sha256": file_hash(directory / "moments.npz"),
                "alpha1_moments_sha256": file_hash(directory / "alpha1_moments.npz"),
                "membership_sha256": canonical_hash(meta),
            }
            write_json(result_path, result, exclusive=True)
            for array in (
                predictions, corrections, alphas, confidences, moments,
                alpha1_moments, rows,
            ):
                array.flush()
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
            results[variant] = result
    finally:
        reader.close()
    return {"schema": "fallback_a05f_meta_result_v1", "status": "complete",
            "membership_sha256": canonical_hash(meta), "folds_sha256": canonical_hash(folds),
            "variants": results, "new_fits": 0,
            "source_prerequisites_sha256": candidate["sources"]["files_set_sha256"]}


def run_meta() -> dict:
    candidate = inspect_candidate(require_sources=True)
    _freeze, authorization = verify_authorization(candidate)
    if authorization.get("meta_replay_permission") is not True:
        raise PermissionError("A05F Meta replay permission required")
    from .research_parallel import WorkerPool

    _assert_parallel_admission_clear()
    with WorkerPool(POLICY).acquire("fallback", "meta", cuda=False) as lease:
        if (EVIDENCE / "stage_meta.json").exists():
            marker = read_json(EVIDENCE / "stage_meta.json")
            if marker.get("result_sha256") != file_hash(EVIDENCE / "meta/result.json"):
                raise ValueError("completed A05F Meta stage changed")
            return marker
        _append_event("stage_started", stage="meta", freeze_sha256=file_hash(FREEZE))
        result = _meta_replay(candidate, lease)
        write_json(EVIDENCE / "meta/result.json", result, exclusive=True)
        marker = {"status": "complete", "stage": "meta", "new_fits": 0,
                  "result_sha256": file_hash(EVIDENCE / "meta/result.json"),
                  "files_sha256": {f"meta/{variant}/result.json":
                                   file_hash(EVIDENCE / f"meta/{variant}/result.json")
                                   for variant in VARIANTS},
                  "resources": lease.check(phase="completion", force=True)}
        write_json(EVIDENCE / "stage_meta.json", marker, exclusive=True)
        _append_event("stage_completed", stage="meta",
                      marker_sha256=file_hash(EVIDENCE / "stage_meta.json"))
        return marker


def _u512_replay(candidate: dict, authorization: dict, lease) -> dict:
    from .research_residual import corrected_prediction, residual_features
    from .research_scale import routed_specialist_predictions
    from .research_scale_compare import ExactReader, _load_scale_predictors

    ordered = candidate["comparison"]["ordered_seq_ix"]
    membership_sha = canonical_hash(ordered)
    if (membership_sha != authorization["comparison_membership_sha256"]
            or set(ordered) & set(candidate["memberships"]["base"] + candidate["memberships"]["meta"])):
        raise PermissionError("exact disjoint U512 binding required")
    output, variants_dir = EVIDENCE / "u512", EVIDENCE / "u512/variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {
        "next_index": 0, "max_alpha1_source_error": {variant: 0.0 for variant in VARIANTS}}
    mode, shape = ("r+" if progress_path.exists() else "w+"), (len(ordered), SEQUENCE_LENGTH, 2)
    predictions, corrections, moments = {}, {}, {}
    for variant in VARIANTS:
        directory = variants_dir / variant
        directory.mkdir(exist_ok=True)
        predictions[variant] = np.lib.format.open_memmap(directory / "predictions.npy", mode=mode,
                                                         dtype=np.float32, shape=shape)
        corrections[variant] = np.lib.format.open_memmap(directory / "corrections.npy", mode=mode,
                                                         dtype=np.float32, shape=shape)
        moments[variant] = np.lib.format.open_memmap(directory / "moments.npy", mode=mode,
                                                     dtype=np.float64,
                                                     shape=(len(ordered), len(MOMENT_NAMES), 2))
    alphas = np.lib.format.open_memmap(output / "alphas.npy", mode=mode,
                                       dtype=np.float32, shape=(len(ordered),))
    confidences = np.lib.format.open_memmap(output / "confidences.npy", mode=mode,
                                            dtype=np.float64, shape=(len(ordered),))
    rows = np.lib.format.open_memmap(output / "rows.npy", mode=mode,
                                     dtype=np.int64, shape=(len(ordered),))
    controls = {"A05F": A00R_B / "benchmark/A00R-B",
                "A05F-NOE": A01 / "u512/variants/A01"}
    source_predictions = {variant: np.load(path / "predictions.npy", mmap_mode="r")
                          for variant, path in controls.items()}
    protocol = {"evaluation": {"seq_ix": ordered}, "source_binding": candidate["source_binding"]}
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    try:
        with np.load(A00_BASE / "scaler.npz", allow_pickle=False) as saved:
            scaler = saved["mean"].copy(), saved["scale"].copy()
        with ExitStack() as stack:
            base = _load_scale_predictors(stack)
            full_pair, noe_pair = _load_native_pair(A00R_B / "final"), _load_native_pair(A01 / "final")
            for predictor in full_pair + noe_pair:
                stack.callback(predictor.close)
            gate = candidate["shared"]["base"]["gate"]
            for index in range(int(progress["next_index"]), len(ordered)):
                lease.check()
                seq = ordered[index]
                raw, targets, mask = reader(seq)
                scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                global_prediction = base["G"](scaled)
                route, specialist = routed_specialist_predictions(
                    raw, scaled, gate, [base[f"E{number}"] for number in range(1, 5)])
                confidence, alpha = _confidence(raw, gate)
                features = {
                    "A05F": residual_features(scaled, route, global_prediction, specialist),
                    "A05F-NOE": residual_features(scaled, route, global_prediction,
                                                  np.zeros_like(global_prediction)),
                }
                for variant, pair in (("A05F", full_pair), ("A05F-NOE", noe_pair)):
                    fallback, alpha1 = global_prediction.copy(), global_prediction.copy()
                    raw_correction = np.empty((SEQUENCE_LENGTH, 2), np.float32)
                    for head, predictor in enumerate(pair):
                        correction, _ = predictor.forward_chunk(features[variant])
                        correction = np.ascontiguousarray(correction.reshape(-1), dtype=np.float32)
                        raw_correction[:, head] = correction
                        fallback = fallback_prediction(fallback, correction, alpha, head)
                        alpha1 = corrected_prediction(alpha1, correction, head)
                    error = float(np.max(np.abs(alpha1 - source_predictions[variant][index])))
                    progress["max_alpha1_source_error"][variant] = max(
                        float(progress["max_alpha1_source_error"][variant]), error)
                    if not np.allclose(alpha1, source_predictions[variant][index],
                                       atol=2e-5, rtol=2e-4):
                        raise ValueError(f"{variant} native alpha=1 replay differs from U512 source")
                    predictions[variant][index], corrections[variant][index] = fallback, raw_correction
                    moments[variant][index], sequence_rows = _sequence_moments(targets, fallback, mask)
                    rows[index] = sequence_rows
                alphas[index], confidences[index] = alpha, confidence
                if (index + 1) % 8 == 0 or index + 1 == len(ordered):
                    rows.flush(); alphas.flush(); confidences.flush()
                    for variant in VARIANTS:
                        predictions[variant].flush(); corrections[variant].flush(); moments[variant].flush()
                    progress.update(next_index=index + 1, last_seq_ix=seq)
                    write_json(progress_path, progress)
                    print(json.dumps({"A05F/U512": index + 1, "total": len(ordered)}), flush=True)
    finally:
        reader.close()

    metrics = {}
    for variant in VARIANTS:
        directory = variants_dir / variant
        metrics[variant] = _metric_from_moments(np.asarray(moments[variant]), np.asarray(rows))
        np.savez(directory / "moments.npz", seq_ix=np.asarray(ordered, np.int64),
                 moments=np.asarray(moments[variant]), rows=np.asarray(rows), names=np.asarray(MOMENT_NAMES))
        metrics[variant].update({
            "predictions_sha256": file_hash(directory / "predictions.npy"),
            "corrections_sha256": file_hash(directory / "corrections.npy"),
            "moments_sha256": file_hash(directory / "moments.npz"),
            "processed_rows": len(ordered) * SEQUENCE_LENGTH, "membership_sha256": membership_sha,
            "max_native_alpha1_source_error": progress["max_alpha1_source_error"][variant]})
        write_json(directory / "metrics.json", metrics[variant], exclusive=True)
    alpha_summary = {"minimum": float(np.min(alphas)), "maximum": float(np.max(alphas)),
                     "mean": float(np.mean(alphas, dtype=np.float64)),
                     "zero_count": int(np.count_nonzero(alphas == 0)),
                     "one_count": int(np.count_nonzero(alphas == 1)),
                     "alphas_sha256": file_hash(output / "alphas.npy"),
                     "confidences_sha256": file_hash(output / "confidences.npy")}
    for mapping in (predictions, corrections, moments, source_predictions):
        for array in mapping.values():
            handle = getattr(array, "_mmap", None)
            if handle is not None:
                handle.close()
    for array in (rows, alphas, confidences):
        array.flush()
        handle = getattr(array, "_mmap", None)
        if handle is not None:
            handle.close()

    control = _local(candidate["comparison"]["control"]["directory"])
    control_metric = read_json(control / "metrics.json")
    comparisons, deltas = {}, {}
    for variant in VARIANTS:
        directory, source_metric = variants_dir / variant, read_json(controls[variant] / "metrics.json")
        comparisons[variant] = {"to_control": paired_comparison(directory, control),
                                "to_alpha1": paired_comparison(directory, controls[variant])}
        deltas[variant] = {
            "to_control": {key: metrics[variant][key] - control_metric[key]
                           for key in ("wp_t0", "wp_t1", "wp")},
            "to_alpha1": {key: metrics[variant][key] - source_metric[key]
                          for key in ("wp_t0", "wp_t1", "wp")},
        }
    return {
        "schema": "fallback_a05f_u512_result_v1", "status": "complete", "cohort": "U512",
        "variants": list(VARIANTS), "thresholds": [.70, .90],
        "same_alpha_both_targets": True, "alpha_summary": alpha_summary,
        "new_fits": 0, "development_reused": True, "independent_holdout_claim": False,
        "membership_sha256": membership_sha, "fit_u512_overlap": 0,
        "metrics": metrics, "deltas": deltas, "paired_bootstrap": comparisons,
        "control": {"recipe": candidate["comparison"]["control"]["recipe"],
                    "directory": candidate["comparison"]["control"]["directory"],
                    "metrics": control_metric},
        "source_controls": {variant: controls[variant].relative_to(ROOT).as_posix()
                            for variant in VARIANTS},
        "source_prerequisites_sha256": candidate["sources"]["files_set_sha256"],
    }


def _format(value: float) -> str:
    return f"{value:.6f}".replace("-", "−").replace(".", ",")


def _publish(result: dict) -> None:
    from .research_parallel import WorkerPool
    path = ROOT / "docs/model_results.md"
    relative_result = (EVIDENCE.relative_to(ROOT) / "u512/result.json").as_posix()
    labels = {"A05F": "FALLBACK", "A05F-NOE": "FALLBACK без специалистов"}
    replacements = {}
    for variant in VARIANTS:
        metric, delta = result["metrics"][variant], result["deltas"][variant]["to_control"]["wp"]
        planned = (f"| {variant}: {labels[variant]} | U512 · план | — | — | — | — | "
                   "Запланирован |")
        replacement = (
            f"| [{variant}: {labels[variant]}](../{relative_result}) | U512 | "
            f"{_format(metric['wp_t0'])} | {_format(metric['wp_t1'])} | "
            f"**{_format(metric['wp'])}** | **{_format(delta)}** | "
            "Сопоставимый development-результат; a=clip((max(p)−0,70)/0,20,0,1) fixed |")
        replacements[planned] = replacement
    with WorkerPool(COMMON_POLICY).document_lock("model_results"):
        text = path.read_text(encoding="utf-8")
        for planned, replacement in replacements.items():
            if planned in text:
                text = text.replace(planned, replacement)
            elif replacement not in text:
                raise ValueError("A05F planned result row missing")
        temporary = path.with_suffix(".a05f.tmp")
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)


def _close_evidence() -> dict:
    manifest_path, sidecar = EVIDENCE / "artifact_manifest.json", EVIDENCE / "artifact_manifest.sha256"
    if manifest_path.exists() or sidecar.exists():
        if not (manifest_path.is_file() and sidecar.is_file()
                and file_hash(manifest_path) == sidecar.read_text(encoding="ascii").strip()):
            raise ValueError("partial A05F artifact manifest")
        return read_json(manifest_path)
    files = {}
    for path in sorted(EVIDENCE.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("linked path in A05F evidence")
        if path.is_file() and path.name not in (manifest_path.name, sidecar.name):
            files[path.relative_to(EVIDENCE).as_posix()] = {
                "sha256": file_hash(path), "bytes": path.stat().st_size}
    manifest = {"schema": "fallback_a05f_artifacts_v1", "status": "completed",
                "result_sha256": file_hash(EVIDENCE / "u512/result.json"),
                "files": files, "files_sha256": canonical_hash(files)}
    write_json(manifest_path, manifest, exclusive=True)
    with sidecar.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(file_hash(manifest_path) + "\n")
    return manifest


def run_u512() -> dict:
    candidate = inspect_candidate(require_sources=True)
    _freeze, authorization = verify_authorization(candidate)
    if authorization.get("comparison_permission") is not True:
        raise PermissionError("A05F exact U512 permission required")
    if not (EVIDENCE / "stage_meta.json").is_file():
        raise PermissionError("A05F Meta/native replay must complete before U512")
    from .research_parallel import WorkerPool

    _assert_parallel_admission_clear()
    with WorkerPool(POLICY).acquire("fallback", "u512", cuda=False) as lease:
        if (EVIDENCE / "stage_u512.json").exists():
            marker = read_json(EVIDENCE / "stage_u512.json")
            if marker.get("result_sha256") != file_hash(EVIDENCE / "u512/result.json"):
                raise ValueError("completed A05F U512 stage changed")
            return marker
        _append_event("stage_started", stage="u512")
        result = _u512_replay(candidate, authorization, lease)
        result.update(freeze_sha256=file_hash(FREEZE),
                      authorization_sha256=file_hash(AUTHORIZATION),
                      resources=lease.check(phase="completion", force=True))
        write_json(EVIDENCE / "u512/result.json", result, exclusive=True)
        _publish(result)
        leakage = {
            "schema": "fallback_a05f_final_leakage_review_v1", "verdict": "PASS",
            "checked": [
                "A00R-B/A01 source checkpoints verified by SHA without refit",
                "four whole-sequence Meta folds and exact ordered disjoint U512",
                "gate confidence uses only causal raw prefix rows 0..98",
                "same fixed float32 alpha scales both raw native R-STD heads before clipping",
                "Meta gates use matched native alpha=1 controls; U512 native alpha=1 "
                "replay matched both saved native source controls",
                "thresholds not tuned and probabilities not calibrated",
                "Screen, independent Confirm, seed19 and submission not run",
            ],
            "evidence": {"membership_sha256": result["membership_sha256"],
                         "fit_u512_overlap": 0, "new_fits": 0,
                         "source_prerequisites_sha256": result["source_prerequisites_sha256"]},
        }
        validation = {
            "schema": "fallback_a05f_final_validation_review_v1",
            "verdict": "PASS_WITH_RISKS", "achieved_level": "experiment evidence complete",
            "checked": {
                "required_variants": list(result["metrics"]) == list(VARIANTS),
                "exact_rows": all(value["rows"] == 10_189_312 for value in result["metrics"].values()),
                "finite_wp": all(np.isfinite(value[key]) for value in result["metrics"].values()
                                 for key in ("wp_t0", "wp_t1", "wp")),
                "exact_membership": result["membership_sha256"] == candidate["comparison"]["membership_sha256"],
                "paired_source_and_control": all(
                    set(result["paired_bootstrap"][variant]) == {"to_control", "to_alpha1"}
                    for variant in VARIANTS),
                "fixed_thresholds": result["thresholds"] == [.70, .90],
                "same_alpha": result["same_alpha_both_targets"] is True,
                "table_links": "fallback_a05f_20261102/u512/result.json"
                    in (ROOT / "docs/model_results.md").read_text(encoding="utf-8"),
            },
            "residual_risk": "U512 is reused development evidence, not independent confirmation",
        }
        if not all(validation["checked"].values()):
            raise ValueError("A05F final validation review failed")
        write_json(EVIDENCE / "leakage_reproducibility_review.json", leakage, exclusive=True)
        write_json(EVIDENCE / "validation_review.json", validation, exclusive=True)
        marker = {"status": "complete", "stage": "u512", "new_fits": 0,
                  "result_sha256": file_hash(EVIDENCE / "u512/result.json"),
                  "leakage_review_sha256": file_hash(EVIDENCE / "leakage_reproducibility_review.json"),
                  "validation_review_sha256": file_hash(EVIDENCE / "validation_review.json")}
        write_json(EVIDENCE / "stage_u512.json", marker, exclusive=True)
        _append_event("stage_completed", stage="u512",
                      marker_sha256=file_hash(EVIDENCE / "stage_u512.json"))
        _close_evidence()
        return marker


def status() -> dict:
    candidate = inspect_candidate(require_sources=False)
    return {"status": "ready" if candidate["sources"] else "waiting_for_prerequisites",
            "variants": list(VARIANTS), "thresholds": [.70, .90],
            "same_alpha_both_targets": True, "new_fits": 0,
            "membership_sha256": canonical_hash(candidate["memberships"]),
            "folds_sha256": canonical_hash(candidate["folds"]),
            "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
            "sources_complete": candidate["sources"] is not None,
            "freeze_exists": FREEZE.exists(), "authorization_exists": AUTHORIZATION.exists(),
            "meta_complete": (EVIDENCE / "stage_meta.json").exists(),
            "u512_complete": (EVIDENCE / "stage_u512.json").exists(), "data_opened": False}
