"""Frozen replay-only A04 HALF and matched A04-NOE experiment.

The runner never fits a model.  It replays SHA-bound A00/A01 fold and final
R-STD checkpoints, applies exactly float32 beta=0.5 to the raw correction, and
scores Meta2048 plus exact ordered U512 under a WorkerPool lease.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import tomllib

import numpy as np

from .data import SEQUENCE_LENGTH
from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, utc_now, write_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_half_residual_v1.toml"
POLICY = ROOT / "configs/experiment_half_residual_resources_v1.json"
FREEZE = ROOT / "configs/experiment_half_residual_v1.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_half_residual_v1.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_half_residual_v1.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_half_residual_v1.validation_review.json"
ADMISSION_REVISION = ROOT / "configs/experiment_half_residual_v1.admission_revision.json"
RUNTIME_REVISION = ROOT / "configs/experiment_half_residual_v1.runtime_revision.json"
EVIDENCE = ROOT / "artifacts/runs/half_residual_a04_20261102"
A00 = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
A00_BASE = A00 / "base_meta"
A00R_B = ROOT / "artifacts/runs/a00r_b_20261102"
A01 = ROOT / "artifacts/runs/shared_a06_a07_20261102/A01"
SHARED = A01.parent
NATIVE_LIBRARY = SHARED / "native/shared_gru.dll"
U512 = ROOT / "configs/universal_compare_u512.json"
VARIANTS = ("A04", "A04-NOE")
BETA = np.float32(0.5)
USER_COMMAND = (
    "Выполни A04 HALF с фиксированным beta=0.5 для обеих целей и matched "
    "A04-NOE по утверждённому плану. Переиспользуй только SHA-проверенные "
    "A00R-B/A01 artifacts; если они ещё не готовы, жди и не переобучай их. "
    "Выполни допустимые Meta/native/U512 проверки этого рецепта. Не подбирай "
    "beta и не запускай A05F."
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


def half_prediction(global_prediction: np.ndarray, correction: np.ndarray,
                    head: int) -> np.ndarray:
    """Apply the frozen HALF formula without recovering R from clipped output."""
    global_prediction = np.asarray(global_prediction)
    correction = np.asarray(correction)
    if (global_prediction.dtype != np.float32 or correction.dtype != np.float32
            or global_prediction.ndim != 2 or global_prediction.shape[1] != 2
            or correction.shape not in ((len(global_prediction),),
                                         (len(global_prediction), 1))
            or head not in (0, 1)):
        raise ValueError("HALF expects float32 G[steps,2] and raw R[steps]")
    raw = correction.reshape(-1)
    result = global_prediction.copy()
    result[:, head] = np.clip(
        np.clip(result[:, head], np.float32(-2), np.float32(2))
        + np.float32(BETA * raw),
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
        A00_BASE / "oof/R.npy", A00_BASE / "meta_predictions/manifest.json",
        A00R_B / "artifact_manifest.json", A00R_B / "artifact_manifest.sha256",
        A00R_B / "result.json", A00R_B / "stage_benchmark.json",
        A00R_B / "final/pair_complete.json", A01 / "oof/result.json",
        A01 / "oof/R.npy", A01 / "meta_predictions/manifest.json",
        A01 / "final/completion.json", A01 / "final/pair_complete.json",
        A01 / "u512/result.json", A01 / "u512/completion.json",
        A01 / "u512/leakage_reproducibility_review.json",
        A01 / "u512/validation_review.json", NATIVE_LIBRARY,
    ]
    for fold in range(4):
        required_paths.extend([
            A00_BASE / f"oof/fold{fold}/R{head}.{suffix}"
            for head in (0, 1) for suffix in ("pt", "json")
        ])
        models = A01 / f"oof/fold{fold}/models"
        required_paths.extend([
            models / name for name in (
                "R0.pt", "R0.json", "R0.parity.json",
                "R1.pt", "R1.json", "R1.parity.json", "LIN.npz", "pair_complete.json",
            )
        ])
    required_paths.extend([
        A01 / "final" / name for name in (
            "R0.pt", "R0.json", "R0.parity.json",
            "R1.pt", "R1.json", "R1.parity.json", "LIN.npz",
        )
    ])
    required_paths.extend([
        A01 / "u512/variants/A01" / name
        for name in ("predictions.npy", "moments.npz", "metrics.json")
    ])
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        if required:
            names = ", ".join(path.relative_to(ROOT).as_posix() for path in missing)
            raise FileNotFoundError("A04 prerequisites incomplete: " + names)
        return None

    a00_manifest = read_json(A00_BASE / "artifact_manifest.json")
    if a00_manifest.get("status") != "completed":
        raise ValueError("A00 evidence is not sealed")
    a00r_manifest_path = A00R_B / "artifact_manifest.json"
    a00r_sidecar = (A00R_B / "artifact_manifest.sha256").read_text(encoding="ascii").strip()
    a00r_manifest = read_json(a00r_manifest_path)
    if (a00r_manifest.get("status") != "completed"
            or file_hash(a00r_manifest_path) != a00r_sidecar):
        raise ValueError("A00R-B evidence is not sealed")
    a00r_stage = read_json(A00R_B / "stage_benchmark.json")
    a00r_result = read_json(A00R_B / "result.json")
    if (a00r_stage.get("status") != "complete"
            or a00r_stage.get("result_sha256") != file_hash(A00R_B / "result.json")
            or a00r_result.get("status") != "complete"
            or a00r_result.get("membership_sha256")
                != candidate["comparison"]["membership_sha256"]):
        raise ValueError("A00R-B exact U512 result binding changed")
    a00r_pair = _verify_pair(A00R_B / "final")
    if a00r_pair.get("training_membership_sha256") != canonical_hash(
            candidate["memberships"]["meta"]):
        raise ValueError("A00R-B final training membership changed")

    a01_final = _verify_marker(
        A01 / "final/completion.json", A01 / "final", schema="a01_final_completion_v1"
    )
    _verify_pair(A01 / "final")
    if (a01_final.get("membership_sha256")
            != canonical_hash(candidate["memberships"]["meta"])):
        raise ValueError("A01 final training membership changed")
    a01_completion = _verify_marker(
        A01 / "u512/completion.json", A01 / "u512", schema="a01_u512_completion_v1"
    )
    a01_result_path = A01 / "u512/result.json"
    a01_result = read_json(a01_result_path)
    if (a01_completion.get("result_sha256") != file_hash(a01_result_path)
            or a01_completion.get("leakage_review_sha256") != file_hash(
                A01 / "u512/leakage_reproducibility_review.json")
            or a01_completion.get("validation_review_sha256") != file_hash(
                A01 / "u512/validation_review.json")
            or a01_result.get("status") != "complete"
            or a01_result.get("membership_sha256")
                != candidate["comparison"]["membership_sha256"]
            or a01_result.get("fit_u512_overlap") != 0):
        raise ValueError("A01 exact U512 result binding changed")

    for fold in range(4):
        a01_models = A01 / f"oof/fold{fold}/models"
        _verify_pair(a01_models)
        expected_train = [seq for seq in candidate["memberships"]["meta"]
                          if seq not in frozenset(candidate["folds"][fold])]
        for head in (0, 1):
            checkpoint = A00_BASE / f"oof/fold{fold}/R{head}.pt"
            record = read_json(A00_BASE / f"oof/fold{fold}/R{head}.json")
            a01_checkpoint = a01_models / f"R{head}.pt"
            a01_record = read_json(a01_models / f"R{head}.json")
            if (record.get("checkpoint_sha256") != file_hash(checkpoint)
                    or record.get("train_ids") != expected_train
                    or a01_record.get("checkpoint_sha256") != file_hash(a01_checkpoint)
                    or a01_record.get("train_ids") != expected_train):
                raise ValueError("A00 fold checkpoint binding changed")
    for head in (0, 1):
        final_record = read_json(A01 / f"final/R{head}.json")
        if final_record.get("train_ids") != candidate["memberships"]["meta"]:
            raise ValueError("A01 final checkpoint membership changed")

    files = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in required_paths}
    return {
        "files_sha256": files,
        "files_set_sha256": canonical_hash(files),
        "a00r_b_result": a00r_result,
        "a01_result": a01_result,
        "a01_final": a01_final,
    }


def inspect_candidate(*, require_sources: bool = False) -> dict:
    from .research_shared import inspect_candidate as inspect_shared

    config = _config()
    shared = inspect_shared()
    memberships, folds = shared["memberships"], shared["folds"]
    if (config.get("experiment", {}).get("id") != "half_residual_a04_u512_v1"
            or config["experiment"].get("variants") != list(VARIANTS)
            or config["experiment"].get("user_command") != USER_COMMAND):
        raise ValueError("A04 experiment identity changed")
    recipe = config["recipe"]
    if (recipe.get("beta_t0") != .5 or recipe.get("beta_t1") != .5
            or recipe.get("dtype") != "float32" or recipe.get("oof_fits") != 0
            or recipe.get("final_fits") != 0 or recipe.get("beta_search") is not False):
        raise ValueError("A04 fixed HALF recipe changed")
    if recipe.get("formula") != (
            "clip(float32(clipped_G + float32(0.5) * raw_R_STD), -2, 2)"):
        raise ValueError("A04 HALF operation order changed")
    expected_reuse = {
        "a00_root": A00, "a00_oof": A00_BASE / "oof/result.json",
        "a00_meta_predictions": A00_BASE / "meta_predictions",
        "a00r_b_root": A00R_B, "a00r_b_final": A00R_B / "final/pair_complete.json",
        "a00r_b_result": A00R_B / "result.json",
        "a00r_b_manifest": A00R_B / "artifact_manifest.json",
        "a01_root": A01, "a01_oof": A01 / "oof/result.json",
        "a01_final": A01 / "final/completion.json",
        "a01_u512": A01 / "u512/result.json",
        "a01_u512_completion": A01 / "u512/completion.json",
        "native_library": NATIVE_LIBRARY,
    }
    if (any(_local(config["reuse"].get(key, "")) != path
            for key, path in expected_reuse.items())
            or config["reuse"].get("refit_sources") is not False):
        raise ValueError("A04 source reuse paths changed")
    scope = config["scope"]
    if (scope.get("fit_permission") is not False
            or scope.get("a05f_permission") is not False
            or scope.get("other_recipe_permission") is not False
            or any(scope.get(key) is not False for key in
                   ("screen_permission", "independent_confirm_permission",
                    "seed19_permission", "submission_permission"))):
        raise ValueError("A04 closed scope changed")
    if (config["membership"]["membership_sha256"] != canonical_hash(memberships)
            or config["membership"]["folds_sha256"] != canonical_hash(folds)
            or config["comparison"]["membership_sha256"]
                != shared["comparison"]["membership_sha256"]
            or set(shared["comparison"]["ordered_seq_ix"])
                & set(memberships["base"] + memberships["meta"])):
        raise ValueError("A04 split/comparison binding changed")
    comparison = config["comparison"]
    if (comparison.get("name") != "U512" or comparison.get("sequence_count") != 512
            or comparison.get("processed_rows") != 10_240_000
            or comparison.get("scored_rows") != 10_189_312
            or comparison.get("development_reused") is not True
            or comparison.get("independent_holdout_claim") is not False
            or _local(comparison.get("binding", "")) != U512
            or _local(comparison.get("control_directory", ""))
                != _local(shared["comparison"]["control"]["directory"])):
        raise ValueError("A04 exact U512 comparison contract changed")
    policy = read_json(POLICY)
    worker = policy.get("workers", {}).get("half", {})
    if (policy.get("schema") != "parallel_workers_v1"
            or worker.get("allowed_experiments") != list(VARIANTS)
            or set(worker.get("stages", {})) != {"meta", "u512"}
            or policy.get("limits", {}).get("max_owned_disk_bytes", 0)
                <= worker.get("max_disk_bytes", 0)
            or policy.get("contracts", {}).get("allowed_new_fits") != []
            or policy.get("contracts", {}).get("fixed_beta") != [.5, .5]):
        raise ValueError("A04 resource policy changed")
    candidate = {
        "config": config, "config_sha256": file_hash(CONFIG),
        "memberships": memberships, "folds": folds, "labels": shared["labels"],
        "source_binding": shared["source_binding"], "comparison": shared["comparison"],
        "policy": policy, "shared": shared, "data_opened": False,
    }
    candidate["sources"] = _source_bindings(candidate, required=require_sources)
    return candidate


def freeze_candidate() -> dict:
    if any(path.exists() for path in (FREEZE, AUTHORIZATION, LEAKAGE_REVIEW, VALIDATION_REVIEW)):
        raise FileExistsError("A04 freeze/review already exists; never overwrite")
    candidate = inspect_candidate(require_sources=True)
    code_paths = [
        CONFIG, POLICY, ADMISSION_REVISION, RUNTIME_REVISION, U512, Path(__file__),
        ROOT / "scripts/prepare_half_residual.py",
        ROOT / "src/alpha_connectome/research_shared.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/paths.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_meta.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/research_runtime.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research_scale_resources.py",
        ROOT / "tests/test_research_half_residual.py",
        ROOT / "tests/reproduce_half_residual_native_source.py",
    ]
    for path in code_paths:
        if not path.is_file():
            raise FileNotFoundError(f"A04 freeze input missing: {path.relative_to(ROOT)}")
    leakage = {
        "schema": "half_residual_static_leakage_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "scope": "pre-run replay-only freeze",
        "checked": [
            "whole-sequence original 5+2 Meta folds",
            "zero Base/Meta intersection with exact ordered U512",
            "A00/A01 fold and final checkpoints reused by SHA",
            "raw R-STD correction is scaled before final clipping",
            "beta fixed at float32 0.5 for both targets",
            "no fit, Screen, independent Confirm, seed19, A05F or submission permission",
        ],
        "missing_evidence": ["A04 Meta replay", "A04/A04-NOE exact U512 metrics"],
    }
    validation = {
        "schema": "half_residual_static_validation_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L0",
        "scope": "static recipe/source/resource consistency",
        "missing_evidence": ["live admission", "Meta/native/U512 runtime evidence"],
    }
    write_json(LEAKAGE_REVIEW, leakage, exclusive=True)
    write_json(VALIDATION_REVIEW, validation, exclusive=True)
    files = {path.relative_to(ROOT).as_posix(): file_hash(path)
             for path in code_paths + [LEAKAGE_REVIEW, VALIDATION_REVIEW]}
    freeze = {
        "schema": "half_residual_a04_freeze_v1", "status": "frozen-candidate",
        "run_permission": False, "user_command": USER_COMMAND,
        "user_saw_future_freeze_sha": False,
        "recipe_sha256": candidate["config_sha256"],
        "membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "ordered_base": candidate["memberships"]["base"],
        "ordered_meta": candidate["memberships"]["meta"],
        "ordered_folds": candidate["folds"],
        "comparison_binding": candidate["comparison"],
        "source_binding": candidate["source_binding"],
        "prerequisites": candidate["sources"]["files_sha256"],
        "prerequisites_set_sha256": candidate["sources"]["files_set_sha256"],
        "budget_snapshot": candidate["policy"]["workers"]["half"],
        "common_limits": candidate["policy"]["limits"],
        "files_sha256": files, "file_set_sha256": canonical_hash(files),
        "forbidden": {"fit": True, "beta_search": True, "A05F": True,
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
    if (freeze.get("schema") != "half_residual_a04_freeze_v1"
            or freeze.get("status") != "frozen-candidate"
            or freeze.get("run_permission") is not False
            or freeze.get("user_command") != USER_COMMAND
            or canonical_hash({key: value for key, value in freeze.items()
                               if key != "payload_sha256"}) != freeze.get("payload_sha256")
            or canonical_hash(freeze.get("files_sha256", {}))
                != freeze.get("file_set_sha256")):
        raise ValueError("invalid A04 freeze payload")
    for name, digest in freeze["files_sha256"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"A04 implementation changed after freeze: {name}")
    for name, digest in freeze["prerequisites"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"A04 prerequisite changed after freeze: {name}")
    if (freeze["recipe_sha256"] != candidate["config_sha256"]
            or freeze["membership_sha256"] != canonical_hash(candidate["memberships"])
            or freeze["folds_sha256"] != canonical_hash(candidate["folds"])
            or freeze["ordered_base"] != candidate["memberships"]["base"]
            or freeze["ordered_meta"] != candidate["memberships"]["meta"]
            or freeze["ordered_folds"] != candidate["folds"]
            or freeze["comparison_binding"] != candidate["comparison"]
            or freeze["source_binding"] != candidate["source_binding"]
            or freeze["prerequisites_set_sha256"]
                != candidate["sources"]["files_set_sha256"]
            or freeze["budget_snapshot"] != candidate["policy"]["workers"]["half"]
            or freeze["common_limits"] != candidate["policy"]["limits"]):
        raise ValueError("A04 candidate differs from freeze")
    return freeze


def write_authorization() -> dict:
    if AUTHORIZATION.exists():
        raise FileExistsError("A04 authorization already exists; never overwrite")
    candidate = inspect_candidate(require_sources=True)
    freeze = verify_freeze(candidate)
    from .paths import DEFAULT_CONFIG, load_data_paths

    authorization = {
        "schema": "half_residual_a04_authorization_v1",
        "run_permission": True, "data_access_permission": True,
        "meta_replay_permission": True, "comparison_permission": True,
        "fit_permission": False, "screen_permission": False,
        "independent_confirm_permission": False, "seed19_permission": False,
        "submission_permission": False, "a05f_permission": False,
        "scope": "A04/A04-NOE replay, native verification and exact U512 only; no fit",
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
    freeze = verify_freeze(candidate)
    authorization = read_json(AUTHORIZATION)
    from .paths import DEFAULT_CONFIG, load_data_paths

    if (authorization.get("schema") != "half_residual_a04_authorization_v1"
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("meta_replay_permission") is not True
            or authorization.get("comparison_permission") is not True
            or any(authorization.get(key) is not False for key in
                   ("fit_permission", "screen_permission", "independent_confirm_permission",
                    "seed19_permission", "submission_permission", "a05f_permission",
                    "user_saw_future_freeze_sha"))
            or authorization.get("user_command") != USER_COMMAND
            or authorization.get("scientific_freeze_sha256") != file_hash(FREEZE)
            or authorization.get("source_binding") != candidate["source_binding"]
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != str(load_data_paths().train.resolve())
            or authorization.get("comparison_membership_sha256")
                != candidate["comparison"]["membership_sha256"]
            or authorization.get("prerequisites_set_sha256")
                != freeze["prerequisites_set_sha256"]):
        raise PermissionError("exact A04 authorization changed")
    return freeze, authorization


def _append_event(event: str, **details) -> None:
    from .research_scale_io import Ledger
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(EVIDENCE, append_existing=(EVIDENCE / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _load_native_pair(directory: Path):
    import torch
    from .research_gru import NativeResidualGRUPredictor
    from .research_residual import ResidualGRU

    predictors = []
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
    return predictors


def _native_pair_parity(directory: Path) -> dict:
    """Gate an immutable residual pair against CPU Torch, not historical GPU output."""
    import torch
    from .research_gru import check_residual_synthetic_parity
    from .research_residual import ResidualGRU

    checks = {}
    checkpoints = {}
    for head in (0, 1):
        checkpoint = directory / f"R{head}.pt"
        record = read_json(directory / f"R{head}.json")
        digest = file_hash(checkpoint)
        if record.get("checkpoint_sha256") != digest:
            raise ValueError(f"source checkpoint changed: {checkpoint.relative_to(ROOT)}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(saved["model"], strict=True)
        model.eval()
        checks[f"R{head}"] = check_residual_synthetic_parity(
            model, steps=SEQUENCE_LENGTH, library=NATIVE_LIBRARY
        )
        checkpoints[f"R{head}.pt"] = digest
    return {
        "schema": "half_residual_native_pair_parity_v1",
        "status": "pass",
        "reference": "CPU Torch snapshot of the exact checkpoint",
        "historical_oof_role": "SHA-bound numerical audit only",
        "checkpoints_sha256": checkpoints,
        "checks": checks,
    }


def _source_replay_audit(actual: np.ndarray, historical: np.ndarray) -> dict:
    """Measure CPU-native drift from historical OOF without treating OOF as parity."""
    actual = np.asarray(actual)
    historical = np.asarray(historical)
    if (actual.dtype != np.float32 or historical.dtype != np.float32
            or actual.shape != historical.shape or actual.ndim != 2
            or actual.shape[1] != 2 or not np.isfinite(actual).all()
            or not np.isfinite(historical).all()):
        raise ValueError("source replay audit expects finite float32 [steps,2] arrays")
    difference = np.abs(actual - historical)
    outside = ~np.isclose(actual, historical, atol=2e-5, rtol=2e-4)
    return {
        "max_abs_error": float(difference.max(initial=np.float32(0))),
        "mean_abs_error": float(difference.mean(dtype=np.float64)),
        "outside_native_tolerance": int(np.count_nonzero(outside)),
        "elements": int(actual.size),
        "reference_role": "historical GPU OOF audit; not CPU native parity gate",
    }


def _metric_from_moments(moments: np.ndarray, rows: np.ndarray) -> dict:
    from .research import bootstrap_scores
    values = bootstrap_scores(moments, np.arange(len(moments))[None, :])[0]
    return {"wp_t0": float(values[0]), "wp_t1": float(values[1]),
            "wp": float(values.mean()), "rows": int(np.sum(rows)),
            "undefined_targets": [], "sequence_count": len(moments)}


def _sequence_moments(targets, prediction, mask):
    from .metric import GlobalWeightedPearson
    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _gate(candidate: dict, control: dict) -> dict:
    checks = {
        "delta_mean_ge_00005": candidate["wp"] - control["wp"] >= .0005,
        "each_target_delta_ge_minus_001": all(
            candidate[key] - control[key] >= -.001 for key in ("wp_t0", "wp_t1")
        ),
    }
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks,
            "screen_permission": False, "u512_permission": True}


def _variant_meta_source(variant: str, fold: int) -> tuple[Path, Path, Path]:
    if variant == "A04":
        return (A00_BASE / "meta_predictions", A00_BASE / f"oof/fold{fold}",
                A00_BASE / "oof/R.npy")
    if variant == "A04-NOE":
        return (A01 / "meta_predictions", A01 / f"oof/fold{fold}/models",
                A01 / "oof/R.npy")
    raise ValueError("unknown HALF variant")


def _meta_replay(candidate: dict, authorization: dict, lease) -> dict:
    from .research_residual import corrected_prediction
    from .research_scale_compare import ExactReader
    from .research_scale_experiment import MetaView, SequenceView

    meta, folds = candidate["memberships"]["meta"], candidate["folds"]
    protocol = {"evaluation": {"seq_ix": candidate["comparison"]["ordered_seq_ix"]},
                "source_binding": candidate["source_binding"]}
    reader = ExactReader(protocol, meta)
    output = EVIDENCE / "meta"
    output.mkdir(parents=True, exist_ok=True)
    index = {seq: position for position, seq in enumerate(meta)}
    shape = (len(meta), SEQUENCE_LENGTH, 2)
    results = {}
    try:
        with np.load(A00_BASE / "scaler.npz", allow_pickle=False) as saved:
            scaler = (saved["mean"].copy(), saved["scale"].copy())
        scaled = SequenceView(reader, meta, scaler=scaler, check=lease.check)
        for variant in VARIANTS:
            directory = output / variant
            directory.mkdir(exist_ok=True)
            result_path = directory / "result.json"
            if result_path.exists():
                result = read_json(result_path)
                if (result.get("status") != "complete"
                        or result.get("predictions_sha256")
                            != file_hash(directory / "predictions.npy")
                        or result.get("corrections_sha256")
                            != file_hash(directory / "corrections.npy")):
                    raise ValueError(f"completed {variant} Meta replay changed")
                results[variant] = result
                continue
            progress_path = directory / "progress.json"
            progress = read_json(progress_path) if progress_path.exists() else {"next_fold": 0}
            mode = "r+" if progress_path.exists() else "w+"
            predictions = np.lib.format.open_memmap(
                directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape
            )
            corrections = np.lib.format.open_memmap(
                directory / "corrections.npy", mode=mode, dtype=np.float32, shape=shape
            )
            moments = np.lib.format.open_memmap(
                directory / "moments.npy", mode=mode, dtype=np.float64,
                shape=(len(meta), len(MOMENT_NAMES), 2),
            )
            rows = np.lib.format.open_memmap(
                directory / "rows.npy", mode=mode, dtype=np.int64, shape=(len(meta),)
            )
            max_source_error = float(progress.get("max_beta1_source_error", 0.0))
            source_violation_count = int(progress.get("source_violation_count", 0))
            source_element_count = int(progress.get("source_element_count", 0))
            parity_files = dict(progress.get("native_parity_files_sha256", {}))
            for fold in range(int(progress["next_fold"]), len(folds)):
                predictions_dir, models_dir, source_oof_path = _variant_meta_source(variant, fold)
                source_oof = np.load(source_oof_path, mmap_mode="r")
                view = MetaView(scaled, predictions_dir, meta, folds[fold])
                if variant == "A04":
                    parity_path = directory / f"fold{fold}.native_parity.json"
                    if parity_path.exists():
                        parity = read_json(parity_path)
                        expected = {
                            f"R{head}.pt": file_hash(models_dir / f"R{head}.pt")
                            for head in (0, 1)
                        }
                        if (parity.get("status") != "pass"
                                or parity.get("checkpoints_sha256") != expected):
                            raise ValueError("completed A04 native parity changed")
                    else:
                        parity = _native_pair_parity(models_dir)
                        write_json(parity_path, parity, exclusive=True)
                    parity_files[parity_path.name] = file_hash(parity_path)
                pair = _load_native_pair(models_dir)
                try:
                    for seq in folds[fold]:
                        lease.check()
                        position = index[seq]
                        values, targets, mask = view.get(seq)
                        baseline = np.ascontiguousarray(values[:, 116:118], dtype=np.float32)
                        half = baseline.copy()
                        beta1 = baseline.copy()
                        raw = np.empty((SEQUENCE_LENGTH, 2), np.float32)
                        for head, predictor in enumerate(pair):
                            correction, _ = predictor.forward_chunk(values)
                            correction = np.ascontiguousarray(correction.reshape(-1), dtype=np.float32)
                            raw[:, head] = correction
                            half = half_prediction(half, correction, head)
                            beta1 = corrected_prediction(beta1, correction, head)
                        audit = _source_replay_audit(beta1, source_oof[position])
                        max_source_error = max(max_source_error, audit["max_abs_error"])
                        source_violation_count += audit["outside_native_tolerance"]
                        source_element_count += audit["elements"]
                        predictions[position] = half
                        corrections[position] = raw
                        moments[position], rows[position] = _sequence_moments(targets, half, mask)
                finally:
                    for predictor in pair:
                        predictor.close()
                    mapping = getattr(source_oof, "_mmap", None)
                    if mapping is not None:
                        mapping.close()
                for array in (predictions, corrections, moments, rows):
                    array.flush()
                write_json(progress_path, {
                    "next_fold": fold + 1,
                    "max_beta1_source_error": max_source_error,
                    "source_violation_count": source_violation_count,
                    "source_element_count": source_element_count,
                    "native_parity_files_sha256": parity_files,
                })
            metric = _metric_from_moments(np.asarray(moments), np.asarray(rows))
            control_result = read_json(
                A00_BASE / "oof/result.json" if variant == "A04" else A01 / "oof/result.json"
            )
            control = control_result["scores"]["R"]
            np.savez(directory / "moments.npz", seq_ix=np.asarray(meta, np.int64),
                     moments=np.asarray(moments), rows=np.asarray(rows), names=np.asarray(MOMENT_NAMES))
            result = {
                "status": "complete", "variant": variant, "cohort": "Meta2048",
                "beta": [.5, .5], "raw_correction": True, "new_fits": 0,
                "metric": metric, "control": control,
                "delta_to_beta1": {key: metric[key] - control[key]
                                    for key in ("wp_t0", "wp_t1", "wp")},
                "gate": _gate(metric, control),
                "max_native_beta1_source_error": max_source_error,
                "historical_oof_audit": {
                    "outside_native_tolerance": source_violation_count,
                    "elements": source_element_count,
                    "reference_role": "historical GPU OOF audit; not CPU native parity gate",
                },
                "native_parity": (
                    {"status": "pass", "files_sha256": parity_files,
                     "reference": "CPU Torch snapshot of the exact checkpoint"}
                    if variant == "A04" else
                    {"status": "pass", "binding": "SHA-verified A01 per-fold parity files"}
                ),
                "predictions_sha256": file_hash(directory / "predictions.npy"),
                "corrections_sha256": file_hash(directory / "corrections.npy"),
                "moments_sha256": file_hash(directory / "moments.npz"),
                "membership_sha256": canonical_hash(meta),
            }
            write_json(result_path, result, exclusive=True)
            for array in (predictions, corrections, moments, rows):
                array.flush()
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
            results[variant] = result
    finally:
        reader.close()
    return {
        "schema": "half_residual_meta_result_v1", "status": "complete",
        "membership_sha256": canonical_hash(meta), "folds_sha256": canonical_hash(folds),
        "variants": results, "new_fits": 0,
        "source_prerequisites_sha256": candidate["sources"]["files_set_sha256"],
    }


def run_meta() -> dict:
    candidate = inspect_candidate(require_sources=True)
    _freeze, authorization = verify_authorization(candidate)
    if authorization.get("meta_replay_permission") is not True:
        raise PermissionError("A04 Meta replay permission required")
    from .research_parallel import WorkerPool

    with WorkerPool(POLICY).acquire("half", "meta", cuda=False) as lease:
        if (EVIDENCE / "stage_meta.json").exists():
            marker = read_json(EVIDENCE / "stage_meta.json")
            if marker.get("result_sha256") != file_hash(EVIDENCE / "meta/result.json"):
                raise ValueError("completed A04 Meta stage changed")
            return marker
        _append_event("stage_started", stage="meta", freeze_sha256=file_hash(FREEZE))
        result = _meta_replay(candidate, authorization, lease)
        write_json(EVIDENCE / "meta/result.json", result, exclusive=True)
        marker = {
            "status": "complete", "stage": "meta", "new_fits": 0,
            "result_sha256": file_hash(EVIDENCE / "meta/result.json"),
            "files_sha256": {
                f"meta/{variant}/result.json": file_hash(EVIDENCE / f"meta/{variant}/result.json")
                for variant in VARIANTS
            },
            "resources": lease.check(phase="completion", force=True),
        }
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
            or set(ordered) & set(candidate["memberships"]["base"]
                                  + candidate["memberships"]["meta"])):
        raise PermissionError("exact disjoint U512 binding required")
    output = EVIDENCE / "u512"
    variants_dir = output / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {
        "next_index": 0, "max_beta1_source_error": {variant: 0.0 for variant in VARIANTS}
    }
    mode = "r+" if progress_path.exists() else "w+"
    shape = (len(ordered), SEQUENCE_LENGTH, 2)
    predictions, corrections, moments = {}, {}, {}
    for variant in VARIANTS:
        directory = variants_dir / variant
        directory.mkdir(exist_ok=True)
        predictions[variant] = np.lib.format.open_memmap(
            directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape
        )
        corrections[variant] = np.lib.format.open_memmap(
            directory / "corrections.npy", mode=mode, dtype=np.float32, shape=shape
        )
        moments[variant] = np.lib.format.open_memmap(
            directory / "moments.npy", mode=mode, dtype=np.float64,
            shape=(len(ordered), len(MOMENT_NAMES), 2),
        )
    rows = np.lib.format.open_memmap(
        output / "rows.npy", mode=mode, dtype=np.int64, shape=(len(ordered),)
    )
    controls = {
        "A04": A00R_B / "benchmark/A00R-B",
        "A04-NOE": A01 / "u512/variants/A01",
    }
    source_predictions = {
        variant: np.load(path / "predictions.npy", mmap_mode="r")
        for variant, path in controls.items()
    }
    protocol = {"evaluation": {"seq_ix": ordered}, "source_binding": candidate["source_binding"]}
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    full_pair, noe_pair = [], []
    try:
        with np.load(A00_BASE / "scaler.npz", allow_pickle=False) as saved:
            scaler = (saved["mean"].copy(), saved["scale"].copy())
        with ExitStack() as stack:
            base = _load_scale_predictors(stack)
            full_pair = _load_native_pair(A00R_B / "final")
            noe_pair = _load_native_pair(A01 / "final")
            for predictor in full_pair + noe_pair:
                stack.callback(predictor.close)
            for index in range(int(progress["next_index"]), len(ordered)):
                lease.check()
                seq = ordered[index]
                raw, targets, mask = reader(seq)
                scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                global_prediction = base["G"](scaled)
                route, specialist = routed_specialist_predictions(
                    raw, scaled, candidate["shared"]["base"]["gate"],
                    [base[f"E{number}"] for number in range(1, 5)],
                )
                features = {
                    "A04": residual_features(scaled, route, global_prediction, specialist),
                    "A04-NOE": residual_features(
                        scaled, route, global_prediction, np.zeros_like(global_prediction)
                    ),
                }
                for variant, pair in (("A04", full_pair), ("A04-NOE", noe_pair)):
                    half, beta1 = global_prediction.copy(), global_prediction.copy()
                    raw_correction = np.empty((SEQUENCE_LENGTH, 2), np.float32)
                    for head, predictor in enumerate(pair):
                        correction, _ = predictor.forward_chunk(features[variant])
                        correction = np.ascontiguousarray(correction.reshape(-1), dtype=np.float32)
                        raw_correction[:, head] = correction
                        half = half_prediction(half, correction, head)
                        beta1 = corrected_prediction(beta1, correction, head)
                    error = float(np.max(np.abs(beta1 - source_predictions[variant][index])))
                    progress["max_beta1_source_error"][variant] = max(
                        float(progress["max_beta1_source_error"][variant]), error
                    )
                    if not np.allclose(beta1, source_predictions[variant][index],
                                       atol=2e-5, rtol=2e-4):
                        raise ValueError(f"{variant} native beta=1 replay differs from U512 source")
                    predictions[variant][index] = half
                    corrections[variant][index] = raw_correction
                    moments[variant][index], sequence_rows = _sequence_moments(
                        targets, half, mask
                    )
                    rows[index] = sequence_rows
                if (index + 1) % 8 == 0 or index + 1 == len(ordered):
                    rows.flush()
                    for variant in VARIANTS:
                        predictions[variant].flush(); corrections[variant].flush()
                        moments[variant].flush()
                    progress.update(next_index=index + 1, last_seq_ix=seq)
                    write_json(progress_path, progress)
                    print(json.dumps({"A04/U512": index + 1, "total": len(ordered)}), flush=True)
    finally:
        reader.close()

    metrics = {}
    for variant in VARIANTS:
        directory = variants_dir / variant
        metrics[variant] = _metric_from_moments(np.asarray(moments[variant]), np.asarray(rows))
        np.savez(directory / "moments.npz", seq_ix=np.asarray(ordered, np.int64),
                 moments=np.asarray(moments[variant]), rows=np.asarray(rows),
                 names=np.asarray(MOMENT_NAMES))
        metrics[variant].update({
            "predictions_sha256": file_hash(directory / "predictions.npy"),
            "corrections_sha256": file_hash(directory / "corrections.npy"),
            "moments_sha256": file_hash(directory / "moments.npz"),
            "processed_rows": len(ordered) * SEQUENCE_LENGTH,
            "membership_sha256": membership_sha,
            "max_native_beta1_source_error": progress["max_beta1_source_error"][variant],
        })
        write_json(directory / "metrics.json", metrics[variant], exclusive=True)
    for mapping in (predictions, corrections, moments, source_predictions):
        for array in mapping.values():
            handle = getattr(array, "_mmap", None)
            if handle is not None:
                handle.close()
    rows.flush()
    handle = getattr(rows, "_mmap", None)
    if handle is not None:
        handle.close()

    control = _local(candidate["comparison"]["control"]["directory"])
    control_metric = read_json(control / "metrics.json")
    comparisons, deltas = {}, {}
    for variant in VARIANTS:
        directory = variants_dir / variant
        source_metric = read_json(controls[variant] / "metrics.json")
        comparisons[variant] = {
            "to_control": paired_comparison(directory, control),
            "to_beta1": paired_comparison(directory, controls[variant]),
        }
        deltas[variant] = {
            "to_control": {key: metrics[variant][key] - control_metric[key]
                           for key in ("wp_t0", "wp_t1", "wp")},
            "to_beta1": {key: metrics[variant][key] - source_metric[key]
                         for key in ("wp_t0", "wp_t1", "wp")},
        }
    return {
        "schema": "half_residual_u512_result_v1", "status": "complete",
        "cohort": "U512", "variants": list(VARIANTS), "beta": [.5, .5],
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
    replacements = {}
    labels = {"A04": "HALF, beta=0,5", "A04-NOE": "HALF без специалистов"}
    for variant in VARIANTS:
        metric = result["metrics"][variant]
        delta = result["deltas"][variant]["to_control"]["wp"]
        planned = (f"| {variant}: {labels[variant]} | U512 · план | — | — | — | — | "
                   "Запланирован |")
        replacement = (
            f"| [{variant}: {labels[variant]}](../artifacts/runs/half_residual_a04_20261102/"
            f"u512/result.json) | U512 | {_format(metric['wp_t0'])} | "
            f"{_format(metric['wp_t1'])} | **{_format(metric['wp'])}** | "
            f"**{_format(delta)}** | Сопоставимый development-результат; beta=0,5 fixed |"
        )
        replacements[planned] = replacement
    common = ROOT / "configs/parallel_workers_v1.json"
    with WorkerPool(common).document_lock("model_results"):
        text = path.read_text(encoding="utf-8")
        for planned, replacement in replacements.items():
            if planned in text:
                text = text.replace(planned, replacement)
            elif replacement not in text:
                raise ValueError("A04 planned result row missing")
        temporary = path.with_suffix(".a04.tmp")
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)


def _close_evidence(result: dict) -> dict:
    manifest_path = EVIDENCE / "artifact_manifest.json"
    sidecar = EVIDENCE / "artifact_manifest.sha256"
    if manifest_path.exists() or sidecar.exists():
        if not (manifest_path.is_file() and sidecar.is_file()
                and file_hash(manifest_path) == sidecar.read_text(encoding="ascii").strip()):
            raise ValueError("partial A04 artifact manifest")
        return read_json(manifest_path)
    files = {}
    for path in sorted(EVIDENCE.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("linked path in A04 evidence")
        if path.is_file() and path.name not in (manifest_path.name, sidecar.name):
            files[path.relative_to(EVIDENCE).as_posix()] = {
                "sha256": file_hash(path), "bytes": path.stat().st_size,
            }
    manifest = {"schema": "half_residual_a04_artifacts_v1", "status": "completed",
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
        raise PermissionError("A04 exact U512 permission required")
    if not (EVIDENCE / "stage_meta.json").is_file():
        raise PermissionError("A04 Meta/native replay must complete before U512")
    from .research_parallel import WorkerPool

    with WorkerPool(POLICY).acquire("half", "u512", cuda=False) as lease:
        if (EVIDENCE / "stage_u512.json").exists():
            marker = read_json(EVIDENCE / "stage_u512.json")
            if marker.get("result_sha256") != file_hash(EVIDENCE / "u512/result.json"):
                raise ValueError("completed A04 U512 stage changed")
            return marker
        _append_event("stage_started", stage="u512")
        result = _u512_replay(candidate, authorization, lease)
        result.update(freeze_sha256=file_hash(FREEZE),
                      authorization_sha256=file_hash(AUTHORIZATION),
                      resources=lease.check(phase="completion", force=True))
        write_json(EVIDENCE / "u512/result.json", result, exclusive=True)
        _publish(result)
        leakage = {
            "schema": "half_residual_final_leakage_review_v1", "verdict": "PASS",
            "checked": [
                "A00R-B/A01 source checkpoints verified by SHA without refit",
                "four whole-sequence Meta folds and exact ordered disjoint U512",
                "raw native R-STD scaled by float32 0.5 before clipping",
                "native beta=1 replay matched both saved source controls",
                "same causal state, predicted route, mask and scorer as sources",
                "A05F, Screen, independent Confirm, seed19 and submission not run",
            ],
            "evidence": {"membership_sha256": result["membership_sha256"],
                         "fit_u512_overlap": 0, "new_fits": 0,
                         "source_prerequisites_sha256": result["source_prerequisites_sha256"]},
        }
        validation = {
            "schema": "half_residual_final_validation_review_v1",
            "verdict": "PASS_WITH_RISKS", "achieved_level": "experiment evidence complete",
            "checked": {
                "required_variants": list(result["metrics"]) == list(VARIANTS),
                "exact_rows": all(value["rows"] == 10_189_312
                                  for value in result["metrics"].values()),
                "finite_wp": all(np.isfinite(value[key])
                                 for value in result["metrics"].values()
                                 for key in ("wp_t0", "wp_t1", "wp")),
                "exact_membership": result["membership_sha256"]
                    == candidate["comparison"]["membership_sha256"],
                "paired_source_and_control": all(
                    set(result["paired_bootstrap"][variant]) == {"to_control", "to_beta1"}
                    for variant in VARIANTS
                ),
                "table_links": "half_residual_a04_20261102/u512/result.json"
                    in (ROOT / "docs/model_results.md").read_text(encoding="utf-8"),
            },
            "residual_risk": "U512 is reused development evidence, not independent confirmation",
        }
        if not all(validation["checked"].values()):
            raise ValueError("A04 final validation review failed")
        write_json(EVIDENCE / "leakage_reproducibility_review.json", leakage, exclusive=True)
        write_json(EVIDENCE / "validation_review.json", validation, exclusive=True)
        marker = {
            "status": "complete", "stage": "u512", "new_fits": 0,
            "result_sha256": file_hash(EVIDENCE / "u512/result.json"),
            "leakage_review_sha256": file_hash(EVIDENCE / "leakage_reproducibility_review.json"),
            "validation_review_sha256": file_hash(EVIDENCE / "validation_review.json"),
        }
        write_json(EVIDENCE / "stage_u512.json", marker, exclusive=True)
        _append_event("stage_completed", stage="u512",
                      marker_sha256=file_hash(EVIDENCE / "stage_u512.json"))
        _close_evidence(result)
        return marker


def status() -> dict:
    candidate = inspect_candidate(require_sources=False)
    return {
        "status": "ready" if candidate["sources"] else "waiting_for_prerequisites",
        "variants": list(VARIANTS), "beta": [.5, .5], "new_fits": 0,
        "membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "sources_complete": candidate["sources"] is not None,
        "freeze_exists": FREEZE.exists(), "authorization_exists": AUTHORIZATION.exists(),
        "meta_complete": (EVIDENCE / "stage_meta.json").exists(),
        "u512_complete": (EVIDENCE / "stage_u512.json").exists(),
        "data_opened": False,
    }
