"""T01-R: exact U512-clean memberships and frozen MG14 refit recipe.

This preparation module never opens Parquet values and never trains.  It turns
the retained legacy memberships into an append-only clean split, preserving the
original order where possible and replacing only forbidden sequences.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OLD_ROOT = ROOT.parent / "Alpha-Connectome-ML-Competition"
OLD_SPLIT = OLD_ROOT / "archive/local/runs/f0_lightgbm_s17_20261016T073500Z/split.json"
OLD_FIT8192 = OLD_ROOT / "artifacts/runs/g01_fit8192_reference17_20261024/selection.json"
OLD_CASCADE = OLD_ROOT / "configs/cascade_current.json"
T01_MEMBERSHIPS = ROOT / "artifacts/runs/research_v2/T01/candidate_freeze_20261106/memberships.candidate.json"
U512 = ROOT / "configs/universal_compare_u512.json"
SPLIT_OUTPUT = ROOT / "configs/research_v2_t01_refit_v1.split.candidate.json"
FREEZE_OUTPUT = ROOT / "configs/research_v2_t01_refit_v1.freeze.candidate.json"
GPU_FREEZE_OUTPUT = ROOT / "configs/research_v2_t01_refit_v2.freeze.draft.json"
GPU_FINAL_FREEZE_OUTPUT = ROOT / "configs/research_v2_t01_refit_v2.freeze.json"
GPU_LEAKAGE_OUTPUT = ROOT / "configs/research_v2_t01_refit_v2.leakage_review.json"
GPU_VALIDATION_OUTPUT = ROOT / "configs/research_v2_t01_refit_v2.validation_review.json"
GPU_CALIBRATION_FREEZE = ROOT / "configs/research_v2_t01_gpu_control_calibration_v1.freeze.json"
GPU_CALIBRATION_AUTHORIZATION = ROOT / "configs/research_v2_t01_gpu_control_calibration_v1.authorization.json"
GPU_CALIBRATION_RESULT = ROOT / "artifacts/runs/research_v2/T01/a16_gpu_u512_calibration_20261106/complete.json"
LEAKAGE_OUTPUT = ROOT / "configs/research_v2_t01_refit_v1.leakage_review.json"
VALIDATION_OUTPUT = ROOT / "configs/research_v2_t01_refit_v1.validation_review.json"
LEGACY_IMPLEMENTATION = ROOT / "src/alpha_connectome/research_t01_legacy.py"
RUNNER_IMPLEMENTATION = ROOT / "src/alpha_connectome/research_t01_refit_runner.py"
GPU_TREE_IMPLEMENTATION = ROOT / "src/alpha_connectome/research_gpu_trees.py"
GPU_A16_IMPLEMENTATION = ROOT / "src/alpha_connectome/research_t01_gpu.py"
GPU_TREE_TEST = ROOT / "tests/test_research_gpu_trees.py"
GPU_CALIBRATION_RUNNER = ROOT / "src/alpha_connectome/research_t01_gpu_calibration.py"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=True).encode()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def derive_split() -> dict:
    legacy = _read(OLD_SPLIT)
    fit8192_old = [int(x["seq_ix"] if isinstance(x, dict) else x)
                   for x in _read(OLD_FIT8192)["fit8192"]]
    memberships = _read(T01_MEMBERSHIPS)
    u512_doc = _read(U512)
    selection = [int(x) for x in memberships["selection"]["ordered_seq_ix"]]
    evaluation = [int(x) for x in memberships["evaluation"]["ordered_seq_ix"]]
    u512 = [int(x) for x in u512_doc["ordered_seq_ix"]]
    original_fit = [int(x) for x in legacy["fit"]]
    universe = original_fit + [int(x) for x in legacy["dev"]] + [int(x) for x in legacy["audit"]]
    if len(universe) != 10607 or len(set(universe)) != 10607:
        raise ValueError("legacy universe is not exact ordered 10607")
    forbidden = set(selection) | set(evaluation) | set(u512)
    if len(forbidden) != 780:
        raise ValueError("Selection/Evaluation/U512 must be disjoint")

    fit8485 = [seq for seq in original_fit if seq not in forbidden]
    replacements8485 = [seq for seq in universe
                         if seq not in forbidden and seq not in set(fit8485)]
    fit8485.extend(replacements8485[:8485 - len(fit8485)])
    if len(fit8485) != 8485 or len(set(fit8485)) != 8485:
        raise ValueError("cannot derive exact clean Fit8485")

    fit8192 = [seq for seq in fit8192_old if seq not in forbidden]
    fit8192.extend(seq for seq in fit8485 if seq not in set(fit8192))
    fit8192 = fit8192[:8192]
    if len(fit8192) != 8192 or len(set(fit8192)) != 8192 or not set(fit8192) <= set(fit8485):
        raise ValueError("cannot derive exact clean Fit8192 subset")

    occupied = set(fit8485) | forbidden
    unused = [seq for seq in universe if seq not in occupied]
    row_groups = {int(k): int(v) for k, v in legacy["seq_ix_to_row_group"].items()}
    roles = {"fit8485": fit8485, "fit8192": fit8192,
             "gru_scaler2048": fit8192[:2048], "selection122": selection,
             "evaluation146": evaluation, "u512": u512, "unused1342": unused}
    result = {
        "schema": "research_v2_t01_refit_split_candidate_v1",
        "status": "candidate_not_authorized_for_fit",
        "derivation": {
            "policy": "preserve legacy ordered membership; remove all Selection122/Evaluation146/U512; fill from legacy universe order",
            "legacy_fit8485_removed": 8485 - len([x for x in original_fit if x not in forbidden]),
            "legacy_fit8192_removed": 8192 - len([x for x in fit8192_old if x not in forbidden]),
            "fit8485_replacement_count": len([x for x in fit8485 if x not in set(original_fit)]),
        },
        "memberships": roles,
        "row_groups": {role: [row_groups[x] for x in ids] for role, ids in roles.items()},
        "membership_sha256": {role: canonical(ids) for role, ids in roles.items()},
        "checks": {
            "fit8485_count": len(fit8485), "fit8192_count": len(fit8192),
            "fit8192_subset_fit8485": set(fit8192) <= set(fit8485),
            "fit8485_overlap_selection": len(set(fit8485) & set(selection)),
            "fit8485_overlap_evaluation": len(set(fit8485) & set(evaluation)),
            "fit8485_overlap_u512": len(set(fit8485) & set(u512)),
            "fit8192_overlap_u512": len(set(fit8192) & set(u512)),
            "selection_evaluation_overlap": len(set(selection) & set(evaluation)),
            "unused_count": len(unused),
        },
        "sources_sha256": {"legacy_split": sha(OLD_SPLIT), "legacy_fit8192": sha(OLD_FIT8192),
                           "t01_memberships": sha(T01_MEMBERSHIPS), "u512": sha(U512)},
    }
    result["payload_sha256"] = canonical(result)
    return result


def recipe(split: dict) -> dict:
    cascade = _read(OLD_CASCADE)
    return {
        "schema": "research_v2_t01_refit_freeze_candidate_v1",
        "status": "FROZEN_AWAITING_RUN_PERMISSION",
        "objective": "refit the exact selected MG14 family without U512/Selection/Evaluation overlap, then reselect T01 blend weights on Selection122 and score exact U512",
        "split_sha256": sha(SPLIT_OUTPUT),
        "comparison_binding": {
            "u512_membership_sha256": _read(U512)["membership_sha256"],
            "control": "A16-ENS", "control_exact_mean": 0.429949358224216,
            "same_scorer_mask_dtype_clip": True,
        },
        "learned_transforms": {
            "gru_scaler": "refit on ordered clean gru_scaler2048 only",
            "mingru_scaler": "refit on clean Fit8192 only",
            "t168_selector_and_scaler": "refit on clean Fit8485 only",
        },
        "components": cascade["components"],
        "refit_protocols": {
            "gru_order1": {"model": "LegacyGRU 2x64", "seeds": [17, 19], "fit": "clean Fit8192",
                           "epochs": 10, "batch_sequences": 16, "chunk_steps": 512,
                           "optimizer": "AdamW", "learning_rate": 0.0003, "weight_decay": 0.0001,
                           "gradient_clip": 1.0, "batch_order": "PCG64(2026102401), ten permutations of 512 intact batches",
                           "checkpoint": "fixed E10"},
            "gru_order2": {"model": "LegacyGRU 2x64", "seeds": [17, 19], "fit": "clean Fit8192",
                           "epochs": 10, "batch_sequences": 16, "chunk_steps": 512,
                           "optimizer": "AdamW", "learning_rate": 0.0003, "weight_decay": 0.0001,
                           "gradient_clip": 1.0, "batch_order": "PCG64(2026102402), ten permutations of 512 intact batches",
                           "checkpoint": "fixed E10"},
            "gru_e12": {"parents": "order1 E10 seeds17/19 with exact AdamW moments and RNG",
                         "epochs": [11, 12], "batch_order": "sequential original clean Fit8192 batches",
                         "learning_rate": 0.0001, "only_change_from_parent": "learning rate"},
            "mingru": {"model": "legacy residual minGRU width64 blocks2 identity candidate",
                       "seed": 17, "fit": "clean Fit8192", "epochs": 8,
                       "batch_sequences": 16, "chunk_steps": 1024, "optimizer": "AdamW",
                       "learning_rate": 0.001, "weight_decay": 0.0001, "gradient_clip": 1.0,
                       "checkpoint": "fixed E8"},
            "t168": {"selector": "legacy weighted lag selector on ordered first64 clean Fit8485",
                     "scaler": "all scored rows clean Fit8485", "causal_windows": "selector output",
                     "model": "LightGBM weighted pair", "seed": 17, "trees_per_target": 300,
                     "learning_rate": 0.05, "num_leaves": 31, "max_depth": 8,
                     "min_data_in_leaf": 100, "max_bin": 63, "device_type": "gpu",
                     "gpu_use_dp": True, "num_threads": 8},
        },
        "mixing": cascade["mixing"],
        "blend": {"alpha_grid": [i / 20 for i in range(21)], "per_target": True,
                  "selection": "Selection122 global WP", "tie_break": "smaller alpha",
                  "base_order": ["MG14-refit", "A16"]},
        "stages": [
            "t168_prepare_fit_score_and_release_scratch",
            "neural_raw_cache_prepare",
            "gru_order1_seed17_seed19_E10",
            "gru_order2_seed17_seed19_E10",
            "mingru_seed17_fixed_E8",
            "gru_order1_seed17_seed19_continue_E10_to_E12_lr1e-4",
            "sealed_predictions_selection_evaluation_u512",
            "selection122_weight_freeze",
            "evaluation146_confirmation",
            "exact_u512_score_and_publish",
        ],
        "resource_lifecycle": {
            "policy": "work-conserving stage leases only; live CPU/RAM/GPU/VRAM/disk before every stage",
            "gpu_release": "immediately after each durable fit checkpoint",
            "cleanup": "manifest-only task-owned scratch/cache with zero consumers; no globs or ancestor paths",
            "disk_check": "before admission, after every stage, after cleanup",
            "minimum_free_disk_after_projection_gib": 4,
            "minimum_free_disk_authorization": "user explicitly authorized reduction from 8 GiB to 4 GiB",
        },
        "permissions": {"implementation": True, "data_read": False, "fit": False,
                        "selection_scoring": False, "u512_scoring": False, "submission": False},
        "legacy_recipe_source_sha256": sha(OLD_CASCADE),
        "implementation": {
            "scientific_primitives": str(LEGACY_IMPLEMENTATION.relative_to(ROOT)).replace("\\", "/"),
            "scientific_primitives_sha256": sha(LEGACY_IMPLEMENTATION),
            "coordinator": str(RUNNER_IMPLEMENTATION.relative_to(ROOT)).replace("\\", "/"),
            "coordinator_sha256": sha(RUNNER_IMPLEMENTATION),
            "authorization_gate": "exact freeze/split SHA plus explicit data/fit/Selection/U512 permissions",
        },
        "split_payload_sha256": split["payload_sha256"],
    }


def prepare() -> dict:
    split = derive_split()
    _write(SPLIT_OUTPUT, split)
    frozen = recipe(split)
    frozen["payload_sha256"] = canonical(frozen)
    _write(FREEZE_OUTPUT, frozen)
    leakage = {
        "schema": "research_v2_t01_refit_leakage_review_v1", "verdict": "HOLD",
        "passed": ["whole-sequence split", "zero Fit8485/Fit8192 overlap with U512",
                   "zero Fit overlap with Selection122/Evaluation146", "all learned transforms refit on Fit"],
        "blockers": ["live preflight must be repeated immediately before every numerical stage",
                     "explicit frozen-recipe run permission absent"],
    }
    validation = {
        "schema": "research_v2_t01_refit_validation_review_v1", "verdict": "HOLD",
        "achieved_level": "L0", "validated": ["deterministic memberships and hashes",
                                                "recipe inventory and comparison binding",
                                                "implementation source bound into freeze"],
        "not_run": ["data read", "fit", "prediction", "Selection/Evaluation/U512 scoring"],
    }
    _write(LEAKAGE_OUTPUT, leakage)
    _write(VALIDATION_OUTPUT, validation)
    return {"status": "prepared_candidate", "split": str(SPLIT_OUTPUT),
            "freeze": str(FREEZE_OUTPUT), "split_payload_sha256": split["payload_sha256"],
            "freeze_payload_sha256": frozen["payload_sha256"], "checks": split["checks"]}


def prepare_gpu_revision() -> dict:
    """Supersede v1 without reading the legacy repository or experiment data."""
    import copy
    import importlib.metadata
    import torch

    source = _read(FREEZE_OUTPUT)
    split = _read(SPLIT_OUTPUT)
    frozen = copy.deepcopy(source)
    frozen["schema"] = "research_v2_t01_refit_freeze_draft_v2"
    frozen["status"] = "DRAFT_AWAITING_GPU_CONTROL_CALIBRATION"
    frozen["supersedes_freeze_sha256"] = sha(FREEZE_OUTPUT)
    previous_control = frozen["comparison_binding"]
    frozen["comparison_binding"] = {
        "u512_membership_sha256": previous_control["u512_membership_sha256"],
        "control": "A16-GPU-R1",
        "control_exact_mean": None,
        "control_prediction_sha256": None,
        "control_metric_artifact_sha256": None,
        "same_scorer_mask_dtype_clip": True,
        "status": "awaiting_separately_authorized_exact_u512_gpu_control_calibration",
        "superseded_cpu_control_reference": {
            "name": previous_control["control"],
            "mean": previous_control["control_exact_mean"],
            "reason": "CUDA GRU replay is deterministic but not numerically identical to the old CPU C++ kernel",
        },
    }
    frozen["device_policy"] = {
        "training": "CUDA only; no CPU fit or fallback",
        "research_inference": "CUDA only; no CPU model inference or fallback",
        "cpu_allowed": "feature construction, I/O, orchestration, scoring, tests and evidence",
        "device_index": 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "cudnn": torch.backends.cudnn.version(),
        "lightgbm": importlib.metadata.version("lightgbm"),
        "catboost": importlib.metadata.version("catboost"),
        "neural_dtype": "float32",
        "tree_input_dtype": {"lightgbm": "float64", "catboost": "float32"},
        "tree_accumulator_dtype": "float64",
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cpu_fallback": False,
    }
    frozen["research_inference"] = {
        "MG14-R_neural": "torch CUDA",
        "MG14-R_T168": "torch CUDA evaluator from LightGBM dump_model",
        "A16_GRU": "torch CUDA from immutable checkpoints",
        "A16_scale_gate": "torch CUDA float64 logits",
        "A16_LightGBM": "torch CUDA evaluator from LightGBM dump_model",
        "A16_CatBoost": "torch CUDA evaluator from CatBoost JSON model description",
        "A16_linear_and_blends": "torch CUDA float32",
        "production_runtime_claim": False,
    }
    frozen["implementation"] = {
        "scientific_primitives": str(LEGACY_IMPLEMENTATION.relative_to(ROOT)).replace("\\", "/"),
        "scientific_primitives_sha256": sha(LEGACY_IMPLEMENTATION),
        "coordinator": str(RUNNER_IMPLEMENTATION.relative_to(ROOT)).replace("\\", "/"),
        "coordinator_sha256": sha(RUNNER_IMPLEMENTATION),
        "gpu_trees": str(GPU_TREE_IMPLEMENTATION.relative_to(ROOT)).replace("\\", "/"),
        "gpu_trees_sha256": sha(GPU_TREE_IMPLEMENTATION),
        "gpu_a16": str(GPU_A16_IMPLEMENTATION.relative_to(ROOT)).replace("\\", "/"),
        "gpu_a16_sha256": sha(GPU_A16_IMPLEMENTATION),
        "gpu_tree_test": str(GPU_TREE_TEST.relative_to(ROOT)).replace("\\", "/"),
        "gpu_tree_test_sha256": sha(GPU_TREE_TEST),
        "authorization_gate": "exact r2 freeze/split SHA plus explicit data/fit/Selection/U512 permissions",
    }
    frozen["permissions"] = {
        "implementation": True, "gpu_control_calibration": False,
        "data_read": False, "fit": False, "selection_scoring": False,
        "u512_scoring": False, "submission": False,
    }
    frozen["split_payload_sha256"] = split["payload_sha256"]
    frozen.pop("payload_sha256", None)
    frozen["payload_sha256"] = canonical(frozen)
    _write(GPU_FREEZE_OUTPUT, frozen)

    leakage = {
        "schema": "research_v2_t01_refit_leakage_review_v2", "verdict": "HOLD",
        "passed": ["v1 whole-sequence split and zero Fit/U512 overlap unchanged",
                   "GPU inference implementation does not alter memberships or fitted artifacts"],
        "blockers": ["exact U512 A16-GPU-R1 control metric and prediction SHA are not calibrated",
                     "r2 is a draft and has no exact authorization"],
    }
    validation = {
        "schema": "research_v2_t01_refit_validation_review_v2", "verdict": "HOLD",
        "achieved_level": "L0 plus synthetic CUDA execution",
        "validated": ["CUDA tree semantics", "full synthetic A16 CUDA graph",
                      "same-process A16 CUDA repeat determinism"],
        "not_run": ["experiment data read", "fit", "GPU control U512 calibration",
                    "Selection/Evaluation/U512 candidate scoring"],
    }
    _write(GPU_LEAKAGE_OUTPUT, leakage)
    _write(GPU_VALIDATION_OUTPUT, validation)
    return {
        "status": frozen["status"], "freeze": str(GPU_FREEZE_OUTPUT),
        "freeze_payload_sha256": frozen["payload_sha256"],
        "next_gate": frozen["comparison_binding"]["status"],
    }


def _a16_gpu_artifacts() -> dict[str, str]:
    paths = []
    scale = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
    paths.extend(scale / f"{name}.pt" for name in ("G", "E1", "E2", "E3", "E4"))
    paths.append(scale / "scaler.npz")
    paths.append(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz")
    for relative in (
        "artifacts/runs/residual_catboost_a10c_20261102/final/A10C",
        "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L",
    ):
        directory = ROOT / relative
        marker = _read(directory / "complete.json")
        attempt = directory / marker["attempt"]
        paths.append(directory / "complete.json")
        suffix = ".cbm" if "catboost" in relative else ".txt"
        paths.extend(attempt / f"t{target}{suffix}" for target in (0, 1))
    paths.extend((
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz",
        ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/meta_selection/leaders.json",
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/shared_scaler/complete.json",
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/shared_scaler/binding.json",
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/shared_scaler/scaler_X1.npz",
    ))
    a09 = ROOT / "artifacts/runs/x1_a09_a09s_20261103/A09S/base/G"
    a09_marker = _read(a09 / "complete.json")
    paths.extend((a09 / "complete.json", a09 / a09_marker["checkpoint"]))
    a11 = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L"
    for name in ("E1", "E2", "E3", "E4"):
        directory = a11 / "base" / name
        paths.extend((directory / "complete.json", directory / "t0.txt", directory / "t1.txt"))
    paths.extend((a11 / "final/full/LIN.npz", a11 / "final/full/pair_complete.json"))
    paths.append(ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/meta/selection.json")
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in paths}


def prepare_gpu_control_calibration() -> dict:
    """Freeze and authorize the user-approved A16-GPU-R1 U512 calibration."""
    import importlib.metadata
    import torch

    u512 = _read(U512)
    prior_authorization = _read(ROOT / "configs/research_v2_t01_refit_v1.authorization.json")
    freeze = {
        "schema": "research_v2_t01_gpu_control_calibration_freeze_v1",
        "status": "FROZEN_AWAITING_RUN_PERMISSION",
        "objective": "measure immutable A16-GPU-R1 on exact ordered U512 for the r2 control binding",
        "membership": {
            "path": U512.relative_to(ROOT).as_posix(), "file_sha256": sha(U512),
            "membership_sha256": u512["membership_sha256"],
            "sequence_count": 512, "processed_rows": 10_240_000,
            "scored_rows": 10_189_312, "development_reused": True,
            "independent_holdout_claim": False,
        },
        "data": {
            "path_config_sha256": prior_authorization["path_config_sha256"],
            "train_path": prior_authorization["train_path"],
            "train_bytes": prior_authorization["train_bytes"],
            "train_footer_sha256": prior_authorization["train_footer_sha256"],
        },
        "model": {"name": "A16-GPU-R1", "fit": False, "selection": False,
                  "artifact_sha256": _a16_gpu_artifacts()},
        "inference": {
            "backend": "src/alpha_connectome/research_t01_gpu.py",
            "backend_sha256": sha(GPU_A16_IMPLEMENTATION),
            "tree_backend": "src/alpha_connectome/research_gpu_trees.py",
            "tree_backend_sha256": sha(GPU_TREE_IMPLEMENTATION),
            "calibration_runner": "src/alpha_connectome/research_t01_gpu_calibration.py",
            "calibration_runner_sha256": sha(GPU_CALIBRATION_RUNNER),
            "authorized_reader": "src/alpha_connectome/research_t01_refit_runner.py",
            "authorized_reader_sha256": sha(RUNNER_IMPLEMENTATION),
            "device": "cuda:0", "device_name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__, "cuda": str(torch.version.cuda),
            "cudnn": torch.backends.cudnn.version(),
            "lightgbm": importlib.metadata.version("lightgbm"),
            "catboost": importlib.metadata.version("catboost"),
            "neural_dtype": "float32", "lightgbm_input_dtype": "float64",
            "catboost_input_dtype": "float32", "tree_accumulator_dtype": "float64",
            "cudnn_deterministic": True, "cudnn_benchmark": False,
            "cpu_model_fallback": False,
        },
        "metric": {
            "scorer": "src/alpha_connectome/metric.py", "scorer_sha256": sha(ROOT / "src/alpha_connectome/metric.py"),
            "mask": "need_prediction", "dtype": "float32", "clip": [-2, 2],
            "weight": "abs(clipped target)", "aggregation": "global pooled WP t0/t1 then mean",
        },
        "outputs": {
            "root": "artifacts/runs/research_v2/T01/a16_gpu_u512_calibration_20261106",
            "prediction_shape": [512, 20_000, 2], "prediction_dtype": "float32",
            "prediction_bytes": 81_920_000,
        },
        "resources": {"minimum_free_disk_gib": 4, "minimum_free_vram_bytes": 1_073_741_824},
        "permissions": {"data_read": False, "gpu_inference": False, "target_read": False,
                        "scoring": False, "fit": False, "selection": False,
                        "submission": False, "git_publish": False},
    }
    freeze["payload_sha256"] = canonical(freeze)
    _write(GPU_CALIBRATION_FREEZE, freeze)
    authorization = {
        "schema": "research_v2_t01_gpu_control_calibration_authorization_v1",
        "status": "authorized", "authorized_at_local": "2026-11-06",
        "user_command": "да",
        "scope": "exact A16-GPU-R1 inference and scoring on ordered U512 only; no fit, selection, submission or git publication",
        "freeze_sha256": sha(GPU_CALIBRATION_FREEZE),
        "data_read": True, "gpu_inference": True, "target_read": True, "scoring": True,
        "fit": False, "selection": False, "submission": False, "git_publish": False,
    }
    _write(GPU_CALIBRATION_AUTHORIZATION, authorization)
    return {"freeze": str(GPU_CALIBRATION_FREEZE), "freeze_sha256": sha(GPU_CALIBRATION_FREEZE),
            "authorization": str(GPU_CALIBRATION_AUTHORIZATION),
            "authorization_sha256": sha(GPU_CALIBRATION_AUTHORIZATION)}


def finalize_gpu_revision() -> dict:
    """Bind the completed GPU control calibration into the runnable r2 freeze."""
    draft = _read(GPU_FREEZE_OUTPUT)
    calibration = _read(GPU_CALIBRATION_RESULT)
    if (calibration.get("status") != "complete"
            or calibration.get("membership_sha256") != draft["comparison_binding"]["u512_membership_sha256"]
            or calibration.get("rows") != 10_189_312
            or calibration.get("freeze_sha256") != sha(GPU_CALIBRATION_FREEZE)
            or calibration.get("authorization_sha256") != sha(GPU_CALIBRATION_AUTHORIZATION)):
        raise ValueError("GPU control calibration is not exact or complete")
    frozen = json.loads(json.dumps(draft))
    frozen["schema"] = "research_v2_t01_refit_freeze_v2"
    frozen["status"] = "FROZEN_AWAITING_RUN_PERMISSION"
    frozen["comparison_binding"].update({
        "control": "A16-GPU-R1",
        "control_exact_t0": calibration["wp_t0"],
        "control_exact_t1": calibration["wp_t1"],
        "control_exact_mean": calibration["wp"],
        "control_prediction_sha256": calibration["predictions_sha256"],
        "control_metric_artifact_sha256": calibration["metrics_sha256"],
        "status": "frozen_exact_gpu_control",
        "calibration_result": GPU_CALIBRATION_RESULT.relative_to(ROOT).as_posix(),
        "calibration_result_sha256": sha(GPU_CALIBRATION_RESULT),
        "calibration_freeze_sha256": sha(GPU_CALIBRATION_FREEZE),
        "calibration_authorization_sha256": sha(GPU_CALIBRATION_AUTHORIZATION),
    })
    frozen["implementation"]["coordinator_sha256"] = sha(RUNNER_IMPLEMENTATION)
    frozen["permissions"] = {
        "implementation": True, "gpu_control_calibration": True,
        "data_read": False, "fit": False, "selection_scoring": False,
        "u512_scoring": False, "submission": False,
    }
    frozen.pop("payload_sha256", None)
    frozen["payload_sha256"] = canonical(frozen)
    _write(GPU_FINAL_FREEZE_OUTPUT, frozen)
    _write(GPU_LEAKAGE_OUTPUT, {
        "schema": "research_v2_t01_refit_leakage_review_v2", "verdict": "HOLD",
        "passed": ["whole-sequence clean Fit/U512 split unchanged",
                   "exact ordered U512 A16-GPU-R1 control calibrated and SHA-bound",
                   "GPU-only research inference has no CPU fallback"],
        "blockers": ["exact r2 run authorization is absent",
                     "live preflight must pass before each numerical stage"],
    })
    _write(GPU_VALIDATION_OUTPUT, {
        "schema": "research_v2_t01_refit_validation_review_v2", "verdict": "HOLD",
        "achieved_level": "L1 control calibration",
        "validated": ["CUDA tree unit tests", "full A16 CUDA synthetic execution",
                      "exact U512 A16-GPU-R1 control metric and prediction SHA"],
        "not_run": ["T01-R fit", "Selection122", "Evaluation146", "T01-R exact U512 scoring"],
    })
    return {"status": frozen["status"], "freeze": str(GPU_FINAL_FREEZE_OUTPUT),
            "freeze_sha256": sha(GPU_FINAL_FREEZE_OUTPUT),
            "freeze_payload_sha256": frozen["payload_sha256"],
            "control": frozen["comparison_binding"]}
