"""A11L/A12L bounded LightGBM G/E preparation and immutable checkpoints.

The module deliberately does not own A09S, the native X1 GRU ABI, residual
training, or the shared worker policy.  It prepares the one
missing primitive: exact X1-S4 rows streamed to an owned file and fixed-round
two-target LightGBM fits that can be resumed without retraining completed
targets.  Higher stages remain fail-closed until their immutable dependencies
and coordinator-owned admission are present.
"""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .research import canonical_hash, file_hash, write_json
from .research_x1_specialists import INPUT_SIZE, s4_loss_mask, s4_phase


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_lgb_specialists_v1.toml"
FREEZE = ROOT / "configs/experiment_lgb_specialists_v1.a12l.r1.freeze.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_lgb_specialists_v1.a12l.r1.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_lgb_specialists_v1.a12l.r1.validation_review.json"
AUTHORIZATION = ROOT / "configs/experiment_lgb_specialists_v1.a12l.r1.authorization.json"
EVIDENCE = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103"
A09_EVIDENCE = ROOT / "artifacts/runs/x1_a09_a09s_20261103"
RECIPES = ("A11L", "A12L")
MODELS = ("G", "E1", "E2", "E3", "E4")
BENCHMARK_VARIANTS = {
    recipe: (recipe, f"{recipe}-LIN", f"{recipe}-NOE", f"{recipe}-NOE-LIN")
    for recipe in RECIPES
}
SPOOL_FILES = ("features.float32", "targets.float32", "weights.float32", "manifest.json")


def _read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _replace_json(path: Path | str, value: Mapping) -> None:
    target = Path(path); temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _local(path: Path | str) -> Path:
    result = (ROOT / Path(path)).resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError("path escapes repository")
    return result


def load_config(path: Path | str = CONFIG) -> dict:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def _load_activation_profile(config: Mapping) -> tuple[Path, dict]:
    path = _local(config["resources"]["activation_profile"])
    profile = _read_json(path)
    if (profile.get("schema") != "lgb_specialists_a12l_resource_activation_v1"
            or profile.get("worker_id") != config["resources"]["worker_id"]
            or profile.get("allowed_experiments") != ["A12L", "A12L-NOE"]
            or profile.get("max_disk_bytes") != config["resources"]["owned_disk_bytes"]
            or set(profile.get("stages", {})) != set(config["resources"]["stages"])
            or profile.get("technical_lease_is_not_fit_permission") is not True):
        raise ValueError("A12L resource activation profile changed")
    return path, profile


def _apply_a12_activation(pool, profile: Mapping):
    """Add the reviewed A12L reservation in memory without rebinding live peers."""
    from .research_parallel import _digest
    if (_digest(pool.policy) != pool.policy_sha256
            or profile.get("base_policy_sha256") != pool.policy_sha256
            or profile.get("status") != "passed_validation"):
        raise PermissionError("reviewed A12L activation over the exact base policy required")
    base = pool.policy["workers"].get("lgb_a11", {})
    if (base.get("max_disk_bytes") != 48 * 2**30
            or {"A12L", "A12L-NOE"} & set(base.get("allowed_experiments", ()))
            or base.get("output_directory")
            != "artifacts/runs/lgb_specialists_a11l_a12l_20261103"):
        raise PermissionError("unexpected lgb_a11 base worker")
    derived = deepcopy(pool.policy)
    worker = derived["workers"]["lgb_a11"]
    worker["allowed_experiments"] = list(dict.fromkeys(
        [*worker["allowed_experiments"], *profile["allowed_experiments"]]
    ))
    worker["max_disk_bytes"] = profile["max_disk_bytes"]
    worker["stages"].update(deepcopy(profile["stages"]))
    for key in derived["cumulative_budget"]:
        derived["cumulative_budget"][key] = sum(
            stage[key]
            for item in derived["workers"].values()
            for stage in item["stages"].values()
        )
    pool.policy = derived
    pool._validate()
    return pool


def lightgbm_parameters(config: Mapping | None = None) -> tuple[dict, int]:
    recipe = dict((config or load_config())["lightgbm"])
    rounds = recipe.pop("num_boost_round")
    version = recipe.pop("version")
    if version != "4.7.0" or rounds != 300 or recipe.pop("early_stopping_round") != 0:
        raise ValueError("LightGBM version/round contract changed")
    expected = {
        "boosting_type": "gbdt", "tree_learner": "serial", "objective": "regression_l2",
        "metric": "None", "learning_rate": .05, "num_leaves": 31, "max_depth": 8,
        "min_data_in_leaf": 1000, "min_sum_hessian_in_leaf": .001,
        "min_gain_to_split": 0.0, "lambda_l1": 0.0, "lambda_l2": 1.0,
        "max_bin": 63, "bin_construct_sample_cnt": 200000, "feature_fraction": 1.0,
        "bagging_fraction": 1.0, "bagging_freq": 0, "boost_from_average": True,
        "linear_tree": False, "extra_trees": False, "feature_pre_filter": False,
        "zero_as_missing": False, "use_missing": False, "device_type": "cpu",
        "num_threads": 8, "deterministic": True, "force_col_wise": True,
        "histogram_pool_size": 512, "seed": 17, "data_random_seed": 17,
        "feature_fraction_seed": 17, "bagging_seed": 17,
    }
    if recipe != expected:
        raise ValueError("LightGBM L recipe differs from the frozen plan")
    return {**recipe, "verbosity": -1}, rounds


def inspect_candidate(config_path: Path | str = CONFIG) -> dict:
    """Static scientific/admission inspection; never resolves or reads train data."""
    config = load_config(config_path)
    lightgbm_parameters(config)
    from .research_x1_specialists import _validate_neural_contract
    _validate_neural_contract(config)
    authorized_stages = [
        "A12L_base", "A12L_meta", "A12L_oof",
        "A12L_final", "A12L_native", "A12L_benchmark",
    ]
    if (config["experiment"]["recipes"] != list(RECIPES)
            or config["features"]["input_size"] != INPUT_SIZE
            or config["features"]["ordered_blocks"] != ["raw112", "diff112", "EMA16", "EMA128"]
            or config["features"]["sequence_batch_rows"] != 32768
            or config["scope"]["screen_permission"] is not False
            or config["scope"]["confirm_permission"] is not False
            or config["scope"]["seed19_permission"] is not False
            or config["scope"].get("u512_scoring_permission") is not True
            or config["scope"].get("benchmark_permission") is not True
            or config["scope"].get("authorized_stages") != authorized_stages
            or config["recipes"]["negative_meta_skips_final_or_benchmark"] is not False
            or config["comparison"]["control"] != "A14-ENS: BLEND-RAW"
            or config["comparison"]["control_directory"]
            != "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW"
            or config["comparison"]["control_t0"] != 0.4162536735675669
            or config["comparison"]["control_t1"] != 0.42771287112470613
            or config["comparison"]["control_mean"] != 0.42198327234613653):
        raise ValueError("A11L/A12L scope or feature contract changed")
    if (config.get("budget", {}).get("A11L") != {
            "expected_gpu_hours": 2, "expected_cpu_hours": 24, "expected_wall_hours": 8,
            "hard_gpu_hours": 4, "hard_cpu_hours": 50, "hard_wall_hours": 16,
            "lightgbm_E_single_fit_cpu_hour_cap": 12,
        } or config.get("budget", {}).get("A12L") != {
            "expected_gpu_hours": 4, "expected_cpu_hours": 24, "expected_wall_hours": 10,
            "hard_gpu_hours": 8, "hard_cpu_hours": 50, "hard_wall_hours": 20,
            "lightgbm_G_single_fit_cpu_hour_cap": 16,
        } or config.get("budget", {}).get("execution") != {
            "enforce_timeouts": False, "one_owned_fit_at_a_time": True,
            "tree_cpu_threads": 8, "scratch_layouts_at_once": 1,
        }):
        raise ValueError("A11L/A12L numerical budget changed")
    source = config["sources"]
    resources = config["resources"]
    activation_path, activation = _load_activation_profile(config)
    expected_stages = set(authorized_stages)
    if (resources.get("worker_id") != "lgb_a11"
            or resources.get("active_recipes") != ["A12L"]
            or resources.get("deferred_recipes") != []
            or set(resources.get("stages", ())) != expected_stages
            or resources.get("peak_ram_bytes") != 28 * 2**30
            or resources.get("peak_vram_bytes") != 8 * 2**30
            or resources.get("owned_disk_bytes") != 64 * 2**30
            or resources.get("free_disk_floor_bytes") != 32 * 2**30
            or resources.get("admission_free_ram_bytes") != 36 * 2**30):
        raise ValueError("A12L-only resource scope changed")
    if resources.get("benchmark_request") != {
        "cpu_threads": 4, "max_ram_bytes": 4 * 2**30,
        "max_vram_bytes": 0, "max_disk_bytes": 6 * 2**30,
        "minimum_available_ram_bytes": 4 * 2**30,
    }:
        raise ValueError("A12L benchmark resource request changed")
    split, folded, labels, comparison = map(
        _read_json, (_local(source["split"]), _local(source["folds"]),
                     _local(source["labels"]), _local(source["comparison"])),
    )
    memberships = split["memberships"]
    folds = [folded["folds"][str(index)] for index in range(4)]
    from .research_scale_experiment import validate_memberships
    validate_memberships(memberships, folds, labels["labels"])
    if (split.get("membership_sha256") != source["membership_sha256"]
            or canonical_hash(memberships) != source["membership_sha256"]
            or canonical_hash(folds) != source["folds_sha256"]
            or labels.get("labels_sha256") != source["labels_sha256"]
            or canonical_hash(labels["labels"]) != source["labels_sha256"]
            or comparison.get("membership_sha256") != source["comparison_membership_sha256"]
            or canonical_hash(comparison["ordered_seq_ix"])
            != source["comparison_membership_sha256"]
            or len(memberships["base"]) != 6144 or len(memberships["meta"]) != 2048
            or any(len(fold) != 512 for fold in folds)
            or comparison.get("sequence_count") != 512
            or comparison.get("scored_rows") != 10_189_312
            or comparison.get("control", {}).get("recipe") != "LightGBM + GRU17, 50/50"):
        raise ValueError("split/folds/U512 binding changed")
    overlap = (set(memberships["base"]) | set(memberships["meta"])) & set(comparison["ordered_seq_ix"])
    if overlap:
        raise ValueError("Base/Meta overlaps U512")
    rows_by_scale = {scale: 0 for scale in range(4)}
    for seq_ix in memberships["base"]:
        rows_by_scale[int(labels["labels"][str(seq_ix)])] += (
            4976 if s4_phase(int(seq_ix)) == 0 else 4975
        )
    max_a11l_spool_bytes = max(rows_by_scale.values()) * (INPUT_SIZE * 4 + 16)
    base_rows = sum(rows_by_scale.values())
    max_a12l_spool_bytes = base_rows * (INPUT_SIZE * 4 + 16)
    if (max_a11l_spool_bytes != resources.get("max_a11l_spool_bytes")
            or max_a12l_spool_bytes != resources.get("max_a12l_spool_bytes")
            or resources["owned_disk_bytes"] < max_a12l_spool_bytes + 8 * 2**30):
        raise ValueError("A12L spool/resource binding changed")
    ancestor_path = _local(source["a09s_complete_marker"])
    ancestor_root = _local(source["a09s_evidence"])
    ancestor_status = "missing"
    ancestor = None
    if ancestor_path.is_file():
        ancestor = _read_json(ancestor_path)
        required = ancestor.get("files_sha256", {})
        if (ancestor.get("status") == "complete" and ancestor.get("recipe") == "A09S"
                and ancestor.get("stage") == "A09S_benchmark"
                and required and all((ancestor_root / name).is_file()
                                     and file_hash(ancestor_root / name) == digest
                                     for name, digest in required.items())):
            ancestor_status = "complete_and_bound"
        else:
            ancestor_status = "incompatible"
    a11_stages = (
        "preparation", "A11L_base", "A11L_meta", "A11L_oof",
        "A11L_final", "A11L_native", "A11L_benchmark",
    )
    a11_ancestor_status = "missing"
    try:
        completed = [_completed_stage(stage) for stage in a11_stages]
        if all(completed):
            a11_ancestor_status = "complete_and_bound"
    except (ValueError, OSError):
        a11_ancestor_status = "incompatible"
    policy_path = _local(config["resources"]["policy"])
    policy = _read_json(policy_path)
    worker = policy.get("workers", {}).get(config["resources"]["worker_id"])
    worker_status = "missing"
    if worker:
        from .research_parallel import _digest
        if (policy.get("execution_enabled") is True
                and str(policy.get("validation_status", "")).startswith("passed")
                and activation.get("status") == "passed_validation"
                and activation.get("base_policy_sha256") == _digest(policy)
                and worker.get("cpu_threads") == 8
                and worker.get("max_ram_bytes", 0) >= resources["peak_ram_bytes"]
                and worker.get("max_vram_bytes", 0) >= resources["peak_vram_bytes"]
                and activation.get("max_disk_bytes") == resources["owned_disk_bytes"]
                and activation.get("max_disk_bytes")
                <= policy["limits"]["max_owned_disk_bytes"]
                and worker.get("output_directory") == config["experiment"]["evidence_root"]):
            worker_status = "registered"
        else:
            worker_status = "incompatible"
    return {
        "config": config, "memberships": memberships, "folds": folds,
        "labels": labels["labels"], "comparison": comparison,
        "membership_sha256": source["membership_sha256"],
        "folds_sha256": source["folds_sha256"],
        "comparison_membership_sha256": source["comparison_membership_sha256"],
        "training_u512_overlap": 0, "ancestor_status": ancestor_status,
        "a11_ancestor_status": a11_ancestor_status,
        "max_a11l_spool_bytes": max_a11l_spool_bytes,
        "max_a12l_spool_bytes": max_a12l_spool_bytes,
        "ancestor": ancestor, "worker_status": worker_status,
        "policy_path": policy_path, "activation_path": activation_path,
        "activation_profile": activation, "data_opened": False,
    }


def _scientific_source_paths(inspected: Mapping) -> list[Path]:
    config, source = inspected["config"], inspected["config"]["sources"]
    control = _local(config["comparison"]["control_directory"])
    paths = [
        *(_local(source[name]) for name in ("split", "folds", "labels", "comparison")),
        *(control / name for name in ("metrics.json", "predictions.npy", "moments.npz")),
        control.parent / "result.json",
        control.parent / "complete.json",
        *(A09_EVIDENCE / "stages" / f"{stage}.complete.json" for stage in
          ("A09S_base", "A09S_meta", "A09S_oof", "A09S_final", "A09S_benchmark")),
        A09_EVIDENCE / "A09S/base/G/complete.json",
        A09_EVIDENCE / "A09S/meta_predictions/noE/manifest.json",
        A09_EVIDENCE / "A09S/oof/noE/result.json",
        A09_EVIDENCE / "A09S/final/noE/pair_complete.json",
        A09_EVIDENCE / "shared_scaler/complete.json",
        A09_EVIDENCE / "shared_scaler/binding.json",
        A09_EVIDENCE / "shared_scaler/scaler_X1.npz",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/scaler.npz",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz",
    ]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing frozen scientific source: {missing[0]}")
    return paths


def _verify_frozen_sources(frozen: Mapping) -> None:
    sources = frozen.get("source_sha256")
    if not isinstance(sources, dict) or not sources:
        raise PermissionError("freeze source inventory is missing")
    for name, digest in sources.items():
        path = _local(name)
        if not path.is_file() or file_hash(path) != digest:
            raise PermissionError(f"frozen source changed: {name}")


def freeze_candidate(path: Path | str = FREEZE) -> dict:
    inspected = inspect_candidate()
    if inspected["ancestor_status"] != "complete_and_bound":
        raise PermissionError("immutable A09S ancestor evidence is not complete")
    if inspected["a11_ancestor_status"] != "complete_and_bound":
        raise PermissionError("immutable A11L ancestor evidence is not complete")
    if inspected["worker_status"] != "registered":
        raise PermissionError("lgb_a11 is not registered in the common worker pool")
    ancestor_marker = _local(inspected["config"]["sources"]["a09s_complete_marker"])
    a11_stage_names = (
        "preparation", "A11L_base", "A11L_meta", "A11L_oof",
        "A11L_final", "A11L_native", "A11L_benchmark",
    )
    a11_markers = [EVIDENCE / "stages" / f"{stage}.complete.json"
                   for stage in a11_stage_names]
    a11_artifacts = [
        EVIDENCE / name
        for marker in a11_markers
        for name in _read_json(marker).get("files_sha256", {})
    ]
    sources = [
        CONFIG, Path(__file__), ROOT / "scripts/prepare_lgb_specialists.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_lgb.py",
        ROOT / "src/alpha_connectome/research_x1_specialists.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/native_gru.cpp",
        ROOT / "src/alpha_connectome/metric.py",
        inspected["policy_path"],
        inspected["activation_path"],
        ancestor_marker,
        *a11_markers,
        *a11_artifacts,
        *_scientific_source_paths(inspected),
    ]
    sources = list(dict.fromkeys(sources))
    value = {
        "schema": "lgb_specialists_a12l_freeze_v1", "status": "frozen_pending_reviews",
        "recipes": ["A12L"], "deferred_recipes": [],
        "stages": list(inspected["config"]["scope"]["authorized_stages"]),
        "deferred_stages": [],
        "config_sha256": file_hash(CONFIG),
        "membership_sha256": inspected["membership_sha256"],
        "folds_sha256": inspected["folds_sha256"],
        "comparison_membership_sha256": inspected["comparison_membership_sha256"],
        "training_u512_overlap": 0,
        "benchmark_resource_request": inspected["config"]["resources"]["benchmark_request"],
        "labels_sha256": inspected["config"]["sources"]["labels_sha256"],
        "split_binding": {
            "source_status": _read_json(_local(inspected["config"]["sources"]["split"])).get("status"),
            "base_sequences": len(inspected["memberships"]["base"]),
            "meta_sequences": len(inspected["memberships"]["meta"]),
            "membership_sha256": inspected["membership_sha256"],
        },
        "source_sha256": {item.relative_to(ROOT).as_posix(): file_hash(item) for item in sources},
        "ancestor_complete_sha256": file_hash(ancestor_marker),
        "a11_ancestor_complete_sha256": {
            stage: file_hash(EVIDENCE / "stages" / f"{stage}.complete.json")
            for stage in a11_stage_names
        },
        "control_binding": {
            "recipe": inspected["config"]["comparison"]["control"],
            "directory": inspected["config"]["comparison"]["control_directory"],
            "metrics_sha256": file_hash(
                _local(inspected["config"]["comparison"]["control_directory"]) / "metrics.json"
            ),
            "mean": inspected["config"]["comparison"]["control_mean"],
        },
        "recipe_binding": canonical_hash(inspected["config"]),
        "run_permission": False, "screen_permission": False,
    }
    target = Path(path)
    if target.exists():
        if _read_json(target) != value:
            raise ValueError("existing freeze differs; create an explicit revision")
    else:
        write_json(target, value, exclusive=True)
    return value


def write_review(path: Path | str, *, kind: str, verdict: str, evidence: Mapping) -> dict:
    """Persist an independent review bound to the immutable freeze."""
    if kind not in ("leakage_reproducibility", "validation"):
        raise ValueError("unknown review kind")
    if verdict not in ("PASS", "PASS_WITH_RISKS"):
        raise ValueError("positive explicit review required")
    if not FREEZE.is_file() or not evidence:
        raise PermissionError("immutable freeze and nonempty review evidence required")
    value = {"schema": f"lgb_specialists_{kind}_review_v1", "verdict": verdict,
             "freeze_sha256": file_hash(FREEZE), "evidence": dict(evidence)}
    write_json(Path(path), value, exclusive=True)
    return value


def write_authorization(user_command: str, path: Path | str = AUTHORIZATION) -> dict:
    """Bind existing user authority only after both independent review artifacts."""
    if not isinstance(user_command, str) or not user_command.strip():
        raise ValueError("exact post-freeze user command is required")
    inspected = inspect_candidate()
    frozen = _read_json(FREEZE)
    _verify_frozen_sources(frozen)
    leakage, validation = _read_json(LEAKAGE_REVIEW), _read_json(VALIDATION_REVIEW)
    if (frozen.get("status") != "frozen_pending_reviews"
            or frozen.get("config_sha256") != file_hash(CONFIG)
            or frozen.get("ancestor_complete_sha256")
            != file_hash(_local(inspected["config"]["sources"]["a09s_complete_marker"]))
            or any(review.get("freeze_sha256") != file_hash(FREEZE)
                   or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
                   for review in (leakage, validation))
            or inspected["worker_status"] != "registered"):
        raise PermissionError("freeze/reviews/admission are not jointly valid")
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding
    memberships = {role: inspected["memberships"][role] for role in ("base", "meta")}
    value = {
        "schema": "lgb_specialists_a12l_authorization_v1",
        "freeze_sha256": file_hash(FREEZE),
        "user_command": user_command.strip(),
        "prior_scope_command": inspected["config"]["experiment"]["user_command"],
        "resource_split_user_command": inspected["config"]["experiment"]["resource_split_user_command"],
        "recipes": ["A12L"], "deferred_recipes": [],
        "stages": list(frozen["stages"]),
        "deferred_stages": list(frozen["deferred_stages"]),
        "split_accepted": True, "recipe_accepted": True, "budget_accepted": True,
        "data_access_permission": True, "run_permission": True,
        "comparison_permission": True, "u512_scoring_permission": True,
        "docs_model_results_update_permission": True,
        "screen_permission": False,
        "confirm_permission": False, "submission_permission": False,
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": canonical_hash(memberships),
        "comparison_membership_sha256": inspected["comparison_membership_sha256"],
        "review": {"leakage_reproducibility": leakage["verdict"],
                   "validation": validation["verdict"]},
    }
    write_json(Path(path), value, exclusive=True)
    return value


def require_execution_gates(stage: str | None = None) -> dict:
    """Revalidate immutable science, reviews and common-pool admission before data/fit."""
    inspected = inspect_candidate()
    frozen, authorization = _read_json(FREEZE), _read_json(AUTHORIZATION)
    _verify_frozen_sources(frozen)
    if (stage is not None and stage not in inspected["config"]["resources"]["stages"]):
        raise PermissionError("stage is outside the frozen A12L-only scope")
    if (inspected["ancestor_status"] != "complete_and_bound"
            or inspected["a11_ancestor_status"] != "complete_and_bound"
            or inspected["worker_status"] != "registered"
            or frozen.get("recipes") != ["A12L"]
            or frozen.get("deferred_recipes") != []
            or frozen.get("stages") != inspected["config"]["scope"]["authorized_stages"]
            or frozen.get("deferred_stages") != []
            or frozen.get("config_sha256") != file_hash(CONFIG)
            or frozen.get("ancestor_complete_sha256")
            != file_hash(_local(inspected["config"]["sources"]["a09s_complete_marker"]))
            or authorization.get("freeze_sha256") != file_hash(FREEZE)
            or authorization.get("recipes") != ["A12L"]
            or authorization.get("deferred_recipes") != []
            or authorization.get("stages") != frozen.get("stages")
            or authorization.get("deferred_stages") != frozen.get("deferred_stages")
            or not str(authorization.get("user_command", "")).strip()
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("comparison_permission") is not True
            or authorization.get("u512_scoring_permission") is not True
            or authorization.get("docs_model_results_update_permission") is not True
            or authorization.get("screen_permission") is not False
            or authorization.get("confirm_permission") is not False
            or authorization.get("base_meta_membership_sha256") != canonical_hash({
                role: inspected["memberships"][role] for role in ("base", "meta")
            })):
        raise PermissionError("A12L execution gates are not satisfied")
    if stage is not None and stage not in frozen["stages"]:
        raise PermissionError("stage is outside the benchmark freeze")
    return inspected


def _apply_benchmark_request(pool, stage: str, request: Mapping):
    """Request less than the base worker ceilings; keep its live registry identity.

    The base policy and its journal SHA stay immutable for already running peers.
    Only this new process's request/Job caps shrink. Shared admission still checks
    the same total capacities and records the actual smaller lease reservations.
    """
    expected = {"cpu_threads": 4, "max_ram_bytes": 4 * 2**30,
                "max_vram_bytes": 0, "max_disk_bytes": 6 * 2**30,
                "minimum_available_ram_bytes": 4 * 2**30}
    if stage != "A12L_benchmark" or dict(request) != expected:
        raise PermissionError("only the frozen A12L benchmark request is allowed")
    _, activation = _load_activation_profile(load_config())
    if (pool.policy_sha256 != activation.get("base_policy_sha256")
            or pool.policy["workers"]["lgb_a11"].get("max_disk_bytes")
            != activation.get("max_disk_bytes")
            or stage not in pool.policy["workers"]["lgb_a11"].get("stages", {})):
        raise ValueError("A12L activation must preserve the base registry identity")
    original = pool.policy["workers"]["lgb_a11"]
    if any(request[key] > original[key] for key in expected
           if key != "minimum_available_ram_bytes"):
        raise PermissionError("benchmark request cannot raise a base worker ceiling")
    derived = deepcopy(pool.policy)
    derived["workers"]["lgb_a11"].update({
        key: value for key, value in request.items() if key != "minimum_available_ram_bytes"})
    derived["limits"]["minimum_available_ram_bytes"] = request["minimum_available_ram_bytes"]
    pool.policy = derived
    pool._validate()
    return pool


def acquire_stage(stage: str):
    """Acquire the common worker with the immutable A12L activation profile."""
    inspected = require_execution_gates(stage)
    from .research_parallel import WorkerPool
    pool = WorkerPool(inspected["policy_path"])
    pool = _apply_a12_activation(pool, inspected["activation_profile"])
    request = inspected["config"]["resources"].get("benchmark_request")
    if stage == "A12L_benchmark":
        pool = _apply_benchmark_request(pool, stage, request or {})
    lease = pool.acquire(
        inspected["config"]["resources"]["worker_id"], stage,
        cuda=stage.endswith(("_oof", "_final")),
    )
    try:
        with pool._locked() as state:
            entry = state["leases"][lease.token]
            entry["activation_profile_sha256"] = file_hash(inspected["activation_path"])
            state["events"].append({
                "event": "a12l_resource_activation",
                "lease": lease.token,
                "base_policy_sha256": pool.policy_sha256,
                "activation_profile_sha256": entry["activation_profile_sha256"],
            })
            lease.entry = dict(entry)
    except BaseException:
        lease.close(status="failed")
        raise
    if stage == "A12L_benchmark":
        try:
            with pool._locked() as state:
                entry = state["leases"][lease.token]
                entry["request_profile"] = dict(request)
                entry["request_profile_sha256"] = canonical_hash(request)
                entry["scientific_freeze_sha256"] = file_hash(FREEZE)
                state["events"].append({"event": "narrowed_benchmark_request",
                    "lease": lease.token, "base_policy_sha256": pool.policy_sha256,
                    "request_profile_sha256": canonical_hash(request)})
                lease.entry = dict(entry)
        except BaseException:
            lease.close(status="failed")
            raise
    return lease


def reconcile_common_policy(previous_policy_sha256: str) -> dict:
    """A12L uses an in-memory profile and therefore never rebinds live peers."""
    from .research_parallel import WorkerPool
    config = load_config()
    pool = WorkerPool(_local(config["resources"]["policy"]))
    if previous_policy_sha256 != pool.policy_sha256:
        raise ValueError("unexpected base policy SHA")
    _, profile = _load_activation_profile(config)
    _apply_a12_activation(pool, profile)
    return {"status": "base_policy_unchanged", "policy_sha256": pool.policy_sha256,
            "activation_profile_sha256": file_hash(_local(config["resources"]["activation_profile"]))}


class _LeaseAdmission:
    authorized = True
    def __init__(self, lease):
        self.lease = lease
    def check(self):
        return self.lease.check()


def open_base_meta_reader(candidate: Mapping, lease):
    from .research_scale_io import BaseMetaReader
    authorization = _read_json(AUTHORIZATION)
    memberships = {role: candidate["memberships"][role] for role in ("base", "meta")}
    return BaseMetaReader(memberships, authorization, _LeaseAdmission(lease))


@dataclass(frozen=True)
class TrainingSpool:
    directory: Path
    features: Path
    targets: Path
    weights: Path
    rows: int
    feature_count: int
    ordered_ids: tuple[int, ...]
    manifest_sha256: str


def _spool_manifest(directory: Path, ids: Sequence[int], rows: int, entries: list[dict]) -> dict:
    value = {
        "schema": "lgb_x1_s4_spool_v1", "representation": "X1", "feature_count": INPUT_SIZE,
        "dtype": "float32", "rows": rows, "ordered_seq_ix": [int(x) for x in ids],
        "sequence_rows": entries, "s4": "research_x1_specialists.s4_loss_mask",
        "files_sha256": {name: file_hash(directory / name) for name in SPOOL_FILES[:3]},
    }
    value["payload_sha256"] = canonical_hash(value)
    return value


def materialize_s4(view, ordered_ids: Sequence[int], directory: Path | str, *, check=lambda: None) -> TrainingSpool:
    """Write only exact S4 loss rows; never cache full Base/X1."""
    ids = [int(value) for value in ordered_ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("unique nonempty ordered membership required")
    output = Path(directory)
    if (output / "manifest.json").exists():
        return load_spool(output, ids)
    output.mkdir(parents=True, exist_ok=False)
    feature_path, target_path, weight_path = (output / name for name in SPOOL_FILES[:3])
    rows, entries = 0, []
    try:
        with feature_path.open("xb") as xf, target_path.open("xb") as yf, weight_path.open("xb") as wf:
            for seq_ix in ids:
                check()
                x, y, mask = (np.asarray(value) for value in view.get(seq_ix, "X1"))
                if (x.shape != (SEQUENCE_LENGTH, INPUT_SIZE) or x.dtype != np.float32
                        or y.shape != (SEQUENCE_LENGTH, 2) or y.dtype != np.float32
                        or mask.shape != (SEQUENCE_LENGTH,) or mask.dtype != np.bool_
                        or not np.array_equal(mask, s4_loss_mask(seq_ix, np.arange(SEQUENCE_LENGTH) >= WARMUP_STEPS))
                        or not np.isfinite(x).all() or not np.isfinite(y[mask]).all()):
                    raise ValueError("view differs from exact finite X1-S4 contract")
                selected_x = np.ascontiguousarray(x[mask], dtype=np.float32)
                selected_y = np.ascontiguousarray(np.clip(y[mask], -2, 2), dtype=np.float32)
                selected_w = np.ascontiguousarray(np.abs(selected_y), dtype=np.float32)
                xf.write(memoryview(selected_x)); yf.write(memoryview(selected_y)); wf.write(memoryview(selected_w))
                count = int(mask.sum()); rows += count
                entries.append({"seq_ix": seq_ix, "rows": SEQUENCE_LENGTH, "loss_rows": count})
        manifest = _spool_manifest(output, ids, rows, entries)
        write_json(output / "manifest.json", manifest, exclusive=True)
        return load_spool(output, ids)
    except BaseException:
        # Partial files remain visible for diagnosis and are never accepted by load_spool.
        raise


def load_spool(directory: Path | str, ordered_ids: Sequence[int]) -> TrainingSpool:
    output = Path(directory)
    manifest = _read_json(output / "manifest.json")
    ids = [int(value) for value in ordered_ids]
    payload = {key: value for key, value in manifest.items() if key != "payload_sha256"}
    if (manifest.get("schema") != "lgb_x1_s4_spool_v1"
            or manifest.get("feature_count") != INPUT_SIZE
            or manifest.get("ordered_seq_ix") != ids
            or canonical_hash(payload) != manifest.get("payload_sha256")):
        raise ValueError("spool manifest contract changed")
    rows = int(manifest["rows"])
    sizes = {"features.float32": rows * INPUT_SIZE * 4,
             "targets.float32": rows * 2 * 4, "weights.float32": rows * 2 * 4}
    for name, size in sizes.items():
        path = output / name
        if (not path.is_file() or path.stat().st_size != size
                or file_hash(path) != manifest["files_sha256"].get(name)):
            raise ValueError(f"spool file changed: {name}")
    return TrainingSpool(output, output / SPOOL_FILES[0], output / SPOOL_FILES[1],
                         output / SPOOL_FILES[2], rows, INPUT_SIZE, tuple(ids),
                         file_hash(output / "manifest.json"))


def cleanup_owned_spool(spool: TrainingSpool, evidence_root: Path | str = EVIDENCE) -> None:
    """Remove only an exact owned spool after every consumer has completed."""
    path, root = spool.directory.resolve(), Path(evidence_root).resolve()
    if (spool.directory.name != "spool" or not path.is_relative_to(root)
            or spool.directory.is_symlink() or not (spool.directory / "consumers_complete.json").is_file()):
        raise PermissionError("owned spool cleanup requires exact path and consumers_complete marker")
    load_spool(spool.directory, spool.ordered_ids)
    shutil.rmtree(spool.directory)


@dataclass
class BoosterPair:
    boosters: tuple[Any, Any]
    feature_count: int = INPUT_SIZE
    num_threads: int = 8
    best_iterations: tuple[int, int] = (300, 300)
    representation: str = "X1"

    def predict_sequence(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values)
        if (x.ndim != 2 or x.shape[1] != self.feature_count or x.dtype != np.float32
                or not np.isfinite(x).all()):
            raise ValueError("finite float32 X1 rows required")
        result = np.column_stack([
            model.predict(x, num_iteration=300, num_threads=self.num_threads)
            for model in self.boosters
        ]).astype(np.float32)
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite LightGBM prediction")
        return result

    __call__ = predict_sequence


def native_fast_pair(pair: BoosterPair):
    """Reuse the installed LightGBM SingleRowFast ABI for streaming G/E rows."""
    if (not isinstance(pair, BoosterPair) or pair.feature_count != INPUT_SIZE
            or pair.best_iterations != (300, 300)):
        raise ValueError("native fast route requires an exact completed L pair")
    from .research_runtime import native_inventory, FastLGB
    inventory = native_inventory()
    predictor = FastLGB(pair)
    return predictor, inventory


def _load_complete_pair(lgb, directory: Path, spool: TrainingSpool | None = None) -> BoosterPair | None:
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    value = _read_json(marker)
    if ((spool is not None and value.get("spool_manifest_sha256") != spool.manifest_sha256)
            or not isinstance(value.get("spool_manifest_sha256"), str)
            or len(value["spool_manifest_sha256"]) != 64
            or value.get("rounds") != 300 or value.get("targets") != [0, 1]):
        raise ValueError("completed LightGBM pair binding changed")
    boosters = []
    for target in (0, 1):
        path = directory / f"t{target}.txt"
        if file_hash(path) != value["model_sha256"][f"t{target}"]:
            raise ValueError("completed LightGBM model changed")
        booster = lgb.Booster(model_file=str(path))
        if booster.num_trees() != 300:
            raise ValueError("completed LightGBM model is not iteration300")
        boosters.append(booster)
    return BoosterPair(tuple(boosters))


def load_pair(lgb, directory: Path | str) -> BoosterPair:
    pair = _load_complete_pair(lgb, Path(directory))
    if pair is None:
        raise FileNotFoundError("completed LightGBM pair is missing")
    return pair


def fit_or_load_pair(lgb, spool: TrainingSpool, directory: Path | str, *, check=lambda: None) -> BoosterPair:
    """Fit missing targets only; completed iteration300 models are immutable."""
    output = Path(directory); output.mkdir(parents=True, exist_ok=True)
    complete = _load_complete_pair(lgb, output, spool)
    if complete is not None:
        return complete
    params, rounds = lightgbm_parameters()
    from .research_lgb import _Float32FileRows, _native_runtime_binding
    _native_runtime_binding(lgb)
    targets = np.memmap(spool.targets, np.float32, "r", shape=(spool.rows, 2))
    weights = np.memmap(spool.weights, np.float32, "r", shape=(spool.rows, 2))
    try:
        class FileSequence(_Float32FileRows, lgb.Sequence):
            pass
        class FullParamsDataset(lgb.Dataset):
            def get_params(self):
                return dict(self.params or {})
        with FileSequence(spool.features, spool.rows, INPUT_SIZE, 32768) as sequence:
            dataset = FullParamsDataset(sequence, label=np.ascontiguousarray(targets[:, 0]),
                                        weight=np.ascontiguousarray(weights[:, 0]),
                                        params=params, free_raw_data=True)
            dataset.construct()
            if dataset.data is not None:
                raise RuntimeError("LightGBM retained raw X1 data")
        hashes = {}
        boosters = []
        for target in (0, 1):
            check()
            model_path, record_path = output / f"t{target}.txt", output / f"t{target}.json"
            if record_path.exists():
                record = _read_json(record_path)
                if (record.get("status") != "complete" or record.get("rounds") != rounds
                        or record.get("spool_manifest_sha256") != spool.manifest_sha256
                        or file_hash(model_path) != record.get("model_sha256")):
                    raise ValueError("partial target checkpoint binding changed")
                booster = lgb.Booster(model_file=str(model_path))
            else:
                dataset.set_label(np.ascontiguousarray(targets[:, target]))
                dataset.set_weight(np.ascontiguousarray(weights[:, target]))
                booster = lgb.train(params, dataset, num_boost_round=rounds)
                if booster.num_trees() != rounds:
                    raise RuntimeError("LightGBM did not produce exactly 300 trees")
                booster.save_model(str(model_path), num_iteration=rounds)
                record = {"status": "complete", "target": target, "rounds": rounds,
                          "spool_manifest_sha256": spool.manifest_sha256,
                          "model_sha256": file_hash(model_path)}
                write_json(record_path, record, exclusive=True)
            hashes[f"t{target}"] = file_hash(model_path); boosters.append(booster)
        marker = {"status": "complete", "targets": [0, 1], "rounds": rounds,
                  "spool_manifest_sha256": spool.manifest_sha256, "model_sha256": hashes}
        write_json(output / "complete.json", marker, exclusive=True)
        return BoosterPair(tuple(boosters))
    finally:
        if getattr(targets, "_mmap", None) is not None: targets._mmap.close()
        if getattr(weights, "_mmap", None) is not None: weights._mmap.close()


def fit_base_models(lgb, candidate: Mapping, base_view, output_dir: Path | str,
                    *, recipe: str, check=lambda: None) -> dict[str, BoosterPair]:
    """Sequential bounded base fits: A11L E1..E4 or A12L G only."""
    if recipe not in RECIPES:
        raise ValueError("unknown L specialist recipe")
    from .research_x1_specialists import base_training_ids
    base, labels = candidate["memberships"]["base"], candidate["labels"]
    names = MODELS[1:] if recipe == "A11L" else MODELS[:1]
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in names:
        check(); model_dir = root / name
        ids = base_training_ids(base, labels, name)
        if (model_dir / "complete.json").is_file():
            result[name] = load_pair(lgb, model_dir)
            spool_dir = model_dir / "spool"
            if (spool_dir / "manifest.json").is_file():
                spool = load_spool(spool_dir, ids)
                consumer = spool_dir / "consumers_complete.json"
                expected = {"status": "complete", "model": name,
                    "model_complete_sha256": file_hash(model_dir / "complete.json"),
                    "spool_manifest_sha256": spool.manifest_sha256}
                if consumer.exists():
                    if _read_json(consumer) != expected:
                        raise ValueError("spool consumer marker changed")
                else:
                    write_json(consumer, expected, exclusive=True)
                cleanup_owned_spool(spool, EVIDENCE)
            continue
        spool = materialize_s4(base_view, ids, model_dir / "spool", check=check)
        pair = fit_or_load_pair(lgb, spool, model_dir, check=check)
        write_json(spool.directory / "consumers_complete.json", {
            "status": "complete", "model": name,
            "model_complete_sha256": file_hash(model_dir / "complete.json"),
            "spool_manifest_sha256": spool.manifest_sha256,
        }, exclusive=True)
        cleanup_owned_spool(spool, EVIDENCE)
        result[name] = pair
    marker = {"status": "complete", "recipe": recipe, "models": list(names),
              "files_sha256": {f"{name}/complete.json": file_hash(root / name / "complete.json")
                               for name in names}}
    marker_path = root / "complete.json"
    if marker_path.exists():
        if _read_json(marker_path) != marker:
            raise ValueError("base fit completion marker changed")
    else:
        write_json(marker_path, marker, exclusive=True)
    return result


def routed_tree_predictions(raw: np.ndarray, scaled_x1: np.ndarray, gate, specialists: Sequence[BoosterPair]):
    """Predicted route only; E is exact zero on warmup as required by z120."""
    raw, values = np.asarray(raw), np.asarray(scaled_x1)
    if (raw.shape != (SEQUENCE_LENGTH, 112) or raw.dtype != np.float32
            or values.shape != (SEQUENCE_LENGTH, INPUT_SIZE) or values.dtype != np.float32
            or len(specialists) != 4 or not np.isfinite(raw).all() or not np.isfinite(values).all()):
        raise ValueError("complete finite raw112/X1 and four specialists required")
    route = int(gate.route(raw))
    if route not in range(4):
        raise ValueError("gate route must be 0..3")
    prediction = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
    prediction[WARMUP_STEPS:] = specialists[route].predict_sequence(values[WARMUP_STEPS:])
    return route, prediction


def generate_meta_predictions(reader, ordered_ids: Sequence[int], scaler, gate,
                              global_predictor, specialists: Sequence[BoosterPair],
                              directory: Path | str, *, check=lambda: None) -> str:
    """Persist resumable G/E predictions using the common MetaView format."""
    from .research import expanded_features
    from .research_scale_experiment import verify_meta_predictions
    ids = [int(value) for value in ordered_ids]; output = Path(directory)
    if (output / "manifest.json").exists():
        return verify_meta_predictions(output, ids)
    output.mkdir(parents=True, exist_ok=False); hashes = {}
    for index, seq_ix in enumerate(ids):
        check(); raw, _, _ = reader(seq_ix)
        x1 = np.ascontiguousarray((expanded_features(raw, "X1") - scaler[0]) / scaler[1], dtype=np.float32)
        global_prediction = np.asarray(global_predictor(x1), dtype=np.float32)
        if (global_prediction.shape != (SEQUENCE_LENGTH, 2) or not np.isfinite(global_prediction).all()):
            raise ValueError("invalid global X1 prediction")
        route, specialist = routed_tree_predictions(raw, x1, gate, specialists)
        path = output / f"{index}.npz"
        with path.open("xb") as stream:
            np.savez(stream, seq_ix=np.int64(seq_ix), route=np.int64(route),
                     global_prediction=global_prediction, specialist=specialist)
        hashes[path.name] = file_hash(path)
    write_json(output / "manifest.json", {"seq_ix": ids, "files_sha256": hashes,
               "routing": "predicted raw112 prefix0..98; selected LightGBM E tail; warmup E zero"},
               exclusive=True)
    return verify_meta_predictions(output, ids)


def _residual_config(config: Mapping) -> dict:
    residual = config["residual"]
    if (residual.get("variants") != ["full", "noE"] or residual.get("input_size") != 120
            or residual.get("hidden_size") != 32 or residual.get("layers") != 2
            or residual.get("folds") != 4 or residual.get("ridge_lambda") != .001
            or residual.get("final_required_after_negative_meta") is not True):
        raise ValueError("R-STD/LIN contract changed")
    neural = config["neural"]
    return {"neural_training": {
                "learning_rate": neural["learning_rate"],
                "betas": neural["betas"], "epsilon": neural["epsilon"],
                "weight_decay": neural["weight_decay_ndim_ge_2"],
                "amsgrad": neural["amsgrad"], "foreach": neural["foreach"],
                "fused": neural["fused"],
            },
            "linear_control": {"ridge_lambda": float(residual["ridge_lambda"])}}


def cross_fit_residual_variants(candidate: Mapping, reader,
                                prediction_directories: Mapping[str, Path | str],
                                output_dir: Path | str, *, recipe: str,
                                native_library: Path | str,
                                device="cuda", check=lambda: None) -> dict:
    """Run required full/noE four-fold R-STD+LIN through existing primitives."""
    if recipe not in RECIPES or set(prediction_directories) != {"full", "noE"}:
        raise ValueError("A11L/A12L require both full and noE OOF")
    from .research_scale_experiment import SequenceView, cross_fit_meta
    from .research_shared import fit_or_load_residual_pair
    from .research_x1_specialists import load_x0_scaler

    meta = candidate["memberships"]["meta"]
    scaled_meta = SequenceView(reader, meta, scaler=load_x0_scaler(), check=check)
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    results = {}
    variants = ("full",) if recipe == "A11L" else ("full", "noE")
    for variant in variants:
        check(); output = root / variant
        result_path = output / "result.json"
        if result_path.exists():
            result = _read_json(result_path)
            if any(file_hash(output / f"{name}.npy") != result["prediction_sha256"][name]
                   for name in ("R", "LIN")):
                raise ValueError("completed OOF predictions changed")
            results[variant] = result; continue

        def fit_pair(view, directory):
            return fit_or_load_residual_pair(
                view, Path(directory) / "models", _residual_config(candidate["config"]),
                device=device, native_library=Path(native_library), check=check,
            )
        results[variant] = cross_fit_meta(
            candidate, scaled_meta, Path(prediction_directories[variant]), output, fit_pair,
            gate_fn=lambda scores: {"status": "diagnostic_only",
                "negative_meta_does_not_skip_final_or_benchmark": True,
                "screen_permission": False, "scores_bound": canonical_hash(scores)},
            diagnostic=True, recover=output.exists(),
        )
    if recipe == "A11L":
        reused = A09_EVIDENCE / "A09S/oof/noE/result.json"
        if not reused.is_file():
            raise FileNotFoundError("A09S noE OOF result required for exact SHA reuse")
        source = _read_json(reused)
        for name in ("R", "LIN"):
            path = reused.parent / f"{name}.npy"
            if file_hash(path) != source.get("prediction_sha256", {}).get(name):
                raise ValueError("A09S noE OOF prediction changed")
        results["noE"] = {"reuse_of": reused.relative_to(ROOT).as_posix(),
                          "result_sha256": file_hash(reused)}
    marker = {"status": "complete", "recipe": recipe,
              "files_sha256": {f"{variant}/result.json": file_hash(root / variant / "result.json")
                               for variant in variants},
              "noe_reuse": results["noE"] if recipe == "A11L" else None}
    marker_path = root / "complete.json"
    if marker_path.exists():
        if _read_json(marker_path) != marker:
            raise ValueError("completed OOF marker changed")
    else:
        write_json(marker_path, marker, exclusive=True)
    return results


def fit_final_residual_variants(candidate: Mapping, reader,
                                prediction_directories: Mapping[str, Path | str],
                                output_dir: Path | str, *, recipe: str,
                                native_library: Path | str,
                                device="cuda", check=lambda: None) -> dict:
    """Mandatory full/noE final R-STD fits on all ordered Meta2048."""
    if recipe not in RECIPES or set(prediction_directories) != {"full", "noE"}:
        raise ValueError("A11L/A12L require both full and noE final fits")
    from .research_scale_experiment import MetaView, SequenceView, verify_meta_predictions
    from .research_shared import fit_or_load_residual_pair
    from .research_x1_specialists import load_x0_scaler

    meta = candidate["memberships"]["meta"]
    scaled_meta = SequenceView(reader, meta, scaler=load_x0_scaler(), check=check)
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    files = {}
    variants = ("full",) if recipe == "A11L" else ("full", "noE")
    for variant in variants:
        check(); predictions = Path(prediction_directories[variant])
        verify_meta_predictions(predictions, meta)
        view = MetaView(scaled_meta, predictions, meta, meta); view.fit_weight_mean()
        directory = root / variant
        fit_or_load_residual_pair(
            view, directory, _residual_config(candidate["config"]), device=device,
            native_library=Path(native_library), check=check,
        )
        files[f"{variant}/pair_complete.json"] = file_hash(directory / "pair_complete.json")
    reuse = None
    if recipe == "A11L":
        reused = A09_EVIDENCE / "A09S/final/noE/pair_complete.json"
        if not reused.is_file():
            raise FileNotFoundError("A09S noE final pair required for exact SHA reuse")
        source = _read_json(reused)
        for name, digest in source.get("files_sha256", {}).items():
            if file_hash(reused.parent / name) != digest:
                raise ValueError("A09S noE final artifact changed")
        reuse = {"pair_complete": reused.relative_to(ROOT).as_posix(),
                 "pair_complete_sha256": file_hash(reused)}
    result = {"status": "complete", "recipe": recipe,
              "unconditional_after_meta": True, "files_sha256": files,
              "noe_reuse": reuse}
    marker = root / "complete.json"
    if marker.exists():
        if _read_json(marker) != result:
            raise ValueError("completed final marker changed")
    else:
        write_json(marker, result, exclusive=True)
    return result


def _load_final_predictors(stack: ExitStack, *, recipe: str, variant: str):
    """Load immutable final R/LIN through the single native residual ABI."""
    if recipe not in RECIPES or variant not in ("full", "noE"):
        raise ValueError("invalid final predictor identity")
    import torch
    from .research_gru import GENERIC_LIBRARY, NativeResidualGRUPredictor
    from .research_residual import ResidualGRU
    from .research_shared import _load_linear
    directory = (A09_EVIDENCE / "A09S/final/noE"
                 if recipe == "A11L" and variant == "noE"
                 else EVIDENCE / recipe / "final" / variant)
    marker = _read_json(directory / "pair_complete.json")
    for name, digest in marker.get("files_sha256", {}).items():
        if file_hash(directory / name) != digest:
            raise ValueError("completed final residual artifact changed")
    residual = []
    for head in (0, 1):
        checkpoint = directory / f"R{head}.pt"
        record = _read_json(directory / f"R{head}.json")
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("final residual checkpoint binding changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17); model.load_state_dict(saved["model"], strict=True)
        predictor = NativeResidualGRUPredictor(model.eval(), library=GENERIC_LIBRARY)
        stack.callback(predictor.close); residual.append(predictor)
    return residual, _load_linear(directory / "LIN.npz")


def _control_result_binding(candidate: Mapping, control_metrics: Mapping) -> dict:
    """Return the experiment-frozen control identity, never the membership manifest label."""
    config = candidate["config"]["comparison"]
    comparison = candidate["comparison"]
    if (control_metrics.get("membership_sha256") != comparison["membership_sha256"]
            or control_metrics.get("rows") != comparison["scored_rows"]
            or control_metrics.get("wp_t0") != config["control_t0"]
            or control_metrics.get("wp_t1") != config["control_t1"]
            or control_metrics.get("wp") != config["control_mean"]):
        raise ValueError("frozen U512 control metrics changed")
    return {
        "recipe": config["control"],
        "directory": config["control_directory"],
        "metrics": dict(control_metrics),
    }


def _validated_displayed_control_mean(lines: Sequence[str]) -> float:
    from .research_x1_specialists import _parse_published_mean
    control_rows = [line for line in lines
                    if line.startswith("| [A14-ENS: BLEND-RAW](")]
    if len(control_rows) != 1:
        raise ValueError("model_results must retain one A14-ENS control row")
    displayed = _parse_published_mean(control_rows[0])
    frozen = float(f"{load_config()['comparison']['control_mean']:.6f}")
    if displayed != frozen:
        raise ValueError("displayed control mean differs from frozen A14-ENS")
    return displayed


def _run_u512(candidate: Mapping, lease, *, recipe: str) -> dict:
    """Evaluate native G/E + final R/LIN and noE on exact ordered U512."""
    if recipe not in RECIPES or _completed_stage(f"{recipe}_native") is None:
        raise PermissionError("completed native gate required before U512")
    authorization = _read_json(AUTHORIZATION)
    ordered = list(candidate["comparison"]["ordered_seq_ix"])
    membership_sha = candidate["comparison"]["membership_sha256"]
    if (canonical_hash(ordered) != membership_sha
            or authorization.get("comparison_membership_sha256") != membership_sha
            or authorization.get("comparison_permission") is not True
            or authorization.get("u512_scoring_permission") is not True):
        raise PermissionError("exact ordered U512 authorization required")
    benchmark = EVIDENCE / recipe / "benchmark"; result_path = benchmark / "result.json"
    if result_path.exists():
        result = _read_json(result_path)
        if (result.get("status") != "complete" or result.get("membership_sha256") != membership_sha
                or result.get("freeze_sha256") != file_hash(FREEZE)
                or result.get("authorization_sha256") != file_hash(AUTHORIZATION)):
            raise ValueError("saved U512 result differs from authorization")
        return result

    import lightgbm as lgb
    from .research import MOMENT_NAMES, expanded_features, paired_comparison
    from .research_residual import corrected_prediction, predict_linear_residual, residual_features
    from .research_scale_compare import ExactReader
    from .research_x1_specialists import (
        _metric_from_moments, _sequence_moments, load_scale_gate,
        load_shared_x1_scaler, load_x0_scaler,
    )

    variants = BENCHMARK_VARIANTS[recipe]
    benchmark.mkdir(parents=True, exist_ok=True); variants_root = benchmark / "variants"
    variants_root.mkdir(exist_ok=True)
    progress_path = benchmark / "progress.json"
    progress = _read_json(progress_path) if progress_path.exists() else {"next_index": 0}
    next_index = int(progress.get("next_index", -1))
    if not 0 <= next_index <= len(ordered):
        raise ValueError("invalid U512 progress")
    mode = "r+" if progress_path.exists() else "w+"
    shape = (len(ordered), SEQUENCE_LENGTH, 2)
    rows = np.lib.format.open_memmap(benchmark / "rows.npy", mode=mode, dtype=np.int64,
                                     shape=(len(ordered),))
    predictions, moments = {}, {}
    for name in variants:
        directory = variants_root / name; directory.mkdir(exist_ok=True)
        predictions[name] = np.lib.format.open_memmap(
            directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape)
        moments[name] = np.lib.format.open_memmap(
            directory / "moments.npy", mode=mode, dtype=np.float64,
            shape=(len(ordered), len(MOMENT_NAMES), 2))
    protocol = {"evaluation": {"seq_ix": ordered}, "source_binding": authorization["source_binding"]}
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    scaler, _, _ = load_shared_x1_scaler(A09_EVIDENCE / "shared_scaler", recipe="A09S")
    x0_scaler, gate = load_x0_scaler(), load_scale_gate()
    specialist_pairs = [load_pair(lgb, EVIDENCE / "A11L/base" / name) for name in MODELS[1:]]
    tree_pairs = list(specialist_pairs)
    global_pair = None
    if recipe == "A12L":
        global_pair = load_pair(lgb, EVIDENCE / "A12L/base/G"); tree_pairs.insert(0, global_pair)
    try:
        with ExitStack() as stack:
            fast = {}
            for index, pair in enumerate(tree_pairs):
                predictor, _ = native_fast_pair(pair); stack.callback(predictor.close)
                fast[index] = predictor
            global_native = None
            if recipe == "A11L":
                global_native = _load_a09s_global(); stack.callback(global_native.close)
            residual, linear = {}, {}
            for source in ("full", "noE"):
                residual[source], linear[source] = _load_final_predictors(
                    stack, recipe=recipe, variant=source)
            for index in range(next_index, len(ordered)):
                lease.check(); seq_ix = ordered[index]
                raw, targets, mask = reader(seq_ix)
                x1 = np.ascontiguousarray((expanded_features(raw, "X1") - scaler[0]) / scaler[1],
                                          dtype=np.float32)
                scaled_raw = np.ascontiguousarray((raw - x0_scaler[0]) / x0_scaler[1],
                                                  dtype=np.float32)
                if recipe == "A11L":
                    global_prediction = np.asarray(global_native(x1), dtype=np.float32)
                    specialist_offset = 0
                else:
                    global_prediction = np.stack([fast[0].predict_row(row) for row in x1])
                    specialist_offset = 1
                route = int(gate.route(raw))
                selected = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
                selected[WARMUP_STEPS:] = np.stack([
                    fast[specialist_offset + route].predict_row(row)
                    for row in x1[WARMUP_STEPS:]
                ])
                for source, prefix in (("full", recipe), ("noE", f"{recipe}-NOE")):
                    specialist = selected if source == "full" else np.zeros_like(selected)
                    features = residual_features(scaled_raw, route, global_prediction, specialist)
                    prediction = global_prediction.copy()
                    for head, native in enumerate(residual[source]):
                        correction, _ = native.forward_chunk(features)
                        prediction = corrected_prediction(prediction, correction, head)
                    linear_prediction = predict_linear_residual(linear[source], features)
                    for name, value in ((prefix, prediction), (f"{prefix}-LIN", linear_prediction)):
                        if (value.shape != (SEQUENCE_LENGTH, 2) or value.dtype != np.float32
                                or not np.isfinite(value).all()):
                            raise ValueError("invalid U512 prediction")
                        predictions[name][index] = value
                        packed, sequence_rows = _sequence_moments(targets, value, mask)
                        moments[name][index] = packed; rows[index] = sequence_rows
                if (index + 1) % 8 == 0 or index + 1 == len(ordered):
                    rows.flush()
                    for name in variants:
                        predictions[name].flush(); moments[name].flush()
                    _replace_json(progress_path, {"next_index": index + 1, "last_seq_ix": seq_ix})
    finally:
        reader.close()
    if (not np.all(rows == SEQUENCE_LENGTH - WARMUP_STEPS)
            or int(np.sum(rows, dtype=np.int64)) != candidate["comparison"]["scored_rows"]):
        raise ValueError("U512 scored-row coverage changed")

    control = _local(candidate["config"]["comparison"]["control_directory"])
    control_metrics = _read_json(control / "metrics.json")
    control_binding = _control_result_binding(candidate, control_metrics)
    metrics, comparisons, deltas = {}, {}, {}
    for name in variants:
        directory = variants_root / name
        packed, scored = np.asarray(moments[name]), np.asarray(rows)
        moments_path = directory / "moments.npz"
        if moments_path.exists():
            with np.load(moments_path, allow_pickle=False) as saved:
                if (not np.array_equal(saved["seq_ix"], np.asarray(ordered, np.int64))
                        or not np.array_equal(saved["moments"], packed)
                        or not np.array_equal(saved["rows"], scored)
                        or list(saved["names"]) != list(MOMENT_NAMES)):
                    raise ValueError("saved U512 moments changed")
        else:
            with moments_path.open("xb") as stream:
                np.savez(stream, seq_ix=np.asarray(ordered, np.int64), moments=packed,
                         rows=scored, names=np.asarray(MOMENT_NAMES))
        metrics[name] = _metric_from_moments(packed, scored)
        metrics[name].update({"processed_rows": len(ordered) * SEQUENCE_LENGTH,
            "membership_sha256": membership_sha,
            "predictions_sha256": file_hash(directory / "predictions.npy"),
            "moments_sha256": file_hash(moments_path)})
        metrics_path = directory / "metrics.json"
        if metrics_path.exists():
            if _read_json(metrics_path) != metrics[name]:
                raise ValueError("saved U512 metrics changed")
        else:
            write_json(metrics_path, metrics[name], exclusive=True)
        comparisons[name] = paired_comparison(directory, control)
        deltas[name] = {key: metrics[name][key] - control_metrics[key]
                        for key in ("wp_t0", "wp_t1", "wp")}
    for mapping in (predictions, moments):
        for value in mapping.values():
            value.flush()
            if getattr(value, "_mmap", None) is not None: value._mmap.close()
    rows.flush()
    if getattr(rows, "_mmap", None) is not None: rows._mmap.close()
    result = {"schema": "lgb_specialists_u512_v1", "status": "complete",
              "recipe": recipe, "cohort": "U512", "development_reused": True,
              "membership_sha256": membership_sha, "sequence_count": len(ordered),
              "processed_rows": len(ordered) * SEQUENCE_LENGTH,
              "scored_rows": candidate["comparison"]["scored_rows"],
              "metrics": metrics, "deltas": deltas, "paired_bootstrap": comparisons,
              "control": control_binding,
              "freeze_sha256": file_hash(FREEZE),
              "authorization_sha256": file_hash(AUTHORIZATION),
              "resources": lease.health_snapshot()}
    write_json(result_path, result, exclusive=True)
    return result


def _publish_u512(result: Mapping, lease, *, recipe: str) -> dict:
    """Replace only the two pre-registered rows under the shared document lock."""
    if (result.get("status") != "complete" or result.get("recipe") != recipe
            or result.get("membership_sha256") != load_config()["sources"]["comparison_membership_sha256"]):
        raise ValueError("complete exact U512 result required")
    labels = {recipe: ("A11L: GX1-S4 + E LightGBM" if recipe == "A11L"
                       else "A12L: G LightGBM + E из A11L"),
              f"{recipe}-NOE": ("A11L-NOE: GX1-S4 + R-STD, без E (A11L)"
                                if recipe == "A11L" else
                                "A12L-NOE: G LightGBM без специалистов")}
    from .research_x1_specialists import _format_number, _parse_published_mean
    document = ROOT / "docs/model_results.md"
    with lease.pool.document_lock("model_results"):
        text = document.read_text(encoding="utf-8")
        header = ("| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | "
                  "Средний WP | Δ к A14-ENS | Submissions | Итог |")
        if text.count(header) != 1:
            raise ValueError("model_results must retain one canonical table")
        lines = text.splitlines()
        displayed_control_mean = _validated_displayed_control_mean(lines)
        for name, label in labels.items():
            prefix = f"| {label} |"
            planned = [line for line in lines if line.startswith(prefix)]
            metric = result["metrics"][name]
            displayed_mean = float(f"{metric['wp']:.6f}")
            delta = displayed_mean - displayed_control_mean
            ci = result["paired_bootstrap"][name]["ci95_delta_mean"]
            link = f"../artifacts/runs/lgb_specialists_a11l_a12l_20261103/{recipe}/benchmark/variants/{name}/metrics.json"
            replacement = (f"| [{label}]({link}) | U512 | {_format_number(metric['wp_t0'])} | "
                f"{_format_number(metric['wp_t1'])} | **{_format_number(metric['wp'])}** | "
                f"**{_format_number(delta)}** |  | Сопоставимый development-результат; "
                f"Δ к A14-ENS по отображаемому mean; "
                f"paired 95% CI Δ к A14-ENS "
                f"[{_format_number(ci[0])}; {_format_number(ci[1])}] |")
            published = [line for line in lines if line.startswith(f"| [{label}](")]
            if len(planned) == 1 and "U512 · план" in planned[0] and not published:
                lines.remove(planned[0])
                separator_index = lines.index("|---|---|---:|---:|---:|---:|---|---|")
                insert_index = separator_index + 1
                while insert_index < len(lines):
                    row = lines[insert_index]
                    if not row.startswith("|") or "U512 · план" in row:
                        break
                    if _parse_published_mean(row) < displayed_mean:
                        break
                    insert_index += 1
                lines.insert(insert_index, replacement)
            elif not planned and published == [replacement]:
                pass
            else:
                raise ValueError(f"expected one unchanged or exact published row: {label}")
        text = "\n".join(lines)
        temporary = document.with_suffix(f".md.{recipe.lower()}.tmp")
        temporary.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8", newline="\n")
        os.replace(temporary, document)
    marker = {"status": "published", "recipe": recipe,
              "result_sha256": file_hash(EVIDENCE / recipe / "benchmark/result.json"),
              "model_results_sha256": file_hash(document), "rows": list(labels.values())}
    write_json(EVIDENCE / recipe / "benchmark/publication.json", marker, exclusive=True)
    return marker


def _stage_marker(stage: str) -> Path:
    return EVIDENCE / "stages" / f"{stage}.complete.json"


def _completed_stage(stage: str) -> dict | None:
    path = _stage_marker(stage)
    if not path.exists():
        return None
    value = _read_json(path)
    if value.get("status") != "complete" or value.get("stage") != stage:
        raise ValueError("invalid completed L stage marker")
    for name, digest in value.get("files_sha256", {}).items():
        artifact = EVIDENCE / name
        if not artifact.is_file() or file_hash(artifact) != digest:
            raise ValueError(f"completed L stage artifact changed: {name}")
    return value


def _write_stage_marker(stage: str, files: Sequence[Path], **details) -> dict:
    path = _stage_marker(stage); path.parent.mkdir(parents=True, exist_ok=True)
    value = {"status": "complete", "stage": stage,
             "files_sha256": {item.relative_to(EVIDENCE).as_posix(): file_hash(item)
                              for item in files}, **details}
    write_json(path, value, exclusive=True)
    return value


def _stage_preparation(candidate: Mapping, lease) -> dict:
    if (done := _completed_stage("preparation")) is not None:
        return done
    lease.check()
    from .research_runtime import native_inventory
    inventory = native_inventory()
    ancestor = _local(candidate["config"]["sources"]["a09s_complete_marker"])
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    record = EVIDENCE / "preparation.json"
    write_json(record, {"status": "complete", "ancestor_complete_sha256": file_hash(ancestor),
                        "lightgbm_native": inventory, "health": lease.health_snapshot()},
               exclusive=True)
    return _write_stage_marker("preparation", (record,), health=lease.health_snapshot())


def _a09s_scaler_view(candidate: Mapping, reader, ids: Sequence[int], lease):
    from .research_x1_specialists import load_shared_x1_scaler, X1SequenceView
    scaler, weight_mean, binding = load_shared_x1_scaler(A09_EVIDENCE / "shared_scaler", recipe="A09S")
    if (binding.get("base_membership_sha256") != canonical_hash(candidate["memberships"]["base"])
            or binding.get("feature_engine_sha256") != file_hash(ROOT / "src/alpha_connectome/research.py")):
        raise ValueError("A09S scaler provenance changed")
    return scaler, X1SequenceView(reader, ids, scaler, weight_mean, recipe="A09S",
                                  supervised=True, check=lease.check)


def _stage_base(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_base"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage("preparation") is None:
        raise PermissionError("preparation must complete before L fits")
    if recipe == "A12L" and _completed_stage("A11L_base") is None:
        raise PermissionError("A11L specialist fits must complete before A12L G")
    import lightgbm as lgb
    base = candidate["memberships"]["base"]
    _, view = _a09s_scaler_view(candidate, reader, base, lease)
    root = EVIDENCE / recipe / "base"
    fit_base_models(lgb, candidate, view, root, recipe=recipe, check=lease.check)
    return _write_stage_marker(stage, (root / "complete.json",), recipe=recipe,
                               health=lease.health_snapshot())


def _load_a09s_global():
    from .research_x1_specialists import load_base_model
    from .research_gru import GENERIC_LIBRARY, make_generic_predictor
    model = load_base_model(A09_EVIDENCE / "A09S/base/G", recipe="A09S", model_name="G", device="cpu")
    return make_generic_predictor(model, library=GENERIC_LIBRARY, parity_steps=SEQUENCE_LENGTH)


def _stage_meta(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_meta"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{recipe}_base") is None:
        raise PermissionError("base fits must complete before Meta inference")
    if recipe == "A12L" and _completed_stage("A11L_meta") is None:
        raise PermissionError("A11L Meta must complete before A12L reuse")
    import lightgbm as lgb
    from .research_x1_specialists import load_scale_gate, generate_noe_predictions
    scaler, _ = _a09s_scaler_view(candidate, reader, candidate["memberships"]["meta"], lease)
    specialists = [load_pair(lgb, EVIDENCE / "A11L/base" / name) for name in MODELS[1:]]
    global_predictor = _load_a09s_global() if recipe == "A11L" else load_pair(
        lgb, EVIDENCE / "A12L/base/G")
    full = EVIDENCE / recipe / "meta_predictions/full"
    noe = (A09_EVIDENCE / "A09S/meta_predictions/noE"
           if recipe == "A11L" else EVIDENCE / recipe / "meta_predictions/noE")
    try:
        generate_meta_predictions(reader, candidate["memberships"]["meta"], scaler,
                                  load_scale_gate(), global_predictor, specialists, full,
                                  check=lease.check)
        if recipe == "A11L":
            from .research_scale_experiment import verify_meta_predictions
            verify_meta_predictions(noe, candidate["memberships"]["meta"])
        else:
            generate_noe_predictions(full, candidate["memberships"]["meta"], noe, check=lease.check)
    finally:
        if hasattr(global_predictor, "close"):
            global_predictor.close()
    files = (full / "manifest.json",) if recipe == "A11L" else (
        full / "manifest.json", noe / "manifest.json")
    return _write_stage_marker(stage, files, recipe=recipe,
                               noe_reuse_sha256=file_hash(noe / "manifest.json")
                               if recipe == "A11L" else None,
                               health=lease.health_snapshot())


def _prediction_directories(recipe: str) -> dict[str, Path]:
    return {"full": EVIDENCE / recipe / "meta_predictions/full",
            "noE": (A09_EVIDENCE / "A09S/meta_predictions/noE"
                    if recipe == "A11L" else EVIDENCE / recipe / "meta_predictions/noE")}


def _stage_oof(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_oof"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{recipe}_meta") is None:
        raise PermissionError("Meta predictions must complete before OOF")
    from .research_gru import GENERIC_LIBRARY
    root = EVIDENCE / recipe / "oof"
    cross_fit_residual_variants(candidate, reader, _prediction_directories(recipe), root,
                                recipe=recipe, native_library=GENERIC_LIBRARY,
                                device="cuda", check=lease.check)
    files = (root / "complete.json", root / "full/result.json")
    if recipe == "A12L":
        files += (root / "noE/result.json",)
    return _write_stage_marker(stage, files, recipe=recipe,
                               health=lease.health_snapshot())


def _stage_final(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_final"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{recipe}_oof") is None:
        raise PermissionError("OOF must complete before final")
    from .research_gru import GENERIC_LIBRARY
    root = EVIDENCE / recipe / "final"
    fit_final_residual_variants(candidate, reader, _prediction_directories(recipe), root,
                                recipe=recipe, native_library=GENERIC_LIBRARY,
                                device="cuda", check=lease.check)
    files = (root / "complete.json", root / "full/pair_complete.json")
    if recipe == "A12L":
        files += (root / "noE/pair_complete.json",)
    return _write_stage_marker(stage, files, recipe=recipe,
                               unconditional_after_meta=True, health=lease.health_snapshot())


def _stage_native(candidate: Mapping, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_native"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{recipe}_final") is None:
        raise PermissionError("final residuals must complete before native gate")
    import lightgbm as lgb
    pairs = [load_pair(lgb, EVIDENCE / "A11L/base" / name) for name in MODELS[1:]]
    if recipe == "A12L":
        pairs.insert(0, load_pair(lgb, EVIDENCE / "A12L/base/G"))
    rng = np.random.default_rng(17)
    values = rng.standard_normal((SEQUENCE_LENGTH, INPUT_SIZE)).astype(np.float32)
    checks = []
    for index, pair in enumerate(pairs):
        lease.check(); fast, inventory = native_fast_pair(pair)
        try:
            expected = pair.predict_sequence(values)
            actual = np.stack([fast.predict_row(row) for row in values])
        finally:
            fast.close()
        if not np.array_equal(expected, actual):
            raise ValueError("LightGBM batch/SingleRowFast float32 parity failed")
        checks.append({"model": index, "rows": SEQUENCE_LENGTH,
                       "prediction_sha256": hashlib.sha256(memoryview(actual)).hexdigest()})
    record = EVIDENCE / recipe / "native.json"; record.parent.mkdir(parents=True, exist_ok=True)
    write_json(record, {"status": "complete", "recipe": recipe, "checks": checks,
                        "inventory": inventory, "health": lease.health_snapshot()}, exclusive=True)
    return _write_stage_marker(stage, (record,), recipe=recipe, health=lease.health_snapshot())


def _stage_benchmark(candidate: Mapping, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_benchmark"
    if (done := _completed_stage(stage)) is not None:
        return done
    result = _run_u512(candidate, lease, recipe=recipe)
    publication = _publish_u512(result, lease, recipe=recipe)
    return _write_stage_marker(stage, (
        EVIDENCE / recipe / "benchmark/result.json",
        EVIDENCE / recipe / "benchmark/publication.json",
    ), recipe=recipe,
                               benchmark_variants=list(BENCHMARK_VARIANTS[recipe]),
                               publication=publication["status"],
                               health=lease.health_snapshot())


def run_stage(stage: str) -> dict:
    """Run one coordinator-admitted stage; completed markers make it resumable."""
    candidate = require_execution_gates(stage)
    with acquire_stage(stage) as lease:
        if stage == "preparation":
            return _stage_preparation(candidate, lease)
        recipe = "A12L" if stage.startswith("A12L_") else "A11L"
        action = stage.removeprefix(recipe + "_")
        if action == "native":
            return _stage_native(candidate, lease, recipe=recipe)
        if action == "benchmark":
            return _stage_benchmark(candidate, lease, recipe=recipe)
        if stage == "publication":
            raise ValueError("publication is part of each benchmark stage")
        reader = open_base_meta_reader(candidate, lease)
        try:
            actions = {"base": _stage_base, "meta": _stage_meta,
                       "oof": _stage_oof, "final": _stage_final}
            if action not in actions:
                raise ValueError("unknown L stage")
            return actions[action](candidate, reader, lease, recipe=recipe)
        finally:
            reader.close()

