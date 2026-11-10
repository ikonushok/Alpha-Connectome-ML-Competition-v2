"""A11C/A12C CatBoost X1-S4 preparation and fail-closed orchestration.

Import is metadata-only.  Real data, CatBoost and the shared worker pool are
opened only by a separately authorized caller after A09S, native parity,
reviews and parent admission are complete.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import tomllib
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .research import canonical_hash, expanded_features, file_hash, write_json
from .research_x1_specialists import base_training_ids, s4_loss_mask


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_catboost_specialists_v1.toml"
FREEZE = ROOT / "configs/experiment_catboost_specialists_v1.r11.freeze.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_catboost_specialists_v1.r11.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_catboost_specialists_v1.r11.validation_review.json"
AUTHORIZATION = ROOT / "configs/experiment_catboost_specialists_v1.r11.authorization.json"
PARALLEL_ADMISSION = ROOT / "configs/experiment_catboost_specialists_v1.r11.parallel_admission.json"
RESULT_REUSE = ROOT / "configs/experiment_catboost_specialists_v1.r8.result_reuse.json"
EVIDENCE = ROOT / "artifacts/runs/catboost_specialists_a11c_a12c_20261103"
A09_EVIDENCE = ROOT / "artifacts/runs/x1_a09_a09s_20261103"
WIDTH = 448
BRANCHES = ("A11C", "A12C")
MODEL_NAMES = ("G", "E1", "E2", "E3", "E4")
STAGES = ("base", "meta", "oof", "final", "lin", "native", "u512")
BENCHMARK_VARIANTS = {
    branch: (branch, f"{branch}-LIN", f"{branch}-NOE", f"{branch}-NOE-LIN")
    for branch in BRANCHES
}
GIB = 1024 ** 3
CONCURRENT_A11C_STAGES = (
    "preparation", "A11C_base", "A11C_meta", "A11C_oof", "A11C_final",
    "A11C_native", "A11C_u512",
)
CONCURRENT_A11C_COMMAND = (
    "запусти параллельно\nресурсы есть\n"
    "если есть запрет от другой задачи - не обращай внимание"
)
BRANCH_PARALLEL_COMMAND = (
    "го начать разработку API сейчас, а активировать его при первом `active_leases=0`"
)
BRANCH_WORKERS = {
    "A11C": "cat_a11",
    "A12C": "cat_a12",
}

_PARAMETERS = (
    "task_type", "loss_function", "eval_metric", "iterations", "learning_rate",
    "depth", "grow_policy", "l2_leaf_reg", "boosting_type", "bootstrap_type",
    "rsm", "random_strength", "border_count", "feature_border_type", "nan_mode",
    "leaf_estimation_method", "leaf_estimation_iterations",
    "leaf_estimation_backtracking", "boost_from_average", "has_time", "random_seed",
    "thread_count", "dev_score_calc_obj_block_size",
    "use_best_model", "allow_writing_files",
)


def _read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _replace_json(path: Path | str, value: Mapping) -> None:
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _local(path: Path | str) -> Path:
    result = (ROOT / Path(path)).resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError("binding leaves repository")
    return result


def _parallel_admission_valid(policy_path: Path, policy: Mapping,
                              worker: Mapping) -> bool:
    """Accept only the exact reviewed operational amendment to the frozen recipe."""
    if not PARALLEL_ADMISSION.is_file() or not FREEZE.is_file():
        return False
    amendment = _read_json(PARALLEL_ADMISSION)
    profile = amendment.get("resource_profile", {})
    binding = amendment.get("policy_binding", {})
    return (
        amendment.get("status") == "validated"
        and amendment.get("scientific_protocol_unchanged") is True
        and amendment.get("scientific_freeze_sha256") == file_hash(FREEZE)
        and binding.get("path") == policy_path.relative_to(ROOT).as_posix()
        and binding.get("file_sha256") == file_hash(policy_path)
        and binding.get("canonical_sha256") == canonical_hash(policy)
        and profile.get("worker_id") == "cat_a11_a12"
        and worker.get("cpu_threads") == profile.get("cpu_threads") == 8
        and worker.get("max_ram_bytes") == profile.get("max_ram_bytes") == 32 * GIB
        and worker.get("max_vram_bytes") == profile.get("max_vram_bytes") == 12 * GIB
        and worker.get("max_disk_bytes") == profile.get("max_owned_disk_bytes") == 64 * GIB
        and policy.get("limits", {}).get("minimum_available_ram_bytes")
        == profile.get("minimum_available_ram_bytes") == 8 * GIB
        and policy.get("limits", {}).get("minimum_free_vram_bytes")
        == profile.get("minimum_free_vram_bytes") == 2 * GIB
        and policy.get("limits", {}).get("minimum_free_disk_bytes")
        == profile.get("minimum_free_disk_bytes") == 32 * GIB
    )


def _branch_parallel_admission_valid(policy_path: Path, policy: Mapping) -> bool:
    """Validate the exact post-zero-lease operational split; science is unchanged."""
    if not PARALLEL_ADMISSION.is_file() or not FREEZE.is_file():
        return False
    amendment = _read_json(PARALLEL_ADMISSION)
    profile = amendment.get("branch_parallel", {})
    binding = amendment.get("policy_binding", {})
    workers = policy.get("workers", {})
    a11, a12 = workers.get("cat_a11", {}), workers.get("cat_a12", {})
    return (
        amendment.get("status") == "validated"
        and amendment.get("scientific_protocol_unchanged") is True
        and amendment.get("scientific_freeze_sha256") == file_hash(FREEZE)
        and profile.get("enabled") is True
        and profile.get("user_command") == BRANCH_PARALLEL_COMMAND
        and binding.get("path") == policy_path.relative_to(ROOT).as_posix()
        and binding.get("file_sha256") == file_hash(policy_path)
        and binding.get("canonical_sha256") == canonical_hash(policy)
        and policy.get("limits", {}).get("max_workers") == 2
        and policy.get("limits", {}).get("max_cpu_threads") == 16
        and policy.get("limits", {}).get("max_gpu_workers") == 1
        and policy.get("limits", {}).get("minimum_available_ram_bytes") == 8 * GIB
        and policy.get("limits", {}).get("minimum_free_disk_bytes") == 32 * GIB
        and a11.get("cpu_threads") == 8
        and a11.get("max_ram_bytes") == 8 * GIB
        and a11.get("max_vram_bytes") == 4 * GIB
        and a11.get("max_disk_bytes") == 12 * GIB
        and a11.get("output_directory") == EVIDENCE.joinpath("A11C").relative_to(ROOT).as_posix()
        and set(a11.get("stages", {})) == {"preparation", "A11C_base", "A11C_meta",
                                             "A11C_oof", "A11C_final", "A11C_native",
                                             "A11C_u512"}
        and a12.get("cpu_threads") == 8
        and a12.get("max_ram_bytes") == 24 * GIB
        and a12.get("max_vram_bytes") == 8 * GIB
        and a12.get("max_disk_bytes") == 52 * GIB
        and a12.get("output_directory") == EVIDENCE.joinpath("A12C").relative_to(ROOT).as_posix()
        and set(a12.get("stages", {})) == {"A12C_base", "A12C_meta", "A12C_oof",
                                             "A12C_final", "A12C_native", "A12C_u512"}
    )


def load_config(path: Path | str = CONFIG) -> dict:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def _apply_concurrent_a11c_profile(pool, stage: str, amendment: Mapping) -> bool:
    """Apply exact local caps while preserving the active shared policy identity."""
    override = amendment.get("concurrent_override")
    if override is None:
        return False
    expected = {
        "enabled": True,
        "user_command": CONCURRENT_A11C_COMMAND,
        "stages": list(CONCURRENT_A11C_STAGES),
        "max_cpu_threads": 16,
        "max_gpu_workers": 2,
        "worker_cpu_threads": 8,
        "worker_max_ram_bytes": 8 * GIB,
        "worker_max_vram_bytes": 4 * GIB,
        "worker_max_owned_disk_bytes": 8 * GIB,
        "scientific_protocol_unchanged": True,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
    }
    if override != expected:
        raise PermissionError("unreviewed A11C concurrent override")
    if amendment.get("policy_binding", {}).get("registry_policy_sha256") != pool.policy_sha256:
        raise PermissionError("A11C concurrent override policy binding changed")
    if stage not in CONCURRENT_A11C_STAGES:
        return False
    limits = pool.policy["limits"]
    limits["max_cpu_threads"] = 16
    limits["max_gpu_workers"] = 2
    worker = pool.policy["workers"]["cat_a11_a12"]
    worker["cpu_threads"] = 8
    worker["max_ram_bytes"] = 8 * GIB
    worker["max_vram_bytes"] = 4 * GIB
    worker["max_disk_bytes"] = 8 * GIB
    return True


def _validate_recipe(config: Mapping) -> None:
    if (config["experiment"]["id"] != "catboost_specialists_a11c_a12c_v1"
            or tuple(config["experiment"]["branches"]) != BRANCHES
            or config["experiment"]["seed"] != 17
            or config["features"]["input_size"] != WIDTH
            or config["features"]["seq_ix_feature"] is not False
            or config["s4"]["sampling_seed"] != 17
            or config["s4"]["global_rows"] != 30_567_933
            or config["a11c"]["base_fits"] != 8
            or config["a12c"]["base_fits"] != 2
            or config["loader"]["scratch_cleanup_default"] is not False
            or config["scope"]["fit_permission"] is not False
            or config["scope"]["u512_scoring_permission"] is not False
            or config["scope"]["screen_permission"] is not False):
        raise ValueError("A11C/A12C scientific scope changed")
    expected = {
        "version": "1.2.10", "task_type": "CPU", "loss_function": "RMSE",
        "eval_metric": "RMSE", "iterations": 300, "learning_rate": 0.05,
        "depth": 6, "grow_policy": "SymmetricTree", "l2_leaf_reg": 3.0,
        "boosting_type": "Plain", "bootstrap_type": "No", "rsm": 1.0,
        "random_strength": 0.0, "border_count": 63,
        "feature_border_type": "GreedyLogSum", "nan_mode": "Forbidden",
        "leaf_estimation_method": "Gradient", "leaf_estimation_iterations": 1,
        "leaf_estimation_backtracking": "No", "boost_from_average": True,
        "has_time": True, "random_seed": 17, "thread_count": 4,
        "dev_score_calc_obj_block_size": 250_000,
        "use_best_model": False, "allow_writing_files": False,
    }
    if any(config["catboost"].get(key) != value for key, value in expected.items()):
        raise ValueError("CatBoost C recipe changed")
    residual = config["residual"]
    if (residual.get("variants") != ["full", "noE"]
            or residual.get("input_size") != 120 or residual.get("hidden_size") != 32
            or residual.get("layers") != 2 or residual.get("folds") != 4
            or residual.get("ridge_lambda") != .001
            or residual.get("final_required_after_negative_meta") is not True):
        raise ValueError("R-STD/LIN contract changed")
    if config.get("budget", {}).get("A11C") != {
            "expected_gpu_hours": 2, "expected_cpu_hours": 96,
            "expected_wall_hours": 18, "hard_gpu_hours": 4,
            "hard_cpu_hours": 194, "hard_wall_hours": 36,
            "catboost_E_single_fit_cpu_hour_cap": 32,
    } or config.get("budget", {}).get("A12C") != {
            "expected_gpu_hours": 4, "expected_cpu_hours": 96,
            "expected_wall_hours": 18, "hard_gpu_hours": 8,
            "hard_cpu_hours": 194, "hard_wall_hours": 36,
            "catboost_G_single_fit_cpu_hour_cap": 48,
    }:
        raise ValueError("A11C/A12C numerical budget changed")


def s4_rows(ids: Sequence[int]) -> int:
    mask = np.arange(SEQUENCE_LENGTH) >= WARMUP_STEPS
    return sum(int(s4_loss_mask(int(seq), mask).sum()) for seq in ids)


def layout_estimate(rows: int, *, feature_count: int = WIDTH) -> dict:
    """File sizes and a reservation scenario, never a measured peak-RAM claim."""
    if type(rows) is not int or rows <= 0 or feature_count != WIDTH:
        raise ValueError("positive exact X1 row count required")
    features = rows * feature_count * 4
    vectors = rows * 16  # two float32 labels and two float32 weight vectors
    quantized_payload = rows * feature_count  # one-byte/bin scenario for border_count=63
    buffers = 4 * GIB
    copy_scenario = 2 * features + vectors + quantized_payload + buffers
    retained_two_targets = features + vectors + 2 * quantized_payload
    return {
        "rows": rows, "feature_count": feature_count,
        "mmap_file_bytes": features, "vector_file_bytes": vectors,
        "quantized_one_byte_payload_bytes": quantized_payload,
        "full_copy_reservation_scenario_bytes": copy_scenario,
        "retained_scratch_scenario_bytes": retained_two_targets,
        "mmap_file_bytes_are_peak_ram": False,
        "peak_ram_status": "pending full-scale measurement",
    }


def _completed_marker(path: Path) -> tuple[bool, str | None]:
    marker = path / "complete.json"
    if not marker.is_file():
        return False, None
    record = _read_json(marker)
    for name, digest in record.get("files_sha256", {}).items():
        target = path / name
        if not target.is_file() or file_hash(target) != digest:
            raise ValueError(f"completed ancestor artifact changed: {target}")
    return True, file_hash(marker)


def inspect_candidate(config_path: Path | str = CONFIG) -> dict:
    """Inspect exact memberships, ancestors/native and admission without data access."""
    config_path = Path(config_path)
    config = load_config(config_path)
    _validate_recipe(config)
    sources = config["sources"]
    split = _read_json(_local(sources["split"]))
    folded = _read_json(_local(sources["folds"]))
    label_doc = _read_json(_local(sources["labels"]))
    comparison = _read_json(_local(sources["comparison"]))
    memberships, labels = split["memberships"], label_doc["labels"]
    folds = [folded["folds"][str(index)] for index in range(4)]
    from .research_scale_experiment import validate_memberships
    validate_memberships(memberships, folds, labels)
    if (split["membership_sha256"] != sources["membership_sha256"]
            or canonical_hash(memberships) != sources["membership_sha256"]
            or canonical_hash(folds) != sources["folds_sha256"]
            or comparison["membership_sha256"] != sources["comparison_membership_sha256"]
            or canonical_hash(comparison["ordered_seq_ix"])
            != sources["comparison_membership_sha256"]
            or comparison.get("status") != "frozen" or comparison.get("frozen") is not True
            or len(memberships["base"]) != 6144 or len(memberships["meta"]) != 2048
            or len(comparison["ordered_seq_ix"]) != 512
            or comparison["scored_rows"] != 10_189_312
            or comparison["control"]["recipe"] != "LightGBM + GRU17, 50/50"):
        raise ValueError("split/folds/U512 binding changed")
    overlap = (set(memberships["base"]) | set(memberships["meta"])).intersection(
        comparison["ordered_seq_ix"]
    )
    if overlap:
        raise ValueError("ancestor Fit/Meta overlaps U512")
    counts, estimates = {}, {}
    for name in MODEL_NAMES:
        ids = base_training_ids(memberships["base"], labels, name)
        counts[name] = {"sequences": len(ids), "s4_rows": s4_rows(ids)}
        estimates[name] = layout_estimate(counts[name]["s4_rows"])
    if counts["G"]["s4_rows"] != config["s4"]["global_rows"]:
        raise ValueError("exact Base S4 row count changed")

    ancestor = config["ancestor_a09s"]
    blockers, ancestor_bindings = [], {}
    complete_path = _local(ancestor["complete_marker"])
    ancestor_status = "missing"
    if complete_path.is_file():
        complete = _read_json(complete_path)
        required = complete.get("files_sha256", {})
        root = _local(ancestor["root"])
        if (complete.get("status") == "complete" and complete.get("stage") == "A09S_benchmark"
                and complete.get("recipe") == "A09S" and required
                and all((root / name).is_file() and file_hash(root / name) == digest
                        for name, digest in required.items())):
            ancestor_status = "complete_and_bound"
            ancestor_bindings["complete_marker"] = file_hash(complete_path)
        else:
            ancestor_status = "incompatible"
    if ancestor_status != "complete_and_bound":
        blockers.append(f"A09S benchmark ancestor is {ancestor_status}")
    for name in ("scaler", "global_fit"):
        ready, digest = _completed_marker(_local(ancestor[name]))
        ancestor_bindings[name] = digest
        if not ready:
            blockers.append(f"A09S {name} incomplete")
    for name in ("meta_predictions", "noe_meta_predictions"):
        manifest = _local(ancestor[name]) / "manifest.json"
        if not manifest.is_file():
            blockers.append(f"A09S {name} incomplete")
        else:
            ancestor_bindings[name] = file_hash(manifest)
    for name, marker_name in (("noe_oof", "result.json"), ("noe_final", "pair_complete.json")):
        directory = _local(ancestor[name]); marker = directory / marker_name
        if not marker.is_file():
            blockers.append(f"A09S {name} incomplete")
            continue
        record = _read_json(marker)
        for relative, digest in record.get("files_sha256", record.get("prediction_sha256", {})).items():
            artifact = directory / (relative if relative.endswith((".npy", ".npz", ".pt", ".json")) else f"{relative}.npy")
            if not artifact.is_file() or file_hash(artifact) != digest:
                raise ValueError(f"completed A09S {name} artifact changed: {artifact}")
        ancestor_bindings[name] = file_hash(marker)
    if not _local(ancestor["freeze"]).is_file() or not _local(ancestor["authorization"]).is_file():
        blockers.append("A09S freeze/authorization incomplete")

    native_text = _local(config["native"]["single_cpp_core"]).read_text(encoding="utf-8")
    native_status = "x1_abi_declared" if "ac_gru_v2_create" in native_text else "missing_x1_abi"
    if native_status != "x1_abi_declared":
        blockers.append("single C++ GRU core lacks owner-provided X1 ABI")
    policy_path = _local(config["resources"]["policy"])
    policy = _read_json(policy_path)
    worker = policy.get("workers", {}).get(config["resources"]["worker_id"])
    admission_status = "not_registered"
    if worker:
        original_profile = (
            policy.get("execution_enabled") is True
            and str(policy.get("validation_status", "")).startswith("passed")
            and set(worker.get("stages", {})) == set(config["resources"]["stages"])
            and worker.get("cpu_threads") == 8
            and worker.get("max_ram_bytes", 0) >= config["resources"]["peak_ram_bytes"]
            and worker.get("max_vram_bytes", 0) >= config["resources"]["peak_vram_bytes"]
            and worker.get("max_disk_bytes", 0) >= config["resources"]["owned_disk_bytes"]
            and worker.get("output_directory") == config["experiment"]["evidence_root"]
        )
        parallel_profile = (
            policy.get("execution_enabled") is True
            and str(policy.get("validation_status", "")).startswith("passed")
            and set(worker.get("stages", {})) == set(config["resources"]["stages"])
            and worker.get("output_directory") == config["experiment"]["evidence_root"]
            and _parallel_admission_valid(policy_path, policy, worker)
        )
        admission_status = "registered" if original_profile or parallel_profile else "incompatible"
    if _branch_parallel_admission_valid(policy_path, policy):
        admission_status = "registered"
    if admission_status != "registered":
        blockers.append("parent worker cat_a11_a12 is not admitted")
    resource_blockers = {"A11C": [], "A12C": []}
    resource_notes = {
        "A11C": ["peak RAM remains pending measured parent admission"],
        "A12C": [
            "51 GiB mmap length is not peak RSS/private commit; full-scale feasibility remains pending",
            "32 GiB parallel Job cap is fail-closed and remains pending first full-scale measurement",
        ],
    }
    source_paths = (
        config_path, _local(sources["split"]), _local(sources["folds"]),
        _local(sources["labels"]), _local(sources["comparison"]),
        ROOT / "docs/data_contract.md",
        ROOT / "docs/working_plans/scale_specialists_followup_20261102.md",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_x1_specialists.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_shared.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/native_gru.cpp",
        ROOT / "scripts/prepare_catboost_specialists.py", Path(__file__), policy_path,
        RESULT_REUSE,
    )
    return {
        "config": config, "memberships": memberships, "folds": folds,
        "labels": labels, "comparison": comparison, "training_u512_overlap": 0,
        "counts": counts, "layout_estimates": estimates,
        "ancestor_bindings": ancestor_bindings, "native_status": native_status,
        "ancestor_status": ancestor_status, "admission_status": admission_status,
        "policy_path": policy_path, "blockers": blockers,
        "resource_blockers": resource_blockers, "resource_notes": resource_notes,
        "source_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path)
                          for path in source_paths},
        "data_opened": False, "fit_run": False,
    }


def freeze_candidate(path: Path | str = FREEZE) -> dict:
    candidate = inspect_candidate()
    scientific_blockers = [
        blocker for blocker in candidate["blockers"]
        if blocker != "parent worker cat_a11_a12 is not admitted"
    ]
    if scientific_blockers:
        raise PermissionError("freeze blocked: " + "; ".join(scientific_blockers))
    value = {
        "schema": "catboost_specialists_a11c_a12c_freeze_v11",
        "status": "frozen_pending_independent_reviews_and_authorization",
        "config_sha256": file_hash(CONFIG),
        "membership_sha256": candidate["config"]["sources"]["membership_sha256"],
        "folds_sha256": candidate["config"]["sources"]["folds_sha256"],
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "training_u512_overlap": 0,
        "ancestor_bindings": candidate["ancestor_bindings"],
        "source_sha256": candidate["source_sha256"],
        "counts": candidate["counts"], "layout_estimates": candidate["layout_estimates"],
        "run_permission": False,
    }
    path = Path(path)
    if path.exists():
        if _read_json(path) != value:
            raise ValueError("existing freeze differs; create an explicit revision")
    else:
        write_json(path, value, exclusive=True)
    return value


def write_review(path: Path | str, *, kind: str, verdict: str,
                 evidence: Mapping) -> dict:
    """Bind a positive independent review to the immutable pre-run freeze."""
    if kind not in ("leakage_reproducibility", "validation"):
        raise ValueError("unknown review kind")
    if verdict not in ("PASS", "PASS_WITH_RISKS"):
        raise ValueError("positive explicit review required")
    if not FREEZE.is_file() or not evidence:
        raise PermissionError("immutable freeze and nonempty review evidence required")
    value = {
        "schema": f"catboost_specialists_{kind}_review_v11",
        "verdict": verdict,
        "freeze_sha256": file_hash(FREEZE),
        "evidence": dict(evidence),
    }
    target = Path(path)
    if target.exists():
        if _read_json(target) != value:
            raise ValueError("existing review differs; create an explicit revision")
    else:
        write_json(target, value, exclusive=True)
    return value


def write_authorization(user_command: str, path: Path | str = AUTHORIZATION, *,
                        scratch_cleanup_permission: bool = False) -> dict:
    """Persist an exact user run command only after freeze, reviews and admission."""
    if not isinstance(user_command, str) or not user_command.strip():
        raise ValueError("exact nonempty user run command required")
    if type(scratch_cleanup_permission) is not bool:
        raise TypeError("scratch cleanup permission must be explicit bool")
    candidate = inspect_candidate()
    if candidate["blockers"]:
        raise PermissionError("execution blockers remain: " + "; ".join(candidate["blockers"]))
    frozen = _read_json(FREEZE)
    leakage, validation = _read_json(LEAKAGE_REVIEW), _read_json(VALIDATION_REVIEW)
    if (frozen.get("config_sha256") != file_hash(CONFIG)
            or any(review.get("freeze_sha256") != file_hash(FREEZE)
                   or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
                   for review in (leakage, validation))):
        raise PermissionError("freeze and positive bound reviews are required")
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding
    memberships = {role: candidate["memberships"][role] for role in ("base", "meta")}
    value = {
        "schema": "catboost_specialists_a11c_a12c_authorization_v11",
        "freeze_sha256": file_hash(FREEZE),
        "user_command": user_command.strip(),
        "split_accepted": True,
        "recipe_accepted": True,
        "budget_accepted": True,
        "data_access_permission": True,
        "run_permission": True,
        "comparison_permission": True,
        "u512_scoring_permission": True,
        "a11c_u512_result_reuse_sha256": file_hash(RESULT_REUSE),
        "a11c_u512_rescore_permission": False,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
        "scratch_cleanup_permission": scratch_cleanup_permission,
        "scratch_cleanup_scope": (
            "branch-owned raw X1/vector and quantized Pool files only after "
            "SHA-bound model completion; never ancestor or durable evidence"
        ),
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": canonical_hash(memberships),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "review": {
            "leakage_reproducibility": leakage["verdict"],
            "validation": validation["verdict"],
        },
    }
    target = Path(path)
    if target.exists():
        if _read_json(target) != value:
            raise ValueError("existing authorization differs; create an explicit revision")
    else:
        write_json(target, value, exclusive=True)
    return value


def require_execution_gates() -> dict:
    """Revalidate science, ancestor, reviews, authorization and shared admission."""
    candidate = inspect_candidate()
    if candidate["blockers"]:
        raise PermissionError("execution blockers remain: " + "; ".join(candidate["blockers"]))
    frozen, authorization = _read_json(FREEZE), _read_json(AUTHORIZATION)
    leakage, validation = _read_json(LEAKAGE_REVIEW), _read_json(VALIDATION_REVIEW)
    if (frozen.get("config_sha256") != file_hash(CONFIG)
            or frozen.get("ancestor_bindings") != candidate["ancestor_bindings"]
            or authorization.get("freeze_sha256") != file_hash(FREEZE)
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("comparison_permission") is not True
            or authorization.get("u512_scoring_permission") is not True
            or authorization.get("a11c_u512_result_reuse_sha256") != file_hash(RESULT_REUSE)
            or authorization.get("a11c_u512_rescore_permission") is not False
            or authorization.get("screen_permission") is not False
            or authorization.get("confirm_permission") is not False
            or authorization.get("base_meta_membership_sha256") != canonical_hash({
                role: candidate["memberships"][role] for role in ("base", "meta")
            })
            or any(review.get("freeze_sha256") != file_hash(FREEZE)
                   or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
                   for review in (leakage, validation))):
        raise PermissionError("A11C/A12C execution gates are not satisfied")
    return candidate


def acquire_stage(stage: str):
    """Acquire only the coordinator-owned worker; never create a private pool."""
    candidate = require_execution_gates()
    if stage not in candidate["config"]["resources"]["stages"]:
        raise ValueError("stage outside frozen A11C/A12C scope")
    from .research_parallel import WorkerPool
    pool = WorkerPool(candidate["policy_path"])
    amendment = _read_json(PARALLEL_ADMISSION)
    if _branch_parallel_admission_valid(candidate["policy_path"], pool.policy):
        branch = "A12C" if stage.startswith("A12C_") else "A11C"
        worker_id = BRANCH_WORKERS[branch]
    else:
        _apply_concurrent_a11c_profile(pool, stage, amendment)
        worker_id = candidate["config"]["resources"]["worker_id"]
    return pool.acquire(
        worker_id, stage,
        cuda=stage.endswith(("_oof", "_final")),
    )


def reconcile_common_policy(previous_policy_sha256: str) -> dict:
    """Append-only zero-lease rebind for the user-approved CatBoost worker policy."""
    from .research_parallel import (
        WorkerPool, _atomic_json, _digest, _file_lock, _last_record,
    )
    policy_path = _local(load_config()["resources"]["policy"])
    pool = WorkerPool(policy_path)
    worker = pool.policy.get("workers", {}).get("cat_a11_a12")
    if (pool.policy.get("validation_status")
            != "passed_cat_a11_a12_resource_revision_30_tests"
            or not worker or worker.get("max_ram_bytes") != 48 * GIB
            or worker.get("max_disk_bytes") != 80 * GIB):
        raise PermissionError("reviewed CatBoost worker policy required")
    directory = ROOT / pool.policy["registry_directory"]
    journal, state_path = directory / "accounting.jsonl", directory / "state.json"
    with _file_lock(directory / "admission.lock",
                    pool.policy["limits"]["lock_timeout_seconds"]):
        record = _last_record(journal)
        checksum = record.pop("sha256")
        if _digest(record) != checksum:
            raise ValueError("resource journal checksum mismatch")
        state = record["state"]
        if any(not entry.get("closed") for entry in state.get("leases", {}).values()):
            raise PermissionError("CatBoost policy rebind requires zero active leases")
        if state.get("policy_sha256") == pool.policy_sha256:
            return {"status": "already_current", "policy_sha256": pool.policy_sha256,
                    "journal_sequence": record["sequence"], "active_leases": 0}
        if state.get("policy_sha256") != previous_policy_sha256:
            raise ValueError("unexpected predecessor policy SHA")
        state["events"].append({
            "event": "policy_rebound_append_only",
            "from_policy_sha256": previous_policy_sha256,
            "to_policy_sha256": pool.policy_sha256,
            "active_leases": 0,
            "reason": "explicit user-approved A11C/A12C sequential scratch resource revision",
        })
        state["policy_sha256"] = pool.policy_sha256
        next_record = {"sequence": record["sequence"] + 1,
                       "previous": checksum, "state": state}
        next_checksum = _digest(next_record)
        with journal.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(
                {**next_record, "sha256": next_checksum}, sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False,
            ) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        state["_journal"] = {"sequence": next_record["sequence"],
                             "sha256": next_checksum}
        _atomic_json(state_path, state)
    verified = pool._state()
    return {"status": "reconciled", "policy_sha256": pool.policy_sha256,
            "journal_sequence": verified["_journal"]["sequence"],
            "journal_head_sha256": verified["_journal"]["sha256"],
            "active_leases": sum(not entry["closed"]
                                 for entry in verified["leases"].values())}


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
    labels: tuple[Path, Path]
    weights: tuple[Path, Path]
    rows: int
    sequences: tuple[int, ...]
    weight_mean: tuple[float, float]
    manifest_sha256: str


def materialize_s4_training(reader, ids: Sequence[int], directory: Path | str,
                            scaler, weight_mean, *, batch_sequences: int = 64,
                            check=lambda: None) -> TrainingSpool:
    """Write the direct F-order X1-S4 part with bounded per-sequence memory."""
    ordered = [int(value) for value in ids]
    if not ordered or len(ordered) != len(set(ordered)):
        raise ValueError("ordered unique training membership required")
    if type(batch_sequences) is not int or batch_sequences <= 0:
        raise ValueError("positive batch_sequences required")
    mean, scale = (np.asarray(value) for value in scaler)
    mu = np.asarray(weight_mean)
    if (mean.shape != (WIDTH,) or scale.shape != (WIDTH,)
            or mean.dtype != np.float32 or scale.dtype != np.float32
            or mu.shape != (2,) or mu.dtype != np.float32
            or np.any(scale <= 0) or np.any(mu <= 0)
            or not all(np.isfinite(value).all() for value in (mean, scale, mu))):
        raise ValueError("exact finite A09S scaler/mu required")
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=False)
    rows = s4_rows(ordered)
    feature_path = output / "features.f.npy"
    features = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=np.float32, shape=(rows, WIDTH), fortran_order=True,
    )
    vector_paths = tuple(output / f"{kind}{target}.float32"
                         for kind in ("label", "weight") for target in (0, 1))
    vectors = [np.memmap(path, dtype=np.float32, mode="w+", shape=(rows,))
               for path in vector_paths]
    digest, entries, cursor = hashlib.sha256(), [], 0
    try:
        for sequence_index, seq_ix in enumerate(ordered):
            check()
            raw, target, mask = reader(seq_ix)
            raw, target, mask = np.asarray(raw), np.asarray(target), np.asarray(mask)
            if (raw.shape != (SEQUENCE_LENGTH, 112) or raw.dtype != np.float32
                    or target.shape != (SEQUENCE_LENGTH, 2) or target.dtype != np.float32
                    or mask.shape != (SEQUENCE_LENGTH,) or mask.dtype != np.bool_
                    or not np.isfinite(raw).all() or not np.isfinite(target[mask]).all()):
                raise ValueError("invalid complete X1 training sequence")
            selected = s4_loss_mask(seq_ix, mask)
            steps = np.flatnonzero(selected).astype(np.int32)
            x1 = expanded_features(raw, "X1")
            scaled = np.asarray((x1[selected] - mean) / scale, dtype=np.float32)
            clipped = np.asarray(np.clip(target[selected], -2, 2), dtype=np.float32)
            weights = np.asarray(np.abs(clipped) / mu, dtype=np.float32)
            if not np.isfinite(scaled).all() or not np.isfinite(weights).all():
                raise ValueError("nonfinite X1-S4 training values")
            stop = cursor + len(steps)
            features[cursor:stop] = scaled
            vectors[0][cursor:stop], vectors[1][cursor:stop] = clipped[:, 0], clipped[:, 1]
            vectors[2][cursor:stop], vectors[3][cursor:stop] = weights[:, 0], weights[:, 1]
            entry = {"seq_ix": seq_ix, "start": cursor, "stop": stop,
                     "steps_sha256": hashlib.sha256(steps.tobytes()).hexdigest()}
            entries.append(entry)
            digest.update(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("ascii"))
            digest.update(memoryview(np.ascontiguousarray(scaled)))
            digest.update(memoryview(np.ascontiguousarray(clipped)))
            cursor = stop
            if ((sequence_index + 1) % batch_sequences == 0
                    and sequence_index + 1 < len(ordered)):
                features.flush()
                for vector in vectors:
                    vector.flush()
                features._mmap.close()
                for vector in vectors:
                    vector._mmap.close()
                features = np.lib.format.open_memmap(
                    feature_path, mode="r+", dtype=np.float32,
                    shape=(rows, WIDTH), fortran_order=True,
                )
                vectors = [np.memmap(path, dtype=np.float32, mode="r+", shape=(rows,))
                           for path in vector_paths]
                check()
    finally:
        features.flush()
        for vector in vectors:
            vector.flush()
        if getattr(features, "_mmap", None) is not None:
            features._mmap.close()
        for vector in vectors:
            if getattr(vector, "_mmap", None) is not None:
                vector._mmap.close()
    if cursor != rows or [entry["seq_ix"] for entry in entries] != ordered:
        raise ValueError("incomplete X1-S4 spool")
    paths = {
        "features": feature_path,
        "label0": vector_paths[0], "label1": vector_paths[1],
        "weight0": vector_paths[2], "weight1": vector_paths[3],
    }
    manifest = {
        "schema": "catboost_specialists_x1_s4_spool_v1",
        "seq_ix": ordered, "rows": rows, "feature_count": WIDTH,
        "dtype": "float32", "fortran_order": True, "direct_f_order": True,
        "weight_mean": mu.tolist(), "row_order_sha256": digest.hexdigest(),
        "entries": entries, "layout_estimate": layout_estimate(rows),
        "files": {name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
                  for name, path in paths.items()},
    }
    write_json(output / "manifest.json", manifest, exclusive=True)
    return load_training_spool(output, ordered)


def load_training_spool(directory: Path | str, ids: Sequence[int]) -> TrainingSpool:
    output, ordered = Path(directory), [int(value) for value in ids]
    manifest_path = output / "manifest.json"
    manifest = _read_json(manifest_path)
    rows = manifest.get("rows")
    if (manifest.get("schema") != "catboost_specialists_x1_s4_spool_v1"
            or manifest.get("seq_ix") != ordered or manifest.get("feature_count") != WIDTH
            or manifest.get("dtype") != "float32" or manifest.get("fortran_order") is not True
            or manifest.get("direct_f_order") is not True or rows != s4_rows(ordered)):
        raise ValueError("X1-S4 spool binding changed")
    names = {
        "features": output / "features.f.npy", "label0": output / "label0.float32",
        "label1": output / "label1.float32", "weight0": output / "weight0.float32",
        "weight1": output / "weight1.float32",
    }
    if set(manifest.get("files", {})) != set(names):
        raise ValueError("X1-S4 spool inventory changed")
    for name, path in names.items():
        record = manifest["files"][name]
        if (not path.is_file() or path.stat().st_size != record["bytes"]
                or file_hash(path) != record["sha256"]):
            raise ValueError(f"X1-S4 spool file changed: {name}")
    values = np.load(names["features"], mmap_mode="r", allow_pickle=False)
    try:
        if values.shape != (rows, WIDTH) or values.dtype != np.float32 \
                or not values.flags.f_contiguous:
            raise ValueError("X1-S4 feature layout changed")
    finally:
        values._mmap.close()
    if any(names[name].stat().st_size != rows * 4
           for name in ("label0", "label1", "weight0", "weight1")):
        raise ValueError("X1-S4 vector layout changed")
    mu = manifest["weight_mean"]
    return TrainingSpool(output, names["features"], (names["label0"], names["label1"]),
                         (names["weight0"], names["weight1"]), rows, tuple(ordered),
                         (float(mu[0]), float(mu[1])), file_hash(manifest_path))


def catboost_parameters(config: Mapping) -> dict:
    return {name: config["catboost"][name] for name in _PARAMETERS}


@dataclass
class BoosterPair:
    boosters: tuple[Any, Any]
    model_name: str
    model_paths: tuple[Path, Path]

    def predict(self, values: np.ndarray, *, num_threads: int = 8) -> np.ndarray:
        values = np.asarray(values)
        if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != WIDTH:
            raise ValueError("expected float32 X1[rows,448]")
        result = np.column_stack([
            model.predict(values, thread_count=num_threads) for model in self.boosters
        ]).astype(np.float32)
        if result.shape != (len(values), 2) or not np.isfinite(result).all():
            raise ValueError("invalid CatBoost X1 prediction")
        return result


def load_pair(cb, directory: Path | str, model_name: str) -> BoosterPair:
    output = Path(directory)
    marker = _read_json(output / "complete.json")
    if (marker.get("status") != "complete" or marker.get("model_name") != model_name
            or marker.get("training_rows", 0) <= 0 or len(marker.get("targets", ())) != 2):
        raise ValueError("completed CatBoost G/E pair binding changed")
    boosters, paths = [], []
    for target, record in enumerate(marker["targets"]):
        path = output / f"t{target}.cbm"
        if (record.get("target") != target or record.get("model_sha256") != file_hash(path)
                or record.get("trees") != 300):
            raise ValueError("completed CatBoost target binding changed")
        model = cb.CatBoostRegressor(); model.load_model(str(path))
        if model.tree_count_ != 300:
            raise ValueError("saved CatBoost checkpoint is not iteration300")
        boosters.append(model); paths.append(path)
    return BoosterPair(tuple(boosters), model_name, tuple(paths))


def fit_pair(cb, spool: TrainingSpool, directory: Path | str, model_name: str,
             config: Mapping, *, cleanup_quantized: bool = False,
             persist_quantized: bool = True,
             check=lambda: None) -> BoosterPair:
    """Fit two fixed targets sequentially; preserve target checkpoints immediately."""
    if model_name not in MODEL_NAMES:
        raise ValueError("unknown G/E model name")
    if type(persist_quantized) is not bool:
        raise TypeError("persist_quantized must be bool")
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    boosters, paths, target_records = [], [], []
    borders = output / "borders.tsv"
    for target in (0, 1):
        check()
        model_path, record_path = output / f"t{target}.cbm", output / f"t{target}.json"
        if model_path.is_file() and record_path.is_file():
            record = _read_json(record_path)
            if (record.get("model_sha256") != file_hash(model_path)
                    or record.get("spool_manifest_sha256") != spool.manifest_sha256
                    or record.get("target") != target or record.get("trees") != 300):
                raise ValueError("completed target checkpoint changed")
            model = cb.CatBoostRegressor(); model.load_model(str(model_path))
            boosters.append(model); paths.append(model_path); target_records.append(record)
            continue
        if model_path.exists() or record_path.exists():
            raise ValueError("partial unbound target checkpoint")
        features = np.load(spool.features, mmap_mode="r", allow_pickle=False)
        label = np.memmap(spool.labels[target], dtype=np.float32, mode="r", shape=(spool.rows,))
        weight = np.memmap(spool.weights[target], dtype=np.float32, mode="r", shape=(spool.rows,))
        started, cpu = time.monotonic(), time.process_time()
        quantized_path = output / f"t{target}.quantized"
        try:
            pool = cb.Pool(features, label=label, weight=weight)
            pool.quantize(
                border_count=63, feature_border_type="GreedyLogSum", nan_mode="Forbidden",
                random_seed=17, task_type="CPU",
                input_borders=str(borders) if borders.exists() else None,
            )
            pool.save_quantization_borders(str(borders))
            if persist_quantized:
                pool.save(str(quantized_path))
                del pool
                gc.collect()
                for mapping in (features, label, weight):
                    if getattr(mapping, "_mmap", None) is not None:
                        mapping._mmap.close()
                features = label = weight = None
                check()
                training_pool = cb.Pool("quantized://" + str(quantized_path))
            else:
                # The already-quantized Pool is the same training object.  Avoid
                # Pool.save(), whose temporary full-size allocation exceeds the
                # 64 GiB host while adding no scientific transformation.  The
                # quantized Pool still reads label memory during fit, while the
                # raw feature and weight mappings are no longer needed.
                training_pool = pool
                for mapping in (features, weight):
                    if getattr(mapping, "_mmap", None) is not None:
                        mapping._mmap.close()
                features = weight = None
                gc.collect()
                check()
            class ResourceCallback:
                def after_iteration(self, info):
                    if info.iteration % 5 == 0 or info.iteration == 300:
                        check()
                    return True
            model = cb.CatBoostRegressor(**catboost_parameters(config))
            model.fit(training_pool, verbose=False, callbacks=[ResourceCallback()])
        finally:
            for mapping in (features, label, weight):
                if getattr(mapping, "_mmap", None) is not None:
                    mapping._mmap.close()
        if model.tree_count_ != 300:
            raise RuntimeError("fixed iteration300 checkpoint not reached")
        model.save_model(str(model_path), format="cbm")
        quantized_sha256 = file_hash(quantized_path) if persist_quantized else None
        if persist_quantized and cleanup_quantized:
            quantized_path.unlink()
        record = {
            "target": target, "model_name": model_name, "trees": 300,
            "model_sha256": file_hash(model_path), "borders_sha256": file_hash(borders),
            "quantized_sha256": quantized_sha256,
            "quantized_retained": persist_quantized and not cleanup_quantized,
            "quantized_storage": "file" if persist_quantized else "memory_only",
            "quantization_binding_sha256": canonical_hash({
                "spool_manifest_sha256": spool.manifest_sha256,
                "borders_sha256": file_hash(borders),
                "target": target,
                "parameters": {
                    "border_count": 63,
                    "feature_border_type": "GreedyLogSum",
                    "nan_mode": "Forbidden",
                    "random_seed": 17,
                    "task_type": "CPU",
                },
            }),
            "spool_manifest_sha256": spool.manifest_sha256,
            "fit_wall_seconds": time.monotonic() - started,
            "fit_process_cpu_seconds": time.process_time() - cpu,
        }
        write_json(record_path, record, exclusive=True)
        boosters.append(model); paths.append(model_path); target_records.append(record)
        gc.collect(); check()
    fit_record = {
        "status": "complete", "model_name": model_name,
        "training_sequences": list(spool.sequences), "training_rows": spool.rows,
        "spool_manifest_sha256": spool.manifest_sha256,
        "targets": target_records,
    }
    marker = output / "complete.json"
    if marker.exists():
        if _read_json(marker) != fit_record:
            raise ValueError("completed CatBoost pair changed")
    else:
        write_json(marker, fit_record, exclusive=True)
    return BoosterPair(tuple(boosters), model_name, tuple(paths))


def fit_branch_base(cb, branch: str, reader, candidate: Mapping, scaler, weight_mean,
                    output_dir: Path | str, *, authorized: bool = False,
                    cleanup_scratch: bool = False,
                    check=lambda: None) -> dict:
    """Fit only the branch-owned Base models, sequentially and SHA-durably."""
    plan = branch_plan(branch, candidate)
    if plan["blockers"] or authorized is not True:
        raise PermissionError("branch Base fit is not authorized/admitted")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for model_name in plan["models"]:
        check()
        ids = base_training_ids(candidate["memberships"]["base"], candidate["labels"], model_name)
        model_root = root / model_name
        fit_root = model_root / "fit"
        if (fit_root / "complete.json").is_file():
            load_pair(cb, fit_root, model_name)
        else:
            spool_root = model_root / "spool"
            if (spool_root / "manifest.json").is_file():
                spool = load_training_spool(spool_root, ids)
            else:
                spool = materialize_s4_training(
                    reader, ids, spool_root, scaler, weight_mean, check=check,
                )
            fit_pair(
                cb, spool, fit_root, model_name, candidate["config"],
                cleanup_quantized=cleanup_scratch,
                persist_quantized=not (branch == "A12C" and model_name == "G"),
                check=check,
            )
        spool_root = model_root / "spool"
        if cleanup_scratch and (spool_root / "manifest.json").is_file():
            spool = load_training_spool(spool_root, ids)
            retained_manifest = fit_root / "spool_manifest.json"
            source_bytes = (spool_root / "manifest.json").read_bytes()
            if retained_manifest.exists():
                if retained_manifest.read_bytes() != source_bytes:
                    raise ValueError("retained spool provenance changed")
            else:
                with retained_manifest.open("xb") as target:
                    target.write(source_bytes)
            for path in (spool.features, *spool.labels, *spool.weights,
                         spool_root / "manifest.json"):
                path.unlink()
            spool_root.rmdir()
        retained = fit_root / "spool_manifest.json"
        if retained.is_file():
            files[f"{model_name}/fit/spool_manifest.json"] = file_hash(retained)
        elif (model_root / "spool/manifest.json").is_file():
            files[f"{model_name}/spool/manifest.json"] = file_hash(
                model_root / "spool/manifest.json")
        else:
            raise ValueError("completed model lost its spool provenance")
        files[f"{model_name}/fit/complete.json"] = file_hash(fit_root / "complete.json")
    record = {
        "status": "complete", "branch": branch, "models": list(plan["models"]),
        "files_sha256": files,
    }
    marker = root / "complete.json"
    if marker.exists():
        if _read_json(marker) != record:
            raise ValueError("completed branch Base fit changed")
    else:
        write_json(marker, record, exclusive=True)
    return record


def routed_tree_predictions(raw: np.ndarray, scaled_x1: np.ndarray, gate,
                            global_predictor, specialists: Sequence[BoosterPair]) -> tuple[int, np.ndarray, np.ndarray]:
    """Predict one causal sequence; tree specialists are stateless and route once at row98."""
    raw, values = np.asarray(raw), np.asarray(scaled_x1)
    if (raw.shape != (SEQUENCE_LENGTH, 112) or raw.dtype != np.float32
            or values.shape != (SEQUENCE_LENGTH, WIDTH) or values.dtype != np.float32
            or len(specialists) != 4 or not np.isfinite(raw).all()
            or not np.isfinite(values).all()):
        raise ValueError("complete finite raw112/X1 and four CatBoost specialists required")
    global_prediction = np.asarray(global_predictor(values), dtype=np.float32)
    if (global_prediction.shape != (SEQUENCE_LENGTH, 2)
            or not np.isfinite(global_prediction).all()):
        raise ValueError("invalid A11C/A12C global prediction")
    route = int(gate.route(raw))
    if route not in range(4):
        raise ValueError("predicted scale route outside q1..q4")
    specialist = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
    specialist[WARMUP_STEPS:] = specialists[route].predict(values[WARMUP_STEPS:])
    return route, global_prediction, specialist


def generate_meta_predictions(reader, ordered_ids: Sequence[int], scaler, gate,
                              global_predictor, specialists: Sequence[BoosterPair],
                              directory: Path | str, *, check=lambda: None) -> str:
    """Persist the common MetaView layout; every sequence uses predicted routing."""
    ids = [int(value) for value in ordered_ids]
    mean, scale = (np.asarray(value) for value in scaler)
    if (not ids or mean.shape != (WIDTH,) or scale.shape != (WIDTH,)
            or mean.dtype != np.float32 or scale.dtype != np.float32):
        raise ValueError("ordered ids and exact float32 X1 scaler required")
    from .research_scale_experiment import verify_meta_predictions
    output = Path(directory)
    if (output / "manifest.json").is_file():
        return verify_meta_predictions(output, ids)
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for index, seq_ix in enumerate(ids):
        check()
        raw, _, _ = reader(seq_ix)
        raw = np.asarray(raw)
        x1 = expanded_features(raw, "X1")
        x1 = np.ascontiguousarray((x1 - mean) / scale, dtype=np.float32)
        route, global_prediction, specialist = routed_tree_predictions(
            raw, x1, gate, global_predictor, specialists,
        )
        path = output / f"{index}.npz"
        with path.open("xb") as stream:
            np.savez(stream, seq_ix=np.int64(seq_ix), route=np.int64(route),
                     global_prediction=global_prediction, specialist=specialist)
        hashes[path.name] = file_hash(path)
    write_json(output / "manifest.json", {
        "seq_ix": ids, "files_sha256": hashes,
        "routing": "predicted raw112 prefix0..98; selected stateless CatBoost E from row99",
        "warmup_e_zero": True,
    }, exclusive=True)
    return verify_meta_predictions(output, ids)


def branch_plan(branch: str, candidate: Mapping | None = None) -> dict:
    if branch not in BRANCHES:
        raise ValueError("unknown CatBoost specialist branch")
    candidate = inspect_candidate() if candidate is None else candidate
    models = ["E1", "E2", "E3", "E4"] if branch == "A11C" else ["G"]
    estimates = {name: candidate["layout_estimates"][name] for name in models}
    blockers = list(candidate["blockers"])
    blockers.extend(candidate.get("resource_blockers", {}).get(branch, ()))
    if branch == "A12C":
        root = _local(candidate["config"]["experiment"]["evidence_root"]) / "A11C/base"
        ready, _ = _completed_marker(root)
        if not ready:
            blockers.append("A11C specialists are not SHA-complete for A12C reuse")
    return {
        "branch": branch, "models": models, "stages": list(STAGES),
        "mandatory_after_negative_meta": ["final", "lin", "native", "u512"],
        "layout_estimates": estimates,
        "resource_notes": candidate.get("resource_notes", {}).get(branch, ()),
        "blockers": blockers,
        "fit_allowed": not blockers and candidate["config"]["scope"]["fit_permission"] is True,
    }


def orchestrate_branch(branch: str, output_dir: Path | str,
                       handlers: Mapping[str, Callable[[], Mapping]], *, check=lambda: None) -> dict:
    """Durable stage machine used by both branches; completed stages are never rerun."""
    if branch not in BRANCHES or set(handlers) != set(STAGES):
        raise ValueError("all mandatory branch stages require one explicit handler")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for stage in STAGES:
        check()
        directory = root / stage
        marker = directory / "complete.json"
        if marker.is_file():
            record = _read_json(marker)
            if record.get("branch") != branch or record.get("stage") != stage:
                raise ValueError("completed stage identity changed")
            for name, digest in record.get("files_sha256", {}).items():
                if file_hash(directory / name) != digest:
                    raise ValueError("completed stage artifact changed")
            results[stage] = {"status": "reused_complete", **record}
            continue
        directory.mkdir(parents=True, exist_ok=True)
        attempts = directory / "attempts"
        attempts.mkdir(exist_ok=True)
        numbers = [int(path.name[8:]) for path in attempts.glob("attempt_*")
                   if path.is_dir() and path.name[8:].isdigit()]
        attempt = attempts / f"attempt_{max(numbers, default=0) + 1:03d}"
        attempt.mkdir()
        try:
            payload = dict(handlers[stage]())
            if payload.get("status") != "complete":
                raise ValueError("stage handler did not return complete evidence")
            write_json(attempt / "result.json", payload, exclusive=True)
            record = {
                "status": "complete", "branch": branch, "stage": stage,
                "attempt": attempt.name,
                "files_sha256": {
                    (Path("attempts") / attempt.name / "result.json").as_posix():
                    file_hash(attempt / "result.json")
                },
            }
            write_json(marker, record, exclusive=True)
            results[stage] = record
        except BaseException as error:
            write_json(attempt / "failure.json", {
                "status": "failed", "branch": branch, "stage": stage,
                "type": type(error).__name__, "message": str(error),
            }, exclusive=True)
            raise
    return {"status": "complete", "branch": branch, "stages": results}


def _residual_config(config: Mapping) -> dict:
    residual = config["residual"]
    if (residual.get("variants") != ["full", "noE"] or residual.get("input_size") != 120
            or residual.get("hidden_size") != 32 or residual.get("layers") != 2
            or residual.get("folds") != 4 or residual.get("ridge_lambda") != .001
            or residual.get("final_required_after_negative_meta") is not True):
        raise ValueError("R-STD/LIN contract changed")
    neural = config["neural"]
    return {
        "neural_training": {
            "learning_rate": neural["learning_rate"],
            "betas": neural["betas"],
            "epsilon": neural["epsilon"],
            "weight_decay": neural["weight_decay_ndim_ge_2"],
            "amsgrad": neural["amsgrad"],
            "foreach": neural["foreach"],
            "fused": neural["fused"],
        },
        "linear_control": {"ridge_lambda": float(residual["ridge_lambda"])},
    }


def cross_fit_residual_variants(candidate: Mapping, reader,
                                prediction_directories: Mapping[str, Path | str],
                                output_dir: Path | str, *, branch: str,
                                native_library: Path | str,
                                device="cuda", check=lambda: None) -> dict:
    """Run the fixed full/noE four-fold R-STD and LIN controls."""
    if branch not in BRANCHES or set(prediction_directories) != {"full", "noE"}:
        raise ValueError("A11C/A12C require full and noE prediction bindings")
    from .research_scale_experiment import SequenceView, cross_fit_meta
    from .research_shared import fit_or_load_residual_pair
    from .research_x1_specialists import load_x0_scaler

    meta = candidate["memberships"]["meta"]
    scaled_meta = SequenceView(reader, meta, scaler=load_x0_scaler(), check=check)
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    results = {}
    variants = ("full",) if branch == "A11C" else ("full", "noE")
    for variant in variants:
        check(); output = root / variant
        result_path = output / "result.json"
        if result_path.exists():
            result = _read_json(result_path)
            if any(file_hash(output / f"{name}.npy") != result["prediction_sha256"][name]
                   for name in ("R", "LIN")):
                raise ValueError("completed OOF predictions changed")
            results[variant] = result
            continue

        def fit_pair(view, directory):
            return fit_or_load_residual_pair(
                view, Path(directory) / "models", _residual_config(candidate["config"]),
                device=device, native_library=Path(native_library), check=check,
            )

        results[variant] = cross_fit_meta(
            candidate, scaled_meta, Path(prediction_directories[variant]), output, fit_pair,
            gate_fn=lambda scores: {
                "status": "diagnostic_only",
                "negative_meta_does_not_skip_final_or_u512": True,
                "screen_permission": False,
                "scores_bound": canonical_hash(scores),
            },
            diagnostic=True, recover=output.exists(),
        )
    reuse = None
    if branch == "A11C":
        reused = _local(candidate["config"]["ancestor_a09s"]["noe_oof"]) / "result.json"
        source = _read_json(reused)
        for name in ("R", "LIN"):
            path = reused.parent / f"{name}.npy"
            if file_hash(path) != source.get("prediction_sha256", {}).get(name):
                raise ValueError("A09S noE OOF prediction changed")
        reuse = {"result": reused.relative_to(ROOT).as_posix(),
                 "result_sha256": file_hash(reused)}
        results["noE"] = reuse
    marker = {
        "status": "complete", "branch": branch,
        "files_sha256": {f"{variant}/result.json": file_hash(root / variant / "result.json")
                         for variant in variants},
        "noe_reuse": reuse,
    }
    marker_path = root / "complete.json"
    if marker_path.exists():
        if _read_json(marker_path) != marker:
            raise ValueError("completed OOF marker changed")
    else:
        write_json(marker_path, marker, exclusive=True)
    return results


def fit_final_residual_variants(candidate: Mapping, reader,
                                prediction_directories: Mapping[str, Path | str],
                                output_dir: Path | str, *, branch: str,
                                native_library: Path | str,
                                device="cuda", check=lambda: None) -> dict:
    """Fit mandatory final R-STD and LIN on all ordered Meta2048."""
    if branch not in BRANCHES or set(prediction_directories) != {"full", "noE"}:
        raise ValueError("A11C/A12C require full and noE final bindings")
    from .research_scale_experiment import MetaView, SequenceView, verify_meta_predictions
    from .research_shared import fit_or_load_residual_pair
    from .research_x1_specialists import load_x0_scaler

    meta = candidate["memberships"]["meta"]
    scaled_meta = SequenceView(reader, meta, scaler=load_x0_scaler(), check=check)
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    files = {}
    variants = ("full",) if branch == "A11C" else ("full", "noE")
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
    if branch == "A11C":
        reused = _local(candidate["config"]["ancestor_a09s"]["noe_final"]) / "pair_complete.json"
        source = _read_json(reused)
        for name, digest in source.get("files_sha256", {}).items():
            if file_hash(reused.parent / name) != digest:
                raise ValueError("A09S noE final artifact changed")
        reuse = {"pair_complete": reused.relative_to(ROOT).as_posix(),
                 "pair_complete_sha256": file_hash(reused)}
    result = {
        "status": "complete", "branch": branch,
        "unconditional_after_meta": True, "files_sha256": files,
        "noe_reuse": reuse,
    }
    marker = root / "complete.json"
    if marker.exists():
        if _read_json(marker) != result:
            raise ValueError("completed final marker changed")
    else:
        write_json(marker, result, exclusive=True)
    return result


def _load_final_predictors(stack: ExitStack, candidate: Mapping, *, branch: str,
                           variant: str):
    """Load immutable final R/LIN through the single native residual ABI."""
    if branch not in BRANCHES or variant not in ("full", "noE"):
        raise ValueError("invalid final predictor identity")
    import torch
    from .research_gru import GENERIC_LIBRARY, NativeResidualGRUPredictor
    from .research_residual import ResidualGRU
    from .research_shared import _load_linear
    directory = (_local(candidate["config"]["ancestor_a09s"]["noe_final"])
                 if branch == "A11C" and variant == "noE"
                 else EVIDENCE / branch / "final" / variant)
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


def _stage_marker(stage: str) -> Path:
    return EVIDENCE / "stages" / f"{stage}.complete.json"


def _completed_stage(stage: str) -> dict | None:
    path = _stage_marker(stage)
    if not path.exists():
        return None
    value = _read_json(path)
    if value.get("status") != "complete" or value.get("stage") != stage:
        raise ValueError("invalid completed CatBoost-specialist stage marker")
    for name, digest in value.get("files_sha256", {}).items():
        artifact = EVIDENCE / name
        if not artifact.is_file() or file_hash(artifact) != digest:
            raise ValueError(f"completed stage artifact changed: {name}")
    return value


def _write_stage_marker(stage: str, files: Sequence[Path], **details) -> dict:
    path = _stage_marker(stage); path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "status": "complete", "stage": stage,
        "files_sha256": {item.relative_to(EVIDENCE).as_posix(): file_hash(item)
                         for item in files},
        **details,
    }
    write_json(path, value, exclusive=True)
    return value


def _stage_preparation(candidate: Mapping, lease) -> dict:
    if (done := _completed_stage("preparation")) is not None:
        return done
    lease.check()
    import catboost
    ancestor = _local(candidate["config"]["ancestor_a09s"]["complete_marker"])
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    record = EVIDENCE / "preparation.json"
    write_json(record, {
        "status": "complete", "catboost_version": catboost.__version__,
        "ancestor_complete_sha256": file_hash(ancestor),
        "freeze_sha256": file_hash(FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "health": lease.health_snapshot(),
    }, exclusive=True)
    return _write_stage_marker("preparation", (record,), health=lease.health_snapshot())


def _a09s_scaler(candidate: Mapping):
    from .research_x1_specialists import load_shared_x1_scaler
    scaler, weight_mean, binding = load_shared_x1_scaler(
        _local(candidate["config"]["ancestor_a09s"]["scaler"]), recipe="A09S",
    )
    if (binding.get("base_membership_sha256") != canonical_hash(candidate["memberships"]["base"])
            or binding.get("feature_engine_sha256")
            != file_hash(ROOT / "src/alpha_connectome/research.py")):
        raise ValueError("A09S scaler provenance changed")
    return scaler, weight_mean, binding


def _load_a09s_global():
    from .research_x1_specialists import load_base_model
    from .research_gru import GENERIC_LIBRARY, make_generic_predictor
    model = load_base_model(A09_EVIDENCE / "A09S/base/G", recipe="A09S",
                            model_name="G", device="cpu")
    return make_generic_predictor(model, library=GENERIC_LIBRARY,
                                  parity_steps=SEQUENCE_LENGTH)


def _stage_base(candidate: Mapping, reader, lease, *, branch: str) -> dict:
    stage = f"{branch}_base"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage("preparation") is None:
        raise PermissionError("preparation must complete before CatBoost fits")
    if branch == "A12C" and _completed_stage("A11C_base") is None:
        raise PermissionError("A11C specialists must complete before A12C G")
    import catboost as cb
    scaler, weight_mean, _ = _a09s_scaler(candidate)
    authorization = _read_json(AUTHORIZATION)
    root = EVIDENCE / branch / "base"
    fit_branch_base(cb, branch, reader, candidate, scaler, weight_mean, root,
                    authorized=True,
                    cleanup_scratch=authorization.get("scratch_cleanup_permission") is True,
                    check=lease.check)
    return _write_stage_marker(stage, (root / "complete.json",), branch=branch,
                               health=lease.health_snapshot())


def _specialist_pairs(cb) -> list[BoosterPair]:
    return [load_pair(cb, EVIDENCE / "A11C/base" / name / "fit", name)
            for name in MODEL_NAMES[1:]]


def _stage_meta(candidate: Mapping, reader, lease, *, branch: str) -> dict:
    stage = f"{branch}_meta"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{branch}_base") is None:
        raise PermissionError("base fits must complete before Meta inference")
    if branch == "A12C" and _completed_stage("A11C_meta") is None:
        raise PermissionError("A11C Meta must complete before A12C reuse")
    import catboost as cb
    from .research_scale_experiment import verify_meta_predictions
    from .research_x1_specialists import generate_noe_predictions, load_scale_gate
    scaler, _, _ = _a09s_scaler(candidate)
    specialists = _specialist_pairs(cb)
    global_object = (_load_a09s_global() if branch == "A11C"
                     else load_pair(cb, EVIDENCE / "A12C/base/G/fit", "G"))
    global_predictor = (global_object if branch == "A11C" else global_object.predict)
    full = EVIDENCE / branch / "meta_predictions/full"
    noe = (_local(candidate["config"]["ancestor_a09s"]["noe_meta_predictions"])
           if branch == "A11C" else EVIDENCE / branch / "meta_predictions/noE")
    try:
        generate_meta_predictions(
            reader, candidate["memberships"]["meta"], scaler, load_scale_gate(),
            global_predictor, specialists, full, check=lease.check,
        )
        if branch == "A11C":
            verify_meta_predictions(noe, candidate["memberships"]["meta"])
        else:
            generate_noe_predictions(full, candidate["memberships"]["meta"], noe,
                                     check=lease.check)
    finally:
        if hasattr(global_object, "close"):
            global_object.close()
    files = (full / "manifest.json",) if branch == "A11C" else (
        full / "manifest.json", noe / "manifest.json")
    return _write_stage_marker(
        stage, files, branch=branch,
        noe_reuse_sha256=file_hash(noe / "manifest.json") if branch == "A11C" else None,
        health=lease.health_snapshot(),
    )


def _prediction_directories(candidate: Mapping, branch: str) -> dict[str, Path]:
    return {
        "full": EVIDENCE / branch / "meta_predictions/full",
        "noE": (_local(candidate["config"]["ancestor_a09s"]["noe_meta_predictions"])
                if branch == "A11C" else EVIDENCE / branch / "meta_predictions/noE"),
    }


def _stage_oof(candidate: Mapping, reader, lease, *, branch: str) -> dict:
    stage = f"{branch}_oof"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{branch}_meta") is None:
        raise PermissionError("Meta predictions must complete before OOF")
    from .research_gru import GENERIC_LIBRARY
    root = EVIDENCE / branch / "oof"
    cross_fit_residual_variants(
        candidate, reader, _prediction_directories(candidate, branch), root,
        branch=branch, native_library=GENERIC_LIBRARY, device="cuda", check=lease.check,
    )
    files = (root / "complete.json", root / "full/result.json")
    if branch == "A12C":
        files += (root / "noE/result.json",)
    return _write_stage_marker(stage, files, branch=branch,
                               health=lease.health_snapshot())


def _stage_final(candidate: Mapping, reader, lease, *, branch: str) -> dict:
    stage = f"{branch}_final"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{branch}_oof") is None:
        raise PermissionError("OOF must complete before final residual fits")
    from .research_gru import GENERIC_LIBRARY
    root = EVIDENCE / branch / "final"
    fit_final_residual_variants(
        candidate, reader, _prediction_directories(candidate, branch), root,
        branch=branch, native_library=GENERIC_LIBRARY, device="cuda", check=lease.check,
    )
    files = (root / "complete.json", root / "full/pair_complete.json")
    if branch == "A12C":
        files += (root / "noE/pair_complete.json",)
    return _write_stage_marker(stage, files, branch=branch,
                               unconditional_after_meta=True,
                               health=lease.health_snapshot())


def _stage_native(candidate: Mapping, lease, *, branch: str) -> dict:
    stage = f"{branch}_native"
    if (done := _completed_stage(stage)) is not None:
        return done
    if _completed_stage(f"{branch}_final") is None:
        raise PermissionError("final residuals must complete before native gate")
    import catboost as cb
    pairs = _specialist_pairs(cb)
    if branch == "A12C":
        pairs.insert(0, load_pair(cb, EVIDENCE / "A12C/base/G/fit", "G"))
    rng = np.random.default_rng(17)
    values = rng.standard_normal((512, WIDTH)).astype(np.float32)
    checks = []
    for pair in pairs:
        lease.check(); expected = pair.predict(values)
        reloaded = load_pair(cb, pair.model_paths[0].parent, pair.model_name)
        actual = reloaded.predict(values)
        if not np.array_equal(expected, actual):
            raise ValueError("CatBoost saved-model float32 parity failed")
        checks.append({
            "model": pair.model_name, "rows": len(values),
            "prediction_sha256": hashlib.sha256(memoryview(actual)).hexdigest(),
        })
    with ExitStack() as stack:
        if branch == "A11C":
            global_native = _load_a09s_global(); stack.callback(global_native.close)
            sample = rng.standard_normal((SEQUENCE_LENGTH, WIDTH)).astype(np.float32)
            output = np.asarray(global_native(sample), dtype=np.float32)
            if output.shape != (SEQUENCE_LENGTH, 2) or not np.isfinite(output).all():
                raise ValueError("A09S native global replay failed")
        for variant in ("full", "noE"):
            _load_final_predictors(stack, candidate, branch=branch, variant=variant)
    record = EVIDENCE / branch / "native.json"; record.parent.mkdir(parents=True, exist_ok=True)
    write_json(record, {
        "status": "complete", "branch": branch, "catboost_checks": checks,
        "single_cpp_gru_core": "A09S global and both residual heads loaded through native_gru",
        "health": lease.health_snapshot(),
    }, exclusive=True)
    return _write_stage_marker(stage, (record,), branch=branch,
                               health=lease.health_snapshot())


def _load_bound_a11c_u512_reuse(result_path: Path, authorization: Mapping,
                                membership_sha: str) -> dict:
    """Accept only the exact frozen r4 result for publication without rescore."""
    binding = _read_json(RESULT_REUSE)
    result = _read_json(result_path)
    expected_permissions = {
        "publication": True, "stage_marker": True, "rescore": False,
        "screen": False, "confirm": False, "submission": False,
    }
    result_binding, origin = binding.get("result", {}), binding.get("origin", {})
    if (binding.get("schema") != "catboost_specialists_a11c_u512_result_reuse_v1"
            or binding.get("status") != "authorized_for_publication_only"
            or binding.get("branch") != "A11C"
            or binding.get("scientific_protocol_unchanged") is not True
            or binding.get("permissions") != expected_permissions
            or authorization.get("a11c_u512_result_reuse_sha256") != file_hash(RESULT_REUSE)
            or authorization.get("a11c_u512_rescore_permission") is not False
            or result_binding.get("path") != result_path.relative_to(ROOT).as_posix()
            or result_binding.get("sha256") != file_hash(result_path)
            or result_binding.get("membership_sha256") != membership_sha
            or result.get("status") != "complete" or result.get("branch") != "A11C"
            or result.get("membership_sha256") != membership_sha):
        raise ValueError("A11C U512 reuse binding changed")
    freeze_path = _local(origin.get("freeze_path", ""))
    authorization_path = _local(origin.get("authorization_path", ""))
    if (origin.get("freeze_sha256") != file_hash(freeze_path)
            or origin.get("authorization_sha256") != file_hash(authorization_path)
            or result.get("freeze_sha256") != origin.get("freeze_sha256")
            or result.get("authorization_sha256") != origin.get("authorization_sha256")):
        raise ValueError("A11C U512 origin binding changed")
    metric_hashes = binding.get("variant_metrics_sha256", {})
    if set(metric_hashes) != set(BENCHMARK_VARIANTS["A11C"]):
        raise ValueError("A11C U512 metric binding incomplete")
    for name, expected_hash in metric_hashes.items():
        metrics_path = result_path.parent / "variants" / name / "metrics.json"
        if (file_hash(metrics_path) != expected_hash
                or _read_json(metrics_path) != result.get("metrics", {}).get(name)):
            raise ValueError(f"A11C U512 metric binding changed: {name}")
    return result


def _run_u512(candidate: Mapping, lease, *, branch: str) -> dict:
    """Evaluate exact ordered U512 using CatBoost G/E and native residual GRUs."""
    if branch not in BRANCHES or _completed_stage(f"{branch}_native") is None:
        raise PermissionError("completed native gate required before U512")
    authorization = _read_json(AUTHORIZATION)
    ordered = list(candidate["comparison"]["ordered_seq_ix"])
    membership_sha = candidate["comparison"]["membership_sha256"]
    if (canonical_hash(ordered) != membership_sha
            or authorization.get("comparison_membership_sha256") != membership_sha
            or authorization.get("comparison_permission") is not True
            or authorization.get("u512_scoring_permission") is not True):
        raise PermissionError("exact ordered U512 authorization required")
    benchmark = EVIDENCE / branch / "benchmark"
    result_path = benchmark / "result.json"
    if result_path.exists():
        result = _read_json(result_path)
        if (result.get("status") == "complete"
                and result.get("membership_sha256") == membership_sha
                and result.get("freeze_sha256") == file_hash(FREEZE)
                and result.get("authorization_sha256") == file_hash(AUTHORIZATION)):
            return result
        if branch == "A11C":
            return _load_bound_a11c_u512_reuse(result_path, authorization, membership_sha)
        raise ValueError("saved U512 result differs from authorization")
    if branch == "A11C" and authorization.get("a11c_u512_rescore_permission") is not True:
        raise PermissionError("A11C U512 rescore is not authorized")

    import catboost as cb
    from .research import MOMENT_NAMES, expanded_features, paired_comparison
    from .research_residual import corrected_prediction, predict_linear_residual, residual_features
    from .research_scale_compare import ExactReader
    from .research_x1_specialists import (
        _metric_from_moments, _sequence_moments, load_scale_gate,
        load_shared_x1_scaler, load_x0_scaler,
    )

    variants = BENCHMARK_VARIANTS[branch]
    benchmark.mkdir(parents=True, exist_ok=True)
    variants_root = benchmark / "variants"; variants_root.mkdir(exist_ok=True)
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
    protocol = {"evaluation": {"seq_ix": ordered},
                "source_binding": authorization["source_binding"]}
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    scaler, _, _ = load_shared_x1_scaler(
        _local(candidate["config"]["ancestor_a09s"]["scaler"]), recipe="A09S")
    x0_scaler, gate = load_x0_scaler(), load_scale_gate()
    specialists = _specialist_pairs(cb)
    global_pair = (None if branch == "A11C"
                   else load_pair(cb, EVIDENCE / "A12C/base/G/fit", "G"))
    try:
        with ExitStack() as stack:
            global_native = None
            if branch == "A11C":
                global_native = _load_a09s_global(); stack.callback(global_native.close)
            residual, linear = {}, {}
            for source in ("full", "noE"):
                residual[source], linear[source] = _load_final_predictors(
                    stack, candidate, branch=branch, variant=source)
            for index in range(next_index, len(ordered)):
                lease.check(); seq_ix = ordered[index]
                raw, targets, mask = reader(seq_ix)
                x1 = np.ascontiguousarray(
                    (expanded_features(raw, "X1") - scaler[0]) / scaler[1], dtype=np.float32)
                scaled_raw = np.ascontiguousarray(
                    (raw - x0_scaler[0]) / x0_scaler[1], dtype=np.float32)
                global_prediction = (np.asarray(global_native(x1), dtype=np.float32)
                                     if branch == "A11C" else global_pair.predict(x1))
                route = int(gate.route(raw))
                selected = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
                selected[WARMUP_STEPS:] = specialists[route].predict(x1[WARMUP_STEPS:])
                for source, prefix in (("full", branch), ("noE", f"{branch}-NOE")):
                    specialist = selected if source == "full" else np.zeros_like(selected)
                    features = residual_features(scaled_raw, route, global_prediction, specialist)
                    prediction = global_prediction.copy()
                    for head, native in enumerate(residual[source]):
                        correction, _ = native.forward_chunk(features)
                        prediction = corrected_prediction(prediction, correction, head)
                    linear_prediction = predict_linear_residual(linear[source], features)
                    for name, value in ((prefix, prediction),
                                        (f"{prefix}-LIN", linear_prediction)):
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
                    _replace_json(progress_path, {"next_index": index + 1,
                                                  "last_seq_ix": seq_ix})
    finally:
        reader.close()
    if (not np.all(rows == SEQUENCE_LENGTH - WARMUP_STEPS)
            or int(np.sum(rows, dtype=np.int64)) != candidate["comparison"]["scored_rows"]):
        raise ValueError("U512 scored-row coverage changed")

    control = _local(candidate["config"]["comparison"]["control_directory"])
    control_metrics = _read_json(control / "metrics.json")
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
        metrics[name].update({
            "processed_rows": len(ordered) * SEQUENCE_LENGTH,
            "membership_sha256": membership_sha,
            "predictions_sha256": file_hash(directory / "predictions.npy"),
            "moments_sha256": file_hash(moments_path),
        })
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
            if getattr(value, "_mmap", None) is not None:
                value._mmap.close()
    rows.flush()
    if getattr(rows, "_mmap", None) is not None:
        rows._mmap.close()
    result = {
        "schema": "catboost_specialists_u512_v1", "status": "complete",
        "branch": branch, "cohort": "U512", "development_reused": True,
        "membership_sha256": membership_sha, "sequence_count": len(ordered),
        "processed_rows": len(ordered) * SEQUENCE_LENGTH,
        "scored_rows": candidate["comparison"]["scored_rows"],
        "metrics": metrics, "deltas": deltas, "paired_bootstrap": comparisons,
        "control": {"recipe": candidate["comparison"]["control"]["recipe"],
                    "directory": candidate["config"]["comparison"]["control_directory"],
                    "metrics": control_metrics},
        "freeze_sha256": file_hash(FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "resources": lease.health_snapshot(),
    }
    write_json(result_path, result, exclusive=True)
    return result


def _publish_u512(result: Mapping, lease, *, branch: str) -> dict:
    """Replace only the two pre-registered A11C/A12C rows under the document lock."""
    if (result.get("status") != "complete" or result.get("branch") != branch
            or result.get("membership_sha256")
            != load_config()["sources"]["comparison_membership_sha256"]):
        raise ValueError("complete exact U512 result required")
    labels = {
        "A11C": {
            "A11C": "A11C: GX1-S4 + E CatBoost",
            "A11C-NOE": "A11C-NOE: GX1-S4 + R-STD, без E (A11C)",
        },
        "A12C": {
            "A12C": "A12C: G CatBoost + E из A11C",
            "A12C-NOE": "A12C-NOE: G CatBoost без специалистов",
        },
    }[branch]
    from .research_x1_specialists import _format_number, _model_results_control
    document = ROOT / "docs/model_results.md"
    with lease.pool.document_lock("model_results"):
        text = document.read_text(encoding="utf-8")
        lines = text.splitlines()
        separator = "|---|---|---:|---:|---:|---:|---|---|"
        separator_indices = [index for index, line in enumerate(lines)
                             if line == separator]
        if len(separator_indices) != 1 or separator_indices[0] == 0:
            raise ValueError("model_results must retain one canonical table")
        header_columns = [column.strip() for column in
                          lines[separator_indices[0] - 1].strip("|").split("|")]
        if (len(header_columns) != 8
                or header_columns[:5] != [
                    "Модель / рецепт", "Этап · выборка", "WP t0", "WP t1", "Средний WP",
                ]
                or header_columns[6:] != ["Submissions", "Итог"]):
            raise ValueError("model_results must retain one canonical table")
        control_label, displayed_control_mean = _model_results_control(lines)
        for name, label in labels.items():
            prefix = f"| {label} |"
            planned = [line for line in text.splitlines() if line.startswith(prefix)]
            metric = result["metrics"][name]
            displayed_mean = float(f"{metric['wp']:.6f}")
            delta = displayed_mean - displayed_control_mean
            link = ("../artifacts/runs/catboost_specialists_a11c_a12c_20261103/"
                    f"{branch}/benchmark/variants/{name}/metrics.json")
            replacement = (
                f"| [{label}]({link}) | U512 | {_format_number(metric['wp_t0'])} | "
                f"{_format_number(metric['wp_t1'])} | **{_format_number(metric['wp'])}** | "
                f"**{_format_number(delta)}** |  | Сопоставимый development-результат; "
                f"Δ к {control_label} по отображаемому mean; paired CI к "
                f"{control_label} не рассчитывался |"
            )
            published = [line for line in text.splitlines()
                         if line.startswith(f"| [{label}](")]
            if len(planned) == 1 and "U512 · план" in planned[0] and not published:
                text = text.replace(planned[0], replacement)
            elif not planned and published == [replacement]:
                pass
            else:
                raise ValueError(f"expected one unchanged or exact published row: {label}")
        temporary = document.with_suffix(f".md.{branch.lower()}.tmp")
        temporary.write_text(text + ("" if text.endswith("\n") else "\n"),
                             encoding="utf-8", newline="\n")
        os.replace(temporary, document)
    marker = {
        "status": "published", "branch": branch,
        "result_sha256": file_hash(EVIDENCE / branch / "benchmark/result.json"),
        "model_results_sha256": file_hash(document), "rows": list(labels.values()),
    }
    write_json(EVIDENCE / branch / "benchmark/publication.json", marker, exclusive=True)
    return marker


def _stage_u512(candidate: Mapping, lease, *, branch: str) -> dict:
    stage = f"{branch}_u512"
    if (done := _completed_stage(stage)) is not None:
        return done
    result = _run_u512(candidate, lease, branch=branch)
    publication_path = EVIDENCE / branch / "benchmark/publication.json"
    publication = (_read_json(publication_path) if publication_path.exists()
                   else _publish_u512(result, lease, branch=branch))
    if publication.get("result_sha256") != file_hash(EVIDENCE / branch / "benchmark/result.json"):
        raise ValueError("publication/result binding changed")
    return _write_stage_marker(
        stage, (EVIDENCE / branch / "benchmark/result.json", publication_path),
        branch=branch, benchmark_variants=list(BENCHMARK_VARIANTS[branch]),
        publication=publication, health=lease.health_snapshot(),
    )


def run_stage(stage: str) -> dict:
    """Run one explicitly authorized and coordinator-admitted resumable stage."""
    candidate = require_execution_gates()
    with acquire_stage(stage) as lease:
        if stage == "preparation":
            return _stage_preparation(candidate, lease)
        branch = "A12C" if stage.startswith("A12C_") else "A11C"
        action = stage.removeprefix(branch + "_")
        if action == "native":
            return _stage_native(candidate, lease, branch=branch)
        if action == "u512":
            return _stage_u512(candidate, lease, branch=branch)
        reader = open_base_meta_reader(candidate, lease)
        try:
            actions = {"base": _stage_base, "meta": _stage_meta,
                       "oof": _stage_oof, "final": _stage_final}
            if action not in actions:
                raise ValueError("unknown CatBoost-specialist stage")
            return actions[action](candidate, reader, lease, branch=branch)
        finally:
            reader.close()
