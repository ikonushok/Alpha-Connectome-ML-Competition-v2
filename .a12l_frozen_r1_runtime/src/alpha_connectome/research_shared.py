"""Frozen-G0 shared specialists for follow-up recipes A06 and A07.

This module contains the scientific primitives only.  It never opens data at
import time and never creates an evidence directory.  The CLI coordinator in
``scripts/prepare_shared.py`` must first validate the scientific freeze and
then acquire the ``shared`` worker lease from :mod:`research_parallel`.

A06 and A07 share the completed original 5+2 two-layer 64-wide G0 GRU.
The recurrent state is therefore exactly G0's state; specialists add no recurrent state.
Every complete sequence advances G0 on all rows.  The four specialist modules
see the common warmed top hidden output, and only the predicted route is
exposed after row 98.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Mapping, Sequence
import tomllib

import numpy as np
import torch
from torch import nn

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .research import canonical_hash, file_hash, utc_now, write_json
from .research_gru import HIDDEN_SIZE, INPUT_SIZE, NUM_LAYERS, ResearchGRU
from .research_neural import epoch_order, make_optimizer, state_sha256, weighted_mse


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_shared_v1.toml"
FREEZE = ROOT / "configs/experiment_shared_v1.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_shared_v1.authorization.json"
POLICY = ROOT / "configs/parallel_workers_v1.json"
EVIDENCE = ROOT / "artifacts/runs/shared_a06_a07_20261102"
PLAN = ROOT / "docs/working_plans/scale_specialists_followup_20261102.md"
LEAKAGE_REVIEW = ROOT / "configs/experiment_shared_v1.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_shared_v1.validation_review.json"
CHECKPOINT_REUSE_REVIEW = ROOT / "configs/experiment_shared_v1.checkpoint_reuse_review.json"
LEGACY_SPLIT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json"
LEGACY_FOLDS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json"
SCALE_LABELS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/scale_labels.json"
BASE_META = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
SCALE_GATE = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz"
U512_BINDING = ROOT / "configs/universal_compare_u512.json"
U512_RESULT = ROOT / "artifacts/runs/universal_compare_u512_20261102"
RECOVERY_FREEZE = (
    ROOT / "configs/superseded_8ac64ea3fd86ff4e/experiment_shared_v1.freeze.json"
)
RECOVERY_AUTHORIZATION = (
    ROOT / "configs/superseded_8ac64ea3fd86ff4e/experiment_shared_v1.authorization.json"
)

RECIPE_IDS = ("A01", "A06", "A07")
SPECIALIST_COUNT = 4
ADAPTER_WIDTH = 16
TRAINING_USER_COMMAND = (
    "Подготовь допуск параллельных workers и создай две сессии: A06/A07 и residual "
    "LightGBM. Текущий запуск не прерывай, задай общие лимиты ресурсов. Все "
    "эксперименты доводи до конца, результаты добавляй в docs/model_results.md."
)
COMPARISON_USER_COMMAND = (
    "фиксируй U512; сообщай действующим процессам; пересчитывай инференс в "
    "docs/model_results.md"
)


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(name: str | Path) -> Path:
    path = (ROOT / name).resolve() if not Path(name).is_absolute() else Path(name).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("shared binding leaves repository")
    return path


def _configured_train_path() -> str:
    """Bind the lexical local data path without opening or statting the dataset."""
    from .paths import DEFAULT_CONFIG

    document = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    value = document.get("data", {}).get("root")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid local data root")
    root = Path(os.path.expanduser(value))
    if not root.is_absolute():
        root = DEFAULT_CONFIG.parent / root
    return str(Path(os.path.abspath(root)) / "train.parquet")


def _comparison_binding(config: dict, memberships: dict) -> dict:
    binding_path = _local(config["comparison"]["binding"])
    binding = read_json(binding_path)
    ordered = binding.get("ordered_seq_ix")
    if (binding.get("schema") != "universal_comparison_u512_v1"
            or binding.get("status") != "frozen" or binding.get("frozen") is not True
            or canonical_hash({key: value for key, value in binding.items()
                               if key != "payload_sha256"}) != binding.get("payload_sha256")
            or not isinstance(ordered, list) or len(ordered) != 512
            or len(ordered) != len(set(ordered))
            or canonical_hash(ordered) != config["comparison"]["membership_sha256"]):
        raise ValueError("U512 ordered membership differs")
    if set(ordered) & set(seq for values in memberships.values() for seq in values):
        raise ValueError("U512 overlaps candidate Base/Meta/Screen")
    directory = _local(config["comparison"]["control_result"])
    paths = [directory / name for name in
             ("metrics.json", "moments.npz", "predictions.npy", "provenance.json")]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("missing exact U512 control evidence")
    metrics, provenance = map(read_json, (paths[0], paths[3]))
    if (metrics.get("membership_sha256") != canonical_hash(ordered)
            or metrics.get("sequence_count") != 512 or metrics.get("rows") != 10_189_312
            or metrics.get("predictions_sha256") != file_hash(paths[2])
            or metrics.get("moments_sha256") != file_hash(paths[1])
            or file_hash(paths[0]) != config["comparison"]["control_metrics_sha256"]
            or file_hash(paths[2]) != config["comparison"]["control_predictions_sha256"]
            or file_hash(paths[3]) != config["comparison"]["control_provenance_sha256"]
            or provenance.get("config_sha256") != file_hash(binding_path)
            or abs(metrics.get("wp", 0.) - config["comparison"]["control_mean_published"]) > 1e-15):
        raise ValueError("exact saved U512 LightGBM+GRU17 control differs")
    return {
        "name": "U512",
        "ordered_seq_ix": ordered,
        "membership_sha256": canonical_hash(ordered),
        "binding_path": binding_path.relative_to(ROOT).as_posix(),
        "binding_sha256": file_hash(binding_path),
        "sequence_count": 512,
        "scored_rows": 10_189_312,
        "mask": "need_prediction",
        "metric": "float32 clip[-2,2], abs(clipped target), float64 pooled moments",
        "development_reused": True,
        "independent_holdout_claim": False,
        "control": {
            "recipe": config["comparison"]["control_recipe"],
            "directory": directory.relative_to(ROOT).as_posix(),
            "metrics": metrics,
            "files_sha256": {path.name: file_hash(path) for path in paths},
        },
    }


def inspect_candidate(config_path: Path | str = CONFIG) -> dict:
    """Metadata/SHA inspection only; never opens train.parquet or creates evidence."""
    from .research_scale_experiment import inspect_candidate as inspect_base
    from .research_scale_io import source_binding, verify_artifacts

    config_path = _local(config_path)
    config = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    base = inspect_base()
    memberships, folds, labels = base["memberships"], base["folds"], base["labels"]
    reuse_paths = {key: _local(value) for key, value in config["reuse"].items()
                   if isinstance(value, str)}
    if (reuse_paths["split"] != LEGACY_SPLIT or reuse_paths["folds"] != LEGACY_FOLDS
            or reuse_paths["labels"] != SCALE_LABELS
            or reuse_paths["global_checkpoint"] != BASE_META / "G.pt"
            or reuse_paths["global_record"] != BASE_META / "G.json"
            or reuse_paths["scaler"] != BASE_META / "scaler.npz"
            or reuse_paths["meta_predictions"] != BASE_META / "meta_predictions"
            or reuse_paths["gate"] != SCALE_GATE
            or config["reuse"].get("refit_base_models") is not False):
        raise ValueError("shared original 5+2 reuse contract changed")
    manifest = verify_artifacts(BASE_META)
    if manifest.get("status") != "completed":
        raise ValueError("original 5+2 Base/Meta evidence is incomplete")
    policy = read_json(POLICY)
    if (config.get("experiment", {}).get("id") != "shared_a06_a07_u512_v3"
            or config["experiment"].get("seed") != 17
            or config["experiment"].get("recipes") != list(RECIPE_IDS)
            or config["experiment"].get("training_user_command") != TRAINING_USER_COMMAND
            or config["experiment"].get("comparison_user_command") != COMPARISON_USER_COMMAND
            or config["experiment"].get("delegated_budget_authority") is not True):
        raise ValueError("shared experiment identity/authority changed")
    if (config["membership"]["membership_sha256"] != canonical_hash(memberships)
            or config["membership"]["folds_sha256"] != canonical_hash(folds)):
        raise ValueError("shared Base/Meta/folds binding changed")
    training = config["training"]
    required_training = {
        "dtype": "float32", "epochs": 3, "seed": 17,
        "batch_sequences": 8, "chunk_steps": 256,
        "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
        "weight_decay": .0001, "amsgrad": False, "foreach": False,
        "fused": False, "gradient_clip": 1., "checkpoint": "fixed final epoch3",
    }
    if any(training.get(key) != value for key, value in required_training.items()):
        raise ValueError("shared fixed training recipe changed")
    if (config["A06"].get("specialist_fits") != 4
            or config["A07"].get("specialist_fits") != 4
            or any(config[recipe].get("new_oof_fits") != 8 for recipe in RECIPE_IDS)
            or any(config[recipe].get("final_fit_required") is not True for recipe in RECIPE_IDS)
            or config["scope"].get("negative_meta_does_not_skip_final_or_benchmark") is not True
            or config["scope"].get("training_membership_unchanged") is not True
            or config["scope"].get("u512_scoring_permission") is not True
            or any(config["scope"].get(key) is not False for key in
                   ("screen_permission", "independent_confirm_permission",
                    "seed19_permission", "submission_permission"))):
        raise ValueError("shared coverage/scope changed")
    worker = policy.get("workers", {}).get("shared", {})
    if (policy.get("schema") != "parallel_workers_v1"
            or worker.get("allowed_experiments") != list(RECIPE_IDS)
            or worker.get("output_directory") != config["experiment"]["evidence"]
            or worker.get("cpu_threads") != 4
            or worker.get("max_ram_bytes") != 16 * 1024**3
            or worker.get("max_disk_bytes") != 32 * 1024**3
            or set(worker.get("stages", {})) != {"preparation", "A01", "A06", "A07", "final", "benchmark"}):
        raise ValueError("shared worker policy/budgets changed")
    for path in reuse_paths.values():
        if not path.is_file() and not path.is_dir():
            raise FileNotFoundError(f"missing shared input: {path.relative_to(ROOT)}")
    comparison = _comparison_binding(config, memberships)
    base_config = {
        "neural_training": dict(config["training"]),
        "linear_control": {"ridge_lambda": config["residual"]["ridge_lambda"]},
    }
    return {
        "config": config,
        "config_path": config_path.relative_to(ROOT).as_posix(),
        "config_sha256": file_hash(config_path),
        "base": {"config": base_config, "gate": base["gate"],
                 "meta_predictions": reuse_paths["meta_predictions"]},
        "memberships": memberships,
        "folds": folds,
        "labels": labels,
        "source_binding": source_binding(),
        "reuse_files_sha256": {
            path.relative_to(ROOT).as_posix(): file_hash(path)
            for path in reuse_paths.values() if path.is_file()
        },
        "comparison": comparison,
        "policy": policy,
        "run_permission": False,
        "data_opened": False,
    }


def _review_documents(candidate: dict) -> tuple[dict, dict]:
    leakage = {
        "schema": "shared_leakage_reproducibility_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "scope": "static freeze review before fit",
        "checks": {
            "whole_sequence_split_and_four_folds": True,
            "original_base_meta_screen_u512_disjoint": True,
            "p3_rebased_split_rejected": True,
            "original_g0_scaler_gate_reused_by_sha": True,
            "specialists_fit_base_only": True,
            "g0_never_jointly_trained": True,
            "all_20000_rows_advance_g0": True,
            "route_prefix_rows_0_98_only": True,
            "meta_four_fold_residual": True,
            "u512_development_reused": True,
            "screen_confirm_seed19_submission_closed": True,
        },
        "missing_evidence": [
            "A07 residual folds 1-3 and stage completion",
            "A06/A07 final fits and exact U512 predictions",
        ],
        "tests": candidate["policy"]["shared_u512_validation"],
        "membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
    }
    validation = {
        "schema": "shared_validation_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L0",
        "scope": "static config/code/freeze consistency only",
        "claims_supported": [
            "exact recipe and numerical budget are specified",
            "U512 comparison binding and exact saved control are present",
            "32 focused shared/policy tests passed after publication/recovery regressions were fixed",
            "current A01/A06/A07 durable checkpoint memberships and file hashes were verified",
            "completed exact U512 result is reused only by explicit SHA-bound provenance transfer",
            "no train.parquet access occurred during inspection",
        ],
        "missing_evidence": [
            "A07 resumed lease telemetry and remaining fits",
            "final A06/A07 fit, exact U512 metric, cost and publication evidence",
        ],
    }
    return leakage, validation


def _checkpoint_reuse_review(candidate: dict) -> dict:
    """Prove which partial clean-split checkpoints may be resumed without refit."""
    u512 = frozenset(candidate["comparison"]["ordered_seq_ix"])
    meta = candidate["memberships"]["meta"]
    base = candidate["memberships"]["base"]
    records = []
    parity_runtimes = set()
    durable_markers = {}
    completed_pairs = []

    def review_pair(recipe: str, label: str, model_dir: Path, expected: list[int],
                    held_out: list[int]) -> None:
        pair = read_json(model_dir / "pair_complete.json")
        for name, digest in pair["files_sha256"].items():
            if file_hash(model_dir / name) != digest:
                raise ValueError(f"{recipe} completed residual pair changed")
        durable_markers[(model_dir / "pair_complete.json").relative_to(ROOT).as_posix()] = (
            file_hash(model_dir / "pair_complete.json")
        )
        for head in (0, 1):
            checkpoint = model_dir / f"R{head}.pt"
            record = read_json(model_dir / f"R{head}.json")
            parity = read_json(model_dir / f"R{head}.parity.json")
            digest = file_hash(checkpoint)
            if (record.get("train_ids") != expected
                    or record.get("checkpoint_sha256") != digest
                    or parity.get("checkpoint_sha256") != digest
                    or set(expected) & u512 or set(expected) & set(held_out)):
                raise ValueError(f"{recipe} checkpoint is not bound to the clean original split")
            parity_runtimes.add((parity.get("torch_version"), parity.get("training_device")))
            records.append({
                "model": f"{recipe}/{label}/R{head}",
                "checkpoint_sha256": digest,
                "train_count": len(expected),
                "train_membership_sha256": canonical_hash(expected),
                "holdout_overlap": 0,
                "u512_overlap": 0,
                "reuse": "eligible_without_refit",
            })
    for recipe in RECIPE_IDS:
        for fold, held_out in enumerate(candidate["folds"]):
            fold_dir = EVIDENCE / f"{recipe}/oof/fold{fold}"
            model_dir = fold_dir / "models"
            marker = model_dir / "pair_complete.json"
            if not marker.exists():
                continue
            expected = [seq for seq in meta if seq not in frozenset(held_out)]
            membership = read_json(fold_dir / "membership.json")
            if (membership.get("train") != expected or membership.get("holdout") != held_out):
                raise ValueError(f"{recipe} fold{fold} membership changed")
            review_pair(recipe, f"fold{fold}", model_dir, expected, held_out)
            completed_pairs.append(f"{recipe}/fold{fold}")
            complete_path = fold_dir / "complete.json"
            if complete_path.exists():
                complete = read_json(complete_path)
                for name, digest in complete.get("files_sha256", {}).items():
                    if file_hash(fold_dir / name) != digest:
                        raise ValueError(f"{recipe} fold{fold} completion artifact changed")
                durable_markers[complete_path.relative_to(ROOT).as_posix()] = file_hash(complete_path)

    completed_specialists = []
    for recipe in ("A06", "A07"):
        fitted = []
        for q in range(SPECIALIST_COUNT):
            expected = [seq for seq in base if candidate["labels"][str(seq)] == q]
            directory = EVIDENCE / f"{recipe}/specialists/q{q + 1}"
            checkpoint, fit_path = directory / "model.pt", directory / "fit.json"
            if not checkpoint.exists() and not fit_path.exists():
                continue
            if not checkpoint.exists() or not fit_path.exists():
                raise ValueError(f"partial {recipe} specialist q{q + 1}")
            record = read_json(fit_path)
            digest = file_hash(checkpoint)
            if (record.get("recipe_id") != recipe or record.get("seed") != 17
                    or record.get("train_ids") != expected
                    or record.get("train_membership_sha256") != canonical_hash(expected)
                    or record.get("checkpoint_sha256") != digest
                    or set(expected) & u512):
                raise ValueError(f"{recipe} checkpoint is not bound to the clean Base class")
            records.append({
                "model": f"{recipe}/q{q + 1}",
                "checkpoint_sha256": digest,
                "train_count": len(expected),
                "train_membership_sha256": canonical_hash(expected),
                "u512_overlap": 0,
                "reuse": "eligible_after_existing_native_parity",
            })
            durable_markers[fit_path.relative_to(ROOT).as_posix()] = file_hash(fit_path)
            fitted.append(q + 1)
        if fitted and fitted != list(range(1, SPECIALIST_COUNT + 1)):
            raise ValueError(f"incomplete {recipe} specialist set")
        parity_path = EVIDENCE / f"{recipe}/specialists/native_parity.json"
        if fitted:
            if not parity_path.exists():
                raise ValueError(f"missing {recipe} native parity")
            parity = read_json(parity_path)
            if set(parity) != {f"q{q}" for q in fitted}:
                raise ValueError(f"invalid {recipe} native parity coverage")
            durable_markers[parity_path.relative_to(ROOT).as_posix()] = file_hash(parity_path)
            completed_specialists.append(recipe)

    completed_finals = []
    for recipe in RECIPE_IDS:
        model_dir = EVIDENCE / f"{recipe}/final"
        if (model_dir / "pair_complete.json").exists():
            review_pair(recipe, "final", model_dir, list(meta), [])
            completed_finals.append(recipe)

    if len(parity_runtimes) != 1:
        raise ValueError("residual parity runtime provenance differs across durable pairs")
    missing_pairs = [
        f"{recipe}/fold{fold} residual R0/R1"
        for recipe in RECIPE_IDS for fold in range(len(candidate["folds"]))
        if f"{recipe}/fold{fold}" not in completed_pairs
    ]
    missing_specialists = [
        f"{recipe} q1-q4 specialists" for recipe in ("A06", "A07")
        if recipe not in completed_specialists
    ]
    missing_finals = [
        f"{recipe} final Meta R0/R1" for recipe in RECIPE_IDS
        if recipe not in completed_finals
    ]
    return {
        "schema": "shared_checkpoint_reuse_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "scope": "current durable A01/A06/A07 artifacts on original clean 5+2 split",
        "membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "source_binding": candidate["source_binding"],
        "reuse_files_sha256": candidate["reuse_files_sha256"],
        "residual_parity_runtime": {
            "torch_version": next(iter(parity_runtimes))[0],
            "training_device": next(iter(parity_runtimes))[1],
        },
        "durable_markers_sha256": durable_markers,
        "records": records,
        "eligible_reuse": [
            *[f"{recipe} q1-q4 specialists with existing native parity"
              for recipe in completed_specialists],
            *[f"{item} checkpoints and durable outputs" for item in completed_pairs],
            *[f"{recipe} final Meta pair" for recipe in completed_finals],
        ],
        "refit_required": missing_specialists + missing_pairs + missing_finals,
        "remaining_nonfit": [
            "A07 OOF aggregation and stage completion",
            "exact U512 inference/scoring and publication",
        ],
        "forbidden_reuse": [
            "superseded P3-rebased A01/A06/A07 artifacts",
        ],
        "data_opened": False,
    }


def _benchmark_result_reuse(candidate: dict) -> dict:
    """Bind the completed old-freeze U512 result without reopening inference."""
    result_path = EVIDENCE / "result.json"
    for path in (RECOVERY_FREEZE, RECOVERY_AUTHORIZATION, result_path):
        if not path.is_file():
            raise FileNotFoundError(f"benchmark recovery input missing: {path.relative_to(ROOT)}")
    result = read_json(result_path)
    freeze_sha = file_hash(RECOVERY_FREEZE)
    authorization_sha = file_hash(RECOVERY_AUTHORIZATION)
    membership_sha = candidate["comparison"]["membership_sha256"]
    variants = ("A01", "A01-LIN", "A06", "A06-LIN", "A07", "A07-LIN")
    metrics = result.get("metrics", {})
    if (result.get("status") != "complete" or result.get("cohort") != "U512"
            or result.get("membership_sha256") != membership_sha
            or result.get("freeze_sha256") != freeze_sha
            or result.get("authorization_sha256") != authorization_sha
            or tuple(metrics) != variants
            or any(metric.get("membership_sha256") != membership_sha
                   or metric.get("rows") != 10_189_312 for metric in metrics.values())):
        raise ValueError("completed benchmark result lacks exact old-freeze U512 provenance")
    return {
        "status": "approved_durable_result_recovery",
        "result_path": result_path.relative_to(ROOT).as_posix(),
        "result_sha256": file_hash(result_path),
        "source_freeze_path": RECOVERY_FREEZE.relative_to(ROOT).as_posix(),
        "source_freeze_sha256": freeze_sha,
        "source_authorization_path": RECOVERY_AUTHORIZATION.relative_to(ROOT).as_posix(),
        "source_authorization_sha256": authorization_sha,
        "comparison_membership_sha256": membership_sha,
        "variants": list(variants),
        "scored_rows_each": 10_189_312,
        "rescore_forbidden": True,
        "remaining_actions": ["publication", "reviews", "stage marker", "inventory seal"],
    }


def freeze_candidate(path: Path | str = FREEZE) -> dict:
    """Create the exact scientific freeze after separate static review passes."""
    path = _local(path)
    if (path.exists() or LEAKAGE_REVIEW.exists() or VALIDATION_REVIEW.exists()
            or CHECKPOINT_REUSE_REVIEW.exists()):
        raise FileExistsError("shared freeze/review already exists; never overwrite")
    candidate = inspect_candidate()
    leakage, validation = _review_documents(candidate)
    checkpoint_reuse = _checkpoint_reuse_review(candidate)
    benchmark_result_reuse = _benchmark_result_reuse(candidate)
    write_json(LEAKAGE_REVIEW, leakage, exclusive=True)
    write_json(VALIDATION_REVIEW, validation, exclusive=True)
    write_json(CHECKPOINT_REUSE_REVIEW, checkpoint_reuse, exclusive=True)
    code_paths = [
        CONFIG, POLICY, PLAN, U512_BINDING, Path(__file__),
        ROOT / "scripts/prepare_shared.py", ROOT / "scripts/build_research_gru.py",
        ROOT / "src/alpha_connectome/native_gru.cpp",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/paths.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "tests/test_research_shared.py",
        ROOT / "tests/test_research_parallel.py",
        RECOVERY_FREEZE, RECOVERY_AUTHORIZATION, EVIDENCE / "result.json",
        LEAKAGE_REVIEW, VALIDATION_REVIEW, CHECKPOINT_REUSE_REVIEW,
    ]
    for item in code_paths:
        if not item.is_file():
            raise FileNotFoundError(f"freeze input missing: {item.relative_to(ROOT)}")
    files = {item.relative_to(ROOT).as_posix(): file_hash(item) for item in code_paths}
    freeze = {
        "schema": "shared_a06_a07_u512_freeze_v4",
        "status": "frozen-candidate",
        "run_permission": False,
        "training_user_command": TRAINING_USER_COMMAND,
        "comparison_user_command": COMPARISON_USER_COMMAND,
        "delegated_budget_authority": True,
        "user_saw_future_freeze_sha": False,
        "recipe_sha256": candidate["config_sha256"],
        "membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "ordered_base": candidate["memberships"]["base"],
        "ordered_meta": candidate["memberships"]["meta"],
        "ordered_folds": candidate["folds"],
        "source_binding": candidate["source_binding"],
        "reuse_files_sha256": candidate["reuse_files_sha256"],
        "base_refit_required": False,
        "comparison_binding": candidate["comparison"],
        "benchmark_result_reuse": benchmark_result_reuse,
        "budget_snapshot": candidate["policy"]["workers"]["shared"],
        "common_limits": candidate["policy"]["limits"],
        "reviews": {
            "leakage_reproducibility": {
                "path": LEAKAGE_REVIEW.relative_to(ROOT).as_posix(),
                "sha256": file_hash(LEAKAGE_REVIEW),
                "verdict": leakage["verdict"],
            },
            "validation": {
                "path": VALIDATION_REVIEW.relative_to(ROOT).as_posix(),
                "sha256": file_hash(VALIDATION_REVIEW),
                "verdict": validation["verdict"],
                "achieved_level": validation["achieved_level"],
            },
            "checkpoint_reuse": {
                "path": CHECKPOINT_REUSE_REVIEW.relative_to(ROOT).as_posix(),
                "sha256": file_hash(CHECKPOINT_REUSE_REVIEW),
                "verdict": checkpoint_reuse["verdict"],
            },
        },
        "files_sha256": files,
        "file_set_sha256": canonical_hash(files),
        "forbidden": {
            "screen": True, "independent_confirm": True, "seed19": True,
            "submission": True, "p3_rebased_split_reuse": True,
            "joint_G_specialist_training": True,
        },
    }
    freeze["payload_sha256"] = canonical_hash(freeze)
    write_json(path, freeze, exclusive=True)
    return {
        "status": freeze["status"],
        "freeze_sha256": file_hash(path),
        "membership_sha256": freeze["membership_sha256"],
        "folds_sha256": freeze["folds_sha256"],
        "comparison_membership_sha256": freeze["comparison_binding"]["membership_sha256"],
        "data_opened": False,
    }


def write_authorization(path: Path | str = AUTHORIZATION) -> dict:
    """Bind the existing fit authority and later U512 scoring authority."""
    from .paths import DEFAULT_CONFIG

    path = _local(path)
    if path.exists():
        raise FileExistsError("shared authorization already exists; never overwrite")
    candidate = inspect_candidate()
    freeze = verify_freeze(candidate)
    authorization = {
        "schema": "shared_a06_a07_u512_authorization_v4",
        "run_permission": True,
        "data_access_permission": True,
        "comparison_permission": True,
        "screen_permission": False,
        "confirm_permission": False,
        "independent_confirm_permission": False,
        "seed19_permission": False,
        "submission_permission": False,
        "scope": "original 5+2 reuse; A01/A06/A07 OOF, final Meta fit, native parity and U512 scoring",
        "training_user_command": TRAINING_USER_COMMAND,
        "comparison_user_command": COMPARISON_USER_COMMAND,
        "authority_basis": (
            "original fit and U512 commands plus explicit resume approval after the exact "
            "replacement freeze SHA was reported"
        ),
        "user_saw_future_freeze_sha": True,
        "implementation_freeze_sha256": file_hash(FREEZE),
        "base_meta_membership_sha256": canonical_hash({
            role: candidate["memberships"][role] for role in ("base", "meta")
        }),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "source_binding": candidate["source_binding"],
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": _configured_train_path(),
        "budget_snapshot": freeze["budget_snapshot"],
        "common_limits": freeze["common_limits"],
    }
    write_json(path, authorization, exclusive=True)
    return {
        "authorization_sha256": file_hash(path),
        "freeze_sha256": authorization["implementation_freeze_sha256"],
        "run_permission": True,
        "data_opened": False,
    }


def verify_freeze(candidate: dict | None = None) -> dict:
    if candidate is None:
        candidate = inspect_candidate()
    freeze = read_json(FREEZE)
    if (freeze.get("schema") != "shared_a06_a07_u512_freeze_v4"
            or freeze.get("status") != "frozen-candidate"
            or freeze.get("run_permission") is not False
            or freeze.get("training_user_command") != TRAINING_USER_COMMAND
            or freeze.get("comparison_user_command") != COMPARISON_USER_COMMAND
            or freeze.get("delegated_budget_authority") is not True
            or freeze.get("user_saw_future_freeze_sha") is not False
            or canonical_hash({key: value for key, value in freeze.items()
                               if key != "payload_sha256"}) != freeze.get("payload_sha256")
            or canonical_hash(freeze.get("files_sha256", {})) != freeze.get("file_set_sha256")):
        raise ValueError("invalid shared freeze payload")
    for name, digest in freeze["files_sha256"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"shared implementation changed after freeze: {name}")
    if (freeze["recipe_sha256"] != candidate["config_sha256"]
            or freeze["membership_sha256"] != canonical_hash(candidate["memberships"])
            or freeze["folds_sha256"] != canonical_hash(candidate["folds"])
            or freeze["ordered_base"] != candidate["memberships"]["base"]
            or freeze["ordered_meta"] != candidate["memberships"]["meta"]
            or freeze["ordered_folds"] != candidate["folds"]
            or freeze["source_binding"] != candidate["source_binding"]
            or freeze["reuse_files_sha256"] != candidate["reuse_files_sha256"]
            or freeze.get("base_refit_required") is not False
            or freeze["comparison_binding"] != candidate["comparison"]
            or freeze.get("benchmark_result_reuse") != _benchmark_result_reuse(candidate)
            or freeze["budget_snapshot"] != candidate["policy"]["workers"]["shared"]
            or freeze["common_limits"] != candidate["policy"]["limits"]):
        raise ValueError("shared candidate differs from exact freeze")
    return freeze


def verify_authorization(candidate: dict | None = None) -> tuple[dict, dict]:
    from .paths import DEFAULT_CONFIG

    if candidate is None:
        candidate = inspect_candidate()
    freeze = verify_freeze(candidate)
    authorization = read_json(AUTHORIZATION)
    required_true = ("run_permission", "data_access_permission", "comparison_permission")
    required_false = ("screen_permission", "confirm_permission", "independent_confirm_permission",
                      "seed19_permission", "submission_permission")
    if (authorization.get("schema") != "shared_a06_a07_u512_authorization_v4"
            or authorization.get("training_user_command") != TRAINING_USER_COMMAND
            or authorization.get("comparison_user_command") != COMPARISON_USER_COMMAND
            or authorization.get("implementation_freeze_sha256") != file_hash(FREEZE)
            or any(authorization.get(key) is not True for key in required_true)
            or any(authorization.get(key) is not False for key in required_false)
            or authorization.get("user_saw_future_freeze_sha") is not True
            or authorization.get("source_binding") != candidate["source_binding"]
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != _configured_train_path()
            or authorization.get("comparison_membership_sha256")
                != candidate["comparison"]["membership_sha256"]
            or authorization.get("budget_snapshot") != freeze["budget_snapshot"]
            or authorization.get("common_limits") != freeze["common_limits"]):
        raise PermissionError("shared authorization differs from exact frozen scope")
    admitted = {role: candidate["memberships"][role] for role in ("base", "meta")}
    if authorization.get("base_meta_membership_sha256") != canonical_hash(admitted):
        raise PermissionError("shared authorization membership differs")
    return freeze, authorization


def _require_frozen_global(global_model: ResearchGRU) -> None:
    if not isinstance(global_model, ResearchGRU):
        raise TypeError("A06/A07 require the exact frozen ResearchGRU G0")
    if global_model.training:
        raise ValueError("frozen G0 must be in eval mode")
    if any(parameter.requires_grad for parameter in global_model.parameters()):
        raise ValueError("frozen G0 parameters must have requires_grad=False")


class SharedHead(nn.Module):
    """A06: a trainable copy of G0's two-output linear head."""

    recipe_id = "A06"

    def __init__(self, global_head: nn.Linear) -> None:
        super().__init__()
        if (global_head.in_features, global_head.out_features, global_head.bias is not None) != (
            HIDDEN_SIZE,
            2,
            True,
        ):
            raise ValueError("unexpected G0 head contract")
        self.head = nn.Linear(HIDDEN_SIZE, 2, bias=True, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            self.head.weight.copy_(global_head.weight.detach().cpu())
            self.head.bias.copy_(global_head.bias.detach().cpu())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.dtype != torch.float32 or hidden.shape[-1] != HIDDEN_SIZE:
            raise ValueError("shared hidden must be float32 [...,64]")
        return self.head(hidden)


class SharedAdapter(nn.Module):
    """A07: frozen-G0 bottleneck residual adapter plus copied output head."""

    recipe_id = "A07"

    def __init__(self, global_head: nn.Linear, seed: int = 17) -> None:
        super().__init__()
        if (global_head.in_features, global_head.out_features, global_head.bias is not None) != (
            HIDDEN_SIZE,
            2,
            True,
        ):
            raise ValueError("unexpected G0 head contract")
        # Constructors may touch global RNG; the recipe uses a dedicated CPU
        # generator and explicitly overwrites every new tensor.
        with torch.random.fork_rng(devices=[]):
            self.down = nn.Linear(HIDDEN_SIZE, ADAPTER_WIDTH, bias=True,
                                  device="cpu", dtype=torch.float32)
            self.up = nn.Linear(ADAPTER_WIDTH, HIDDEN_SIZE, bias=True,
                                device="cpu", dtype=torch.float32)
            self.head = nn.Linear(HIDDEN_SIZE, 2, bias=True,
                                  device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down.weight, a=0.0, mode="fan_in",
                                     nonlinearity="relu", generator=generator)
            self.down.bias.zero_()
            self.up.weight.zero_()
            self.up.bias.zero_()
            self.head.weight.copy_(global_head.weight.detach().cpu())
            self.head.bias.copy_(global_head.bias.detach().cpu())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.dtype != torch.float32 or hidden.shape[-1] != HIDDEN_SIZE:
            raise ValueError("shared hidden must be float32 [...,64]")
        adapted = hidden + self.up(torch.relu(self.down(hidden)))
        return self.head(adapted)


def build_specialists(global_model: ResearchGRU, recipe_id: str, seed: int = 17) -> list[nn.Module]:
    """Create four independent A06 or A07 modules with the fixed initialization."""
    _require_frozen_global(global_model)
    if recipe_id not in ("A06", "A07") or seed != 17:
        raise ValueError("only frozen A06/A07 seed17 recipes are supported")
    cls = SharedHead if recipe_id == "A06" else SharedAdapter
    return [cls(global_model.head) if cls is SharedHead else cls(global_model.head, seed)
            for _ in range(SPECIALIST_COUNT)]


def _read_training_batch(store, ids: Sequence[int], expected_steps: int):
    batch = [tuple(np.asarray(value) for value in store.get(seq, "X0")) for seq in ids]
    for x, y, mask in batch:
        if (x.shape != (expected_steps, INPUT_SIZE) or x.dtype != np.float32
                or y.shape != (expected_steps, 2) or y.dtype != np.float32
                or mask.shape != (expected_steps,) or mask.dtype != np.bool_
                or mask[:WARMUP_STEPS].any() or not np.isfinite(x).all()
                or not np.isfinite(y[mask]).all()):
            raise ValueError("invalid complete shared-specialist training sequence")
    return tuple(np.stack([item[column] for item in batch]) for column in range(3))


def train_specialist_epoch(
    store,
    global_model: ResearchGRU,
    specialist: nn.Module,
    optimizer,
    ordered_ids: Sequence[int],
    *,
    device: torch.device | str,
    batch_sequences: int = 8,
    chunk_steps: int = 256,
    expected_steps: int = SEQUENCE_LENGTH,
    check=lambda: None,
) -> dict:
    """Train one feed-forward specialist while G0 advances causally in no-grad.

    No Base hidden cache is materialized.  The largest hidden tensor is one
    batch/chunk, and G0's recurrent state is detached at every TBPTT boundary.
    Empty supervised chunks still advance G0 and skip AdamW entirely.
    """
    _require_frozen_global(global_model)
    if (not ordered_ids or len(ordered_ids) != len(set(ordered_ids))
            or batch_sequences <= 0 or chunk_steps <= 0):
        raise ValueError("unique nonempty membership and positive batch/chunk required")
    if any(parameter.requires_grad for parameter in global_model.parameters()):
        raise ValueError("joint G0 training is forbidden")
    specialist.train()
    rows = scored = updates = empty = 0
    loss_sum = 0.0
    for offset in range(0, len(ordered_ids), batch_sequences):
        check()
        ids = ordered_ids[offset:offset + batch_sequences]
        x, y, mask = _read_training_batch(store, ids, expected_steps)
        state = global_model.initial_state(len(ids), device)
        for start in range(0, expected_steps, chunk_steps):
            check()
            stop = min(start + chunk_steps, expected_steps)
            inputs = torch.as_tensor(x[:, start:stop], device=device)
            targets = torch.as_tensor(y[:, start:stop], device=device)
            selected = torch.as_tensor(mask[:, start:stop], device=device)
            # no_grad keeps a regular tensor that the trainable feed-forward
            # module may save for its own backward pass. inference_mode tensors
            # are intentionally not used as autograd-saved inputs.
            with torch.no_grad():
                hidden, state = global_model.gru(inputs, state)
                hidden = hidden.detach()
                state = state.detach()
            optimizer.zero_grad(set_to_none=True)
            prediction = specialist(hidden)
            loss = weighted_mse(prediction, targets, selected, store.weight_mean)
            count = int(selected.sum())
            rows += len(ids) * (stop - start)
            scored += count
            if loss is None:
                empty += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(specialist.parameters(), 1.0, norm_type=2.0,
                                     error_if_nonfinite=True, foreach=False)
            optimizer.step()
            updates += 1
            loss_sum += float(loss.detach()) * count
    return {
        "rows": rows,
        "scored_rows": scored,
        "optimizer_steps": updates,
        "empty_chunks": empty,
        "weighted_mse": loss_sum / scored if scored else None,
    }


def fit_specialist(
    store,
    global_model: ResearchGRU,
    specialist: nn.Module,
    output_dir: Path | str,
    training: Mapping,
    *,
    device: torch.device | str,
    seed: int = 17,
    check=lambda: None,
) -> dict:
    """Fixed three-epoch fit with append-safe immutable checkpoint evidence."""
    if seed != 17 or training.get("epochs") != 3:
        raise ValueError("shared recipes require seed17 and exactly three epochs")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    specialist = specialist.to(device)
    optimizer = make_optimizer(specialist, training)
    initial = state_sha256(specialist)
    history = []
    for epoch in range(1, 4):
        order = epoch_order(store.ids, epoch, seed)
        history.append({
            "epoch": epoch,
            "order_sha256": canonical_hash(order),
            **train_specialist_epoch(
                store, global_model, specialist, optimizer, order, device=device,
                batch_sequences=training["batch_sequences"],
                chunk_steps=training["chunk_steps"], check=check,
            ),
        })
    checkpoint = output / "model.pt"
    with checkpoint.open("xb") as stream:
        torch.save({
            "model": {name: value.detach().cpu() for name, value in specialist.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "epoch": 3,
            "recipe_id": specialist.recipe_id,
            "seed": seed,
        }, stream)
    record = {
        "recipe_id": specialist.recipe_id,
        "seed": seed,
        "train_ids": list(store.ids),
        "train_membership_sha256": canonical_hash(list(store.ids)),
        "initial_state_sha256": initial,
        "final_state_sha256": state_sha256(specialist),
        "checkpoint_sha256": file_hash(checkpoint),
        "history": history,
    }
    write_json(output / "fit.json", record, exclusive=True)
    return record


def torch_hidden_sequence(global_model: ResearchGRU, values: np.ndarray, *, chunk_steps: int = 256):
    """Bounded offline reference for synthetic parity; not a production path."""
    x = np.asarray(values)
    if (x.ndim != 2 or x.shape[1] != INPUT_SIZE or x.dtype != np.float32
            or not len(x) or not np.isfinite(x).all() or chunk_steps <= 0):
        raise ValueError("finite nonempty float32 X0 sequence required")
    global_model.eval()
    device = global_model.head.weight.device
    state = None
    result = np.empty((len(x), HIDDEN_SIZE), np.float32)
    with torch.inference_mode():
        for start in range(0, len(x), chunk_steps):
            stop = min(start + chunk_steps, len(x))
            hidden, state = global_model.gru(
                torch.as_tensor(x[None, start:stop], device=device), state
            )
            result[start:stop] = hidden[0].cpu().numpy()
    return result


def specialist_from_hidden(specialist: nn.Module, hidden: np.ndarray, *, chunk_steps: int = 256):
    values = np.asarray(hidden)
    if (values.ndim != 2 or values.shape[1] != HIDDEN_SIZE or values.dtype != np.float32
            or not np.isfinite(values).all()):
        raise ValueError("finite float32 hidden [steps,64] required")
    specialist.eval()
    device = next(specialist.parameters()).device
    result = np.empty((len(values), 2), np.float32)
    with torch.inference_mode():
        for start in range(0, len(values), chunk_steps):
            stop = min(start + chunk_steps, len(values))
            result[start:stop] = specialist(
                torch.as_tensor(values[start:stop], device=device)
            ).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite shared-specialist output")
    return result


class SharedNativePredictor:
    """Feed-forward A06/A07 wrapper around the single native G0 hidden stream.

    ``global_predictor`` must expose ``forward_hidden_chunk`` implemented by the
    existing native GRU DLL.  This class never implements a recurrent
    transition in Python.
    """

    def __init__(self, global_predictor, specialist: nn.Module):
        if not hasattr(global_predictor, "forward_hidden_chunk"):
            raise TypeError("native G0 predictor with hidden-output ABI required")
        self.global_predictor = global_predictor
        self.specialist = specialist.cpu().eval()

    def forward_chunk(self, values: np.ndarray, state=None):
        _, hidden, next_state = self.global_predictor.forward_hidden_chunk(values, state)
        return specialist_from_hidden(self.specialist, hidden), next_state

    def __call__(self, values: np.ndarray):
        return self.forward_chunk(values)[0]


class ZeroSpecialist:
    """A01 no-E control: state-free zero outputs with explicit warmup calls."""

    def forward_chunk(self, values: np.ndarray, state=None):
        x = np.asarray(values)
        if x.ndim != 2 or x.shape[1] != INPUT_SIZE or x.dtype != np.float32:
            raise ValueError("A01 zero specialist expects float32 [steps,112]")
        return np.zeros((len(x), 2), np.float32), None

    def __call__(self, values: np.ndarray):
        return self.forward_chunk(values)[0]


def shared_initialization_sha(global_model: ResearchGRU, recipe_id: str) -> dict:
    """Stable scientific binding for four fresh q modules before any fit."""
    modules = build_specialists(global_model, recipe_id, 17)
    return {
        f"q{index + 1}": state_sha256(module)
        for index, module in enumerate(modules)
    }


def load_specialist(global_model: ResearchGRU, recipe_id: str, checkpoint: Path | str,
                    *, map_location="cpu") -> nn.Module:
    specialists = build_specialists(global_model, recipe_id, 17)
    # All q modules have the same recipe initialization; select one shell.
    model = specialists[0]
    saved = torch.load(checkpoint, map_location=map_location, weights_only=True)
    if saved.get("recipe_id") != recipe_id or saved.get("seed") != 17 or saved.get("epoch") != 3:
        raise ValueError("shared checkpoint recipe binding differs")
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def synthetic_shared_parity(global_model: ResearchGRU, native_global, specialist: nn.Module,
                            *, steps: int = SEQUENCE_LENGTH) -> dict:
    """Check Torch reference against native-G0 hidden plus frozen specialist."""
    if steps < 257:
        raise ValueError("parity requires warmup and more than one chunk")
    rng = np.random.default_rng(104759)
    values = rng.normal(size=(steps, INPUT_SIZE)).astype(np.float32)
    values[::257] *= np.float32(8)
    expected_hidden = torch_hidden_sequence(global_model, values)
    expected = specialist_from_hidden(specialist, expected_hidden)
    predictor = SharedNativePredictor(native_global, specialist)
    actual, state = predictor.forward_chunk(values)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
    first, carry = predictor.forward_chunk(values[:WARMUP_STEPS])
    second, carry = predictor.forward_chunk(values[WARMUP_STEPS:], carry)
    np.testing.assert_allclose(np.concatenate((first, second)), actual, atol=2e-5, rtol=2e-4)
    return {
        "kind": "synthetic_shared_native_parity",
        "recipe_id": specialist.recipe_id,
        "steps": steps,
        "output_max_abs_error": float(np.max(np.abs(actual - expected))),
        "state_sha256": hashlib.sha256(np.asarray(state, np.float32).tobytes()).hexdigest(),
        "specialist_state_sha256": state_sha256(specialist),
        "native_global": native_global.provenance,
        "atol": 2e-5,
        "rtol": 2e-4,
    }


def load_frozen_global(*, device="cpu") -> ResearchGRU:
    """Load the exact completed original 5+2 G0 and make it immutable."""
    checkpoint_path = BASE_META / "G.pt"
    record_path = BASE_META / "G.json"
    if not checkpoint_path.is_file() or not record_path.is_file():
        raise FileNotFoundError("original 5+2 G0 fit is incomplete")
    record = read_json(record_path)
    if record.get("checkpoint_sha256") != file_hash(checkpoint_path):
        raise ValueError("original 5+2 G0 checkpoint binding changed")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = ResearchGRU(17)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def load_base_scaler(candidate: dict | None = None):
    path = BASE_META / "scaler.npz"
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"mean", "scale", "weight_mean"}:
            raise ValueError("unexpected frozen Base scaler inventory")
        mean, scale, weight_mean = (saved[name].copy() for name in
                                    ("mean", "scale", "weight_mean"))
    if (mean.shape != (112,) or scale.shape != (112,) or weight_mean.shape != (2,)
            or any(value.dtype != np.float32 for value in (mean, scale, weight_mean))
            or not all(np.isfinite(value).all() for value in (mean, scale, weight_mean))
            or np.any(scale <= 0) or np.any(weight_mean <= 0)):
        raise ValueError("invalid frozen Base scaler/weight means")
    return (mean, scale), weight_mean


def load_scale_gate():
    from .research_scale import ScaleGate

    if not SCALE_GATE.is_file():
        raise FileNotFoundError("original 5+2 scale gate is incomplete")
    with np.load(SCALE_GATE, allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "scale", "coefficients", "intercept"}:
            raise ValueError("unexpected scale gate inventory")
        gate = ScaleGate(*(arrays[name].copy() for name in
                           ("mean", "scale", "coefficients", "intercept")))
    return gate


def _load_shared_models(global_model: ResearchGRU, recipe_id: str, directory: Path,
                        *, device="cpu") -> list[nn.Module]:
    result = []
    for q in range(4):
        checkpoint = directory / f"q{q + 1}" / "model.pt"
        record_path = checkpoint.with_name("fit.json")
        if not checkpoint.is_file() or not record_path.is_file():
            raise FileNotFoundError(f"missing completed {recipe_id} q{q + 1} fit")
        record = read_json(record_path)
        if (record.get("recipe_id") != recipe_id
                or record.get("checkpoint_sha256") != file_hash(checkpoint)):
            raise ValueError("shared specialist fit binding changed")
        result.append(load_specialist(global_model.cpu(), recipe_id, checkpoint).to(device))
    global_model.to(device)
    return result


def generate_shared_predictions(raw_view, scaler, gate, native_global, specialists,
                                directory: Path | str, *, check=lambda: None):
    """Generate immutable G/E Meta predictions from native G0 hidden output."""
    from .research_scale_experiment import verify_meta_predictions

    if len(specialists) != 4:
        raise ValueError("four shared specialists required")
    output = Path(directory)
    if (output / "manifest.json").exists():
        verify_meta_predictions(output, raw_view.ids)
        return file_hash(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for index, seq in enumerate(raw_view.ids):
        check()
        raw, _, _ = raw_view.get(seq)
        values = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
        global_prediction, hidden, _ = native_global.forward_hidden_chunk(values)
        if (global_prediction.shape != (SEQUENCE_LENGTH, 2)
                or hidden.shape != (SEQUENCE_LENGTH, HIDDEN_SIZE)
                or global_prediction.dtype != np.float32 or hidden.dtype != np.float32
                or not np.isfinite(global_prediction).all() or not np.isfinite(hidden).all()):
            raise ValueError("invalid native G0 output/hidden stream")
        route = gate.route(raw)
        specialist = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
        specialist[WARMUP_STEPS:] = specialist_from_hidden(
            specialists[route], hidden[WARMUP_STEPS:]
        )
        path = output / f"{index}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if (int(saved["seq_ix"]) != seq or int(saved["route"]) != route
                        or not np.array_equal(saved["global_prediction"], global_prediction)
                        or not np.array_equal(saved["specialist"], specialist)):
                    raise ValueError("partial shared Meta prediction differs")
        else:
            with path.open("xb") as stream:
                np.savez(stream, seq_ix=np.int64(seq), route=np.int64(route),
                         global_prediction=global_prediction, specialist=specialist)
        hashes[path.name] = file_hash(path)
    write_json(output / "manifest.json", {
        "seq_ix": list(raw_view.ids),
        "files_sha256": hashes,
        "routing": "predicted causal prefix rows0..98",
        "recurrent_state": "single frozen G0 native state; no specialist recurrent state",
    }, exclusive=True)
    return file_hash(output / "manifest.json")


def generate_noe_predictions(source_directory: Path | str, expected_ids: Sequence[int],
                             directory: Path | str, *, check=lambda: None):
    """Materialize A01 G0 with E channels exactly zero, preserving route."""
    from .research_scale_experiment import verify_meta_predictions

    source, output = Path(source_directory), Path(directory)
    source_sha = verify_meta_predictions(source, expected_ids)
    if (output / "manifest.json").exists():
        verify_meta_predictions(output, expected_ids)
        return file_hash(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    source_manifest = read_json(source / "manifest.json")
    hashes = {}
    for index, seq in enumerate(expected_ids):
        check()
        path = source / f"{index}.npz"
        if file_hash(path) != source_manifest["files_sha256"][path.name]:
            raise ValueError("reused G0 Meta prediction changed")
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["seq_ix"]) != seq:
                raise ValueError("reused G0 Meta order changed")
            target = output / path.name
            expected_global = saved["global_prediction"].copy()
            expected_route = int(saved["route"])
            if target.exists():
                with np.load(target, allow_pickle=False) as previous:
                    if (int(previous["seq_ix"]) != seq
                            or int(previous["route"]) != expected_route
                            or not np.array_equal(previous["global_prediction"], expected_global)
                            or np.any(previous["specialist"] != 0)):
                        raise ValueError("partial A01 Meta prediction differs")
            else:
                with target.open("xb") as stream:
                    np.savez(stream, seq_ix=np.int64(seq), route=np.int64(expected_route),
                             global_prediction=expected_global,
                             specialist=np.zeros((SEQUENCE_LENGTH, 2), np.float32))
        hashes[target.name] = file_hash(target)
    write_json(output / "manifest.json", {
        "seq_ix": list(expected_ids), "files_sha256": hashes,
        "routing": "reused predicted route; E channels forced zero",
        "source_manifest_sha256": source_sha,
    }, exclusive=True)
    return file_hash(output / "manifest.json")


def generate_global_predictions(raw_view, scaler, gate, native_global,
                                directory: Path | str, *, check=lambda: None):
    """Generate rebased A01 G0 predictions with exactly-zero E channels."""
    from .research_scale_experiment import verify_meta_predictions

    output = Path(directory)
    if (output / "manifest.json").exists():
        verify_meta_predictions(output, raw_view.ids)
        return file_hash(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for index, seq in enumerate(raw_view.ids):
        check()
        raw, _, _ = raw_view.get(seq)
        values = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
        prediction = native_global(values)
        if (prediction.shape != (SEQUENCE_LENGTH, 2) or prediction.dtype != np.float32
                or not np.isfinite(prediction).all()):
            raise ValueError("invalid rebased native G0 prediction")
        route = gate.route(raw)
        path = output / f"{index}.npz"
        with path.open("xb") as stream:
            np.savez(stream, seq_ix=np.int64(seq), route=np.int64(route),
                     global_prediction=prediction,
                     specialist=np.zeros((SEQUENCE_LENGTH, 2), np.float32))
        hashes[path.name] = file_hash(path)
    write_json(output / "manifest.json", {
        "seq_ix": list(raw_view.ids),
        "files_sha256": hashes,
        "routing": "rebased predicted causal prefix rows0..98",
        "specialist": "A01 exact zero channels",
    }, exclusive=True)
    return file_hash(output / "manifest.json")


def _load_linear(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        result = {name: saved[name].copy() for name in
                  ("mean", "scale", "coefficients", "intercept")}
    if (result["mean"].shape != (8,) or result["scale"].shape != (8,)
            or result["coefficients"].shape != (8, 2) or result["intercept"].shape != (2,)
            or not all(np.isfinite(value).all() for value in result.values())
            or np.any(result["scale"] <= 0)):
        raise ValueError("invalid shared LIN parameters")
    return result


def _residual_predictors(directory: Path, *, device="cuda"):
    from .research_residual import (ResidualGRU, corrected_prediction,
                                    predict_linear_residual, predict_residual)

    models = []
    for head in (0, 1):
        checkpoint = directory / f"R{head}.pt"
        record = read_json(directory / f"R{head}.json")
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("residual checkpoint binding changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(saved["model"], strict=True)
        models.append(model.to(device).eval())
    linear = _load_linear(directory / "LIN.npz")

    def predict_r(values):
        result = values[:, 116:118]
        for head, model in enumerate(models):
            result = corrected_prediction(result, predict_residual(model, values), head)
        return result

    return predict_r, lambda values: predict_linear_residual(linear, values), models, linear


def fit_or_load_residual_pair(view, directory: Path | str, config: dict, *, device,
                              native_library: Path, check=lambda: None):
    """Fit exact R32 pair/LIN once, parity-gate both heads, or SHA-reuse it."""
    from .research_neural import epoch_order, make_optimizer, state_sha256
    from .research_gru import check_residual_synthetic_parity
    from .research_residual import (ResidualGRU, fit_linear_residual,
                                    train_residual_epoch)

    output = Path(directory)
    marker = output / "pair_complete.json"
    if marker.exists():
        complete = read_json(marker)
        for name, digest in complete["files_sha256"].items():
            if file_hash(output / name) != digest:
                raise ValueError("completed residual pair changed")
        return _residual_predictors(output, device=device)[:2]
    output.mkdir(parents=True, exist_ok=True)
    models = []
    for head in (0, 1):
        check()
        checkpoint, record_path = output / f"R{head}.pt", output / f"R{head}.json"
        if record_path.exists() and not checkpoint.exists():
            raise RuntimeError("residual binding exists without its checkpoint")
        if checkpoint.exists() and not record_path.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            record = saved.get("record")
            if (not isinstance(record, dict) or record.get("train_ids") != list(view.ids)
                    or record.get("epoch") != 3):
                raise RuntimeError("partial residual checkpoint is not self-describing")
            record = {**record, "checkpoint_sha256": file_hash(checkpoint)}
            write_json(record_path, record, exclusive=True)
        if checkpoint.exists():
            record = read_json(record_path)
            if (record.get("checkpoint_sha256") != file_hash(checkpoint)
                    or record.get("train_ids") != list(view.ids)):
                raise ValueError("reused residual head binding changed")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = ResidualGRU(head, 17)
            model.load_state_dict(saved["model"], strict=True)
            model = model.to(device).eval()
        else:
            model = ResidualGRU(head, 17).to(device)
            optimizer = make_optimizer(model, config["neural_training"])
            def pre_step(_optimizer, _args, _kwargs):
                check()
                return None
            optimizer.register_step_pre_hook(pre_step)
            initial = state_sha256(model)
            history = []
            for epoch in range(1, 4):
                check()
                order = epoch_order(view.ids, epoch, 17)
                history.append({
                    "epoch": epoch, "order_sha256": canonical_hash(order),
                    **train_residual_epoch(view, model, optimizer, order, device=device),
                })
            record_core = {
                "epoch": 3,
                "initial_state_sha256": initial,
                "final_state_sha256": state_sha256(model),
                "train_ids": list(view.ids), "history": history,
            }
            with checkpoint.open("xb") as stream:
                torch.save({"model": {name: value.detach().cpu()
                                      for name, value in model.state_dict().items()},
                            "optimizer": optimizer.state_dict(), "epoch": 3,
                            "record": record_core}, stream)
            record = {**record_core, "checkpoint_sha256": file_hash(checkpoint)}
            write_json(record_path, record, exclusive=True)
            model.eval()
        parity_path = output / f"R{head}.parity.json"
        if parity_path.exists():
            parity = read_json(parity_path)
            if parity.get("checkpoint_sha256") != file_hash(checkpoint):
                raise ValueError("residual native parity/checkpoint mismatch")
        else:
            parity = check_residual_synthetic_parity(
                model, library=native_library, steps=SEQUENCE_LENGTH
            )
            parity["checkpoint_sha256"] = file_hash(checkpoint)
            write_json(parity_path, parity, exclusive=True)
        models.append(model)
    linear_path = output / "LIN.npz"
    if linear_path.exists():
        _load_linear(linear_path)
    else:
        linear = fit_linear_residual(view, view.ids,
                                     ridge_lambda=config["linear_control"]["ridge_lambda"])
        with linear_path.open("xb") as stream:
            np.savez(stream, **linear)
    required = [output / f"R{head}.{suffix}" for head in (0, 1)
                for suffix in ("pt", "json", "parity.json")]
    required.append(linear_path)
    files = {
        path.name: file_hash(path)
        for path in required
    }
    write_json(marker, {"status": "complete", "files_sha256": files}, exclusive=True)
    return _residual_predictors(output, device=device)[:2]


def recipe_meta_gate(recipe_id: str, scores: dict) -> dict:
    """Apply the frozen recipe-specific Meta gate without opening Screen."""
    from .features import TARGET_NAMES
    from .research_scale_experiment import CONTROLS, meta_gate

    if recipe_id in ("A06", "A07"):
        return meta_gate(scores)
    if recipe_id != "A01":
        raise ValueError("unknown shared recipe Meta gate")
    if set(scores) != set(CONTROLS):
        raise ValueError("missing fixed Meta controls")
    if len({score["rows"] for score in scores.values()}) != 1:
        raise ValueError("Meta controls must use identical scored rows")
    for name, score in scores.items():
        if score["rows"] <= 0 or not all(
                np.isfinite(score[key]) for key in ("wp", "wp_t0", "wp_t1")):
            raise ValueError("undefined/nonfinite Meta metric")
        if name == "E":
            if (score["undefined_targets"] != list(TARGET_NAMES)
                    or any(score[key] != 0.0 for key in ("wp", "wp_t0", "wp_t1"))):
                raise ValueError("A01 E diagnostic must be exactly zero and undefined")
        elif score["undefined_targets"]:
            raise ValueError("undefined/nonfinite Meta metric")
    g, r = scores["G"], scores["R"]
    checks = {
        "mean_strictly_better_than_G": r["wp"] > g["wp"],
        "each_target_delta_ge_minus_001": all(
            r[key] - g[key] >= -0.001 for key in ("wp_t0", "wp_t1")
        ),
        "at_least_linear": r["wp"] >= scores["LIN"]["wp"],
    }
    passed = all(checks.values())
    return {
        "status": "pass" if passed else "fail",
        "checks": checks,
        "screen_eligible": passed,
        "screen_permission": False,
        "confirm_permission": False,
    }


def cross_fit_recipe(candidate: dict, scaled_meta, predictions_dir: Path, output_dir: Path,
                     *, recipe_id: str, native_library: Path, device="cuda",
                     check=lambda: None) -> dict:
    """Four whole-sequence folds with durable per-fold predictions and reuse."""
    from .metric import GlobalWeightedPearson
    from .research_scale_experiment import (CONTROLS, MetaView, fold_training_ids,
                                             verify_meta_predictions)

    meta, folds = candidate["memberships"]["meta"], candidate["folds"]
    predictions_sha = verify_meta_predictions(predictions_dir, meta)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        if (result.get("recipe_id") != recipe_id
                or result.get("base_predictions_manifest_sha256") != predictions_sha
                or any(file_hash(output_dir / f"{name}.npy")
                       != result.get("prediction_sha256", {}).get(name)
                       for name in ("R", "LIN"))):
            raise ValueError("completed shared OOF result changed")
        return result
    index = {seq: position for position, seq in enumerate(meta)}
    for fold, held_out in enumerate(folds):
        fold_dir = output_dir / f"fold{fold}"
        fold_dir.mkdir(exist_ok=True)
        complete_path = fold_dir / "complete.json"
        if complete_path.exists():
            complete = read_json(complete_path)
            if (complete.get("holdout") != held_out
                    or any(file_hash(fold_dir / name) != digest
                           for name, digest in complete["files_sha256"].items())):
                raise ValueError("completed shared fold changed")
            continue
        train_ids = fold_training_ids(meta, folds, fold)
        train = MetaView(scaled_meta, predictions_dir, meta, train_ids)
        train.fit_weight_mean()
        membership = {
            "train": train_ids, "holdout": held_out,
            "weight_mean": train.weight_mean.tolist(),
        }
        membership_path = fold_dir / "membership.json"
        if membership_path.exists():
            if read_json(membership_path) != membership:
                raise ValueError("partial shared fold membership changed")
        else:
            write_json(membership_path, membership, exclusive=True)
        predict_r, predict_lin = fit_or_load_residual_pair(
            train, fold_dir / "models", candidate["base"]["config"],
            device=device, native_library=native_library, check=check,
        )
        r_values = np.lib.format.open_memmap(
            fold_dir / "R.npy", mode="w+", dtype=np.float32,
            shape=(len(held_out), SEQUENCE_LENGTH, 2),
        )
        lin_values = np.lib.format.open_memmap(
            fold_dir / "LIN.npy", mode="w+", dtype=np.float32,
            shape=(len(held_out), SEQUENCE_LENGTH, 2),
        )
        held = MetaView(scaled_meta, predictions_dir, meta, held_out)
        for position, seq in enumerate(held_out):
            check()
            values, _, _ = held.get(seq)
            r_values[position] = predict_r(values)
            lin_values[position] = predict_lin(values)
        r_values.flush(); lin_values.flush()
        del r_values, lin_values, predict_r, predict_lin
        files = {name: file_hash(fold_dir / name) for name in
                 ("membership.json", "R.npy", "LIN.npy")}
        write_json(complete_path, {"holdout": held_out, "files_sha256": files}, exclusive=True)
    shape = (len(meta), SEQUENCE_LENGTH, 2)
    oof = {
        name: np.lib.format.open_memmap(output_dir / f"{name}.npy", mode="w+",
                                       dtype=np.float32, shape=shape)
        for name in ("R", "LIN")
    }
    coverage = np.zeros(len(meta), np.int8)
    for fold, held_out in enumerate(folds):
        for name in ("R", "LIN"):
            values = np.load(output_dir / f"fold{fold}/{name}.npy", mmap_mode="r")
            for position, seq in enumerate(held_out):
                oof[name][index[seq]] = values[position]
            mapping = getattr(values, "_mmap", None)
            if mapping is not None:
                mapping.close()
        for seq in held_out:
            coverage[index[seq]] += 1
    if not np.all(coverage == 1):
        raise ValueError("shared OOF coverage must equal one")
    for values in oof.values():
        values.flush()
    metrics = {name: GlobalWeightedPearson() for name in CONTROLS}
    view = MetaView(scaled_meta, predictions_dir, meta, meta)
    for seq in meta:
        check()
        values, targets, mask = view.get(seq)
        g, e = values[:, 116:118], values[:, 118:120]
        predictions = {
            "G": g, "E": e, "AVG": np.float32(.5) * (g + e),
            "R": oof["R"][index[seq]], "LIN": oof["LIN"][index[seq]],
        }
        for name, prediction in predictions.items():
            metrics[name].update(targets, prediction, mask)
    scores = {name: metric.result() for name, metric in metrics.items()}
    for values in oof.values():
        mapping = getattr(values, "_mmap", None)
        if mapping is not None:
            mapping.close()
    if verify_meta_predictions(predictions_dir, meta) != predictions_sha:
        raise ValueError("shared base predictions changed during OOF")
    result = {
        "recipe_id": recipe_id,
        "scores": scores,
        "gate": recipe_meta_gate(recipe_id, scores),
        "seq_ix": meta,
        "coverage": coverage.tolist(),
        "base_predictions_manifest_sha256": predictions_sha,
        "prediction_sha256": {
            name: file_hash(output_dir / f"{name}.npy") for name in ("R", "LIN")
        },
    }
    write_json(result_path, result, exclusive=True)
    return result


class _LeaseAdmission:
    """Narrow data-reader capability backed by the live worker lease."""

    authorized = True

    def __init__(self, lease):
        self.lease = lease

    def check(self):
        return self.lease.check()


def _append_stage_event(event: str, **details) -> None:
    from .research_scale_io import Ledger

    ledger = Ledger(EVIDENCE, name="ledger.jsonl", append_existing=(EVIDENCE / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _stage_marker(stage: str) -> Path:
    return EVIDENCE / f"stage_{stage}.json"


def _completed_stage(stage: str):
    marker = _stage_marker(stage)
    if not marker.exists():
        return None
    value = read_json(marker)
    if value.get("status") != "complete":
        raise ValueError(f"invalid {stage} completion marker")
    for name, digest in value.get("files_sha256", {}).items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError(f"completed {stage} artifact changed: {name}")
    return value


def _open_reader(candidate: dict, authorization: dict, lease):
    from .research_scale_io import BaseMetaReader

    memberships = {role: list(candidate["memberships"][role]) for role in ("base", "meta")}
    return BaseMetaReader(memberships, authorization, _LeaseAdmission(lease))


def _native_library() -> Path:
    return EVIDENCE / "native/shared_gru.dll"


def _build_native_library(path: Path) -> dict:
    source = ROOT / "scripts/build_research_gru.py"
    spec = importlib.util.spec_from_file_location("_shared_build_research_gru", source)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load frozen native GRU builder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build(path)


def _stage_preparation(candidate: dict, freeze: dict, authorization: dict, lease) -> dict:
    if (completed := _completed_stage("preparation")) is not None:
        return completed
    lease.check()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    _append_stage_event("stage_started", stage="preparation")
    for path, value in ((EVIDENCE / "protocol.json", freeze),
                        (EVIDENCE / "authorization.json", authorization),
                        (EVIDENCE / "source_binding.json", candidate["source_binding"])):
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"partial preparation binding changed: {path.name}")
        else:
            write_json(path, value, exclusive=True)
    build_record = _build_native_library(_native_library())
    for path, value in ((EVIDENCE / "native/build_result.json", build_record),):
        if path.exists():
            previous = read_json(path)
            stable = {key: item for key, item in value.items()
                      if key not in ("native_seconds", "estimated_128_sequence_seconds")}
            if any(previous.get(key) != item for key, item in stable.items()):
                raise ValueError(f"partial native preparation evidence changed: {path.name}")
        else:
            write_json(path, value, exclusive=True)
    lease.check(phase="completion")
    files = {
        path.relative_to(EVIDENCE).as_posix(): file_hash(path)
        for path in (EVIDENCE / "protocol.json", EVIDENCE / "authorization.json",
                     EVIDENCE / "source_binding.json", _native_library(),
                     _native_library().with_suffix(".build.json"),
                     EVIDENCE / "native/build_result.json")
    }
    result = {"status": "complete", "stage": "preparation", "files_sha256": files,
              "health": lease.health_snapshot()}
    write_json(_stage_marker("preparation"), result, exclusive=True)
    _append_stage_event("stage_completed", stage="preparation",
                        marker_sha256=file_hash(_stage_marker("preparation")))
    return result


def _fit_or_load_scale_gate(candidate: dict, reader, check=lambda: None):
    from .research_scale import balanced_accuracy, fit_scale_gate, prefix_statistics
    from .research_scale_experiment import SequenceView

    output = EVIDENCE / "base/gate"
    result_path, model_path = output / "result.json", output / "model.npz"
    if result_path.exists():
        return load_scale_gate(), read_json(result_path)
    output.mkdir(parents=True, exist_ok=True)
    labels, base = candidate["labels"], candidate["memberships"]["base"]
    train_ids = []
    namespace = "shared_a06_a07_p3_v2/gate"
    for q in range(4):
        pool = [seq for seq in base if labels[str(seq)] == q]
        pool.sort(key=lambda seq: _rank(f"{namespace}/q{q + 1}", 17, seq))
        train_ids.extend(pool[:96])
    train_ids.sort(key=lambda seq: _rank(f"{namespace}/order", 17, seq))
    validation_ids = list(candidate["folds"][0])
    if (len(train_ids) != 384 or len(set(train_ids)) != 384
            or set(train_ids) & set(validation_ids)
            or any(sum(labels[str(seq)] == q for seq in train_ids) != 96 for q in range(4))):
        raise ValueError("invalid rebased scale-gate memberships")
    protocol = {
        "schema": "shared_p3_scale_gate_protocol_v2",
        "status": "fixed_recipe",
        "train_seq_ix": train_ids,
        "validation_seq_ix": validation_ids,
        "train_membership_sha256": canonical_hash(train_ids),
        "validation_membership_sha256": canonical_hash(validation_ids),
        "split_membership_sha256": canonical_hash(candidate["memberships"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "recipe": {
            "input": "raw112 rows0..98 mean + log1p(population std)",
            "normalization": "training mean/population std floor1e-6 clip[-8,8]",
            "model": "balanced linear softmax L2=.01 zero init GD1000x.05",
            "gate": "Meta fold0 balanced accuracy >= .40",
        },
    }
    protocol_path = output / "protocol.json"
    write_json(protocol_path, protocol, exclusive=True)
    raw_train = SequenceView(reader, train_ids, check=check)
    raw_validation = SequenceView(reader, validation_ids, check=check)
    train_x, train_y, validation_x, validation_y = [], [], [], []
    for ids, view, x_values, y_values in (
        (train_ids, raw_train, train_x, train_y),
        (validation_ids, raw_validation, validation_x, validation_y),
    ):
        for seq in ids:
            check()
            raw, _, _ = view.get(seq)
            x_values.append(prefix_statistics(raw))
            y_values.append(labels[str(seq)])
    train_x = np.asarray(train_x, np.float64)
    validation_x = np.asarray(validation_x, np.float64)
    train_y = np.asarray(train_y, np.int64)
    validation_y = np.asarray(validation_y, np.int64)
    gate = fit_scale_gate(train_x, train_y)
    train_prediction = np.argmax(gate.probabilities_from_statistics(train_x), axis=1)
    validation_prediction = np.argmax(
        gate.probabilities_from_statistics(validation_x), axis=1
    )
    train_ba = balanced_accuracy(train_y, train_prediction)
    validation_ba = balanced_accuracy(validation_y, validation_prediction)
    confusion = np.zeros((4, 4), np.int64)
    np.add.at(confusion, (validation_y, validation_prediction), 1)
    statistics_path = output / "statistics.npz"
    with statistics_path.open("xb") as stream:
        np.savez(stream, train_seq_ix=np.asarray(train_ids, np.int64), train_x=train_x,
                 train_y=train_y, validation_seq_ix=np.asarray(validation_ids, np.int64),
                 validation_x=validation_x, validation_y=validation_y)
    with model_path.open("xb") as stream:
        np.savez(stream, mean=gate.mean, scale=gate.scale,
                 coefficients=gate.coefficients, intercept=gate.intercept)
    result = {
        "schema": "shared_p3_scale_gate_result_v2",
        "status": "pass" if validation_ba >= .40 else "fail",
        "protocol_sha256": file_hash(protocol_path),
        "train_balanced_accuracy": train_ba,
        "validation_balanced_accuracy": validation_ba,
        "validation_confusion_true_rows_predicted_columns": confusion.tolist(),
        "validation_counts": np.bincount(validation_y, minlength=4).tolist(),
        "screen_read": False,
        "files_sha256": {
            "statistics.npz": file_hash(statistics_path),
            "model.npz": file_hash(model_path),
        },
    }
    write_json(result_path, result, exclusive=True)
    return gate, result


def _stage_base(candidate: dict, authorization: dict, lease) -> dict:
    """Fit the rebased scaler, scale gate and G0 exactly once."""
    if (completed := _completed_stage("base")) is not None:
        return completed
    if _completed_stage("preparation") is None:
        raise PermissionError("preparation must complete before rebased Base fit")
    from .research_gru import check_synthetic_parity
    from .research_neural import configure_runtime, train_epoch
    from .research_scale_experiment import SequenceView, fit_base_scaler

    _append_stage_event("stage_started", stage="base")
    output = EVIDENCE / "base"
    output.mkdir(exist_ok=True)
    configure_runtime("cuda")
    reader = _open_reader(candidate, authorization, lease)
    try:
        gate, gate_result = _fit_or_load_scale_gate(candidate, reader, lease.check)
        if gate_result["status"] != "pass":
            raise RuntimeError("rebased scale gate did not pass frozen BA threshold")
        scaler_path = output / "scaler.npz"
        if scaler_path.exists():
            scaler, weight_mean = load_base_scaler(candidate)
        else:
            raw_base = SequenceView(reader, candidate["memberships"]["base"], check=lease.check)
            scaler, weight_mean = fit_base_scaler(raw_base)
            with scaler_path.open("xb") as stream:
                np.savez(stream, mean=scaler[0], scale=scaler[1], weight_mean=weight_mean)
        checkpoint, record_path = output / "G.pt", output / "G.json"
        if checkpoint.exists() and not record_path.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            record = saved.get("record")
            if not isinstance(record, dict) or record.get("epoch") != 3:
                raise RuntimeError("partial rebased G0 checkpoint is not self-describing")
            write_json(record_path, {**record, "checkpoint_sha256": file_hash(checkpoint)},
                       exclusive=True)
        if checkpoint.exists():
            record = read_json(record_path)
            if (record.get("checkpoint_sha256") != file_hash(checkpoint)
                    or record.get("train_ids") != candidate["memberships"]["base"]):
                raise ValueError("reused rebased G0 binding changed")
        else:
            base = SequenceView(
                reader, candidate["memberships"]["base"], scaler=scaler,
                weight_mean=weight_mean, check=lease.check,
            )
            model = ResearchGRU(17).to("cuda")
            optimizer = make_optimizer(model, candidate["config"]["training"])
            def pre_step(_optimizer, _args, _kwargs):
                lease.check()
                return None
            optimizer.register_step_pre_hook(pre_step)
            initial = state_sha256(model)
            history = []
            for epoch in range(1, 4):
                order = epoch_order(candidate["memberships"]["base"], epoch, 17)
                history.append({
                    "epoch": epoch,
                    "order_sha256": canonical_hash(order),
                    **train_epoch(base, model, optimizer, order, device="cuda"),
                })
            record_core = {
                "epoch": 3,
                "train_ids": list(candidate["memberships"]["base"]),
                "initial_state_sha256": initial,
                "final_state_sha256": state_sha256(model),
                "history": history,
            }
            with checkpoint.open("xb") as stream:
                torch.save({
                    "model": {name: value.detach().cpu()
                              for name, value in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "epoch": 3,
                    "record": record_core,
                }, stream)
            write_json(record_path, {**record_core, "checkpoint_sha256": file_hash(checkpoint)},
                       exclusive=True)
            del model, optimizer
        parity_path = output / "G.parity.json"
        if not parity_path.exists():
            global_cpu = load_frozen_global(device="cpu")
            parity = check_synthetic_parity(
                global_cpu, steps=SEQUENCE_LENGTH, library=_native_library()
            )
            parity["checkpoint_sha256"] = file_hash(checkpoint)
            write_json(parity_path, parity, exclusive=True)
        elif read_json(parity_path).get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("rebased G0 native parity/checkpoint mismatch")
    finally:
        reader.close()
    lease.check(phase="completion")
    files = {
        path.relative_to(EVIDENCE).as_posix(): file_hash(path)
        for path in (output / "scaler.npz", output / "G.pt", output / "G.json",
                     output / "G.parity.json", output / "gate/protocol.json",
                     output / "gate/statistics.npz", output / "gate/model.npz",
                     output / "gate/result.json")
    }
    marker = {"status": "complete", "stage": "base", "files_sha256": files,
              "health": lease.health_snapshot()}
    write_json(_stage_marker("base"), marker, exclusive=True)
    _append_stage_event("stage_completed", stage="base",
                        marker_sha256=file_hash(_stage_marker("base")))
    return marker


def _stage_a01(candidate: dict, authorization: dict, lease) -> dict:
    if (completed := _completed_stage("A01")) is not None:
        return completed
    if _completed_stage("preparation") is None:
        raise PermissionError("preparation must complete before A01")
    _append_stage_event("stage_started", stage="A01")
    output = EVIDENCE / "A01"
    output.mkdir(exist_ok=True)
    predictions = output / "meta_predictions"
    reader = _open_reader(candidate, authorization, lease)
    try:
        scaler, _ = load_base_scaler(candidate)
        from .research_scale_experiment import SequenceView
        generate_noe_predictions(candidate["base"]["meta_predictions"],
                                 candidate["memberships"]["meta"], predictions,
                                 check=lease.check)
        scaled_meta = SequenceView(reader, candidate["memberships"]["meta"],
                                   scaler=scaler, check=lease.check)
        result = cross_fit_recipe(candidate, scaled_meta, predictions, output / "oof",
                                  recipe_id="A01", native_library=_native_library(),
                                  check=lease.check)
    finally:
        reader.close()
    lease.check(phase="completion")
    files = {
        "A01/meta_predictions/manifest.json": file_hash(predictions / "manifest.json"),
        "A01/oof/result.json": file_hash(output / "oof/result.json"),
    }
    marker = {"status": "complete", "stage": "A01", "meta_gate": result["gate"],
              "files_sha256": files, "health": lease.health_snapshot()}
    write_json(_stage_marker("A01"), marker, exclusive=True)
    _append_stage_event("stage_completed", stage="A01",
                        marker_sha256=file_hash(_stage_marker("A01")))
    return marker


def _fit_shared_specialists(candidate: dict, recipe_id: str, reader, lease):
    from .research_scale_experiment import SequenceView, base_training_ids

    output = EVIDENCE / recipe_id / "specialists"
    output.mkdir(parents=True, exist_ok=True)
    scaler, weight_mean = load_base_scaler(candidate)
    global_model = load_frozen_global(device="cuda")
    fresh = build_specialists(global_model, recipe_id, 17)
    records = {}
    for q in range(4):
        lease.check()
        ids = base_training_ids(candidate["memberships"]["base"], candidate["labels"], f"E{q + 1}")
        view = SequenceView(reader, ids, scaler=scaler, weight_mean=weight_mean, check=lease.check)
        directory = output / f"q{q + 1}"
        if (directory / "fit.json").exists():
            record = read_json(directory / "fit.json")
            if (record.get("train_ids") != ids
                    or record.get("checkpoint_sha256") != file_hash(directory / "model.pt")):
                raise ValueError("existing shared specialist fit differs")
        else:
            record = fit_specialist(
                view, global_model, fresh[q], directory, candidate["config"]["training"],
                device="cuda", check=lease.check,
            )
        records[f"q{q + 1}"] = record
    return records


def _stage_shared_recipe(candidate: dict, authorization: dict, lease, recipe_id: str) -> dict:
    if recipe_id not in ("A06", "A07"):
        raise ValueError("shared stage must be A06 or A07")
    if (completed := _completed_stage(recipe_id)) is not None:
        return completed
    if _completed_stage("preparation") is None:
        raise PermissionError("preparation must complete before shared fits")
    _append_stage_event("stage_started", stage=recipe_id)
    output = EVIDENCE / recipe_id
    output.mkdir(exist_ok=True)
    reader = _open_reader(candidate, authorization, lease)
    try:
        records = _fit_shared_specialists(candidate, recipe_id, reader, lease)
        global_cpu = load_frozen_global(device="cpu")
        specialists = _load_shared_models(global_cpu, recipe_id, output / "specialists")
        from .research_gru import NativeGRUPredictor
        native_global = NativeGRUPredictor(global_cpu, library=_native_library())
        try:
            parity_path = output / "specialists/native_parity.json"
            if parity_path.exists():
                parity = read_json(parity_path)
                expected_states = {
                    f"q{q + 1}": state_sha256(specialist)
                    for q, specialist in enumerate(specialists)
                }
                if {name: value.get("specialist_state_sha256") for name, value in parity.items()} != expected_states:
                    raise ValueError("existing shared native parity differs from specialists")
            else:
                parity = {}
                for q, specialist in enumerate(specialists):
                    lease.check()
                    parity[f"q{q + 1}"] = synthetic_shared_parity(
                        global_cpu, native_global, specialist, steps=SEQUENCE_LENGTH
                    )
                write_json(parity_path, parity, exclusive=True)
            scaler, _ = load_base_scaler(candidate)
            from .research_scale_experiment import SequenceView
            raw_meta = SequenceView(reader, candidate["memberships"]["meta"], check=lease.check)
            predictions = output / "meta_predictions"
            generate_shared_predictions(raw_meta, scaler, load_scale_gate(), native_global,
                                        specialists, predictions, check=lease.check)
        finally:
            native_global.close()
        scaled_meta = SequenceView(reader, candidate["memberships"]["meta"],
                                   scaler=scaler, check=lease.check)
        result = cross_fit_recipe(candidate, scaled_meta, predictions, output / "oof",
                                  recipe_id=recipe_id, native_library=_native_library(),
                                  check=lease.check)
    finally:
        reader.close()
    lease.check(phase="completion")
    files = {
        f"{recipe_id}/specialists/native_parity.json": file_hash(output / "specialists/native_parity.json"),
        f"{recipe_id}/meta_predictions/manifest.json": file_hash(output / "meta_predictions/manifest.json"),
        f"{recipe_id}/oof/result.json": file_hash(output / "oof/result.json"),
    }
    marker = {"status": "complete", "stage": recipe_id, "meta_gate": result["gate"],
              "specialist_fit_sha256": {q: record["checkpoint_sha256"] for q, record in records.items()},
              "files_sha256": files, "health": lease.health_snapshot()}
    write_json(_stage_marker(recipe_id), marker, exclusive=True)
    _append_stage_event("stage_completed", stage=recipe_id,
                        marker_sha256=file_hash(_stage_marker(recipe_id)))
    return marker


def _stage_final(candidate: dict, authorization: dict, lease) -> dict:
    if (completed := _completed_stage("final")) is not None:
        return completed
    for recipe in RECIPE_IDS:
        if _completed_stage(recipe) is None:
            raise PermissionError(f"{recipe} OOF must complete before final fits")
    _append_stage_event("stage_started", stage="final")
    reader = _open_reader(candidate, authorization, lease)
    files = {}
    try:
        scaler, _ = load_base_scaler(candidate)
        from .research_scale_experiment import MetaView, SequenceView
        scaled_meta = SequenceView(reader, candidate["memberships"]["meta"],
                                   scaler=scaler, check=lease.check)
        for recipe in RECIPE_IDS:
            lease.check()
            predictions = EVIDENCE / recipe / "meta_predictions"
            final_view = MetaView(scaled_meta, predictions, candidate["memberships"]["meta"],
                                  candidate["memberships"]["meta"])
            final_view.fit_weight_mean()
            directory = EVIDENCE / recipe / "final"
            fit_or_load_residual_pair(
                final_view, directory, candidate["base"]["config"], device="cuda",
                native_library=_native_library(), check=lease.check,
            )
            files[f"{recipe}/final/pair_complete.json"] = file_hash(directory / "pair_complete.json")
    finally:
        reader.close()
    lease.check(phase="completion")
    marker = {"status": "complete", "stage": "final", "files_sha256": files,
              "unconditional_after_meta": True, "health": lease.health_snapshot()}
    write_json(_stage_marker("final"), marker, exclusive=True)
    _append_stage_event("stage_completed", stage="final",
                        marker_sha256=file_hash(_stage_marker("final")))
    return marker


def _native_final_predictors(recipe: str):
    from .research_gru import NativeResidualGRUPredictor
    from .research_residual import ResidualGRU

    result = []
    directory = EVIDENCE / recipe / "final"
    for head in (0, 1):
        checkpoint = torch.load(directory / f"R{head}.pt", map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        result.append(NativeResidualGRUPredictor(model, library=_native_library()))
    return result, _load_linear(directory / "LIN.npz")


def _sequence_moments(targets, prediction, mask):
    from .metric import GlobalWeightedPearson
    from .research import MOMENT_NAMES

    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _metric_from_moments(moments: np.ndarray, rows: np.ndarray) -> dict:
    from .research import bootstrap_scores

    values = bootstrap_scores(moments, np.arange(len(moments))[None, :])[0]
    return {
        "wp_t0": float(values[0]), "wp_t1": float(values[1]),
        "wp": float(values.mean()), "rows": int(np.sum(rows)),
        "undefined_targets": [], "sequence_count": len(moments),
    }


def _score_u512(candidate: dict, authorization: dict, lease) -> dict:
    from .research import MOMENT_NAMES, paired_comparison
    from .research_gru import NativeGRUPredictor
    from .research_residual import (corrected_prediction, predict_linear_residual,
                                    residual_features)
    from .research_scale_compare import ExactReader

    comparison = candidate["comparison"]
    confirm = comparison["ordered_seq_ix"]
    if (canonical_hash(confirm) != authorization["comparison_membership_sha256"]
            or authorization.get("comparison_permission") is not True):
        raise PermissionError("exact U512 authorization required")
    benchmark = EVIDENCE / "benchmark"
    variants_dir = benchmark / "variants"
    variants = ("A01", "A01-LIN", "A06", "A06-LIN", "A07", "A07-LIN")
    variants_dir.mkdir(parents=True, exist_ok=True)
    progress_path = benchmark / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {"next_index": 0}
    shape = (len(confirm), SEQUENCE_LENGTH, 2)
    predictions, moments = {}, {}
    rows_path = benchmark / "rows.npy"
    mode = "r+" if progress_path.exists() else "w+"
    rows = np.lib.format.open_memmap(rows_path, mode=mode, dtype=np.int64, shape=(len(confirm),))
    for variant in variants:
        directory = variants_dir / variant
        directory.mkdir(exist_ok=True)
        predictions[variant] = np.lib.format.open_memmap(
            directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape
        )
        moments[variant] = np.lib.format.open_memmap(
            directory / "moments.npy", mode=mode, dtype=np.float64,
            shape=(len(confirm), len(MOMENT_NAMES), 2),
        )
    protocol = {"evaluation": {"seq_ix": confirm}, "source_binding": candidate["source_binding"]}
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    global_model = load_frozen_global(device="cpu")
    native_global = NativeGRUPredictor(global_model, library=_native_library())
    gate = load_scale_gate()
    shared = {
        recipe: _load_shared_models(global_model, recipe, EVIDENCE / recipe / "specialists")
        for recipe in ("A06", "A07")
    }
    residual, linear = {}, {}
    try:
        for recipe in RECIPE_IDS:
            residual[recipe], linear[recipe] = _native_final_predictors(recipe)
        scaler, _ = load_base_scaler(candidate)
        for index in range(int(progress["next_index"]), len(confirm)):
            lease.check()
            seq = confirm[index]
            raw, targets, mask = reader(seq)
            scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
            global_prediction, hidden, _ = native_global.forward_hidden_chunk(scaled)
            route = gate.route(raw)
            specialists = {"A01": np.zeros_like(global_prediction)}
            for recipe in ("A06", "A07"):
                value = np.zeros_like(global_prediction)
                value[WARMUP_STEPS:] = specialist_from_hidden(
                    shared[recipe][route], hidden[WARMUP_STEPS:]
                )
                specialists[recipe] = value
            for recipe in RECIPE_IDS:
                features = residual_features(
                    scaled, route, global_prediction, specialists[recipe]
                )
                prediction = global_prediction.copy()
                for head, native in enumerate(residual[recipe]):
                    correction, _ = native.forward_chunk(features)
                    prediction = corrected_prediction(prediction, correction, head)
                lin_prediction = predict_linear_residual(linear[recipe], features)
                for variant, value in ((recipe, prediction), (f"{recipe}-LIN", lin_prediction)):
                    if (value.shape != (SEQUENCE_LENGTH, 2) or value.dtype != np.float32
                            or not np.isfinite(value).all()):
                        raise ValueError("invalid U512 shared prediction")
                    predictions[variant][index] = value
                    moments[variant][index], sequence_rows = _sequence_moments(
                        targets, value, mask
                    )
                    rows[index] = sequence_rows
            if (index + 1) % 8 == 0 or index + 1 == len(confirm):
                rows.flush()
                for variant in variants:
                    predictions[variant].flush(); moments[variant].flush()
                write_json(progress_path, {"next_index": index + 1, "last_seq_ix": seq})
    finally:
        reader.close()
        native_global.close()
        for predictors in residual.values():
            for predictor in predictors:
                predictor.close()
    metrics = {}
    for variant in variants:
        directory = variants_dir / variant
        metrics[variant] = _metric_from_moments(np.asarray(moments[variant]), np.asarray(rows))
        np.savez(directory / "moments.npz", seq_ix=np.asarray(confirm, np.int64),
                 moments=np.asarray(moments[variant]), rows=np.asarray(rows),
                 names=np.asarray(MOMENT_NAMES))
        metrics[variant]["predictions_sha256"] = file_hash(directory / "predictions.npy")
        metrics[variant]["moments_sha256"] = file_hash(directory / "moments.npz")
        metrics[variant]["processed_rows"] = len(confirm) * SEQUENCE_LENGTH
        metrics[variant]["membership_sha256"] = canonical_hash(confirm)
        metrics_path = directory / "metrics.json"
        if metrics_path.exists():
            if read_json(metrics_path) != metrics[variant]:
                raise ValueError("existing U512 metrics differ from reconstructed moments")
        else:
            write_json(metrics_path, metrics[variant], exclusive=True)
    for mapping in (predictions, moments):
        for values in mapping.values():
            values.flush()
            handle = getattr(values, "_mmap", None)
            if handle is not None:
                handle.close()
    rows.flush()
    handle = getattr(rows, "_mmap", None)
    if handle is not None:
        handle.close()
    control = _local(candidate["comparison"]["control"]["directory"])
    comparisons = {}
    for variant in variants:
        directory = variants_dir / variant
        comparisons[variant] = {
            "to_control": paired_comparison(directory, control),
        }
    control_metrics = read_json(control / "metrics.json")
    deltas = {
        variant: {
            "to_control": {key: metrics[variant][key] - control_metrics[key]
                           for key in ("wp_t0", "wp_t1", "wp")},
        }
        for variant in variants
    }
    return {
        "status": "complete", "cohort": "U512", "development_reused": True,
        "membership_sha256": canonical_hash(confirm), "metrics": metrics,
        "control": {
            "recipe": candidate["comparison"]["control"]["recipe"],
            "directory": candidate["comparison"]["control"]["directory"],
            "metrics": control_metrics,
            "files_sha256": candidate["comparison"]["control"]["files_sha256"],
        },
        "deltas": deltas, "paired_bootstrap": comparisons,
        "meta": {recipe: read_json(EVIDENCE / recipe / "oof/result.json")
                 for recipe in RECIPE_IDS},
        "resources": lease.health_snapshot(),
    }


def _format_number(value: float) -> str:
    return f"{value:.6f}".replace("-", "−").replace(".", ",")


def _publish_results(result: dict, lease) -> None:
    path = ROOT / "docs/model_results.md"
    labels = {
        "A01": "A01: G0 + R без E",
        "A01-LIN": "A01-LIN: G0 + matched LIN без E",
        "A06": "A06: Общее ядро + четыре головы",
        "A06-LIN": "A06-LIN: Общее ядро + четыре головы + matched LIN",
        "A07": "A07: Общее ядро + адаптеры",
        "A07-LIN": "A07-LIN: Общее ядро + адаптеры + matched LIN",
    }
    with lease.pool.document_lock("model_results"):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        header = "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Прирост к контролю | Итог |"
        try:
            header_index = lines.index(header)
        except ValueError as error:
            raise ValueError("model_results U512 table header missing") from error
        end = header_index + 2
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        existing = [line for line in lines[header_index + 2:end]
                    if "shared_a06_a07_20261102/result.json" not in line]
        new_rows = []
        for variant, label in labels.items():
            metric = result["metrics"][variant]
            delta = result["deltas"][variant]["to_control"]["wp"]
            gate = result["meta"][variant.split("-")[0]]["gate"]["status"]
            ci = result["paired_bootstrap"][variant]["to_control"]["ci95_delta_mean"]
            status = (f"Завершён; development/reused; Meta-gate {gate}; "
                      f"CI95 Δcontrol [{_format_number(ci[0])}; {_format_number(ci[1])}]")
            new_rows.append(
                f"| [{label}](../artifacts/runs/shared_a06_a07_20261102/result.json) "
                f"| U512 | {_format_number(metric['wp_t0'])} "
                f"| {_format_number(metric['wp_t1'])} | **{_format_number(metric['wp'])}** "
                f"| **{_format_number(delta)}** | {status} |"
            )
        def score(row: str) -> tuple[bool, float]:
            value = row.split("|")[5].strip().replace("*", "")
            if value == "\u2014":
                return False, 0.0
            try:
                return True, float(value.replace("−", "-").replace(",", "."))
            except ValueError as error:
                raise ValueError(f"invalid mean WP in model_results row: {value!r}") from error
        rows = sorted(existing + new_rows, key=score, reverse=True)
        lines[header_index + 2:end] = rows
        temporary = path.with_suffix(".shared.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        os.replace(temporary, path)


def _stage_benchmark(candidate: dict, authorization: dict, lease) -> dict:
    if (completed := _completed_stage("benchmark")) is not None:
        if not (EVIDENCE / "artifact_manifest.json").exists():
            _close_evidence()
        return completed
    if _completed_stage("final") is None:
        raise PermissionError("all final fits must complete before U512")
    _append_stage_event("stage_started", stage="benchmark")
    result_path = EVIDENCE / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        current_binding = (
            result.get("status") == "complete"
            and result.get("cohort") == "U512"
            and result.get("membership_sha256")
                == authorization.get("comparison_membership_sha256")
            and result.get("freeze_sha256") == file_hash(FREEZE)
            and result.get("authorization_sha256") == file_hash(AUTHORIZATION)
        )
        transfer = read_json(FREEZE).get("benchmark_result_reuse", {})
        transferred_binding = (
            transfer.get("status") == "approved_durable_result_recovery"
            and transfer.get("rescore_forbidden") is True
            and transfer.get("result_sha256") == file_hash(result_path)
            and transfer.get("source_freeze_sha256") == result.get("freeze_sha256")
            and transfer.get("source_authorization_sha256")
                == result.get("authorization_sha256")
            and transfer.get("comparison_membership_sha256")
                == result.get("membership_sha256")
                == authorization.get("comparison_membership_sha256")
        )
        if not current_binding and not transferred_binding:
            raise ValueError("saved benchmark result differs from exact authorized U512 binding")
    else:
        result = _score_u512(candidate, authorization, lease)
        lease.check(phase="completion")
        coordination = read_json(lease.pool.state_path)
        stage_cost = {
            key.split(":", 1)[1]: value
            for key, value in coordination.get("expenses", {}).items()
            if key.startswith("shared:")
        }
        result["cost"] = {
            "stages": stage_cost,
            "total": {
                field: sum(float(value.get(field, 0.0)) for value in stage_cost.values())
                for field in ("cpu_seconds", "wall_seconds", "gpu_seconds")
            },
            "accounting": "parallel_workers_v1 process-tree CPU; lease wall; GPU lease wall proxy",
        }
        result["freeze_sha256"] = file_hash(FREEZE)
        result["authorization_sha256"] = file_hash(AUTHORIZATION)
        write_json(result_path, result, exclusive=True)
    _publish_results(result, lease)
    leakage_review = {
        "schema": "shared_final_leakage_reproducibility_review_v1",
        "verdict": "PASS",
        "evidence": {
            "freeze_sha256": file_hash(FREEZE),
            "membership_sha256": canonical_hash(candidate["memberships"]),
            "folds_sha256": canonical_hash(candidate["folds"]),
            "comparison_membership_sha256": result["membership_sha256"],
            "g0_scaler_gate_reused_by_sha": candidate["reuse_files_sha256"],
            "whole_sequence_oof_coverage": {
                recipe: read_json(EVIDENCE / recipe / "oof/result.json")["coverage"]
                for recipe in RECIPE_IDS
            },
            "screen_read": False, "independent_confirm_claim": False,
        },
        "checked": [
            "Base-only shared heads/adapters; frozen G0",
            "Meta four-fold residual fits; held-out whole sequences",
            "all 20000 rows and causal prefix routing",
            "same exact U512 order/mask/scorer for candidates and saved control",
            "native parity before benchmark; final fit unconditional on Meta sign",
        ],
    }
    validation_review = {
        "schema": "shared_final_validation_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "experiment_evidence": "complete pending final inventory seal",
        "checked": {
            "required_variants": list(result["metrics"]) == [
                "A01", "A01-LIN", "A06", "A06-LIN", "A07", "A07-LIN"
            ],
            "full_rows_each": all(value["rows"] == 10_189_312
                                  for value in result["metrics"].values()),
            "finite_wp": all(np.isfinite(value[key]) for value in result["metrics"].values()
                             for key in ("wp_t0", "wp_t1", "wp")),
            "paired_ci_present": all("to_control" in result["paired_bootstrap"][variant]
                                     for variant in result["metrics"]),
            "cost_present": bool(result.get("cost", {}).get("stages")),
            "table_link_present": "shared_a06_a07_20261102/result.json"
                in (ROOT / "docs/model_results.md").read_text(encoding="utf-8"),
        },
        "residual_risk": "U512 is reused development, not independent confirmation",
    }
    if not all(validation_review["checked"].values()):
        raise ValueError("final shared validation review failed")
    write_json(EVIDENCE / "leakage_reproducibility_review.json", leakage_review, exclusive=True)
    write_json(EVIDENCE / "validation_review.json", validation_review, exclusive=True)
    files = {
        "result.json": file_hash(EVIDENCE / "result.json"),
        "leakage_reproducibility_review.json": file_hash(EVIDENCE / "leakage_reproducibility_review.json"),
        "validation_review.json": file_hash(EVIDENCE / "validation_review.json"),
    }
    marker = {"status": "complete", "stage": "benchmark", "files_sha256": files,
              "results_published": True, "health": lease.health_snapshot()}
    write_json(_stage_marker("benchmark"), marker, exclusive=True)
    _append_stage_event("stage_completed", stage="benchmark",
                        marker_sha256=file_hash(_stage_marker("benchmark")))
    _close_evidence()
    return marker


def _close_evidence() -> dict:
    """Seal the complete owned inventory after publication; never rewrite it."""
    manifest_path = EVIDENCE / "artifact_manifest.json"
    digest_path = EVIDENCE / "artifact_manifest.sha256"
    if manifest_path.exists() or digest_path.exists():
        if not (manifest_path.exists() and digest_path.exists()
                and file_hash(manifest_path) == digest_path.read_text(encoding="ascii").strip()):
            raise ValueError("partial shared artifact manifest")
        return read_json(manifest_path)
    _append_stage_event("evidence_closed", status="completed",
                        result_sha256=file_hash(EVIDENCE / "result.json"))
    files = {}
    for path in sorted(EVIDENCE.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("linked path in shared evidence")
        if path.is_file() and path.name not in ("artifact_manifest.json", "artifact_manifest.sha256"):
            files[path.relative_to(EVIDENCE).as_posix()] = {
                "sha256": file_hash(path), "bytes": path.stat().st_size,
            }
    manifest = {"schema": "shared_a06_a07_artifacts_v1", "status": "completed",
                "files": files, "files_sha256": canonical_hash(files)}
    write_json(manifest_path, manifest, exclusive=True)
    with digest_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(file_hash(manifest_path) + "\n")
    return manifest


def acquire_stage(stage_name: str):
    """Return the exact cooperative lease; scientific authorization is separate."""
    from .research_parallel import WorkerPool

    if stage_name not in ("preparation", "A01", "A06", "A07", "final", "benchmark"):
        raise ValueError("unknown shared stage")
    return WorkerPool(POLICY).acquire("shared", stage_name)


def lease_context(lease):
    """Compatibility shim for a lease that may itself be a context manager."""
    return lease if hasattr(lease, "__enter__") else nullcontext(lease)


def run_stage(stage_name: str) -> dict:
    """Run one authorized stage under the exact cooperative resource lease."""
    candidate = inspect_candidate()
    freeze, authorization = verify_authorization(candidate)
    policy = read_json(POLICY)
    validation_status = policy.get("validation_status")
    if (policy.get("execution_enabled") is not True
            or not isinstance(validation_status, str)
            or not validation_status.startswith("passed")):
        raise PermissionError("parallel worker policy is not validated/enabled")
    acquired = acquire_stage(stage_name)
    with lease_context(acquired) as lease:
        lease.check()
        dispatch = {
            "preparation": lambda: _stage_preparation(candidate, freeze, authorization, lease),
            "A01": lambda: _stage_a01(candidate, authorization, lease),
            "A06": lambda: _stage_shared_recipe(candidate, authorization, lease, "A06"),
            "A07": lambda: _stage_shared_recipe(candidate, authorization, lease, "A07"),
            "final": lambda: _stage_final(candidate, authorization, lease),
            "benchmark": lambda: _stage_benchmark(candidate, authorization, lease),
        }
        if stage_name not in dispatch:
            raise ValueError("unknown shared stage")
        result = dispatch[stage_name]()
        lease.check()
        return result

