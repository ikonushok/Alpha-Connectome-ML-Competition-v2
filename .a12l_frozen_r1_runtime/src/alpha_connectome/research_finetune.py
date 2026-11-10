"""A02 G0-initialized fine-tuning with fail-closed resource handoff.

Metadata inspection, scientific freeze and synthetic validation never open the
external dataset.  A real fit additionally requires an exact coordinator-issued
``experiment_finetune_v1.admission.json``; this module deliberately does not
create a competing resource pool beside the live A03/v1 pools.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import tomllib

import numpy as np
import torch

from .data import SEQUENCE_LENGTH
from .research import canonical_hash, file_hash, utc_now, write_json
from .research_gru import ResearchGRU
from .research_neural import epoch_order, make_optimizer, state_sha256, train_epoch


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_finetune_v1.toml"
PREVIOUS_FREEZE = ROOT / "configs/experiment_finetune_v1.r26.freeze.json"
PREVIOUS_AUTHORIZATION = ROOT / "configs/experiment_finetune_v1.r26.authorization.json"
FREEZE = ROOT / "configs/experiment_finetune_v1.r27.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_finetune_v1.r27.authorization.json"
ADMISSION = ROOT / "configs/experiment_finetune_v1.admission.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_finetune_v1.r27.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_finetune_v1.r27.validation_review.json"
EVIDENCE = ROOT / "artifacts/runs/finetune_a02_20261102"
BASE_ROLES = ("E1", "E2", "E3", "E4")
REJECTED_BASE_ROLES = ("G+",)
VARIANTS = ("A02-FT",)


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(value: str | Path) -> Path:
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("A02 binding leaves repository")
    return path


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def _payload(document: dict, field: str) -> str:
    value = dict(document)
    expected = value.pop(field)
    if canonical_hash(value) != expected:
        raise ValueError(f"invalid canonical payload SHA: {field}")
    return expected


def _validate_recipe(config: dict) -> None:
    experiment = config.get("experiment", {})
    recipe = config.get("finetune", {})
    reuse = config.get("reuse", {})
    if (experiment.get("id") != "finetune_a02_ft_only_v1"
            or tuple(experiment.get("variants", ())) != VARIANTS
            or experiment.get("seed") != 17):
        raise ValueError("unsupported A02 experiment identity")
    if (reuse.get("native_gru_library")
            != "artifacts/runs/native_gru_v2_20261103/native_gru_v2.dll"
            or reuse.get("native_gru_build")
            != "artifacts/runs/native_gru_v2_20261103/native_gru_v2.build.json"):
        raise ValueError("A02 R32 native binding changed")
    required = {
        "models": list(BASE_ROLES), "epochs": 3, "seed": 17,
        "dtype": "float32", "batch_sequences": 8, "chunk_steps": 256,
        "optimizer": "AdamW", "learning_rate": .001,
        "betas": [.9, .999], "epsilon": 1e-8,
        "weight_decay_ndim_ge_2": .0001, "weight_decay_bias": 0.,
        "amsgrad": False, "foreach": False, "fused": False,
        "scheduler": "none", "gradient_clip": 1.,
        "fresh_optimizer": True,
    }
    if any(recipe.get(key) != value for key, value in required.items()):
        raise ValueError("A02 fine-tune recipe changed")
    coverage = config.get("coverage", {})
    if (coverage.get("base_fits") != 4
            or coverage.get("residual_oof_fits") != 8
            or coverage.get("residual_final_fits") != 2
            or tuple(coverage.get("residual_variants", ())) != VARIANTS
            or coverage.get("negative_meta_skips_final_or_u512") is not False
            or coverage.get("main_candidate_global") != "immutable G0"
            or coverage.get("publication_prediction") != "R"
            or coverage.get("publication_rows") != [
                "A02-FT-only: G0 + fine-tune специалистов + R"]):
        raise ValueError("A02 result coverage changed")
    amendment = config.get("amendment", {})
    if (amendment.get("kind") != "append_only_ft_only_after_gplus_parity_rejection"
            or amendment.get("user_approved") is not True
            or amendment.get("preserve_base_roles") != list(BASE_ROLES)
            or amendment.get("rejected_role") != "G+"
            or amendment.get("rejected_checkpoint_sha256")
            != "54f753383c7c18bb3fb2471071e25f4ba06d6357bf99194f58da0f9cd2a97c54"
            or amendment.get("rejected_fit_sha256")
            != "696bac74b85bd019568946ed9100dee6643a475332251e1b4d69c49029d355d6"):
        raise ValueError("A02 FT-only amendment changed")
    comparison = config.get("comparison", {})
    if (comparison.get("membership_sha256")
            != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or comparison.get("sequence_count") != 512
            or comparison.get("scored_rows") != 10_189_312
            or comparison.get("control_mean") != 0.41323955166275517):
        raise ValueError("A02 U512 comparison binding changed")
    resources = config.get("resources", {})
    required_resources = {
        "worker_id": "finetune_a02", "cpu_threads": 4,
        "max_worker_ram_bytes": 6 * 1024**3,
        "max_worker_vram_bytes": 4 * 1024**3,
        "max_worker_disk_bytes": 12 * 1024**3,
        "max_workers": 3, "max_cpu_threads": 16,
        "max_actual_worker_ram_bytes": 40 * 1024**3,
        "max_device_used_vram_bytes": 12 * 1024**3,
        "max_owned_disk_bytes": 96 * 1024**3,
        "minimum_available_ram_bytes": 8 * 1024**3,
        "minimum_free_vram_bytes": 2 * 1024**3,
        "minimum_free_disk_bytes": 32 * 1024**3,
        "one_fit_per_process": True, "timeouts_enabled": False,
        "health_freshness_seconds": 15,
        "v1_admission_lock": "artifacts/coordination/parallel_workers_v1/admission.lock",
        "v2_admission_lock": "artifacts/coordination/parallel_queue_v2/admission.lock",
        "reservation_directory": "artifacts/coordination/finetune_a02",
    }
    if any(resources.get(key) != value for key, value in required_resources.items()):
        raise ValueError("A02 resource envelope changed")
    execution = config.get("execution", {})
    if (execution.get("run_permission") is not True
            or execution.get("data_access_permission") is not True
            or execution.get("u512_permission") is not True
            or execution.get("resource_admission_required") is not True
            or any(execution.get(key) is not False for key in
                   ("screen_permission", "independent_confirm_permission",
                    "submission_permission"))):
        raise ValueError("A02 execution scope changed")


def _scientific_paths() -> list[Path]:
    config = _config()
    return [
        CONFIG, Path(__file__), ROOT / "scripts/prepare_finetune.py",
        ROOT / "tests/test_research_finetune.py", ROOT / "docs/data_contract.md",
        ROOT / "docs/model_results.md",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research_finetune_resources.py",
        ROOT / "scripts/supervise_finetune.py",
        ROOT / "tests/test_research_finetune_resources.py",
        ROOT / "configs/experiment_finetune_resources_v1.json",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        _local(config["reuse"]["split"]), _local(config["reuse"]["folds"]),
        _local(config["reuse"]["global_checkpoint"]),
        _local(config["reuse"]["global_metadata"]),
        _local(config["reuse"]["base_scaler"]),
        _local(config["reuse"]["gate_model"]),
        _local(config["reuse"]["scale_labels"]),
        _local(config["reuse"]["native_gru_library"]),
        _local(config["reuse"]["native_gru_build"]),
        _local(config["comparison"]["config"]),
        ROOT / "artifacts/runs/universal_compare_u512_20261102/p3/C0-LGB-S17/metrics.json",
        ROOT / "artifacts/runs/universal_compare_u512_20261102/p3/C0-LGB-S17/moments.npz",
        ROOT / "artifacts/runs/universal_compare_u512_20261102/p3/C0-LGB-S17/predictions.npy",
        _local(config["resources"]["source_queue_policy"]),
    ]


def inspect_protocol() -> dict:
    """Inspect exact repository metadata only; never open train.parquet."""
    config = _config()
    _validate_recipe(config)
    split = _json(_local(config["reuse"]["split"]))
    folds = _json(_local(config["reuse"]["folds"]))
    u512 = _json(_local(config["comparison"]["config"]))
    _payload(split, "payload_sha256")
    _payload(folds, "payload_sha256")
    _payload(u512, "payload_sha256")
    memberships = split.get("memberships", {})
    ordered_folds = folds.get("folds", {})
    fold_lists = [ordered_folds.get(str(index)) for index in range(4)]
    if ([len(memberships.get(name, ())) for name in ("base", "meta", "screen")]
            != [6144, 2048, 256]
            or any(not isinstance(part, list) or len(part) != 512 for part in fold_lists)
            or set(sum(fold_lists, [])) != set(memberships["meta"])
            or len(set(sum(fold_lists, []))) != 2048):
        raise ValueError("A02 exact 5+2 memberships/folds changed")
    if (split.get("membership_sha256") != config["reuse"]["membership_sha256"]
            or folds.get("folds_sha256") != config["reuse"]["folds_sha256"]
            or folds.get("split_membership_sha256") != split["membership_sha256"]):
        raise ValueError("A02 membership SHA binding changed")
    all_training = set(memberships["base"] + memberships["meta"] + memberships["screen"])
    evaluation = list(u512.get("ordered_seq_ix", ()))
    if (len(evaluation) != 512 or len(set(evaluation)) != 512
            or all_training.intersection(evaluation)
            or u512.get("membership_sha256") != config["comparison"]["membership_sha256"]):
        raise ValueError("A02 training ancestors are not disjoint from exact U512")
    labels = _json(_local(config["reuse"]["scale_labels"]))
    label_map = labels.get("labels", {})
    base_classes = [int(label_map[str(seq)]) for seq in memberships["base"]]
    if any(value not in range(4) for value in base_classes):
        raise ValueError("invalid frozen Base scale labels")
    checkpoint = _local(config["reuse"]["global_checkpoint"])
    metadata = _json(_local(config["reuse"]["global_metadata"]))
    if (metadata.get("checkpoint_sha256") != file_hash(checkpoint)
            or not isinstance(metadata.get("parity", {}).get("parameter_sha256"), str)):
        raise ValueError("G0 checkpoint differs from completed A00 metadata")
    manifest = _json(_local(config["reuse"]["base_meta_evidence"]) / "artifact_manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("A00 evidence is not completed")
    paths = _scientific_paths()
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("A02 scientific source inventory is incomplete")
    return {
        "config": config, "memberships": memberships, "folds": fold_lists,
        "u512": u512, "base_class_counts": [base_classes.count(i) for i in range(4)],
        "g0": {"checkpoint_sha256": file_hash(checkpoint),
               "metadata_sha256": file_hash(_local(config["reuse"]["global_metadata"])),
               "parameter_sha256": metadata["parity"]["parameter_sha256"]},
        "scientific_files_sha256": {
            path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths
        },
        "data_opened": False, "run_permission": False,
    }


def training_plan() -> dict:
    inspected = inspect_protocol()
    base = [{"stage": "base", "role": role,
             "train_sequences": (len(inspected["memberships"]["base"])
                                 if role == "G+" else
                                 inspected["base_class_counts"][int(role[1]) - 1])}
            for role in BASE_ROLES]
    oof = [{"stage": "oof", "fold": fold, "variant": variant, "head": head}
           for fold in range(4) for variant in VARIANTS for head in (0, 1)]
    final = [{"stage": "final", "variant": variant, "head": head}
             for variant in VARIANTS for head in (0, 1)]
    return {"base": base, "oof": oof, "final": final,
            "lin": list(VARIANTS), "native": [*BASE_ROLES, *VARIANTS],
            "u512": list(VARIANTS), "fit_count": len(base) + len(oof) + len(final),
            "negative_meta_does_not_prune": True, "data_opened": False}


def _run_synthetic_validation() -> tuple[str, str]:
    command = [str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest",
               "tests/test_research_neural.py::test_stable_gradient_clip_handles_finite_float32_norm_overflow",
               "tests/test_research_neural.py::test_stable_gradient_clip_remains_fail_closed_for_nonfinite_gradient",
               "tests/test_research_neural.py::test_scaled_gradient_clip_matches_original_unscaled_clipping",
               "tests/test_research_neural.py::test_train_epoch_retries_nonfinite_backward_with_power_of_two_scale",
               "tests/test_research_neural.py::test_full_sequence_batching_warmup_last32_reset_and_detach",
               "tests/test_research_finetune.py::test_inspect_binds_original_split_g0_and_exact_u512_without_data",
               "tests/test_research_finetune.py::test_plan_is_predeclared_and_negative_meta_cannot_prune",
               "tests/test_research_finetune.py::test_finetune_starts_from_exact_g0_with_fresh_optimizer",
               "tests/test_research_finetune.py::test_synthetic_finetune_uses_existing_trainer_and_updates_fresh_optimizer",
               "tests/test_research_finetune.py::test_epoch_order_restarts_at_one_two_three_and_is_deterministic",
               "tests/test_research_finetune.py::test_specialist_memberships_are_ordered_base_partitions",
               "tests/test_research_finetune.py::test_completed_fit_marker_detects_failure_injection",
               "tests/test_research_finetune.py::test_checkpoint_record_is_self_describing_contract",
               "-q", "--basetemp",
               ".pytest_tmp_a02_freeze"]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                               check=False)
    output = (completed.stdout + completed.stderr).strip()
    if completed.returncode:
        raise RuntimeError(f"A02 synthetic validation failed ({completed.returncode}): {output}")
    return " ".join(command), output


def freeze() -> dict:
    """Freeze exact lists/SHA and reviews; no data or experiment evidence is opened."""
    for path in (FREEZE, LEAKAGE_REVIEW, VALIDATION_REVIEW):
        if path.exists():
            raise FileExistsError(path)
    inspected = inspect_protocol()
    command, output = _run_synthetic_validation()
    leakage = {
        "schema": "finetune_a02_leakage_review_v1", "verdict": "PASS_WITH_RISKS",
        "checks": {
            "original_5plus2_membership_and_folds_bound": True,
            "split_p3_forbidden": True, "base_meta_screen_u512_overlap": 0,
            "g0_checkpoint_bound_by_sha": True, "fresh_optimizer_required": True,
            "candidate_global_remains_g0": True,
            "gplus_is_rejected_and_not_consumed": True,
            "whole_sequence_folds": True, "predicted_route_contract_bound": True,
            "u512_exact_order_and_control_bound": True,
            "stable_clip_changes_only_l2_reduction_dtype": True,
            "backward_retry_uses_fixed_power_of_two_scales": True,
            "backward_retry_restores_unscaled_gradient_and_norm": True,
            "backward_retry_exhaustion_and_underflow_fail_closed": True,
            "gradient_clip_max_norm_loss_lr_seed_epochs_unchanged": True,
            "e1_e2_e3_e4_preserved_by_sha_without_refit": True,
            "gplus_parity_rejection_bound_and_excluded": True,
            "only_a02_ft_variant_remains_active": True,
            "replacement_native_library_has_r32_abi_and_is_bound_by_sha": True,
            "first_oof_checkpoint_and_fit_are_preserved_without_refit": True,
            "publisher_binds_canonical_eight_column_results_table": True,
            "prestart_resource_headroom_remains_hard": True,
            "live_aggregate_resource_values_are_telemetry_not_kill_switch": True,
            "ownership_freshness_a03_absence_and_own_job_ram_remain_hard": True,
        },
        "missing_evidence": ["A02-FT Meta predictions",
                             "remaining OOF/final fits and metrics", "remaining native parity",
                             "U512 result"],
    }
    validation = {
        "schema": "finetune_a02_validation_review_v1", "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L1 targeted synthetic numerical and A02 binding contracts",
        "command": command, "result": output,
        "prior_numerical_validation": "E4 real fit recovered one backward step at 2^-16 and passed native parity",
        "native_r32_validation": "the saved first OOF checkpoint passes the replacement DLL at 20000 steps with output max abs error 1.1920928955078125e-06",
        "real_fit_under_this_revision": False,
        "preserved_real_fit": "E1, E2, E3 and E4 are retained by exact SHA; no refit",
        "missing_evidence": ["resource admission for r27/resource-r25/transfer-r13",
                             "A02-FT Meta generation", "remaining fits/native parity",
                             "U512 scoring"],
    }
    write_json(LEAKAGE_REVIEW, leakage, exclusive=True)
    write_json(VALIDATION_REVIEW, validation, exclusive=True)
    payload = {
        "schema": "finetune_a02_freeze_v1", "status": "frozen",
        "created_utc": utc_now(), "experiment": "A02",
        "recipe_snapshot": inspected["config"], "recipe_sha256": file_hash(CONFIG),
        "membership_sha256": inspected["config"]["reuse"]["membership_sha256"],
        "folds_sha256": inspected["config"]["reuse"]["folds_sha256"],
        "ordered_base": inspected["memberships"]["base"],
        "ordered_meta": inspected["memberships"]["meta"],
        "ordered_screen": inspected["memberships"]["screen"],
        "ordered_folds": inspected["folds"],
        "ordered_u512": inspected["u512"]["ordered_seq_ix"],
        "u512_membership_sha256": inspected["u512"]["membership_sha256"],
        "training_ancestor_u512_overlap": 0,
        "g0": inspected["g0"], "coverage": training_plan(),
        "numerical_correction": {
            "diagnosis": "all gradient elements finite; float32 L2 reduction overflowed",
            "diagnostic_log": "artifacts/coordination/finetune_a02/e2_gradient_diagnostic_r3.log",
            "diagnostic_log_sha256": "7d64ff23663164089711d1814116140add66994a494b0e6bb7b9fd960c24104a",
            "observed_float64_global_l2": 1.5516486230337346e24,
            "implementation": "float64 L2 norm reduction only; gradients and AdamW remain float32",
            "unchanged": ["max_norm=1.0", "loss", "learning_rate", "optimizer", "seed",
                          "epochs", "split", "memberships", "U512 binding"],
            "runtime_callers": [
                "research_neural.train_epoch",
                "research_residual.train_residual_epoch",
                "research_residual.train_linear_residual_epoch",
            ],
            "nonfinite_policy": "fail closed",
        },
        "backward_stabilization": {
            "diagnosis": "E4 epoch3 recurrent backward produced all-NaN gradients while head gradients remained finite",
            "diagnostic_log": "artifacts/coordination/finetune_a02/e4_nonfinite_diagnostic_r1.log",
            "diagnostic_log_sha256": "93f7a39298f6a62b897b7689cef136aeb24b3ec88eacb3895be9e4be5f9292b3",
            "location": {"epoch": 3, "clip_call": 16608, "batch_index": 210,
                         "chunk_index": 17, "chunk_start": 4352},
            "implementation": "retry the same retained graph using fixed loss scales 1,2^-16,...,2^-96; stable clipping restores the original unscaled float64 L2 norm and gradient before AdamW",
            "evidence_fields": ["backward_nonfinite_attempts", "backward_recovered_steps",
                                "minimum_backward_scale", "backward_scale_counts"],
            "unchanged": ["max_norm=1.0", "loss", "learning_rate", "optimizer", "seed",
                          "epochs", "split", "memberships", "U512 binding"],
            "failure_policy": "fail closed if every fixed scale is nonfinite or scaled norm underflows",
        },
        "preserved_completed_fit": {
            "roles": ["E1", "E2", "E3", "E4"], "refit": False,
            "trainer_scientific_freeze_sha256": file_hash(PREVIOUS_FREEZE),
            "trainer_authorization_sha256": file_hash(PREVIOUS_AUTHORIZATION),
            "files_sha256": {
                "artifacts/runs/finetune_a02_20261102/base/E1/model.pt":
                    "ecca195464a218f3ed33dfcbe018e04912ccd70db1d08b1da6f27ba63818ca50",
                "artifacts/runs/finetune_a02_20261102/base/E1/fit.json":
                    "603351b1722fc85af7a4024be3075ad257894685e7d0e3c6cf67145f7309a8be",
                "artifacts/runs/finetune_a02_20261102/base/E1/complete.json":
                    "15de363e14ed4cd0e1ef433d9c208f6ca8b1182504e13c252fe00950bbb3bc51",
                "artifacts/runs/finetune_a02_20261102/base/E1/native_parity.json":
                    "2229fd1c5a107241c3bdf5abe6ceda00a8c3726e37dd3eae6b1988e7b6bfec5d",
                "artifacts/runs/finetune_a02_20261102/base/E2/model.pt":
                    "185053ee7dec478ad17fa2bafdffab978b7270923f234fc4f6f2641c64b358e4",
                "artifacts/runs/finetune_a02_20261102/base/E2/fit.json":
                    "f7debb4afb7f844c30398da1abd9d2b17089117089b136f5f92ad47909f86f17",
                "artifacts/runs/finetune_a02_20261102/base/E2/complete.json":
                    "45d1dd070a2021e874ec250b37590b6c9a6f8ee4d9ef593cadc7d414cddec10c",
                "artifacts/runs/finetune_a02_20261102/base/E2/native_parity.json":
                    "5645a4dbc8eacacb2ff2971ccee655928108ba87b2b68075fb9fc5cecc44d7ef",
                "artifacts/runs/finetune_a02_20261102/base/E3/model.pt":
                    "7ed1da43e500f1d056b7d58045263878ea2585ab2eb3c851f2b69e11f514358d",
                "artifacts/runs/finetune_a02_20261102/base/E3/fit.json":
                    "2edbf01a7dd20d83788bec010dbb30bd6a16d4dac8c20749043424b59eef2507",
                "artifacts/runs/finetune_a02_20261102/base/E3/complete.json":
                    "f949324e0b144874daa9e3fec197fc334a61adc25f9c9e8c2ca21840215abb40",
                "artifacts/runs/finetune_a02_20261102/base/E3/native_parity.json":
                    "813592790d9d250e08db594adcfdf3aa5ea06b4db3a200b61b0fb746fa2f839d",
                "artifacts/runs/finetune_a02_20261102/base/E4/model.pt":
                    "87708375fe8a43294f6b944b03c785a35cca420b74381ab3fc023ed5dff53e60",
                "artifacts/runs/finetune_a02_20261102/base/E4/fit.json":
                    "82c0537c14011eaeeb96404d4e978712a71990dc593ba5228a88830a22c6b654",
                "artifacts/runs/finetune_a02_20261102/base/E4/complete.json":
                    "84726b13bb6ef26a2b7bdff163ee62b9f65d62b9b798fdd43ff0797d26b5acbf",
                "artifacts/runs/finetune_a02_20261102/base/E4/native_parity.json":
                    "d68ecf225de375194e5af930d3f6f6339e0f5c9df4a4c727f8a4ec8da4d89d16",
            },
        },
        "rejected_gplus": {
            "consumed_downstream": False,
            "checkpoint_sha256": "54f753383c7c18bb3fb2471071e25f4ba06d6357bf99194f58da0f9cd2a97c54",
            "fit_sha256": "696bac74b85bd019568946ed9100dee6643a475332251e1b4d69c49029d355d6",
            "rejection_evidence": "artifacts/runs/finetune_a02_20261102/base/Gplus/parity_rejection.json",
            "rejection_evidence_sha256": "3bf5d5495b5e94b2e434830a0b7171958380cf164f63ae736fcac49d17e9d611",
            "reason": "fixed native parity failed for both CPU and CUDA references; no complete marker exists",
        },
        "native_r32_binding_correction": {
            "trigger": "first OOF fit completed all three epochs and saved its checkpoint, then the frozen native library rejected the residual predictor because it predates the R32 ABI",
            "prior_library": "artifacts/runs/research_20261101/W1-GRU/native/research_gru.dll",
            "prior_library_sha256": "60cf2b2c3fdf7681bb7bded1f99717a0170d9c036908cafe92c115edc0c1d2bc",
            "replacement_library": "artifacts/runs/native_gru_v2_20261103/native_gru_v2.dll",
            "replacement_library_sha256": "0e87278a7f1a2937b075569e4edec0c6997c506c4775d5446e9716ad6d3f7de7",
            "replacement_build": "artifacts/runs/native_gru_v2_20261103/native_gru_v2.build.json",
            "replacement_build_sha256": "c4edbfd250526b5f68bd391dd64cd664577a8a401e9d0442fbeb6596d07a33f7",
            "preserved_checkpoint": "artifacts/runs/finetune_a02_20261102/oof/fold0/A02-FT/head0/model.pt",
            "preserved_checkpoint_sha256": "2781d4a92c29103f9b78aac6ee85adc49bd72a1d82fc89bd6e4b9266c432b668",
            "preserved_fit": "artifacts/runs/finetune_a02_20261102/oof/fold0/A02-FT/head0/fit.json",
            "preserved_fit_sha256": "12ca295c6ff56d91d9a8dd0bc3b91da83a5886dadb9faa8873b1f1307e336d63",
            "refit": False,
            "read_only_parity": {"steps": 20000, "output_max_abs_error": 1.1920928955078125e-06,
                                 "state_max_abs_error": 5.997717380523682e-07,
                                 "status": "pass"},
            "unchanged": ["checkpoint", "fit", "split", "memberships", "seed", "model", "optimizer", "scorer", "candidate coverage"],
        },
        "resource_policy_correction": {
            "trigger": "an admitted E2 attempt ended with a generic aggregate resource ceiling/floor violation",
            "trigger_log": "artifacts/coordination/finetune_a02/e2_child_r20_retry1.log",
            "trigger_log_sha256": "d0527e06dfdbb6126cf4c4fe9420c39189650c552a864708f09f5a30f894bf62",
            "violating_sample_known": False,
            "e2_checkpoint_or_fit_created": False,
            "prestart": "capacity/headroom checks remain hard on a fresh host snapshot",
            "during_fit": "aggregate workers/RAM/VRAM/disk/floors are recorded as telemetry and warnings but do not terminate the admitted A02 child",
            "hard_guards": ["fresh health identity", "lane and lock ownership", "A03 absence",
                            "one active A02 child", "handle-bound A02 Job RAM"],
            "foreign_process_eviction": False,
            "scientific_recipe_changed": False,
        },
        "scientific_files_sha256": inspected["scientific_files_sha256"],
        "reviews": {
            "leakage": {"path": LEAKAGE_REVIEW.relative_to(ROOT).as_posix(),
                        "sha256": file_hash(LEAKAGE_REVIEW), "verdict": leakage["verdict"]},
            "validation": {"path": VALIDATION_REVIEW.relative_to(ROOT).as_posix(),
                           "sha256": file_hash(VALIDATION_REVIEW),
                           "verdict": validation["verdict"]},
        },
        "resource_handoff": {
            "required": True, "admission_path": ADMISSION.relative_to(ROOT).as_posix(),
            "fit_blocked_until_handoff": True,
            "forbidden_worker_ids": ["zero_a03", "shared", "residual_lgb"],
        },
        "append_only_revision": {
            "previous_freeze_sha256": file_hash(PREVIOUS_FREEZE),
            "previous_authorization_sha256": file_hash(PREVIOUS_AUTHORIZATION),
            "reason": "r27 preserves the completed A02-FT-only r26 evidence and corrects only the fail-closed publisher binding to the canonical eight-column model-results table; no fit, prediction, scoring, metric or candidate coverage changes",
        },
        "run_permission": False, "screen_permission": False,
        "independent_confirm_permission": False, "submission_permission": False,
    }
    correction = payload["numerical_correction"]
    if file_hash(_local(correction["diagnostic_log"])) != correction["diagnostic_log_sha256"]:
        raise ValueError("A02 E2 numerical diagnostic changed")
    stabilization = payload["backward_stabilization"]
    if file_hash(_local(stabilization["diagnostic_log"])) != stabilization["diagnostic_log_sha256"]:
        raise ValueError("A02 E4 backward diagnostic changed")
    resource_correction = payload["resource_policy_correction"]
    if file_hash(_local(resource_correction["trigger_log"])) != resource_correction["trigger_log_sha256"]:
        raise ValueError("A02 E2 interrupted resource attempt log changed")
    for relative, digest in payload["preserved_completed_fit"]["files_sha256"].items():
        if file_hash(_local(relative)) != digest:
            raise ValueError("completed E1-E4 evidence changed")
    rejected = payload["rejected_gplus"]
    if file_hash(_local(rejected["rejection_evidence"])) != rejected["rejection_evidence_sha256"]:
        raise ValueError("G+ parity rejection evidence changed")
    native = payload["native_r32_binding_correction"]
    for path_key, sha_key in (("replacement_library", "replacement_library_sha256"),
                              ("replacement_build", "replacement_build_sha256"),
                              ("preserved_checkpoint", "preserved_checkpoint_sha256"),
                              ("preserved_fit", "preserved_fit_sha256")):
        if file_hash(_local(native[path_key])) != native[sha_key]:
            raise ValueError("A02 R32 correction evidence changed")
    payload["payload_sha256"] = canonical_hash(payload)
    write_json(FREEZE, payload, exclusive=True)
    return {"freeze_sha256": file_hash(FREEZE),
            "payload_sha256": payload["payload_sha256"], "data_opened": False,
            "fit_blocked_until_resource_handoff": True}


def verify_freeze() -> tuple[dict, dict]:
    inspected, frozen = inspect_protocol(), _json(FREEZE)
    if (frozen.get("status") != "frozen"
            or canonical_hash({k: v for k, v in frozen.items() if k != "payload_sha256"})
            != frozen.get("payload_sha256")
            or frozen.get("recipe_snapshot") != inspected["config"]
            or frozen.get("ordered_base") != inspected["memberships"]["base"]
            or frozen.get("ordered_meta") != inspected["memberships"]["meta"]
            or frozen.get("ordered_screen") != inspected["memberships"]["screen"]
            or frozen.get("ordered_folds") != inspected["folds"]
            or frozen.get("ordered_u512") != inspected["u512"]["ordered_seq_ix"]
            or frozen.get("scientific_files_sha256") != inspected["scientific_files_sha256"]):
        raise ValueError("A02 scientific freeze changed")
    for review in frozen["reviews"].values():
        if file_hash(_local(review["path"])) != review["sha256"]:
            raise ValueError("A02 review changed after freeze")
    return inspected, frozen


def _configured_train_path() -> str:
    from .paths import DEFAULT_CONFIG
    document = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    root = Path(os.path.expanduser(document["data"]["root"]))
    if not root.is_absolute():
        root = DEFAULT_CONFIG.parent / root
    return str(Path(os.path.abspath(root)) / "train.parquet")


def authorize() -> dict:
    """Bind user run authority, while leaving resource admission as a hard gate."""
    if AUTHORIZATION.exists():
        raise FileExistsError(AUTHORIZATION)
    inspected, _frozen = verify_freeze()
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    authorization = {
        "schema": "finetune_a02_authorization_v1", "created_utc": utc_now(),
        "run_permission": True, "data_access_permission": True,
        "u512_permission": True, "screen_permission": False,
        "confirm_permission": False, "independent_confirm_permission": False,
        "submission_permission": False,
        "resource_admission_required": True,
        "scope": "A02 exact frozen recipe: 5 base fine-tunes, 16 OOF R, 4 final R, LIN/native/U512",
        "user_command": inspected["config"]["experiment"]["user_command"],
        "scientific_freeze_sha256": file_hash(FREEZE),
        "base_meta_membership_sha256": canonical_hash({
            key: inspected["memberships"][key] for key in ("base", "meta")}),
        "source_binding": source_binding(), "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": _configured_train_path(),
    }
    write_json(AUTHORIZATION, authorization, exclusive=True)
    return {"authorization_sha256": file_hash(AUTHORIZATION),
            "run_permission": True, "resource_admission": False}


def verify_authorization() -> tuple[dict, dict, dict]:
    inspected, frozen = verify_freeze()
    authorization = _json(AUTHORIZATION)
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    if (authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("u512_permission") is not True
            or authorization.get("resource_admission_required") is not True
            or authorization.get("scientific_freeze_sha256") != file_hash(FREEZE)
            or authorization.get("source_binding") != source_binding()
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != _configured_train_path()
            or any(authorization.get(key) is not False for key in
                   ("screen_permission", "confirm_permission",
                    "independent_confirm_permission",
                    "submission_permission"))):
        raise PermissionError("A02 authorization differs from frozen scope")
    return inspected, frozen, authorization


class HandoffAdmission:
    """Consumer of an externally owned atomic reservation and live monitor."""
    authorized = True

    def __init__(self, document: dict, digest: str):
        self.document, self.digest = document, digest

    @staticmethod
    def _read_live_health(path: Path) -> dict:
        for attempt in range(40):
            try:
                return _json(path)
            except PermissionError as error:
                sharing_error = (error.errno == 13
                                 or getattr(error, "winerror", None) == 5)
                if (os.name != "nt" or not sharing_error
                        or attempt == 39):
                    raise
                time.sleep(.025)
        raise AssertionError("unreachable live health retry")

    def check(self) -> None:
        if file_hash(ADMISSION) != self.digest or _json(ADMISSION) != self.document:
            raise RuntimeError("A02 resource handoff changed during the fit")
        reservation_path = _local(self.document["reservation"]["path"])
        if file_hash(reservation_path) != self.document["reservation"]["sha256"]:
            raise RuntimeError("A02 atomic reservation record changed")
        reservation = _json(reservation_path)
        if (reservation.get("schema") != "finetune_a02_atomic_reservation_v1"
                or reservation.get("status") != "held"
                or reservation.get("lease_id") != self.document["lease_id"]
                or reservation.get("worker_id") != "finetune_a02"
                or reservation.get("pid") != os.getpid()
                or reservation.get("created") != self.document["created"]
                or reservation.get("boot_id") != self.document["boot_id"]
                or reservation.get("source_lane_queue_completed") is not True
                or reservation.get("common_locks_held_during_transfer") != [
                    "artifacts/coordination/parallel_workers_v1/admission.lock",
                    "artifacts/coordination/parallel_queue_v2/admission.lock",
                    "artifacts/coordination/finetune_a02/admission.lock"]):
            raise RuntimeError("A02 reservation is not the reviewed atomic owner transfer")
        health = self._read_live_health(_local(self.document["health_path"]))
        from .research_finetune_resources import validate_health_record
        validate_health_record(self.document, health, time.time(), 15)
        if health.get("host_visibility_confirmed") is not True:
            raise RuntimeError("A02 supervisor lacks host process visibility")
        aggregate = health.get("aggregate", {})
        floors = health.get("floors", {})
        if (health.get("resource_limits_mode") != "admission_headroom_live_telemetry"
                or any(type(aggregate.get(key)) is not int or aggregate[key] < 0 for key in
                       ("workers", "cpu_threads", "worker_ram_bytes",
                        "device_used_vram_bytes", "owned_disk_bytes"))
                or any(type(floors.get(key)) is not int or floors[key] < 0 for key in
                       ("available_ram_bytes", "free_vram_bytes", "free_disk_bytes"))):
            raise RuntimeError("A02 resource telemetry is invalid")


def verify_admission() -> HandoffAdmission:
    if not ADMISSION.is_file():
        raise PermissionError("A02 fit waits for coordinator resource handoff")
    document = _json(ADMISSION)
    config = _config()["resources"]
    from .research_finetune_resources import FREEZE as RESOURCE_FREEZE
    required_totals = {
        "workers": config["max_workers"], "cpu_threads": config["max_cpu_threads"],
        "worker_ram_bytes": config["max_actual_worker_ram_bytes"],
        "device_used_vram_bytes": config["max_device_used_vram_bytes"],
        "owned_disk_bytes": config["max_owned_disk_bytes"],
    }
    if (document.get("schema") != "finetune_a02_resource_handoff_v1"
            or document.get("status") != "admitted"
            or document.get("worker_id") != "finetune_a02"
            or document.get("coordinator_thread_id")
            != "01a19959-9aa9-74e3-8ead-b1a3c4c77451"
            or document.get("host_id") != "local"
            or document.get("atomic_owner_transfer") is not True
            or document.get("coordinator_code_review") != "approved"
            or document.get("resource_limits_mode") != "admission_headroom_live_telemetry"
            or document.get("aggregate_ceiling") != required_totals
            or document.get("queue_policy_sha256")
            != file_hash(_local(config["source_queue_policy"]))
            or document.get("resource_policy_sha256")
            != file_hash(ROOT / "configs/experiment_finetune_resources_v1.json")
            or document.get("resource_freeze_sha256")
            != file_hash(RESOURCE_FREEZE)
            or document.get("scientific_freeze_sha256") != file_hash(FREEZE)
            or document.get("authorization_sha256") != file_hash(AUTHORIZATION)
            or document.get("worker_id") in {"zero_a03", "shared", "residual_lgb"}
            or not isinstance(document.get("lease_id"), str)
            or not document["lease_id"]
            or document.get("pid") != os.getpid()
            or not isinstance(document.get("created"), str)
            or not isinstance(document.get("boot_id"), str)
            or type(document.get("minimum_health_sequence")) is not int
            or set(document.get("reservation", {})) != {"path", "sha256"}
            or document.get("health_path")
            != "artifacts/coordination/finetune_a02/health.json"):
        raise PermissionError("A02 coordinator handoff is incomplete or stale")
    admission = HandoffAdmission(document, file_hash(ADMISSION))
    admission.check()
    return admission


def load_g0_model() -> tuple[ResearchGRU, dict]:
    config = _config()
    checkpoint_path = _local(config["reuse"]["global_checkpoint"])
    metadata = _json(_local(config["reuse"]["global_metadata"]))
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (set(saved) != {"model", "optimizer", "epoch"} or saved["epoch"] != 3
            or metadata.get("checkpoint_sha256") != file_hash(checkpoint_path)):
        raise ValueError("unsupported or changed G0 checkpoint")
    model = ResearchGRU(17)
    model.load_state_dict(saved["model"], strict=True)
    from .research_gru import _parameters
    parameter_sha = hashlib.sha256(_parameters(model).tobytes()).hexdigest()
    if metadata.get("parity", {}).get("parameter_sha256") != parameter_sha:
        raise ValueError("G0 model tensors differ from A00 native-parity metadata")
    return model, {"checkpoint_sha256": file_hash(checkpoint_path),
                   "state_sha256": state_sha256(model),
                   "parameter_sha256": parameter_sha}


def initialized_finetune() -> tuple[ResearchGRU, torch.optim.AdamW, dict]:
    """Exact G0 tensors plus a genuinely fresh AdamW state."""
    model, binding = load_g0_model()
    optimizer = make_optimizer(model, {
        "weight_decay": .0001, "learning_rate": .001, "betas": [.9, .999],
        "epsilon": 1e-8, "amsgrad": False, "foreach": False, "fused": False,
    })
    if optimizer.state or state_sha256(model) != binding["state_sha256"]:
        raise ValueError("fine-tune initialization copied optimizer state or changed G0")
    return model, optimizer, binding


def _fit_directory(role: str) -> Path:
    if role not in BASE_ROLES:
        raise ValueError("unknown A02 base role")
    return EVIDENCE / "base" / role.replace("+", "plus")


def _fit_complete(directory: Path) -> dict | None:
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    value = _json(marker)
    for name, digest in value.get("files_sha256", {}).items():
        if file_hash(directory / name) != digest:
            raise ValueError("completed A02 base fit changed")
    return value


def _role_ids(inspected: dict, role: str) -> list[int]:
    base = inspected["memberships"]["base"]
    if role == "G+":
        return list(base)
    labels = _json(_local(inspected["config"]["reuse"]["scale_labels"]))["labels"]
    wanted = int(role[1]) - 1
    return [seq for seq in base if int(labels[str(seq)]) == wanted]


def _fit_one(view, directory: Path, role: str, admission: HandoffAdmission,
             inspected: dict) -> dict:
    if complete := _fit_complete(directory):
        return complete
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, record_path = directory / "model.pt", directory / "fit.json"
    if checkpoint.exists() and not record_path.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        core = saved.get("record")
        if (not isinstance(core, dict) or core.get("role") != role
                or core.get("epoch") != 3 or core.get("train_ids") != list(view.ids)):
            raise RuntimeError("partial A02 checkpoint is not self-describing")
        write_json(record_path, {**core, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
    elif record_path.exists() and not checkpoint.exists():
        raise RuntimeError("A02 fit record exists without checkpoint")
    elif not checkpoint.exists():
        from .research_neural import configure_runtime
        configure_runtime("cuda")
        model, optimizer, g0 = initialized_finetune()
        initial = state_sha256(model)
        model.to("cuda")
        optimizer = make_optimizer(model, {
            "weight_decay": .0001, "learning_rate": .001, "betas": [.9, .999],
            "epsilon": 1e-8, "amsgrad": False, "foreach": False, "fused": False,
        })
        if optimizer.state:
            raise ValueError("A02 optimizer must start empty")
        optimizer.register_step_pre_hook(lambda *_args, **_kwargs: admission.check())
        history = []
        for epoch in range(1, 4):
            admission.check()
            order = epoch_order(view.ids, epoch, 17)
            history.append({"epoch": epoch, "order_sha256": canonical_hash(order),
                            **train_epoch(view, model, optimizer, order, device="cuda")})
        core = {"role": role, "seed": 17, "epoch": 3, "train_ids": list(view.ids),
                "g0_checkpoint_sha256": g0["checkpoint_sha256"],
                "g0_state_sha256": g0["state_sha256"],
                "initial_state_sha256": initial,
                "fresh_optimizer_initial_state_entries": 0,
                "final_state_sha256": state_sha256(model), "history": history}
        with checkpoint.open("xb") as stream:
            torch.save({"model": {name: value.detach().cpu()
                                  for name, value in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(), "epoch": 3,
                        "record": core}, stream)
        write_json(record_path, {**core, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ResearchGRU(17)
    model.load_state_dict(saved["model"], strict=True)
    parity_path = directory / "native_parity.json"
    if parity_path.exists():
        parity = _json(parity_path)
        if parity.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("A02 parity/checkpoint binding changed")
    else:
        from .research_gru import check_synthetic_parity
        parity = check_synthetic_parity(
            model, steps=SEQUENCE_LENGTH,
            library=_local(inspected["config"]["reuse"]["native_gru_library"]))
        parity["checkpoint_sha256"] = file_hash(checkpoint)
        write_json(parity_path, parity, exclusive=True)
    files = {name: file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    marker = {"status": "complete", "role": role, "files_sha256": files,
              "checkpoint_sha256": files["model.pt"]}
    write_json(directory / "complete.json", marker, exclusive=True)
    return marker


def run_next_base() -> dict:
    """Run exactly one durable active E fit after an externally proven lane handoff."""
    inspected, _frozen, authorization = verify_authorization()
    admission = verify_admission()
    task = next((role for role in BASE_ROLES if _fit_complete(_fit_directory(role)) is None), None)
    if task is None:
        return {"status": "base_complete", "process_must_exit": True}
    from .research_scale_experiment import SequenceView
    from .research_scale_io import BaseMetaReader
    reader = BaseMetaReader({key: list(inspected["memberships"][key])
                             for key in ("base", "meta")}, authorization, admission)
    try:
        ids = _role_ids(inspected, task)
        with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                     allow_pickle=False) as arrays:
            scaler = (arrays["mean"].copy(), arrays["scale"].copy())
            weight_mean = arrays["weight_mean"].copy()
        view = SequenceView(reader, ids, scaler=scaler, weight_mean=weight_mean,
                            check=admission.check)
        marker = _fit_one(view, _fit_directory(task), task, admission, inspected)
    finally:
        reader.close()
    return {"status": "fit_committed", "role": task,
            "checkpoint_sha256": marker["checkpoint_sha256"],
            "process_must_exit": True}


def _open_reader(inspected: dict, authorization: dict, admission: HandoffAdmission):
    from .research_scale_io import BaseMetaReader
    return BaseMetaReader({key: list(inspected["memberships"][key])
                           for key in ("base", "meta")}, authorization, admission)


def _load_gate(inspected: dict):
    from .research_scale import ScaleGate
    with np.load(_local(inspected["config"]["reuse"]["gate_model"]),
                 allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "scale", "coefficients", "intercept"}:
            raise ValueError("unexpected frozen scale gate inventory")
        return ScaleGate(*(arrays[name].copy() for name in
                           ("mean", "scale", "coefficients", "intercept")))


def _checkpoint_for_role(role: str, inspected: dict) -> Path:
    if role == "G0":
        return _local(inspected["config"]["reuse"]["global_checkpoint"])
    directory = _fit_directory(role)
    _fit_complete(directory)
    return directory / "model.pt"


def _load_base_model(role: str, inspected: dict) -> ResearchGRU:
    checkpoint = _checkpoint_for_role(role, inspected)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ResearchGRU(17)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def _load_base_native(stack: ExitStack, role: str, inspected: dict):
    from .research_gru import NativeGRUPredictor
    predictor = NativeGRUPredictor(
        _load_base_model(role, inspected),
        library=_local(inspected["config"]["reuse"]["native_gru_library"]))
    stack.callback(predictor.close)
    return predictor


def _meta_directory(variant: str) -> Path:
    if variant not in VARIANTS:
        raise ValueError("unknown A02 variant")
    return EVIDENCE / "meta_predictions" / variant


def generate_meta_predictions() -> dict:
    """Generate the fixed FT-only Meta stream after all four specialists exist."""
    inspected, _frozen, authorization = verify_authorization()
    admission = verify_admission()
    if any(_fit_complete(_fit_directory(role)) is None for role in BASE_ROLES):
        raise PermissionError("all four active A02 specialist fits are required")
    from .research_scale import routed_specialist_predictions
    from .research_scale_experiment import SequenceView, verify_meta_predictions
    for variant in VARIANTS:
        directory = _meta_directory(variant)
        if (directory / "manifest.json").exists():
            verify_meta_predictions(directory, inspected["memberships"]["meta"])
    if all((_meta_directory(variant) / "manifest.json").exists() for variant in VARIANTS):
        return {"status": "meta_predictions_complete", "process_must_exit": True}
    reader = _open_reader(inspected, authorization, admission)
    try:
        raw_view = SequenceView(reader, inspected["memberships"]["meta"],
                                check=admission.check)
        with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                     allow_pickle=False) as arrays:
            scaler = (arrays["mean"].copy(), arrays["scale"].copy())
        gate = _load_gate(inspected)
        with ExitStack() as stack:
            g0 = _load_base_native(stack, "G0", inspected)
            specialists = [_load_base_native(stack, f"E{i}", inspected)
                           for i in range(1, 5)]
            hashes = {variant: {} for variant in VARIANTS}
            for variant in VARIANTS:
                _meta_directory(variant).mkdir(parents=True, exist_ok=True)
            for index, seq in enumerate(raw_view.ids):
                admission.check()
                raw, _, _ = raw_view.get(seq)
                x = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                route, specialist = routed_specialist_predictions(raw, x, gate, specialists)
                global_predictions = {"A02-FT": g0(x)}
                for variant in VARIANTS:
                    selected = specialist
                    path = _meta_directory(variant) / f"{index}.npz"
                    if path.exists():
                        with np.load(path, allow_pickle=False) as saved:
                            if (int(saved["seq_ix"]) != seq
                                    or int(saved["route"]) != route
                                    or not np.array_equal(saved["global_prediction"],
                                                          global_predictions[variant])
                                    or not np.array_equal(saved["specialist"], selected)):
                                raise ValueError("partial A02 Meta prediction changed")
                    else:
                        with path.open("xb") as stream:
                            np.savez(stream, seq_ix=np.int64(seq), route=np.int64(route),
                                     global_prediction=global_predictions[variant],
                                     specialist=selected)
                    hashes[variant][path.name] = file_hash(path)
            for variant in VARIANTS:
                directory = _meta_directory(variant)
                write_json(directory / "manifest.json", {
                    "seq_ix": list(raw_view.ids), "files_sha256": hashes[variant],
                    "routing": "predicted causal prefix rows0..98",
                    "global": "G0",
                    "specialist": "fine-tuned selected E",
                }, exclusive=True)
                verify_meta_predictions(directory, raw_view.ids)
    finally:
        reader.close()
    return {"status": "meta_predictions_complete", "process_must_exit": True}


def _variant_view(inspected: dict, reader, variant: str, ids, admission,
                  *, fit_weights=False):
    from .research_scale_experiment import MetaView, SequenceView
    with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                 allow_pickle=False) as arrays:
        scaler = (arrays["mean"].copy(), arrays["scale"].copy())
    scaled = SequenceView(reader, inspected["memberships"]["meta"], scaler=scaler,
                          check=admission.check)
    view = MetaView(scaled, _meta_directory(variant),
                    inspected["memberships"]["meta"], ids)
    if fit_weights:
        view.fit_weight_mean()
    return view


def _residual_directory(stage: str, variant: str, head: int,
                        fold: int | None = None) -> Path:
    if stage == "oof":
        return EVIDENCE / "oof" / f"fold{fold}" / variant / f"head{head}"
    return EVIDENCE / "final" / variant / f"head{head}"


def _residual_complete(directory: Path) -> dict | None:
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    value = _json(marker)
    for name, digest in value.get("files_sha256", {}).items():
        if file_hash(directory / name) != digest:
            raise ValueError("completed A02 residual fit changed")
    return value


def _fit_residual(view, directory: Path, head: int, variant: str,
                  admission: HandoffAdmission, inspected: dict) -> dict:
    if complete := _residual_complete(directory):
        return complete
    from .research_residual import ResidualGRU, train_residual_epoch
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, record_path = directory / "model.pt", directory / "fit.json"
    if checkpoint.exists() and not record_path.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        core = saved.get("record")
        if (not isinstance(core, dict) or core.get("variant") != variant
                or core.get("head") != head or core.get("epoch") != 3
                or core.get("train_ids") != list(view.ids)):
            raise RuntimeError("partial A02 residual checkpoint is not self-describing")
        write_json(record_path, {**core, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
    elif record_path.exists() and not checkpoint.exists():
        raise RuntimeError("A02 residual record exists without checkpoint")
    elif not checkpoint.exists():
        from .research_neural import configure_runtime
        configure_runtime("cuda")
        model = ResidualGRU(head, 17).to("cuda")
        optimizer = make_optimizer(model, {
            "weight_decay": .0001, "learning_rate": .001, "betas": [.9, .999],
            "epsilon": 1e-8, "amsgrad": False, "foreach": False, "fused": False,
        })
        optimizer.register_step_pre_hook(lambda *_args, **_kwargs: admission.check())
        initial, history = state_sha256(model), []
        for epoch in range(1, 4):
            order = epoch_order(view.ids, epoch, 17)
            history.append({"epoch": epoch, "order_sha256": canonical_hash(order),
                            **train_residual_epoch(view, model, optimizer, order,
                                                   device="cuda")})
        core = {"variant": variant, "head": head, "seed": 17, "epoch": 3,
                "train_ids": list(view.ids), "initial_state_sha256": initial,
                "final_state_sha256": state_sha256(model), "history": history}
        with checkpoint.open("xb") as stream:
            torch.save({"model": {name: value.detach().cpu()
                                  for name, value in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(), "epoch": 3,
                        "record": core}, stream)
        write_json(record_path, {**core, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ResidualGRU(head, 17)
    model.load_state_dict(saved["model"], strict=True)
    parity_path = directory / "native_parity.json"
    if not parity_path.exists():
        from .research_gru import check_residual_synthetic_parity
        parity = check_residual_synthetic_parity(
            model, steps=SEQUENCE_LENGTH,
            library=_local(inspected["config"]["reuse"]["native_gru_library"]))
        parity["checkpoint_sha256"] = file_hash(checkpoint)
        write_json(parity_path, parity, exclusive=True)
    elif _json(parity_path).get("checkpoint_sha256") != file_hash(checkpoint):
        raise ValueError("A02 residual parity/checkpoint binding changed")
    files = {name: file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    marker = {"status": "complete", "files_sha256": files,
              "checkpoint_sha256": files["model.pt"]}
    write_json(directory / "complete.json", marker, exclusive=True)
    return marker


def _load_residual_native(stack: ExitStack, directory: Path, head: int,
                          inspected: dict):
    from .research_gru import NativeResidualGRUPredictor
    from .research_residual import ResidualGRU
    _residual_complete(directory)
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model = ResidualGRU(head, 17)
    model.load_state_dict(saved["model"], strict=True)
    predictor = NativeResidualGRUPredictor(
        model, library=_local(inspected["config"]["reuse"]["native_gru_library"]))
    stack.callback(predictor.close)
    return predictor


def _lin_path(stage: str, variant: str, fold: int | None = None) -> Path:
    parent = (EVIDENCE / "oof" / f"fold{fold}" / variant if stage == "oof"
              else EVIDENCE / "final" / variant)
    return parent / "LIN.npz"


def _ensure_lin(view, path: Path) -> dict:
    from .research_residual import fit_linear_residual
    if not path.exists():
        parameters = fit_linear_residual(view, view.ids, ridge_lambda=.001)
        with path.open("xb") as stream:
            np.savez(stream, **parameters)
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name].copy() for name in
                ("mean", "scale", "coefficients", "intercept")}


def _fold_prediction_path(fold: int, variant: str, name: str) -> Path:
    return EVIDENCE / "oof" / f"fold{fold}" / variant / f"{name}.npy"


def _finalize_fold(inspected: dict, authorization: dict, admission,
                   fold: int, variant: str) -> dict:
    marker = EVIDENCE / "oof" / f"fold{fold}" / variant / "prediction_complete.json"
    if marker.exists():
        value = _json(marker)
        for name, digest in value["files_sha256"].items():
            if file_hash(marker.parent / name) != digest:
                raise ValueError("A02 fold prediction artifact changed")
        return value
    held = inspected["folds"][fold]
    reader = _open_reader(inspected, authorization, admission)
    try:
        view = _variant_view(inspected, reader, variant, held, admission)
        training = [seq for seq in inspected["memberships"]["meta"] if seq not in set(held)]
        train_view = _variant_view(inspected, reader, variant, training, admission,
                                   fit_weights=True)
        linear = _ensure_lin(train_view, _lin_path("oof", variant, fold))
        outputs = {name: np.lib.format.open_memmap(
            _fold_prediction_path(fold, variant, name), mode="w+", dtype=np.float32,
            shape=(len(held), SEQUENCE_LENGTH, 2)) for name in ("R", "LIN")}
        from .research_residual import corrected_prediction, predict_linear_residual
        with ExitStack() as stack:
            models = [_load_residual_native(
                stack, _residual_directory("oof", variant, head, fold), head, inspected)
                      for head in (0, 1)]
            for position, seq in enumerate(held):
                admission.check()
                features, _, _ = view.get(seq)
                prediction = features[:, 116:118].copy()
                for head, model in enumerate(models):
                    prediction = corrected_prediction(prediction, model(features)[:, 0], head)
                outputs["R"][position] = prediction
                outputs["LIN"][position] = predict_linear_residual(linear, features)
        for values in outputs.values():
            values.flush()
            if getattr(values, "_mmap", None) is not None:
                values._mmap.close()
        files = {f"{name}.npy": file_hash(_fold_prediction_path(fold, variant, name))
                 for name in ("R", "LIN")}
        files["LIN.npz"] = file_hash(_lin_path("oof", variant, fold))
        result = {"status": "complete", "fold": fold, "variant": variant,
                  "holdout": held, "files_sha256": files}
        write_json(marker, result, exclusive=True)
        return result
    finally:
        reader.close()


def _next_oof(inspected: dict):
    for fold in range(4):
        for variant in VARIANTS:
            for head in (0, 1):
                if _residual_complete(_residual_directory("oof", variant, head, fold)) is None:
                    return fold, variant, head
            marker = EVIDENCE / "oof" / f"fold{fold}" / variant / "prediction_complete.json"
            if not marker.exists():
                return fold, variant, None
    return None


def _score_oof(inspected: dict, authorization: dict, admission) -> dict:
    result_path = EVIDENCE / "oof/result.json"
    if result_path.exists():
        return _json(result_path)
    from .metric import GlobalWeightedPearson
    meta = inspected["memberships"]["meta"]
    index = {seq: position for position, seq in enumerate(meta)}
    metrics = {variant: {name: GlobalWeightedPearson() for name in ("R", "LIN")}
               for variant in VARIANTS}
    coverage = {variant: np.zeros(len(meta), np.int8) for variant in VARIANTS}
    reader = _open_reader(inspected, authorization, admission)
    try:
        for fold, held in enumerate(inspected["folds"]):
            for variant in VARIANTS:
                arrays = {name: np.load(_fold_prediction_path(fold, variant, name), mmap_mode="r")
                          for name in ("R", "LIN")}
                for position, seq in enumerate(held):
                    _, targets, mask = reader(seq)
                    destination = index[seq]
                    coverage[variant][destination] += 1
                    for name in ("R", "LIN"):
                        metrics[variant][name].update(targets, arrays[name][position], mask)
        if any(np.any(value != 1) for value in coverage.values()):
            raise ValueError("A02 OOF coverage is not exactly once")
    finally:
        reader.close()
    scores = {variant: {name: metric.result() for name, metric in values.items()}
              for variant, values in metrics.items()}
    result = {"status": "complete", "scores": scores,
              "coverage": {variant: values.tolist() for variant, values in coverage.items()},
              "negative_meta_does_not_prune_final": True}
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, result, exclusive=True)
    return result


def run_next_oof() -> dict:
    inspected, _frozen, authorization = verify_authorization()
    admission = verify_admission()
    if any(not (_meta_directory(variant) / "manifest.json").exists() for variant in VARIANTS):
        raise PermissionError("A02 Meta predictions required")
    task = _next_oof(inspected)
    if task is None:
        return {"status": "oof_complete", "result": _score_oof(
            inspected, authorization, admission), "process_must_exit": True}
    fold, variant, head = task
    if head is None:
        result = _finalize_fold(inspected, authorization, admission, fold, variant)
        return {"status": "fold_predictions_committed", "result": result,
                "process_must_exit": True}
    held = set(inspected["folds"][fold])
    train_ids = [seq for seq in inspected["memberships"]["meta"] if seq not in held]
    reader = _open_reader(inspected, authorization, admission)
    try:
        view = _variant_view(inspected, reader, variant, train_ids, admission,
                             fit_weights=True)
        marker = _fit_residual(view, _residual_directory("oof", variant, head, fold),
                               head, variant, admission, inspected)
    finally:
        reader.close()
    if all(_residual_complete(_residual_directory("oof", variant, h, fold))
           for h in (0, 1)):
        _finalize_fold(inspected, authorization, admission, fold, variant)
    return {"status": "fit_committed", "fold": fold, "variant": variant,
            "head": head, "checkpoint_sha256": marker["checkpoint_sha256"],
            "process_must_exit": True}


def _next_final():
    for variant in VARIANTS:
        for head in (0, 1):
            if _residual_complete(_residual_directory("final", variant, head)) is None:
                return variant, head
    return None


def _finalize_variant(inspected: dict, authorization: dict, admission,
                      variant: str) -> dict:
    marker = EVIDENCE / "final" / variant / "complete.json"
    if marker.exists():
        value = _json(marker)
        for name, digest in value.get("files_sha256", {}).items():
            if file_hash(marker.parent / name) != digest:
                raise ValueError("completed A02 final artifact changed")
        return value
    reader = _open_reader(inspected, authorization, admission)
    try:
        view = _variant_view(inspected, reader, variant,
                             inspected["memberships"]["meta"], admission,
                             fit_weights=True)
        _ensure_lin(view, _lin_path("final", variant))
    finally:
        reader.close()
    files = {"LIN.npz": file_hash(_lin_path("final", variant))}
    for head in (0, 1):
        directory = _residual_directory("final", variant, head)
        complete = _residual_complete(directory)
        if complete is None:
            raise RuntimeError("final A02 residual pair incomplete")
        files[f"head{head}/model.pt"] = complete["checkpoint_sha256"]
    result = {"status": "complete", "variant": variant, "files_sha256": files}
    write_json(marker, result, exclusive=True)
    return result


def run_next_final() -> dict:
    inspected, _frozen, authorization = verify_authorization()
    admission = verify_admission()
    if not (EVIDENCE / "oof/result.json").exists():
        raise PermissionError("complete A02 OOF required")
    task = _next_final()
    if task is None:
        results = {variant: _finalize_variant(inspected, authorization, admission, variant)
                   for variant in VARIANTS}
        return {"status": "final_complete", "results": results,
                "process_must_exit": True}
    variant, head = task
    reader = _open_reader(inspected, authorization, admission)
    try:
        view = _variant_view(inspected, reader, variant,
                             inspected["memberships"]["meta"], admission,
                             fit_weights=True)
        marker = _fit_residual(view, _residual_directory("final", variant, head),
                               head, variant, admission, inspected)
    finally:
        reader.close()
    if all(_residual_complete(_residual_directory("final", variant, h))
           for h in (0, 1)):
        _finalize_variant(inspected, authorization, admission, variant)
    return {"status": "fit_committed", "variant": variant, "head": head,
            "checkpoint_sha256": marker["checkpoint_sha256"],
            "process_must_exit": True}


class U512Reader:
    """Exact U512-only reader bound to the same frozen source fingerprint."""
    def __init__(self, inspected: dict, authorization: dict, admission):
        from .data import footer_sha256, validate_schema
        from .paths import DEFAULT_CONFIG, load_data_paths
        from .research_scale_io import SOURCE_INDEX, source_binding
        import pyarrow.parquet as pq
        admission.check()
        if (authorization.get("u512_permission") is not True
                or authorization.get("source_binding") != source_binding()
                or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)):
            raise PermissionError("exact U512 data authorization required")
        self.ids = list(inspected["u512"]["ordered_seq_ix"])
        self.path = load_data_paths().train
        if str(self.path) != authorization["train_path"]:
            raise ValueError("U512 source path differs from authorization")
        binding = authorization["source_binding"]
        self.stat = self.path.stat()
        if (self.stat.st_size != binding["bytes"]
                or footer_sha256(self.path) != binding["footer_sha256"]):
            raise ValueError("U512 source fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        census = _json(SOURCE_INDEX)["census"]
        if canonical_hash(census) != binding["census_sha256"]:
            raise ValueError("U512 source census changed")
        self.index, self.admission = dict(census), admission
        if not set(self.ids) <= self.index.keys():
            raise ValueError("U512 sequence missing from source")

    def get(self, seq: int):
        from .data import WARMUP_STEPS
        from .features import FEATURE_NAMES, TARGET_NAMES
        if type(seq) is not int or seq not in set(self.ids):
            raise PermissionError("sequence outside exact U512")
        self.admission.check()
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("U512 source changed during scoring")
        table = self.parquet.read_row_group(self.index[seq], use_threads=False)
        keys, steps, mask = (table[name].to_numpy() for name in
                             ("seq_ix", "step_in_seq", "need_prediction"))
        if (len(table) != SEQUENCE_LENGTH or np.any(keys != seq)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH))
                or mask.dtype != np.bool_
                or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError("invalid exact U512 sequence")
        raw = np.ascontiguousarray(np.column_stack(
            [table[name].to_numpy() for name in FEATURE_NAMES]), dtype=np.float32)
        targets = np.ascontiguousarray(np.column_stack(
            [table[name].to_numpy() for name in TARGET_NAMES]), dtype=np.float32)
        if not np.isfinite(raw).all() or not np.isfinite(targets[mask]).all():
            raise ValueError("nonfinite exact U512 source values")
        return raw, targets, mask

    def close(self):
        self.parquet.close()


def _sequence_moments(targets, predictions, mask):
    from .metric import GlobalWeightedPearson
    from .research import MOMENT_NAMES
    metric = GlobalWeightedPearson()
    metric.update(targets, predictions, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def run_u512() -> dict:
    """Score the predeclared FT-only R pipeline once on exact ordered U512."""
    inspected, _frozen, authorization = verify_authorization()
    admission = verify_admission()
    if any(not (EVIDENCE / "final" / variant / "complete.json").exists()
           for variant in VARIANTS):
        raise PermissionError("complete unconditional A02 final fits required")
    output = EVIDENCE / "u512"
    if (output / "result.json").exists():
        return _json(output / "result.json")
    temporary = EVIDENCE / ".u512_inflight"
    if temporary.exists():
        owner = _json(temporary / "owner.json") if (temporary / "owner.json").exists() else None
        if owner != {"experiment": "A02", "stage": "U512"}:
            raise RuntimeError("unowned A02 U512 temporary directory")
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    write_json(temporary / "owner.json", {"experiment": "A02", "stage": "U512"},
               exclusive=True)
    from .metric import GlobalWeightedPearson
    from .research import paired_comparison
    from .research_residual import corrected_prediction, predict_linear_residual, residual_features
    from .research_scale import routed_specialist_predictions
    metrics = {variant: {name: GlobalWeightedPearson() for name in ("R", "LIN")}
               for variant in VARIANTS}
    moments = {variant: {name: [] for name in ("R", "LIN")} for variant in VARIANTS}
    rows = []
    writers = {}
    reader = None
    try:
        with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                     allow_pickle=False) as arrays:
            scaler = (arrays["mean"].copy(), arrays["scale"].copy())
        gate = _load_gate(inspected)
        reader = U512Reader(inspected, authorization, admission)
        for variant in VARIANTS:
            directory = temporary / variant
            directory.mkdir()
            (directory / "LIN").mkdir()
            for name, destination in (("R", directory), ("LIN", directory / "LIN")):
                writers[(variant, name)] = np.lib.format.open_memmap(
                    destination / "predictions.npy", mode="w+", dtype=np.float32,
                    shape=(inspected["u512"]["processed_rows"], 2))
        with ExitStack() as stack:
            g0 = _load_base_native(stack, "G0", inspected)
            specialists = [_load_base_native(stack, f"E{i}", inspected)
                           for i in range(1, 5)]
            residuals = {variant: [_load_residual_native(
                stack, _residual_directory("final", variant, head), head, inspected)
                for head in (0, 1)] for variant in VARIANTS}
            linear = {}
            for variant in VARIANTS:
                with np.load(_lin_path("final", variant), allow_pickle=False) as arrays:
                    linear[variant] = {name: arrays[name].copy() for name in
                                       ("mean", "scale", "coefficients", "intercept")}
            for index, seq in enumerate(reader.ids):
                raw, targets, mask = reader.get(seq)
                x = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                route, specialist = routed_specialist_predictions(raw, x, gate, specialists)
                base = {"A02-FT": (g0(x), specialist)}
                current_rows = None
                for variant in VARIANTS:
                    features = residual_features(x, route, *base[variant])
                    prediction = features[:, 116:118].copy()
                    for head, model in enumerate(residuals[variant]):
                        prediction = corrected_prediction(prediction, model(features)[:, 0], head)
                    # LIN is always evaluated and retained as its fixed matched control.
                    lin_prediction = predict_linear_residual(linear[variant], features)
                    if not np.isfinite(lin_prediction).all():
                        raise FloatingPointError("nonfinite A02 U512 LIN control")
                    start = index * SEQUENCE_LENGTH
                    predictions = {"R": prediction, "LIN": lin_prediction}
                    for name, values in predictions.items():
                        writers[(variant, name)][start:start + SEQUENCE_LENGTH] = values
                        metrics[variant][name].update(targets, values, mask)
                        packed, sequence_rows = _sequence_moments(targets, values, mask)
                        moments[variant][name].append(packed)
                    current_rows = sequence_rows if current_rows is None else current_rows
                    if sequence_rows != current_rows:
                        raise ValueError("A02 U512 variant row mismatch")
                rows.append(current_rows)
        result = {"schema": "finetune_a02_u512_v1", "status": "complete",
                  "membership_sha256": inspected["u512"]["membership_sha256"],
                  "sequence_count": 512, "processed_rows": 10_240_000,
                  "scored_rows": 10_189_312, "models": {}}
        for variant in VARIANTS:
            directory = temporary / variant
            for name, destination in (("R", directory), ("LIN", directory / "LIN")):
                writers[(variant, name)].flush()
                if getattr(writers[(variant, name)], "_mmap", None) is not None:
                    writers[(variant, name)]._mmap.close()
                np.savez(destination / "moments.npz",
                         seq_ix=np.asarray(reader.ids, np.int64),
                         moments=np.stack(moments[variant][name]),
                         rows=np.asarray(rows, np.int64))
                score = metrics[variant][name].result()
                if score["undefined_targets"] or score["rows"] != 10_189_312:
                    raise ValueError("incomplete A02 exact U512 metric")
                score.update({"processed_rows": 10_240_000, "sequence_count": 512,
                              "membership_sha256": inspected["u512"]["membership_sha256"],
                              "predictions_sha256": file_hash(destination / "predictions.npy"),
                              "moments_sha256": file_hash(destination / "moments.npz")})
                write_json(destination / "metrics.json", score, exclusive=True)
        control = ROOT / "artifacts/runs/universal_compare_u512_20261102/p3/C0-LGB-S17"
        for variant in VARIANTS:
            directory = temporary / variant
            score = _json(directory / "metrics.json")
            comparison = paired_comparison(directory, control)
            lin_score = _json(directory / "LIN/metrics.json")
            result["models"][variant] = {
                "metrics": score,
                "lin_control": lin_score,
                "r_minus_lin": {key: score[key] - lin_score[key]
                                  for key in ("wp_t0", "wp_t1", "wp")},
                "delta_to_control": {key: score[key] - inspected["config"]["comparison"][
                    {"wp_t0": "control_t0", "wp_t1": "control_t1", "wp": "control_mean"}[key]]
                    for key in ("wp_t0", "wp_t1", "wp")},
                "paired_bootstrap": comparison,
            }
        write_json(temporary / "result.json", result, exclusive=True)
        if output.exists():
            raise FileExistsError("A02 U512 output appeared during scoring")
        temporary.rename(output)
        return result
    finally:
        if reader is not None:
            reader.close()
        for values in writers.values():
            try:
                values.flush()
            except BaseException:
                pass


def _format_metric(value: float) -> str:
    return f"{value:.6f}".replace(".", ",")


def publish() -> dict:
    """Replace the existing A02 FT-only plan row under the shared document lock."""
    verify_authorization()
    result_path = EVIDENCE / "u512/result.json"
    result = _json(result_path)
    if (result.get("status") != "complete"
            or result.get("membership_sha256")
            != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"):
        raise ValueError("complete exact A02 U512 result required")
    from .research_parallel import _file_lock
    lock = ROOT / "artifacts/coordination/parallel_workers_v1/model_results.lock"
    document = ROOT / "docs/model_results.md"
    labels = {"A02-FT": "A02-FT-only: G0 + fine-tune специалистов + R"}
    with _file_lock(lock, 10):
        text = document.read_text(encoding="utf-8")
        if text.count("| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Прирост к контролю | Submissions | Итог |") != 1:
            raise ValueError("model_results must retain one canonical table")
        for variant, label in labels.items():
            prefix = f"| {label} |"
            lines = [line for line in text.splitlines() if line.startswith(prefix)]
            if len(lines) != 1:
                raise ValueError(f"expected exactly one existing plan row: {label}")
            entry = result["models"][variant]
            score, delta = entry["metrics"], entry["delta_to_control"]["wp"]
            link = f"../artifacts/runs/finetune_a02_20261102/u512/{variant}/metrics.json"
            replacement = (f"| [{label}]({link}) | U512 | {_format_metric(score['wp_t0'])} | "
                           f"{_format_metric(score['wp_t1'])} | **{_format_metric(score['wp'])}** | "
                           f"**{_format_metric(delta)}** |  | Сопоставимый development-результат |")
            text = text.replace(lines[0], replacement)
        temporary = document.with_suffix(".md.a02.tmp")
        temporary.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")
        os.replace(temporary, document)
    marker = {"status": "published", "result_sha256": file_hash(result_path),
              "model_results_sha256": file_hash(document), "rows": list(labels.values())}
    write_json(EVIDENCE / "publication.json", marker, exclusive=True)
    return marker


def status() -> dict:
    plan = training_plan()
    completed = [role for role in BASE_ROLES if _fit_complete(_fit_directory(role))]
    oof = sum(_residual_complete(_residual_directory("oof", variant, head, fold))
              is not None for fold in range(4) for variant in VARIANTS for head in (0, 1))
    final = sum(_residual_complete(_residual_directory("final", variant, head))
                is not None for variant in VARIANTS for head in (0, 1))
    return {"experiment": "A02", "scientific_freeze": FREEZE.exists(),
            "authorization": AUTHORIZATION.exists(), "resource_admission": ADMISSION.exists(),
            "base_completed": completed, "base_total": len(BASE_ROLES),
            "meta_predictions": all((_meta_directory(variant) / "manifest.json").exists()
                                    for variant in VARIANTS),
            "oof_completed": oof, "oof_total": 8,
            "final_completed": final, "final_total": 2,
            "u512_complete": (EVIDENCE / "u512/result.json").exists(),
            "published": (EVIDENCE / "publication.json").exists(),
            "remaining_declared_fits": plan["fit_count"] - len(completed) - oof - final,
            "data_opened": False}
