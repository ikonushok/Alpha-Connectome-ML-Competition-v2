"""Prepare the repository-only U512-clean F01 A16 final-refit split.

This command never opens Parquet files and never trains a model.  It combines
the frozen train census, the unchanged Meta2048 membership, and the previously
frozen valid census into one exact final-refit membership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import tomllib


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CENSUS = ROOT / "artifacts/runs/research_20261101/source_index.json"
ORIGINAL_SPLIT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json"
VALID_PROTOCOL = (
    ROOT
    / "artifacts/runs/research_v2/a18_e10_50_50_20261109"
    / "valid_transfer_20261109/protocol.r2.freeze.json"
)
U512 = ROOT / "configs/universal_compare_u512.json"
OUTPUT = ROOT / "configs/experiment_f01_a16_alldata_v1.split.candidate.json"
LABEL_OUTPUT = ROOT / "artifacts/runs/f01_a16_alldata_20261109/valid_scale_labels.json"
TRAIN_LABELS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/scale_labels.json"
SPLIT_FREEZE = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
READER_FREEZE = ROOT / "configs/experiment_f01_a16_alldata_v1.reader.freeze.json"
TRANSFER_FREEZE = ROOT / "configs/experiment_f01_a16_transfer_v1.recipe.freeze.json"
FOLDS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json"
BASE_META = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
A10C_RUN = ROOT / "artifacts/runs/residual_catboost_a10c_20261102"
A10L_RUN = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2"
A11L_RUN = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L"
A14_RUN = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104"
A16_RUN = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16"

EXPECTED_FILES = {
    TRAIN_CENSUS: "cfd5c18b9c19d4cd4b8e220767b6efb14c3dea23c0419b4a51ba8011cb2a66d3",
    ORIGINAL_SPLIT: "5d550b49549e93be3da330a109217d9e39884186feddefc5bea51c978c2ce9da",
    VALID_PROTOCOL: "b59dc9e4a16a60f83c3e6cf546d57a3ab8ab607a0b9f3b8a5224ddaf09584452",
    U512: "dcfb030a19372917637826f01e790ef4b708b943ae4496b62d19ee2c0f440874",
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bind_file(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": file_hash(path),
        "bytes": path.stat().st_size,
    }


def bind_completed_pair(directory: Path, extension: str) -> dict:
    complete_path = directory / "complete.json"
    complete = read_json(complete_path)
    if complete.get("status") != "complete" or not complete.get("attempt"):
        raise ValueError(f"incomplete frozen pair: {directory}")
    attempt = directory / complete["attempt"]
    models = [attempt / f"t{target}.{extension}" for target in range(2)]
    observed = [file_hash(path) for path in models]
    if observed != complete.get("models_sha256"):
        raise ValueError(f"frozen model hashes changed: {directory}")
    fit = attempt / "fit.json"
    if file_hash(fit) != complete.get("fit_sha256"):
        raise ValueError(f"frozen fit hash changed: {directory}")
    return {
        "complete": bind_file(complete_path),
        "attempt": complete["attempt"],
        "fit": bind_file(fit),
        "models": {f"t{target}": bind_file(path) for target, path in enumerate(models)},
    }


def build_candidate() -> dict:
    observed = {path: file_hash(path) for path in EXPECTED_FILES}
    changed = {
        path.relative_to(ROOT).as_posix(): {"expected": EXPECTED_FILES[path], "actual": digest}
        for path, digest in observed.items()
        if digest != EXPECTED_FILES[path]
    }
    if changed:
        raise ValueError(f"frozen source changed: {changed}")

    source_index = read_json(TRAIN_CENSUS)
    original = read_json(ORIGINAL_SPLIT)
    valid = read_json(VALID_PROTOCOL)
    u512 = read_json(U512)

    train_census = [[int(seq), int(group)] for seq, group in source_index["census"]]
    train = [seq for seq, _ in train_census]
    meta = [int(seq) for seq in original["memberships"]["meta"]]
    valid_ids = [int(seq) for seq in valid["ordered_seq_ix"]]
    u512_ids = [int(seq) for seq in u512["ordered_seq_ix"]]

    if len(train) != 10_607 or len(set(train)) != len(train):
        raise ValueError("train census is not exact unique Train10607")
    if canonical_hash(train_census) != "1b94ea7bac0cb458c034b9ec2d04ecf12a70e31a42b7b39b334841d3ad179109":
        raise ValueError("train census membership changed")
    if len(meta) != 2_048 or len(set(meta)) != len(meta):
        raise ValueError("Meta2048 is not exact and unique")
    if canonical_hash(meta) != "8b4f8818071aa6a851006c18df3f8a5a4f4dbec5ec307a3b5686c978ffed1fee":
        raise ValueError("Meta2048 membership changed")
    if len(valid_ids) != 1_873 or canonical_hash(valid_ids) != valid["membership_sha256"]:
        raise ValueError("valid census membership changed")
    if len(u512_ids) != 512 or canonical_hash(u512_ids) != u512["membership_sha256"]:
        raise ValueError("U512 membership changed")

    meta_set = set(meta)
    u512_set = set(u512_ids)
    valid_set = set(valid_ids)
    if not u512_set <= set(train) or u512_set & valid_set or u512_set & meta_set:
        raise ValueError("U512 must be an exact train-source holdout disjoint from Base/Meta/valid")
    base_train = [seq for seq in train if seq not in meta_set and seq not in u512_set]
    base_valid = valid_ids
    base = base_train + base_valid
    if len(base_train) != 8_047 or len(base_valid) != 1_873 or len(base) != 9_920:
        raise ValueError("unexpected final Base counts")
    if len(set(base)) != len(base) or set(base) & meta_set:
        raise ValueError("final Base is duplicated or overlaps Meta")
    if set(train) & set(valid_ids):
        raise ValueError("train and valid censuses overlap")
    if len(set(base) | meta_set | u512_set) != 12_480:
        raise ValueError("Base/Meta/U512 do not partition all labeled sequences")

    memberships = {"base": base, "meta": meta}
    result = {
        "schema": "f01_a16_alldata_split_candidate_v1",
        "status": "candidate_pending_valid_scale_labels_recipe_freeze_review_and_run_permission",
        "frozen": False,
        "run_permission": False,
        "purpose": "one final A16-family refit with exact U512 preserved as the immutable common control",
        "ordering": {
            "base": "train census order excluding unchanged Meta2048 and exact U512, followed by full valid source order",
            "meta": "unchanged exact ordered Meta2048",
            "u512": "unchanged exact order from configs/universal_compare_u512.json; never enters fit or Meta selection",
            "training_epoch_order": "unchanged seed17 SHA256 epoch ordering from the A16 ancestor recipe",
        },
        "memberships": memberships,
        "counts": {
            "base": len(base),
            "base_train": len(base_train),
            "base_valid": len(base_valid),
            "meta": len(meta),
            "u512": len(u512_ids),
            "fit_and_meta": len(set(base) | meta_set),
            "all_labeled": len(set(base) | meta_set | u512_set),
        },
        "hashes": {
            "base_membership_sha256": canonical_hash(base),
            "meta_membership_sha256": canonical_hash(meta),
            "memberships_sha256": canonical_hash(memberships),
            "train_census_sha256": canonical_hash(train_census),
            "valid_census_membership_sha256": canonical_hash(valid_ids),
            "base_valid_membership_sha256": canonical_hash(base_valid),
            "u512_membership_sha256": canonical_hash(u512_ids),
        },
        "overlap_audit": {
            "base_meta": len(set(base) & meta_set),
            "train_valid": len(set(train) & set(valid_ids)),
            "u512_base": len(set(u512_ids) & set(base)),
            "u512_meta": len(set(u512_ids) & meta_set),
            "u512_train_census": len(u512_set & set(train)),
        },
        "source_bindings": {
            path.relative_to(ROOT).as_posix(): digest for path, digest in observed.items()
        },
        "data_bindings": {
            "train": {
                "bytes": 29_240_219_011,
                "rows": 212_140_000,
                "row_groups": 10_607,
                "sequence_length": 20_000,
                "footer_sha256": "98006ccd48bce08686386ee65c63bcb3544e02913bdb564ff87dfe9262084efd",
                "body_hash": "not_computed",
            },
            "valid": {
                "bytes": valid["source"]["bytes"],
                "rows": 37_460_000,
                "row_groups": 1_873,
                "sequence_length": 20_000,
                "footer_sha256": valid["source"]["footer_sha256"],
                "body_hash": valid["source"]["body_hash"],
            },
        },
        "scientific_consequences": {
            "u512_enters_fit": False,
            "u512_overlap_count": len(set(u512_ids) & set(base)),
            "u512_role": "immutable exact ordered common control for every comparable result",
            "u512_after_fit": "score exactly once only after Meta leader freeze and explicit U512 authorization",
            "valid_is_scored": "forbidden as a feature, loss mask, gate input, or selection signal",
            "valid_training_mask": "need_prediction only; every row still advances causal state",
            "remaining_local_holdout": "exact U512, disjoint from Base9920 and Meta2048",
        },
        "blockers": [
            "A16 ancestor graph must be rebound to the new Base/scaler/gate and unchanged Meta folds",
            "recipe freeze, GPU/RAM/disk preflight, leakage review, and explicit run permission are absent",
        ],
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def rank(namespace: str, seed: int, seq_ix: int) -> str:
    payload = f"{namespace}\n{seed}\n{seq_ix}\n".encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def build_valid_scale_labels(candidate: dict) -> dict:
    """Read only service/target columns from valid Parquet; never fit or score."""
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pyarrow.parquet as pq

    from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS, inspect_parquet
    from alpha_connectome.paths import load_data_paths
    from alpha_connectome.research_scale import Q_VALUES, true_scale_label

    paths = load_data_paths()
    train_info = inspect_parquet(paths.train, "train")
    valid_info = inspect_parquet(paths.valid, "valid")
    expected_train = candidate["data_bindings"]["train"]
    expected_valid = candidate["data_bindings"]["valid"]
    for name, observed, expected in (
        ("train", train_info, expected_train), ("valid", valid_info, expected_valid)
    ):
        for field in ("bytes", "rows", "row_groups", "sequence_length", "footer_sha256"):
            if observed[field] != expected[field]:
                raise ValueError(
                    f"{name} {field} changed: {observed[field]!r} != {expected[field]!r}"
                )

    train_labels_document = read_json(TRAIN_LABELS)
    train_labels = {int(seq): int(label) for seq, label in train_labels_document["labels"].items()}
    if (
        len(train_labels) != 10_607
        or canonical_hash(train_labels_document["labels"])
        != "c0127a4c61cff17b00a72117c9c9cb065ab75e8a051c14d4c419a6ba6b710695"
    ):
        raise ValueError("frozen Train10607 scale labels changed")

    valid_ids = [int(seq) for seq in read_json(VALID_PROTOCOL)["ordered_seq_ix"]]
    labels: dict[str, int] = {}
    counts = np.zeros(len(Q_VALUES), dtype=np.int64)
    started = time.monotonic()
    with pq.ParquetFile(paths.valid) as parquet:
        for group, expected_seq in enumerate(valid_ids):
            table = parquet.read_row_group(
                group,
                columns=["seq_ix", "step_in_seq", "need_prediction", "t0", "t1"],
                use_threads=False,
            )
            seq = table["seq_ix"].to_numpy()
            steps = table["step_in_seq"].to_numpy()
            need = table["need_prediction"].to_numpy()
            if (
                len(seq) != SEQUENCE_LENGTH
                or np.any(seq != expected_seq)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype))
                or need.dtype != np.bool_
                or not np.array_equal(need, steps >= WARMUP_STEPS)
            ):
                raise ValueError(f"valid row group {group} violates the sequence contract")
            targets = np.ascontiguousarray(
                np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]),
                dtype=np.float32,
            )
            label = true_scale_label(targets)
            labels[str(expected_seq)] = label
            counts[label] += 1
            if (group + 1) % 128 == 0:
                print(
                    json.dumps(
                        {"valid_labeled": group + 1, "counts_q1_q4": counts.tolist()}
                    ),
                    flush=True,
                )

    base = candidate["memberships"]["base"]
    meta = candidate["memberships"]["meta"]
    combined_labels = dict(train_labels)
    combined_labels.update({int(seq): label for seq, label in labels.items()})
    if len(combined_labels) != 12_480:
        raise ValueError("combined train+valid scale labels are incomplete")
    base_counts = [sum(combined_labels[seq] == label for seq in base) for label in range(4)]
    meta_counts = [sum(combined_labels[seq] == label for seq in meta) for label in range(4)]

    gate_train: list[int] = []
    for label in range(4):
        pool = [seq for seq in base if combined_labels[seq] == label]
        pool.sort(
            key=lambda seq: (
                rank(f"global_scale_specialists_residual_v1/gate/q{label + 1}", 17, seq),
                seq,
            )
        )
        if len(pool) < 96:
            raise ValueError(f"not enough q{label + 1} sequences for the frozen gate recipe")
        gate_train.extend(pool[:96])
    gate_train.sort(
        key=lambda seq: (rank("global_scale_specialists_residual_v1/gate/order", 17, seq), seq)
    )
    if len(gate_train) != 384 or len(set(gate_train)) != 384 or set(gate_train) & set(meta):
        raise ValueError("invalid F01 gate training membership")

    result = {
        "schema": "f01_a16_alldata_valid_scale_labels_v1",
        "status": "complete_no_fit_no_scoring",
        "scope": "valid Parquet service columns and t0/t1 only",
        "columns_read": ["seq_ix", "step_in_seq", "need_prediction", "t0", "t1"],
        "is_scored_read": False,
        "features_read": False,
        "training_or_fit": False,
        "scoring": False,
        "source": {"train": train_info, "valid": valid_info},
        "split_candidate_sha256": file_hash(OUTPUT),
        "split_payload_sha256": candidate["payload_sha256"],
        "q_values": Q_VALUES.tolist(),
        "valid_labels": labels,
        "valid_counts_q1_q4": counts.tolist(),
        "valid_labels_sha256": canonical_hash(labels),
        "base_counts_q1_q4": base_counts,
        "meta_counts_q1_q4": meta_counts,
        "gate_train_seq_ix": gate_train,
        "gate_train_membership_sha256": canonical_hash(gate_train),
        "gate_validation": "unchanged Meta fold 0; not read or evaluated in this action",
        "processed_sequences": len(labels),
        "processed_rows": len(labels) * SEQUENCE_LENGTH,
        "elapsed_seconds": time.monotonic() - started,
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def build_split_freeze(candidate: dict, label_result: dict) -> dict:
    if label_result.get("status") != "complete_no_fit_no_scoring":
        raise ValueError("valid scale-label evidence is incomplete")
    valid_census = [int(seq) for seq in read_json(VALID_PROTOCOL)["ordered_seq_ix"]]
    valid_labels = {int(seq): int(label) for seq, label in label_result["valid_labels"].items()}
    if (
        label_result.get("processed_sequences") != 1_873
        or set(valid_labels) != set(valid_census)
        or any(label not in range(4) for label in valid_labels.values())
    ):
        raise ValueError("valid scale labels do not cover exact Valid1873")
    if label_result.get("is_scored_read") is not False or label_result.get("features_read") is not False:
        raise ValueError("valid scale-label evidence read forbidden columns")

    train_document = read_json(TRAIN_LABELS)
    train_labels = {int(seq): int(label) for seq, label in train_document["labels"].items()}
    combined_labels = {**train_labels, **valid_labels}
    base, meta = candidate["memberships"]["base"], candidate["memberships"]["meta"]
    base_counts = [sum(combined_labels[seq] == label for seq in base) for label in range(4)]
    meta_counts = [sum(combined_labels[seq] == label for seq in meta) for label in range(4)]
    base_valid = base[-candidate["counts"]["base_valid"] :]
    base_valid_counts = [sum(valid_labels[seq] == label for seq in base_valid) for label in range(4)]
    if sum(base_counts) != 9_920 or sum(meta_counts) != 2_048 or sum(base_valid_counts) != 1_873:
        raise ValueError("Base9920/Meta2048 scale counts are inconsistent")
    gate_train = []
    for label in range(4):
        pool = [seq for seq in base if combined_labels[seq] == label]
        pool.sort(
            key=lambda seq: (
                rank(f"global_scale_specialists_residual_v1/gate/q{label + 1}", 17, seq),
                seq,
            )
        )
        gate_train.extend(pool[:96])
    gate_train.sort(
        key=lambda seq: (rank("global_scale_specialists_residual_v1/gate/order", 17, seq), seq)
    )
    if len(gate_train) != 384 or len(set(gate_train)) != 384 or set(gate_train) & set(meta):
        raise ValueError("invalid Base9920 gate membership")

    folds = read_json(FOLDS)
    if (
        folds.get("folds_sha256")
        != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"
        or {seq for values in folds["folds"].values() for seq in values}
        != set(candidate["memberships"]["meta"])
    ):
        raise ValueError("unchanged Meta2048 folds differ")

    result = {
        "schema": "f01_a16_alldata_split_freeze_v1",
        "status": "frozen_split_only_recipe_pending",
        "frozen": True,
        "run_permission": False,
        "authorization_scope": "user 'го' on 2026-11-09 authorized Parquet preflight and split preparation, not fit",
        "purpose": candidate["purpose"],
        "seed": 17,
        "memberships": candidate["memberships"],
        "counts": candidate["counts"],
        "class_counts_q1_q4": {
            "base": base_counts,
            "meta": meta_counts,
            "base_valid_component": base_valid_counts,
            "valid_census_including_u512": label_result["valid_counts_q1_q4"],
        },
        "hashes": candidate["hashes"],
        "ordering": candidate["ordering"],
        "meta_folds": {
            "path": FOLDS.relative_to(ROOT).as_posix(),
            "file_sha256": file_hash(FOLDS),
            "folds_sha256": folds["folds_sha256"],
            "fold_counts": folds["fold_counts"],
        },
        "scale_labels": {
            "train_path": TRAIN_LABELS.relative_to(ROOT).as_posix(),
            "train_file_sha256": file_hash(TRAIN_LABELS),
            "train_labels_sha256": "c0127a4c61cff17b00a72117c9c9cb065ab75e8a051c14d4c419a6ba6b710695",
            "valid_path": LABEL_OUTPUT.relative_to(ROOT).as_posix(),
            "valid_file_sha256": file_hash(LABEL_OUTPUT),
            "valid_labels_sha256": label_result["valid_labels_sha256"],
            "reuse_scope": "raw Valid1873 labels only; stale derived Base10432 fields are ignored",
            "gate_train_membership_sha256": canonical_hash(gate_train),
            "gate_train_seq_ix": gate_train,
        },
        "data_bindings": candidate["data_bindings"],
        "source_bindings": {
            **candidate["source_bindings"],
            LABEL_OUTPUT.relative_to(ROOT).as_posix(): file_hash(LABEL_OUTPUT),
            TRAIN_LABELS.relative_to(ROOT).as_posix(): file_hash(TRAIN_LABELS),
            FOLDS.relative_to(ROOT).as_posix(): file_hash(FOLDS),
            Path(__file__).resolve().relative_to(ROOT).as_posix(): file_hash(Path(__file__)),
        },
        "overlap_audit": candidate["overlap_audit"],
        "scientific_consequences": candidate["scientific_consequences"],
        "recipe_status": "draft; no fit permitted until implementation, recipe, resources and reviews are frozen",
        "remaining_blockers": [
            "bind the complete A16 ancestor recipe and all new callers to this split SHA",
            "implement and test the two-source sequence reader and F01 orchestration",
            "run GPU/VRAM/RAM/disk preflight after recipe freeze",
            "complete leakage and validation reviews",
            "obtain a separate explicit run command naming the final freeze SHA",
        ],
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def build_reader_freeze(candidate: dict, split_freeze: dict) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from alpha_connectome.f01_data import validate_f01_source_map
    from alpha_connectome.paths import DEFAULT_CONFIG, load_data_paths

    if (
        split_freeze.get("status") != "frozen_split_only_recipe_pending"
        or split_freeze.get("memberships") != candidate["memberships"]
        or split_freeze.get("overlap_audit", {}).get("u512_base") != 0
        or split_freeze.get("overlap_audit", {}).get("u512_meta") != 0
    ):
        raise ValueError("exact F01 split freeze changed")
    train_census = read_json(TRAIN_CENSUS)["census"]
    train_index = {int(seq): int(group) for seq, group in train_census}
    valid_ids = candidate["memberships"]["base"][-candidate["counts"]["base_valid"] :]
    valid_census = [int(seq) for seq in read_json(VALID_PROTOCOL)["ordered_seq_ix"]]
    valid_index = {seq: group for group, seq in enumerate(valid_census)}
    valid_set = set(valid_ids)
    flat = candidate["memberships"]["base"] + candidate["memberships"]["meta"]
    source_by_seq = {seq: "valid" if seq in valid_set else "train" for seq in flat}
    validate_f01_source_map(candidate["memberships"], source_by_seq)
    indices = {
        "train": {str(seq): train_index[seq] for seq in flat if source_by_seq[seq] == "train"},
        "valid": {str(seq): valid_index[seq] for seq in valid_ids},
    }
    paths = load_data_paths()
    tree_backends = {
        "A10C": {
            "config": "configs/experiment_catboost_residual_v1.toml",
            "implementation": "src/alpha_connectome/research_catboost_residual.py",
            "frozen_backend": "CatBoost task_type=CPU, thread_count=8",
            "gpu_policy_compatible": False,
        },
        "A10L": {
            "config": "configs/experiment_lgb_residual_v1.toml",
            "implementation": "src/alpha_connectome/research_lgb_residual.py",
            "frozen_backend": "LightGBM device_type=cpu, tree_learner=serial, num_threads=8",
            "gpu_policy_compatible": False,
        },
        "A11L": {
            "config": "configs/experiment_lgb_specialists_v1.toml",
            "implementation": "src/alpha_connectome/research_lgb_specialists.py",
            "frozen_backend": "LightGBM device_type=cpu, tree_learner=serial, num_threads=8",
            "gpu_policy_compatible": False,
        },
    }
    for entry in tree_backends.values():
        entry["config_sha256"] = file_hash(ROOT / entry["config"])
        entry["implementation_sha256"] = file_hash(ROOT / entry["implementation"])

    source_map_serialized = {str(seq): source_by_seq[seq] for seq in sorted(source_by_seq)}
    result = {
        "schema": "f01_a16_alldata_reader_freeze_v1",
        "status": "frozen_reader_recipe_blocked_by_training_device_policy",
        "run_permission": False,
        "data_access_permission": False,
        "scoring_permission": False,
        "submission_permission": False,
        "memberships_sha256": candidate["hashes"]["memberships_sha256"],
        "split_freeze": {
            "path": SPLIT_FREEZE.relative_to(ROOT).as_posix(),
            "file_sha256": file_hash(SPLIT_FREEZE),
            "payload_sha256": split_freeze["payload_sha256"],
        },
        "reader": {
            "path": "src/alpha_connectome/f01_data.py",
            "sha256": file_hash(ROOT / "src/alpha_connectome/f01_data.py"),
            "class": "TwoSourceBaseMetaReader",
            "read_columns": [
                "seq_ix", "step_in_seq", "need_prediction", "FEATURE_NAMES", "TARGET_NAMES"
            ],
            "forbidden_column": "is_scored",
        },
        "source_by_seq": source_map_serialized,
        "source_map_sha256": canonical_hash(source_map_serialized),
        "indices": indices,
        "indices_sha256": canonical_hash(indices),
        "source_counts": {
            "train": sum(role == "train" for role in source_by_seq.values()),
            "valid": sum(role == "valid" for role in source_by_seq.values()),
        },
        "resolved_paths": {"train": str(paths.train), "valid": str(paths.valid)},
        "path_config": {
            "path": DEFAULT_CONFIG.relative_to(ROOT).as_posix(),
            "sha256": file_hash(DEFAULT_CONFIG),
        },
        "data_bindings": split_freeze["data_bindings"],
        "device_policy_audit": {
            "policy": "AGENTS.md requires every neural, boosting, gate, regressor and learned blend fit on GPU",
            "policy_file_sha256": file_hash(ROOT / "AGENTS.md"),
            "historical_tree_components": tree_backends,
            "verdict": "BLOCK",
            "reason": "an exact A16 all-data refit would execute three frozen CPU tree recipes",
        },
        "allowed_successor_without_cpu_fit": {
            "id": "F01-A16-TRANSFER",
            "description": "GPU-refit G/E on Base9920 while exact U512 stays disjoint; reuse frozen A10C/A10L/A11L fold/final trees; evaluate transfer on Meta2048; select blends on GPU only",
            "status": "proposal requiring explicit user decision and a new recipe freeze",
        },
        "blocked_successor": {
            "id": "F01-A16-ALLDATA exact refit",
            "unblock_requires": "explicit user override permitting the three historical CPU tree fits, or a separately frozen GPU tree recipe acknowledged as a different model",
        },
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def build_transfer_freeze() -> dict:
    if not SPLIT_FREEZE.is_file() or not READER_FREEZE.is_file():
        raise FileNotFoundError("F01 split and reader freezes are required")
    split = read_json(SPLIT_FREEZE)
    reader = read_json(READER_FREEZE)
    split_payload = dict(split)
    split_digest = split_payload.pop("payload_sha256", None)
    reader_payload = dict(reader)
    reader_digest = reader_payload.pop("payload_sha256", None)
    if (
        split_digest != canonical_hash(split_payload)
        or reader_digest != canonical_hash(reader_payload)
        or split.get("hashes", {}).get("memberships_sha256")
        != reader.get("memberships_sha256")
        or split.get("overlap_audit", {}).get("u512_base") != 0
        or split.get("overlap_audit", {}).get("u512_meta") != 0
    ):
        raise ValueError("F01 split/reader binding changed")

    folds = read_json(FOLDS)
    if (
        folds.get("fold_counts") != [512, 512, 512, 512]
        or folds.get("folds_sha256")
        != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"
        or folds.get("split_membership_sha256")
        != "e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8"
    ):
        raise ValueError("historical Meta folds changed")

    base_config_path = ROOT / "configs/experiment_v1.toml"
    base_config = tomllib.loads(base_config_path.read_text(encoding="utf-8"))
    neural = base_config["neural_training"]
    base_models = base_config["base_models"]
    expected = {
        "seed": 17,
        "layers": 2,
        "hidden_size": 64,
        "epochs": 3,
        "batch_sequences": 8,
        "chunk_steps": 256,
        "gradient_clip": 1.0,
    }
    observed = {key: base_models[key] for key in expected}
    if observed != expected or neural["dtype"] != "float32":
        raise ValueError("ancestor G/E recipe changed")

    a10c_oof = {
        str(fold): bind_completed_pair(A10C_RUN / f"oof/fold{fold}/A10C", "cbm")
        for fold in range(4)
    }
    a10l_oof = {
        str(fold): bind_completed_pair(A10L_RUN / f"oof/fold{fold}/A10L", "txt")
        for fold in range(4)
    }
    lin_oof = {
        str(fold): {
            "model": bind_file(BASE_META / f"oof/fold{fold}/LIN.npz"),
            "membership": bind_file(BASE_META / f"oof/fold{fold}/membership.json"),
        }
        for fold in range(4)
    }
    meta = [int(seq) for seq in split["memberships"]["meta"]]
    membership_checks = []
    for fold in range(4):
        held = {int(seq) for seq in folds["folds"][str(fold)]}
        expected_train = [seq for seq in meta if seq not in held]
        if len(held) != 512 or len(expected_train) != 1_536:
            raise ValueError(f"invalid Meta fold membership: {fold}")
        records = {
            "A10C": read_json(ROOT / a10c_oof[str(fold)]["fit"]["path"])[
                "training_sequences"
            ],
            "A10L": read_json(ROOT / a10l_oof[str(fold)]["fit"]["path"])[
                "training_sequences"
            ],
        }
        lin_membership = read_json(BASE_META / f"oof/fold{fold}/membership.json")
        records["LIN"] = lin_membership["train"]
        lin_holdout = [int(seq) for seq in lin_membership["holdout"]]
        if len(lin_holdout) != 512 or set(lin_holdout) != held:
            raise ValueError(f"LIN fold{fold} holdout membership changed")
        for component, ids in records.items():
            ids = [int(seq) for seq in ids]
            if ids != expected_train or set(ids) & held:
                raise ValueError(f"{component} fold{fold} training membership changed")
            membership_checks.append(
                {
                    "component": component,
                    "held_fold": fold,
                    "training_count": len(ids),
                    "training_membership_sha256": canonical_hash(ids),
                    "held_overlap": 0,
                }
            )

    a11_result_path = A11L_RUN / "oof/full/result.json"
    a11_result = read_json(a11_result_path)
    if (
        len(a11_result.get("seq_ix", ())) != 2_048
        or canonical_hash(a11_result["seq_ix"])
        != "8b4f8818071aa6a851006c18df3f8a5a4f4dbec5ec307a3b5686c978ffed1fee"
        or a11_result.get("prediction_sha256", {}).get("LIN")
        != "9d125b5f3d6a775539eff8b27aadde63e0223552d4d78932ae6d593cd9e66f1e"
    ):
        raise ValueError("frozen A11L OOF source changed")
    a11_oof_prediction = A11L_RUN / "oof/full/LIN.npy"
    if file_hash(a11_oof_prediction) != a11_result["prediction_sha256"]["LIN"]:
        raise ValueError("A11L OOF prediction file changed")

    old_a16_selection_path = A16_RUN / "meta/selection.json"
    old_a16_selection = read_json(old_a16_selection_path)
    if old_a16_selection.get("status") != "selected":
        raise ValueError("old A16 control is not selected")
    u512_control_path = A16_RUN / "u512/metrics.json"
    u512_control = read_json(u512_control_path)
    if (
        u512_control.get("membership_sha256")
        != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
        or u512_control.get("sequence_count") != 512
        or u512_control.get("wp") != 0.429949358224216
        or file_hash(A16_RUN / "u512/predictions.npy")
        != u512_control.get("predictions_sha256")
    ):
        raise ValueError("exact U512 control binding changed")

    final_lin = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz"
    result = {
        "schema": "f01_a16_transfer_recipe_freeze_v1",
        "status": "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION",
        "experiment_id": "F01-A16-TRANSFER",
        "run_permission": False,
        "data_access_permission": False,
        "meta_generation_permission": False,
        "meta_selection_permission": False,
        "u512_permission": False,
        "submission_permission": False,
        "task_spec": {
            "goal": "Refit only G/E1-E4 on Base9920, preserve exact U512 as the common control, and test whether the frozen A16 residual graph transfers on Meta2048.",
            "non_goals": "No tree/residual refit, no gate refit, no U512 access before Meta leader freeze, no Screen/Confirm, no submission, no second seed or checkpoint selection.",
            "user_authority": "2026-11-09: user approved implementing and freezing the F01 fit/Meta runner with 'го'; this is not run permission.",
            "source_of_truth": "docs/data_contract.md; F01 split/reader freezes; immutable ancestor artifacts bound below.",
            "knowledge_destination": "docs/working_plans/f01_a16_alldata_20261109.md and one F01 evidence set after separate run permission.",
            "primary_role": "agents/experiment_manager.md",
            "reviewer": "agents/leakage_reproducibility_reviewer.md",
            "validation_target": "Static implementation freeze and synthetic CUDA contracts only; no fit or data read.",
        },
        "split": {
            "base_sequences": 9_920,
            "meta_sequences": 2_048,
            "u512_sequences": 512,
            "memberships_sha256": split["hashes"]["memberships_sha256"],
            "split_freeze": bind_file(SPLIT_FREEZE),
            "split_payload_sha256": split["payload_sha256"],
            "reader_freeze": bind_file(READER_FREEZE),
            "reader_payload_sha256": reader["payload_sha256"],
            "meta_folds": bind_file(FOLDS),
            "meta_folds_sha256": folds["folds_sha256"],
            "u512_overlap": {"base": 0, "meta": 0},
            "u512_consequence": "immutable exact common control; never fit/tune, score only after Meta leader freeze and separate authorization",
        },
        "trainable_stages": {
            "stages": ["base_scaler", "G", "E1", "E2", "E3", "E4", "A14_weights", "A16_weights"],
            "gpu_fit_required": ["G", "E1", "E2", "E3", "E4", "A14_weights", "A16_weights"],
            "cpu_allowed": ["base_scaler moments", "I/O", "feature preparation", "hashing", "orchestration"],
            "forbidden_refits": ["scale gate", "A10C", "A10L", "LIN residual", "A11L"],
        },
        "new_base_ge_recipe": {
            "ancestor_config": bind_file(base_config_path),
            "source_closure": [
                bind_file(ROOT / "src/alpha_connectome/research_neural.py"),
                bind_file(ROOT / "src/alpha_connectome/research_scale_experiment.py"),
                bind_file(ROOT / "src/alpha_connectome/features.py"),
                bind_file(ROOT / "src/alpha_connectome/metric.py"),
            ],
            "models": ["G", "E1", "E2", "E3", "E4"],
            "architecture": {"family": "GRU", "layers": 2, "hidden_size": 64, "outputs": 2},
            "training": {
                "dtype": "float32",
                "seed": 17,
                "epochs": 3,
                "checkpoint": "epoch 3 only; no metric-based selection",
                "optimizer": "AdamW lr=0.001 betas=(0.9,0.999) eps=1e-8 weight_decay=0.0001 on ndim>=2",
                "scheduler": "none",
                "batch_sequences": 8,
                "chunk_steps": 256,
                "gradient_clip": 1.0,
                "device": "CUDA only; deterministic; no AMP/TF32/CPU fallback",
            },
            "loss": "weighted MSE on need_prediction using abs(clipped target), normalized by Base9920 target-wise weight means",
            "ordering": "unchanged seed17 SHA256 epoch ordering over exact Base9920",
        },
        "dual_scaler_contract": {
            "new_ge_scaler": "fit population mean/std on every row of Base9920; used only by new G/E1-E4",
            "frozen_residual_raw112_scaler": bind_file(BASE_META / "scaler.npz"),
            "residual_rule": "A10C/A10L/LIN raw112 block always uses frozen Base6144 scaler; G/E prediction columns come from the new Base9920 models and are clipped float32 without refit",
            "a11l_rule": "A11L-LIN is an unchanged independent X1-S4 branch; reuse its exact saved OOF predictions and final artifact closure",
        },
        "frozen_gate": {
            "model": bind_file(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz"),
            "protocol": bind_file(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/protocol.json"),
            "result": bind_file(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/result.json"),
            "rule": "prefix rows 0..98 raw112 only; no refit; same route feeds E and residual features",
        },
        "frozen_transfer_models": {
            "A10C": {
                "manifest": bind_file(A10C_RUN / "manifest.json"),
                "oof_fold_models": a10c_oof,
                "final": bind_completed_pair(A10C_RUN / "final/A10C", "cbm"),
            },
            "A10L": {
                "manifest": bind_file(A10L_RUN / "manifest.json"),
                "oof_fold_models": a10l_oof,
                "final": bind_completed_pair(A10L_RUN / "final/A10L", "txt"),
            },
            "LIN": {
                "oof_fold_models": lin_oof,
                "final": bind_file(final_lin),
            },
            "A11L_LIN_unchanged_branch": {
                "preparation": bind_file(A11L_RUN.parent / "preparation.json"),
                "base_complete": bind_file(A11L_RUN / "base/complete.json"),
                "meta_manifest": bind_file(A11L_RUN / "meta_predictions/full/manifest.json"),
                "oof_result": bind_file(a11_result_path),
                "oof_predictions": bind_file(a11_oof_prediction),
                "final_complete": bind_file(A11L_RUN / "final/complete.json"),
                "final_pair": bind_file(A11L_RUN / "final/full/pair_complete.json"),
                "final_linear": bind_file(A11L_RUN / "final/full/LIN.npz"),
            },
        },
        "implementation_contract": {
            "scope": "static fail-closed preparation and CUDA residual replay only; no fit, Meta generation, U512 or submission entry point",
            "orchestrator": bind_file(ROOT / "src/alpha_connectome/f01_transfer.py"),
            "cli": bind_file(ROOT / "scripts/prepare_f01_a16_transfer.py"),
            "reader": bind_file(ROOT / "src/alpha_connectome/f01_data.py"),
            "cuda_tree_backend": bind_file(ROOT / "src/alpha_connectome/research_gpu_trees.py"),
            "cuda_linear_backend": bind_file(ROOT / "src/alpha_connectome/research_t01_gpu.py"),
            "contract_tests": bind_file(ROOT / "tests/test_f01_transfer.py"),
            "cuda_backend_tests": bind_file(ROOT / "tests/test_research_gpu_trees.py"),
            "fit_meta_runner": bind_file(ROOT / "src/alpha_connectome/f01_runner.py"),
            "run_cli": bind_file(ROOT / "scripts/run_f01_a16_transfer.py"),
            "runner_tests": bind_file(ROOT / "tests/test_f01_runner.py"),
            "windows_import_order_test": bind_file(ROOT / "tests/test_f01_import_order.py"),
            "reader_freeze_contract_test": bind_file(
                ROOT / "tests/test_prepare_f01_a16_alldata.py"
            ),
            "device_rule": "frozen A10C/A10L tree decisions and LIN prediction execute on CUDA; artifact loading and feature construction may execute on CPU; no research CPU prediction fallback",
            "execution_rule": "fit and Meta run only inside one admitted atomic evidence transaction; exact authorization must bind this recipe file SHA and payload SHA",
            "remaining_before_fit": "repeat preflight after this final freeze, complete reviews, then obtain a separate user run command and materialize its exact authorization",
        },
        "meta_protocol": {
            "membership": "exact ordered unchanged Meta2048",
            "membership_sha256": "8b4f8818071aa6a851006c18df3f8a5a4f4dbec5ec307a3b5686c978ffed1fee",
            "folds": 4,
            "fold_rule": "for held fold k, apply only A10C/A10L/LIN models trained on the other three folds; final models are forbidden",
            "a11l": "reuse exact saved A11L-LIN OOF row order; no refit and no replay with new G/E",
            "a14": "target-wise convex A10C/A10L/LIN simplex, step 0.1; select on the other three folds; exact ties keep first lexicographic weights",
            "a16": "target-wise convex A14/A11L-LIN weight in 0.00..1.00 step 0.01; select on the other three folds; exact ties choose smaller A11L weight",
            "selection_device": "CUDA only for every learned weight selection",
            "replay": "exact float32 predictions, final clip[-2,2], canonical pooled Global WP",
            "frozen_model_membership_audit": {
                "status": "PASS",
                "checks": membership_checks,
            },
        },
        "comparison_and_gate": {
            "control": "replay old A16 sources with the identical nested fold procedure, scorer and GPU selector",
            "old_a14_oof_sources": {
                "A10C": bind_file(A10C_RUN / "oof/A10C.npy"),
                "A10L": bind_file(A10L_RUN / "oof/A10L.npy"),
                "LIN": bind_file(BASE_META / "oof/LIN.npy"),
            },
            "old_a14_oof_provenance": {
                "A10C": bind_file(A10C_RUN / "oof/result.json"),
                "A10L": bind_file(A10L_RUN / "oof/result.json"),
                "LIN": bind_file(BASE_META / "oof/result.json"),
            },
            "old_selection_reference": bind_file(old_a16_selection_path),
            "old_reported_crossfit_reference": old_a16_selection["crossfit"],
            "primary": "new F01 transfer crossfit mean WP > replayed old A16 control mean WP",
            "per_target": "each new-control WP delta >= -0.001",
            "pass_action": "freeze final G/E checkpoints and blend weights, then request one exact U512 comparison against the frozen control",
            "fail_action": "stop before U512; no fallback fit, no second seed, no submission",
        },
        "exact_u512_comparison_binding": {
            "manifest": bind_file(U512),
            "membership_sha256": "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d",
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "control": {
                "name": "A16-ENS: A14 + A11L-LIN",
                "wp_t0": 0.42192935003564674,
                "wp_t1": 0.4379693664127852,
                "wp": 0.429949358224216,
                "metrics": bind_file(u512_control_path),
                "predictions": bind_file(A16_RUN / "u512/predictions.npy"),
            },
            "scorer": bind_file(ROOT / "src/alpha_connectome/metric.py"),
            "mask": "need_prediction",
            "dtype": "float32",
            "clip": [-2.0, 2.0],
            "weight": "abs(clipped target)",
            "authorization": "closed now; one exact score only after Meta leader freeze and separate user command",
        },
        "artifact_lifecycle": {
            "evidence_root": "artifacts/runs/f01_a16_transfer_20261109",
            "required_before_run": ["implementation", "resource preflight", "leakage review", "validation review", "explicit authorization naming this freeze SHA"],
            "required_evidence": ["ledger", "environment", "resource telemetry", "scaler", "checkpoints", "Meta predictions", "selected weights", "float32 replay metrics", "all file SHA256"],
            "comparison_table": "add only after separately authorized exact U512 scoring with the canonical membership/scorer/mask and frozen control",
        },
        "ancestor_references": {
            "a14_leaders": bind_file(A14_RUN / "meta_selection/leaders.json"),
            "a16_selection": bind_file(old_a16_selection_path),
        },
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "inspect", "split", "labels", "freeze-split", "freeze-reader",
            "freeze-transfer",
        ),
    )
    args = parser.parse_args()
    result = build_candidate()
    if args.action == "split":
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        OUTPUT.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if args.action == "labels":
        if not OUTPUT.exists() or read_json(OUTPUT) != result:
            raise ValueError("materialized split candidate differs from the deterministic preparer")
        label_result = build_valid_scale_labels(result)
        if LABEL_OUTPUT.exists():
            raise FileExistsError(LABEL_OUTPUT)
        LABEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        LABEL_OUTPUT.write_text(
            json.dumps(label_result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {
                    "status": label_result["status"],
                    "valid_counts_q1_q4": label_result["valid_counts_q1_q4"],
                    "base_counts_q1_q4": label_result["base_counts_q1_q4"],
                    "meta_counts_q1_q4": label_result["meta_counts_q1_q4"],
                    "gate_train_membership_sha256": label_result[
                        "gate_train_membership_sha256"
                    ],
                    "payload_sha256": label_result["payload_sha256"],
                    "elapsed_seconds": label_result["elapsed_seconds"],
                    "written": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.action == "freeze-split":
        if not OUTPUT.exists() or read_json(OUTPUT) != result:
            raise ValueError("materialized split candidate differs from the deterministic preparer")
        if not LABEL_OUTPUT.exists():
            raise FileNotFoundError(LABEL_OUTPUT)
        label_result = read_json(LABEL_OUTPUT)
        freeze = build_split_freeze(result, label_result)
        if SPLIT_FREEZE.exists():
            raise FileExistsError(SPLIT_FREEZE)
        SPLIT_FREEZE.write_text(
            json.dumps(freeze, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {
                    "status": freeze["status"],
                    "memberships_sha256": freeze["hashes"]["memberships_sha256"],
                    "class_counts_q1_q4": freeze["class_counts_q1_q4"],
                    "u512_base_overlap": freeze["overlap_audit"]["u512_base"],
                    "payload_sha256": freeze["payload_sha256"],
                    "run_permission": freeze["run_permission"],
                    "written": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.action == "freeze-reader":
        if not OUTPUT.exists() or read_json(OUTPUT) != result:
            raise ValueError("materialized split candidate differs from the deterministic preparer")
        if not SPLIT_FREEZE.exists():
            raise FileNotFoundError(SPLIT_FREEZE)
        reader_freeze = build_reader_freeze(result, read_json(SPLIT_FREEZE))
        if READER_FREEZE.exists():
            raise FileExistsError(READER_FREEZE)
        READER_FREEZE.write_text(
            json.dumps(reader_freeze, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {
                    "status": reader_freeze["status"],
                    "source_counts": reader_freeze["source_counts"],
                    "source_map_sha256": reader_freeze["source_map_sha256"],
                    "indices_sha256": reader_freeze["indices_sha256"],
                    "device_policy_verdict": reader_freeze["device_policy_audit"]["verdict"],
                    "payload_sha256": reader_freeze["payload_sha256"],
                    "run_permission": reader_freeze["run_permission"],
                    "written": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.action == "freeze-transfer":
        transfer = build_transfer_freeze()
        if TRANSFER_FREEZE.exists():
            raise FileExistsError(TRANSFER_FREEZE)
        TRANSFER_FREEZE.write_text(
            json.dumps(transfer, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {
                    "status": transfer["status"],
                    "experiment_id": transfer["experiment_id"],
                    "payload_sha256": transfer["payload_sha256"],
                    "run_permission": transfer["run_permission"],
                    "u512_permission": transfer["u512_permission"],
                    "written": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    summary = {
        "status": result["status"],
        "counts": result["counts"],
        "hashes": result["hashes"],
        "overlap_audit": result["overlap_audit"],
        "payload_sha256": result["payload_sha256"],
        "written": args.action == "split",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
