"""Prepare/inspect 5+2 evidence; base-meta requires exact separate authorization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

# This Windows runtime requires the established lightgbm -> torch DLL order
# before NumPy/Arrow entrypoint imports. Importing torch does not initialize CUDA;
# authorization still gates all device/data/staging operations in the launcher.
if __name__ == "__main__" and sys.argv[1:2] == ["base-meta"]:
    import lightgbm  # noqa: F401
    import torch  # noqa: F401

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.data import footer_sha256, validate_schema  # noqa: E402
from alpha_connectome.features import FEATURE_NAMES, TARGET_NAMES  # noqa: E402
from alpha_connectome.paths import load_data_paths  # noqa: E402
from alpha_connectome.research import canonical_hash, file_hash, utc_now, versions, write_json  # noqa: E402
from alpha_connectome.research_scale import (  # noqa: E402
    Q_VALUES, balanced_accuracy, fit_scale_gate, prefix_statistics, true_scale_label,
)


SOURCE = ROOT / "configs/pilot_wave1_split.json"
RESERVED = ROOT / "configs/research_wave2_split.json"
OUTPUT = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
SOURCE_INDEX = ROOT / "artifacts/runs/research_20261101/source_index.json"
CONFIG = ROOT / "configs/experiment_v1.toml"


def rank(namespace: str, seed: int, seq_ix: int) -> str:
    payload = f"{namespace}\n{seed}\n{seq_ix}\n".encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_labels() -> dict:
    source = read_json(SOURCE)
    path = load_data_paths().train
    if footer_sha256(path) != source["source"]["observed"]["footer_sha256"]:
        raise ValueError("train footer differs from the current project census")
    parquet = pq.ParquetFile(path)
    validate_schema(parquet.schema_arrow, "train")
    labels, counts = {}, np.zeros(len(Q_VALUES), dtype=np.int64)
    started = time.monotonic()
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["seq_ix", *TARGET_NAMES], use_threads=False)
        seq = table["seq_ix"].to_numpy()
        if len(seq) != 20_000 or np.any(seq != seq[0]):
            raise ValueError(f"row group {group} is not one sequence")
        targets = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]), dtype=np.float32
        )
        label = true_scale_label(targets)
        key = str(int(seq[0]))
        if key in labels:
            raise ValueError("duplicate seq_ix")
        labels[key] = label
        counts[label] += 1
        if (group + 1) % 256 == 0:
            print(json.dumps({"labeled": group + 1, "counts": counts.tolist()}), flush=True)
    result = {
        "schema": "alpha_connectome_scale_labels_v1",
        "status": "complete",
        "definition": "smallest nonzero absolute raw target among t0/t1 at rows 99..19999",
        "q_values": Q_VALUES.tolist(),
        "class_order": "ascending q; values 0..3 encode q1..q4",
        "source_footer_sha256": footer_sha256(path),
        "source_manifest_sha256": file_hash(SOURCE),
        "labels": labels,
        "counts": counts.tolist(),
        "sequences": len(labels),
        "wall_seconds": time.monotonic() - started,
        "created_utc": utc_now(),
    }
    result["labels_sha256"] = canonical_hash(labels)
    return result


def stratified(ids, labels, counts, namespace, seed):
    selected = []
    for label, count in enumerate(counts):
        pool = [seq for seq in ids if labels[str(seq)] == label]
        pool.sort(key=lambda seq: (rank(f"{namespace}/q{label + 1}", seed, seq), seq))
        if len(pool) < count:
            raise ValueError(f"not enough q{label + 1} sequences: {len(pool)} < {count}")
        selected.extend(pool[:count])
    selected.sort(key=lambda seq: (rank(f"{namespace}/order", seed, seq), seq))
    return selected


def build_split(labels_document) -> dict:
    source = read_json(SOURCE)
    reserved = read_json(RESERVED)
    labels = labels_document["labels"]
    base = list(source["base_seq_ix"])
    if len(base) != 6144 or len(set(base)) != len(base):
        raise ValueError("pilot manifest does not contain the exact parent Base6144")
    reserved_confirm = set(reserved["memberships"]["confirm"])
    all_ids = set(map(int, labels))
    available = sorted(all_ids - set(base) - reserved_confirm)
    seed = 17
    meta = stratified(available, labels, [256, 246, 671, 875],
                      "global_scale_specialists_residual_v1/meta", seed)
    remaining = sorted(set(available) - set(meta))
    screen = stratified(remaining, labels, [29, 40, 83, 104],
                        "global_scale_specialists_residual_v1/screen", seed)
    memberships = {"base": base, "meta": meta, "screen": screen}
    flat = [seq for values in memberships.values() for seq in values]
    if len(flat) != len(set(flat)) or set(flat) & reserved_confirm:
        raise ValueError("split overlaps itself or the reserved R4 Confirm")
    class_counts = {
        role: [sum(labels[str(seq)] == label for seq in values) for label in range(4)]
        for role, values in memberships.items()
    }
    result = {
        "schema": "global_scale_specialists_residual_split_v1",
        "status": "materialized_pending_recipe_review",
        "frozen": False,
        "run_permission": False,
        "seed": seed,
        "algorithm": "per-class sha256_rank_v1",
        "labels_path": OUTPUT.relative_to(ROOT).as_posix() + "/scale_labels.json",
        "labels_sha256": canonical_hash(labels),
        "reserved_confirm_manifest": RESERVED.relative_to(ROOT).as_posix(),
        "reserved_confirm_manifest_sha256": file_hash(RESERVED),
        "reserved_confirm_opened": False,
        "memberships": memberships,
        "counts": {key: len(value) for key, value in memberships.items()},
        "class_counts_q1_q4": class_counts,
        "membership_sha256": canonical_hash(memberships),
        "unassigned_after_split": len(all_ids - set(flat) - reserved_confirm),
        "created_utc": utc_now(),
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def build_folds(labels_document, split_document) -> dict:
    labels = labels_document["labels"]
    meta = split_document["memberships"]["meta"]
    allocation = {
        0: [64, 64, 64, 64],
        1: [62, 62, 61, 61],
        2: [168, 168, 167, 168],
        3: [218, 218, 220, 219],
    }
    folds = [[] for _ in range(4)]
    for label, counts in allocation.items():
        pool = [seq for seq in meta if labels[str(seq)] == label]
        pool.sort(key=lambda seq: (rank(f"global_scale_specialists_residual_v1/folds/q{label + 1}", 17, seq), seq))
        if len(pool) != sum(counts):
            raise ValueError(f"unexpected q{label + 1} Meta count")
        offset = 0
        for fold, count in enumerate(counts):
            folds[fold].extend(pool[offset:offset + count])
            offset += count
    for fold, values in enumerate(folds):
        values.sort(key=lambda seq: (rank(f"global_scale_specialists_residual_v1/folds/{fold}/order", 17, seq), seq))
    if any(len(values) != 512 for values in folds):
        raise ValueError("Meta folds must contain exactly 512 sequences each")
    flat = [seq for values in folds for seq in values]
    if len(flat) != len(set(flat)) or set(flat) != set(meta):
        raise ValueError("Meta folds do not partition Meta exactly")
    result = {
        "schema": "global_scale_specialists_residual_folds_v1",
        "status": "materialized_pending_recipe_review",
        "seed": 17,
        "algorithm": "per-class sha256 rank with frozen allocation matrix",
        "allocation_q1_q4_by_fold": [allocation[label] for label in range(4)],
        "split_membership_sha256": split_document["membership_sha256"],
        "folds": {str(index): values for index, values in enumerate(folds)},
        "fold_counts": [len(values) for values in folds],
        "fold_class_counts_q1_q4": [
            [sum(labels[str(seq)] == label for seq in values) for label in range(4)]
            for values in folds
        ],
        "folds_sha256": canonical_hash(folds),
        "created_utc": utc_now(),
    }
    result["payload_sha256"] = canonical_hash(result)
    return result


def _prefix_rows(parquet, row_by_seq, seq_ids, labels, role):
    values = np.empty((len(seq_ids), 224), dtype=np.float64)
    y = np.empty(len(seq_ids), dtype=np.int64)
    for number, seq_ix in enumerate(seq_ids):
        group = row_by_seq.get(seq_ix)
        if group is None:
            raise ValueError(f"seq_ix missing from source index: {seq_ix}")
        table = parquet.read_row_group(group, columns=list(FEATURE_NAMES), use_threads=False)
        raw = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy()[:99] for name in FEATURE_NAMES]), dtype=np.float32
        )
        values[number] = prefix_statistics(raw)
        y[number] = labels[str(seq_ix)]
        if (number + 1) % 64 == 0:
            print(json.dumps({"gate_role": role, "prefixes": number + 1}), flush=True)
    return values, y


def fit_gate(labels_document, split_document, folds_document) -> dict:
    gate_dir = OUTPUT / "gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = gate_dir / "protocol.json"
    result_path = gate_dir / "result.json"
    if protocol_path.exists() or result_path.exists():
        raise FileExistsError("gate attempt already exists; preserve it and use a new experiment id")
    labels = labels_document["labels"]
    base = split_document["memberships"]["base"]
    train_ids = []
    for label in range(4):
        pool = [seq for seq in base if labels[str(seq)] == label]
        pool.sort(key=lambda seq: (rank(f"global_scale_specialists_residual_v1/gate/q{label + 1}", 17, seq), seq))
        train_ids.extend(pool[:96])
    train_ids.sort(key=lambda seq: (rank("global_scale_specialists_residual_v1/gate/order", 17, seq), seq))
    validation_ids = list(folds_document["folds"]["0"])
    if len(train_ids) != 384 or len(set(train_ids)) != 384 or set(train_ids) & set(validation_ids):
        raise ValueError("invalid gate train/validation memberships")
    source_index = read_json(SOURCE_INDEX)["census"]
    row_by_seq = {int(seq): int(group) for seq, group in source_index}
    if set(row_by_seq) != set(map(int, labels)) or len(row_by_seq) != len(source_index):
        raise ValueError("source index differs from scale-label census")
    protocol = {
        "schema": "global_scale_specialists_residual_gate_protocol_v1",
        "status": "frozen", "run_permission": True,
        "authorization": "user command 2026-11-01 returned G+E1-E4+R0/R1 to active work",
        "scope": "CPU scale classifier only; no base/residual model fit and no Screen read",
        "recipe": {
            "input": "raw112 rows0..98 mean + log1p(population std)",
            "training": "384 Base sequences, exactly 96 per true q",
            "validation": "Meta fold0, 512 whole sequences",
            "normalization": "training mean/population std, floor1e-6, clip[-8,8]",
            "model": "balanced linear softmax, L2=.01, zero init, GD1000x.05",
            "gate": "balanced accuracy >= .40",
        },
        "train_seq_ix": train_ids, "validation_seq_ix": validation_ids,
        "train_membership_sha256": canonical_hash(train_ids),
        "validation_membership_sha256": canonical_hash(validation_ids),
        "labels_sha256": labels_document["labels_sha256"],
        "split_membership_sha256": split_document["membership_sha256"],
        "folds_sha256": folds_document["folds_sha256"],
        "budget": {"cpu_seconds": 1800, "wall_seconds": 3600, "ram_bytes": 8589934592,
                   "disk_bytes": 1073741824, "gpu_seconds": 0},
        "source_sha256": {
            "configs/experiment_v1.toml": file_hash(CONFIG),
            "scripts/prepare_scale_experiment.py": file_hash(Path(__file__)),
            "src/alpha_connectome/research_scale.py": file_hash(ROOT / "src/alpha_connectome/research_scale.py"),
            "artifacts/runs/research_20261101/source_index.json": file_hash(SOURCE_INDEX),
            "scale_labels.json": file_hash(OUTPUT / "scale_labels.json"),
            "split.json": file_hash(OUTPUT / "split.json"),
            "folds.json": file_hash(OUTPUT / "folds.json"),
        },
        "versions": versions(), "created_utc": utc_now(),
    }
    write_json(protocol_path, protocol, exclusive=True)
    started, cpu_started = time.monotonic(), time.process_time()
    data_path = load_data_paths().train
    parquet = pq.ParquetFile(data_path)
    validate_schema(parquet.schema_arrow, "train")
    train_x, train_y = _prefix_rows(parquet, row_by_seq, train_ids, labels, "train")
    validation_x, validation_y = _prefix_rows(parquet, row_by_seq, validation_ids, labels, "validation")
    gate = fit_scale_gate(train_x, train_y)
    train_predictions = np.argmax(gate.probabilities_from_statistics(train_x), axis=1)
    validation_probabilities = gate.probabilities_from_statistics(validation_x)
    validation_predictions = np.argmax(validation_probabilities, axis=1)
    train_ba = balanced_accuracy(train_y, train_predictions)
    validation_ba = balanced_accuracy(validation_y, validation_predictions)
    confusion = np.zeros((4, 4), dtype=np.int64)
    np.add.at(confusion, (validation_y, validation_predictions), 1)
    with (gate_dir / "statistics.npz").open("xb") as stream:
        np.savez(stream, train_seq_ix=np.asarray(train_ids, np.int64), train_x=train_x,
                 train_y=train_y, validation_seq_ix=np.asarray(validation_ids, np.int64),
                 validation_x=validation_x, validation_y=validation_y)
    with (gate_dir / "model.npz").open("xb") as stream:
        np.savez(stream, mean=gate.mean, scale=gate.scale,
                 coefficients=gate.coefficients, intercept=gate.intercept)
    result = {
        "schema": "global_scale_specialists_residual_gate_result_v1",
        "status": "pass" if validation_ba >= 0.40 else "fail",
        "protocol_sha256": file_hash(protocol_path),
        "train_balanced_accuracy": train_ba,
        "validation_balanced_accuracy": validation_ba,
        "validation_confusion_true_rows_predicted_columns": confusion.tolist(),
        "validation_counts": np.bincount(validation_y, minlength=4).tolist(),
        "gate_threshold": 0.40,
        "screen_read": False,
        "resources": {"wall_seconds": time.monotonic() - started,
                      "cpu_seconds": time.process_time() - cpu_started,
                      "disk_free_bytes": shutil.disk_usage(OUTPUT).free},
        "files_sha256": {name: file_hash(gate_dir / name) for name in ("statistics.npz", "model.npz")},
        "created_utc": utc_now(),
    }
    if result["resources"]["wall_seconds"] > 3600 or result["resources"]["cpu_seconds"] > 1800:
        result["status"] = "budget_exceeded"
    write_json(result_path, result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("labels", "split", "folds", "gate", "inspect", "health", "base-meta", "verify-evidence"))
    parser.add_argument("--freeze", type=Path, default=OUTPUT / "implementation_freeze.json")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--health-wait-seconds", type=float, default=60.)
    args = parser.parse_args()
    if args.action == "base-meta":
        from alpha_connectome.research_scale_experiment import launch_base_meta
        result = launch_base_meta(args.freeze, args.authorization)
        print(json.dumps(result, indent=2))
        return
    if args.action == "health":
        from alpha_connectome.research_scale_resources import recover_health, windows_health_snapshot
        result = recover_health(lambda: windows_health_snapshot(OUTPUT), wait_seconds=args.health_wait_seconds)
        print(json.dumps(result, indent=2))
        return
    if args.action == "verify-evidence":
        from alpha_connectome.research_scale_experiment import _local
        from alpha_connectome.research_scale_io import verify_artifacts
        if args.evidence is None:
            parser.error("--evidence is required")
        result = verify_artifacts(_local(args.evidence))
        print(json.dumps({"status": result["status"], "files": len(result["files"])}))
        return
    if args.action == "inspect":
        from alpha_connectome.research_scale_experiment import inspect_candidate
        candidate = inspect_candidate()
        print(json.dumps({"status": "candidate_metadata_pass", "run_permission": False,
                          "counts": {k: len(v) for k, v in candidate["memberships"].items()},
                          "class_counts": candidate["class_counts"],
                          "gate_compatibility": candidate["gate_compatibility"],
                          "budget_execution": "frozen guard implemented; exact separate authorization required",
                          "split_accepted": False, "recipe_accepted": False, "budget_accepted": False,
                          "external_data_read": False, "screen_read": False}, indent=2))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    labels_path = OUTPUT / "scale_labels.json"
    split_path = OUTPUT / "split.json"
    folds_path = OUTPUT / "folds.json"
    if args.action == "labels":
        if labels_path.exists():
            raise FileExistsError("scale_labels.json already exists")
        result = build_labels()
        write_json(labels_path, result, exclusive=True)
    elif args.action == "split":
        if split_path.exists():
            raise FileExistsError("split.json already exists")
        labels = read_json(labels_path)
        if labels.get("status") != "complete" or canonical_hash(labels["labels"]) != labels["labels_sha256"]:
            raise ValueError("labels evidence is incomplete or changed")
        result = build_split(labels)
        write_json(split_path, result, exclusive=True)
    elif args.action == "folds":
        if folds_path.exists():
            raise FileExistsError("folds.json already exists")
        labels = read_json(labels_path)
        split = read_json(split_path)
        if canonical_hash(labels["labels"]) != labels["labels_sha256"]:
            raise ValueError("labels changed")
        if canonical_hash(split["memberships"]) != split["membership_sha256"]:
            raise ValueError("split changed")
        result = build_folds(labels, split)
        write_json(folds_path, result, exclusive=True)
    else:
        labels = read_json(labels_path)
        split = read_json(split_path)
        folds = read_json(folds_path)
        result = fit_gate(labels, split, folds)
    summary = ({key: result[key] for key in (
        "schema", "status", "counts", "sequences", "labels_sha256", "wall_seconds"
    ) if key in result} if args.action == "labels" else {
        "schema": result["schema"], "status": result["status"],
        **({"counts": result["counts"], "class_counts_q1_q4": result["class_counts_q1_q4"],
           "membership_sha256": result["membership_sha256"],
           "reserved_confirm_opened": result["reserved_confirm_opened"],
           "unassigned_after_split": result["unassigned_after_split"]}
          if args.action == "split" else
          {"fold_counts": result["fold_counts"],
           "fold_class_counts_q1_q4": result["fold_class_counts_q1_q4"],
           "folds_sha256": result["folds_sha256"]} if args.action == "folds" else
          {"train_balanced_accuracy": result["train_balanced_accuracy"],
           "validation_balanced_accuracy": result["validation_balanced_accuracy"],
           "confusion": result["validation_confusion_true_rows_predicted_columns"],
           "screen_read": result["screen_read"], "resources": result["resources"]}),
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
