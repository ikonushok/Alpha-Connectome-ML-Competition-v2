"""Frozen A10C/A10C-NOE residual CatBoost experiment.

The module is intentionally separate from the historical P1-P3 CatBoost and
5+2 runners.  It reuses their immutable G/E/scaler/gate evidence, but owns a
bounded file/Sequence loader, fold-only bins, append-only attempts and the
development/reused U512 comparison.  Importing this module never opens the
external Parquet source and never imports CatBoost.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import tomllib
from typing import Any

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, utc_now, write_json
from .research_scale_experiment import MetaView, SequenceView, fold_training_ids, inspect_candidate
from .research_scale_io import Ledger, source_binding, verify_ledger


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_catboost_residual_v1.toml"
FREEZE = ROOT / "configs/experiment_catboost_residual_v1.r13.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_catboost_residual_v1.r13.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_catboost_residual_v1.r13.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_catboost_residual_v1.r13.validation_review.json"
PREVIOUS_FREEZE = ROOT / "configs/experiment_catboost_residual_v1.r12.freeze.json"
PREVIOUS_AUTHORIZATION = ROOT / "configs/experiment_catboost_residual_v1.r12.authorization.json"
ORIGIN_FREEZE = ROOT / "configs/experiment_catboost_residual_v1.r3.freeze.json"
ORIGIN_AUTHORIZATION = ROOT / "configs/experiment_catboost_residual_v1.r3.authorization.json"
POLICY = ROOT / "configs/experiment_catboost_resources_v1.json"
RESOURCE_FREEZE = ROOT / "configs/experiment_catboost_resources_v1.r12.freeze.json"
OUTPUT = ROOT / "artifacts/runs/residual_catboost_a10c_20261102"
PRIOR_CONTINUATION = OUTPUT / "continuation_r12.json"
CONTINUATION = OUTPUT / "continuation_r13.json"
SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
COMPARISON = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4"
WIDTH = 120
E_COLUMNS = (118, 119)
VARIANTS = ("A10C", "A10C-NOE")
METRIC_NAMES = ("G", "E", "AVG", "LIN", "A00-R-STD", *VARIANTS)
_PARAMETERS = (
    "task_type", "loss_function", "eval_metric", "iterations", "learning_rate",
    "depth", "grow_policy", "l2_leaf_reg", "boosting_type", "bootstrap_type",
    "rsm", "random_strength", "border_count", "feature_border_type", "nan_mode",
    "leaf_estimation_method", "leaf_estimation_iterations", "leaf_estimation_backtracking",
    "boost_from_average", "has_time", "random_seed", "thread_count",
    "use_best_model", "allow_writing_files",
)


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(name: str | Path) -> Path:
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("binding leaves repository")
    return path


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def _params(config: dict) -> dict:
    recipe = config["catboost"]
    return {name: recipe[name] for name in _PARAMETERS}


def _runtime_binding(cb) -> dict:
    binary = Path(cb._catboost.__file__).resolve()
    return {"version": cb.__version__, "binary_path": os.path.normcase(str(binary)),
            "binary_sha256": file_hash(binary)}


def _moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def _score_sequence_moments(moments: list[np.ndarray], rows: list[int]) -> dict:
    """Merge durable per-sequence moments in the declared scoring order."""
    if len(moments) != len(rows) or not moments:
        raise ValueError("nonempty aligned sequence moments/rows required")
    merged = GlobalWeightedPearson()
    for values, count in zip(moments, rows):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(MOMENT_NAMES), 2) or int(count) < 0:
            raise ValueError("invalid durable sequence moments")
        weight, mean_y, mean_p, yy, pp, yp = values
        total = merged.weight + weight
        ratio = np.divide(weight, total, out=np.zeros(2), where=total > 0)
        factor = merged.weight * ratio
        delta_y, delta_p = mean_y - merged.mean_y, mean_p - merged.mean_p
        merged.yy += yy + factor * delta_y**2
        merged.pp += pp + factor * delta_p**2
        merged.yp += yp + factor * delta_y * delta_p
        merged.mean_y += ratio * delta_y
        merged.mean_p += ratio * delta_p
        merged.weight = total
        merged.rows += int(count)
    return merged.result()


def _tree_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def _cumulative_expenses() -> dict:
    registry = ROOT / _read_json(POLICY)["registry_directory"] / "state.json"
    return _read_json(registry).get("expenses", {}) if registry.is_file() else {}


def _worker_budget_snapshot() -> dict:
    return _read_json(POLICY)["worker"]


def _remove_owned_spool(path: Path) -> None:
    path = Path(path)
    resolved, root = path.resolve(), OUTPUT.resolve()
    if (path.name != "spool" or not resolved.is_relative_to(root)
            or path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())):
        raise ValueError("refuse recursive cleanup outside exact owned spool")
    if path.exists():
        if any(item.is_symlink() or (hasattr(item, "is_junction") and item.is_junction())
               or not item.resolve().is_relative_to(resolved) for item in path.rglob("*")):
            raise ValueError("linked or escaping entry in owned spool")
        shutil.rmtree(path)


def _validate_recipe(config: dict) -> None:
    if (config.get("experiment", {}).get("id") != "catboost_residual_v1"
            or tuple(config["experiment"].get("variants", ())) != VARIANTS
            or config["experiment"].get("seed") != 17):
        raise ValueError("unsupported residual CatBoost experiment")
    residual, recipe = config["residual"], config["catboost"]
    required = {
        "feature_count": 120, "folds": 4, "fold_train_sequences": 1536,
        "fold_holdout_sequences": 512, "oof_fits": 16, "final_fits": 4,
    }
    if any(residual.get(key) != value for key, value in required.items()):
        raise ValueError("residual fold/layout contract changed")
    fixed = {"version": "1.2.10", "task_type": "CPU", "loss_function": "RMSE",
             "eval_metric": "RMSE", "iterations": 300, "learning_rate": .05,
             "depth": 6, "grow_policy": "SymmetricTree", "l2_leaf_reg": 3.0,
             "boosting_type": "Plain", "bootstrap_type": "No", "rsm": 1.0,
             "random_strength": 0.0, "border_count": 63,
             "feature_border_type": "GreedyLogSum", "nan_mode": "Forbidden",
             "leaf_estimation_method": "Gradient", "leaf_estimation_iterations": 1,
             "leaf_estimation_backtracking": "No", "boost_from_average": True,
             "has_time": True, "random_seed": 17, "thread_count": 8,
             "use_best_model": False, "allow_writing_files": False,
             "sequence_batch_rows": 32768}
    if any(recipe.get(key) != value for key, value in fixed.items()):
        raise ValueError("CatBoost C recipe changed")
    if (config["comparison"].get("name") != "U512"
            or config["comparison"].get("binding_path") != "configs/universal_compare_u512.json"
            or config["comparison"].get("ordered_membership_sha256")
            != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or config["comparison"].get("sequence_count") != 512
            or config["comparison"].get("scored_rows") != 10_189_312
            or config["execution"].get("screen_permission") is not False
            or config["execution"].get("independent_confirm_permission") is not False
            or config["execution"].get("submission_permission") is not False):
        raise ValueError("comparison or closed-stage contract changed")


def inspect_protocol() -> dict:
    """Metadata-only inspection used before any source admission."""
    import catboost as cb

    config = _config()
    _validate_recipe(config)
    if cb.__version__ != config["catboost"]["version"]:
        raise ValueError("CatBoost runtime version differs from frozen recipe")
    candidate = inspect_candidate()
    members, folds = candidate["memberships"], candidate["folds"]
    if (canonical_hash(members) != config["reuse"]["membership_sha256"]
            or canonical_hash(folds) != config["reuse"]["folds_sha256"]
            or config["reuse"]["refit_base_models"] is not False
            or config["reuse"]["regenerate_meta_predictions"] is not False):
        raise ValueError("immutable Base/Meta reuse binding changed")
    comparison_binding = _read_json(_local(config["comparison"]["binding_path"]))
    payload = {key: value for key, value in comparison_binding.items() if key != "payload_sha256"}
    confirm = comparison_binding.get("ordered_seq_ix", [])
    source = _read_json(_local(comparison_binding["selection"]["source_path"]))["memberships"]["confirm"]
    selected = set(confirm)
    if (comparison_binding.get("schema") != "universal_comparison_u512_v1"
            or comparison_binding.get("status") != "frozen"
            or comparison_binding.get("frozen") is not True
            or comparison_binding.get("run_permission") is not True
            or canonical_hash(payload) != comparison_binding.get("payload_sha256")
            or len(confirm) != 512 or len(selected) != 512
            or canonical_hash(confirm) != config["comparison"]["ordered_membership_sha256"]
            or [seq for seq in source if seq in selected] != confirm
            or set(confirm) & set(members["base"] + members["meta"])
            or comparison_binding.get("scored_rows") != 10_189_312
            or comparison_binding.get("metric", {}).get("scorer") != "src/alpha_connectome/metric.py"):
        raise ValueError("U512 binding is invalid or overlaps 5+2 training")
    for name, digest in comparison_binding.get("sources_sha256", {}).items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"U512 source binding changed: {name}")
    control = comparison_binding.get("control", {})
    control_files = {
        "parent_metrics": "parent_metrics_sha256",
        "parent_moments": "parent_moments_sha256",
        "parent_predictions": "parent_predictions_sha256",
    }
    for path_key, sha_key in control_files.items():
        if (not control.get(path_key) or file_hash(_local(control[path_key])) != control.get(sha_key)
                or config["comparison"].get(f"parent_control_{path_key.removeprefix('parent_')}")
                != control[path_key]):
            raise ValueError(f"exact U512 control parent changed: {path_key}")
    with np.load(_local(control["parent_moments"]), allow_pickle=False) as saved:
        if (saved["seq_ix"].tolist() != source or saved["moments"].shape != (768, len(MOMENT_NAMES), 2)
                or saved["rows"].tolist() != [19_901] * 768
                or saved["names"].tolist() != list(MOMENT_NAMES)):
            raise ValueError("saved control moments do not match wave2 Confirm source order")
    reuse_names = [
        config["reuse"]["meta_predictions_manifest"], config["reuse"]["base_scaler"],
        config["reuse"]["global_checkpoint"], *config["reuse"]["specialist_checkpoints"],
        config["reuse"]["gate_model"], config["reuse"]["base_meta_manifest"],
        config["reuse"]["native_gru_library"], config["reuse"]["native_gru_build"],
        config["reuse"]["oof_linear_predictions"], config["reuse"]["oof_residual_predictions"],
        config["reuse"]["split"], config["reuse"]["folds"],
        config["comparison"]["binding_path"],
        config["comparison"]["parent_control_metrics"],
        config["comparison"]["parent_control_moments"],
        config["comparison"]["parent_control_predictions"],
    ]
    reuse = {Path(name).as_posix(): file_hash(_local(name)) for name in reuse_names}
    source_files = [
        CONFIG, Path(__file__), ROOT / "scripts/prepare_catboost_residual.py",
        ROOT / "src/alpha_connectome/research_catboost_resources.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/metric.py",
    ]
    missing = [str(path) for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("required implementation not ready: " + ", ".join(missing))
    files = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in source_files}
    return {
        "config": config, "candidate": candidate, "memberships": members, "folds": folds,
        "confirm": confirm, "source_binding": source_binding(), "reuse_files_sha256": reuse,
        "files_sha256": files, "comparison_binding": comparison_binding,
        "catboost_runtime": _runtime_binding(cb),
    }


def _continuation_source_binding() -> dict:
    protocol = _read_json(OUTPUT / "protocol.json")
    ledger = verify_ledger(OUTPUT / "ledger.jsonl")
    if (protocol.get("freeze_sha256") != file_hash(ORIGIN_FREEZE)
            or protocol.get("authorization_sha256") != file_hash(ORIGIN_AUTHORIZATION)):
        raise ValueError("origin r3 evidence binding changed")
    return {"evidence_root": OUTPUT.relative_to(ROOT).as_posix(),
            "protocol_sha256": file_hash(OUTPUT / "protocol.json"),
            "previous_freeze_sha256": file_hash(PREVIOUS_FREEZE),
            "previous_authorization_sha256": file_hash(PREVIOUS_AUTHORIZATION),
            "prior_continuation_sha256": file_hash(PRIOR_CONTINUATION),
            "ledger_events": ledger["events"],
            "ledger_last_event_sha256": ledger["last_event_sha256"]}


def _validate_continuation_prefix(binding: dict) -> None:
    if (binding.get("protocol_sha256") != file_hash(OUTPUT / "protocol.json")
            or binding.get("previous_freeze_sha256") != file_hash(PREVIOUS_FREEZE)
            or binding.get("previous_authorization_sha256") != file_hash(PREVIOUS_AUTHORIZATION)
            or binding.get("prior_continuation_sha256") != file_hash(PRIOR_CONTINUATION)):
        raise ValueError("r5 continuation source changed")
    expected, previous, count = binding.get("ledger_events"), "0" * 64, 0
    with (OUTPUT / "ledger.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if count == expected:
                break
            record = json.loads(line); digest = record.pop("sha256")
            if (record.get("index") != count or record.get("previous_sha256") != previous
                    or canonical_hash(record) != digest):
                raise ValueError("r5 ledger prefix hash-chain changed")
            previous, count = digest, count + 1
    if count != expected or previous != binding.get("ledger_last_event_sha256"):
        raise ValueError("r5 ledger prefix changed")


def freeze() -> dict:
    """Write the exact scientific/implementation freeze; never opens Parquet."""
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    inspected = inspect_protocol()
    payload = {
        "schema": "catboost_residual_freeze_v1", "status": "frozen",
        "experiment": "A10C+A10C-NOE", "created_utc": utc_now(),
        "recipe_sha256": file_hash(CONFIG), "files_sha256": inspected["files_sha256"],
        "reuse_files_sha256": inspected["reuse_files_sha256"],
        "membership_sha256": canonical_hash(inspected["memberships"]),
        "folds_sha256": canonical_hash(inspected["folds"]),
        "comparison_membership_sha256": canonical_hash(inspected["confirm"]),
        "source_binding": inspected["source_binding"],
        "catboost_runtime": inspected["catboost_runtime"],
        "budget_snapshot": _worker_budget_snapshot(),
        "comparison_binding": {
            "name": "U512", "status": "development/reused",
            "binding_sha256": file_hash(_local(inspected["config"]["comparison"]["binding_path"])),
            "ordered_membership_sha256": canonical_hash(inspected["confirm"]),
            "control": "LightGBM + GRU17 50/50",
            "control_parent_moments_sha256": inspected["comparison_binding"]["control"]["parent_moments_sha256"],
        },
        "resource_policy_sha256": file_hash(POLICY),
        "resource_freeze_sha256": file_hash(RESOURCE_FREEZE),
        "continuation_of": _continuation_source_binding(),
        "review_required_before_authorization": True,
        "run_permission": False, "screen_permission": False,
        "independent_confirm_permission": False, "submission_permission": False,
    }
    payload["payload_sha256"] = canonical_hash(payload)
    write_json(FREEZE, payload, exclusive=True)
    return {"freeze_sha256": file_hash(FREEZE), "payload_sha256": payload["payload_sha256"],
            "raw_read": False}


def authorize(*, leakage_verdict: str, validation_verdict: str) -> dict:
    """Bind delegated run authority after static/synthetic review."""
    if AUTHORIZATION.exists():
        raise FileExistsError(AUTHORIZATION)
    inspected = verify_freeze()
    if leakage_verdict not in ("PASS", "PASS_WITH_RISKS") or validation_verdict not in ("PASS", "PASS_WITH_RISKS"):
        raise PermissionError("positive leakage and validation verdicts required")
    from .paths import DEFAULT_CONFIG, load_data_paths

    for path, schema, verdict in ((LEAKAGE_REVIEW, "catboost_residual_leakage_review_v1",
                                   leakage_verdict),
                                  (VALIDATION_REVIEW, "catboost_residual_validation_review_v1",
                                   validation_verdict)):
        review = _read_json(path)
        if (review.get("schema") != schema or review.get("verdict") != verdict
                or review.get("freeze_sha256") != file_hash(FREEZE)):
            raise PermissionError("review artifact differs from requested verdict")
    authorization = {
        "schema": "catboost_residual_authorization_v1", "created_utc": utc_now(),
        "implementation_freeze_sha256": file_hash(FREEZE),
        "user_command": inspected["config"]["experiment"]["user_command"],
        "delegated_budget_authority": True,
        "review": {"leakage_reproducibility": leakage_verdict, "validation": validation_verdict},
        "split_accepted": True, "recipe_accepted": True, "budget_accepted": True,
        "data_access_permission": True, "run_permission": True,
        "screen_permission": False, "comparison_permission": True,
        "independent_holdout_claim": False, "submission_permission": False,
        "source_binding": inspected["source_binding"],
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": canonical_hash({
            "base": inspected["memberships"]["base"], "meta": inspected["memberships"]["meta"],
        }),
        "comparison_membership_sha256": canonical_hash(inspected["confirm"]),
    }
    write_json(AUTHORIZATION, authorization, exclusive=True)
    amendment = {"schema": "catboost_residual_continuation_v1", "status": "authorized",
                 "predecessor": _read_json(FREEZE)["continuation_of"],
                 "freeze_sha256": file_hash(FREEZE),
                 "authorization_sha256": file_hash(AUTHORIZATION),
                 "reason": "increase CatBoost worker RAM reservation from 28 to 36 GiB after final-fit allocation failure; scientific recipe and complete OOF preserved",
                 "created_utc": utc_now()}
    write_json(CONTINUATION, amendment, exclusive=True)
    ledger = Ledger(OUTPUT, append_existing=True)
    try:
        ledger.append("continuation_authorized", amendment_sha256=file_hash(CONTINUATION),
                      freeze_sha256=file_hash(FREEZE),
                      authorization_sha256=file_hash(AUTHORIZATION))
    finally:
        ledger.close()
    return {"authorization_sha256": file_hash(AUTHORIZATION),
            "continuation_sha256": file_hash(CONTINUATION), "raw_read": False}


def verify_freeze() -> dict:
    frozen = _read_json(FREEZE)
    if (frozen.get("schema") != "catboost_residual_freeze_v1" or frozen.get("status") != "frozen"
            or canonical_hash({k: v for k, v in frozen.items() if k != "payload_sha256"})
            != frozen.get("payload_sha256")):
        raise ValueError("invalid residual CatBoost freeze")
    inspected = inspect_protocol()
    if (frozen["recipe_sha256"] != file_hash(CONFIG)
            or frozen["files_sha256"] != inspected["files_sha256"]
            or frozen["reuse_files_sha256"] != inspected["reuse_files_sha256"]
            or frozen["membership_sha256"] != canonical_hash(inspected["memberships"])
            or frozen["folds_sha256"] != canonical_hash(inspected["folds"])
            or frozen["comparison_membership_sha256"] != canonical_hash(inspected["confirm"])
            or frozen["source_binding"] != inspected["source_binding"]
            or frozen["catboost_runtime"] != inspected["catboost_runtime"]
            or frozen["budget_snapshot"] != _worker_budget_snapshot()
            or frozen.get("resource_policy_sha256") != file_hash(POLICY)
            or frozen.get("resource_freeze_sha256") != file_hash(RESOURCE_FREEZE)):
        raise ValueError("implementation/reuse/budget changed after freeze")
    _validate_continuation_prefix(frozen.get("continuation_of", {}))
    return inspected


def _verify_continuation_amendment(frozen: dict) -> None:
    _validate_continuation_prefix(frozen.get("continuation_of", {}))
    amendment = _read_json(CONTINUATION)
    if (amendment.get("schema") != "catboost_residual_continuation_v1"
            or amendment.get("predecessor") != frozen.get("continuation_of")
            or amendment.get("freeze_sha256") != file_hash(FREEZE)
            or amendment.get("authorization_sha256") != file_hash(AUTHORIZATION)):
        raise ValueError("invalid r13 continuation amendment")
    expected = frozen["continuation_of"]["ledger_events"]
    event = None
    with (OUTPUT / "ledger.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("index") == expected:
                event = record; break
    if (event is None or event.get("event") != "continuation_authorized"
            or event.get("amendment_sha256") != file_hash(CONTINUATION)):
        raise ValueError("r13 continuation ledger event missing")


def verify_authorization() -> dict:
    inspected = verify_freeze()
    authorization = _read_json(AUTHORIZATION)
    if (authorization.get("schema") != "catboost_residual_authorization_v1"
            or authorization.get("implementation_freeze_sha256") != file_hash(FREEZE)
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("comparison_permission") is not True
            or authorization.get("screen_permission") is not False
            or authorization.get("independent_holdout_claim") is not False
            or authorization.get("submission_permission") is not False
            or authorization.get("source_binding") != inspected["source_binding"]
            or authorization.get("comparison_membership_sha256") != canonical_hash(inspected["confirm"])):
        raise PermissionError("authorization differs from exact freeze")
    _verify_continuation_amendment(_read_json(FREEZE))
    return {**inspected, "authorization": authorization}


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


def _write_float32(stream, values: np.ndarray) -> None:
    values = np.ascontiguousarray(values, dtype=np.float32)
    stream.write(memoryview(values))


def materialize_training(view: MetaView, ids: list[int], directory: Path, *, check=lambda: None) -> TrainingSpool:
    """Write one exact training-part without concatenating rows in memory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    paths = {
        "features_c": directory / "features.c.float32",
        "label0": directory / "label0.float32", "label1": directory / "label1.float32",
        "weight0": directory / "weight0.float32", "weight1": directory / "weight1.float32",
    }
    streams = {name: path.open("xb", buffering=0) for name, path in paths.items()}
    rows, sums = 0, np.zeros(2, np.float64)
    entries, digest = [], hashlib.sha256()
    try:
        for seq in ids:
            check()
            values, target, mask = view.get(seq)
            values, target, mask = np.asarray(values), np.asarray(target), np.asarray(mask)
            if (values.shape != (SEQUENCE_LENGTH, WIDTH) or values.dtype != np.float32
                    or target.shape != (SEQUENCE_LENGTH, 2) or target.dtype != np.float32
                    or mask.shape != (SEQUENCE_LENGTH,) or mask.dtype != np.bool_
                    or not np.isfinite(values).all() or not np.isfinite(target[mask]).all()):
                raise ValueError("invalid z120/target/mask training sequence")
            selected = np.ascontiguousarray(values[mask], dtype=np.float32)
            clipped = np.ascontiguousarray(np.clip(target[mask], -2, 2), dtype=np.float32)
            baseline = np.ascontiguousarray(np.clip(values[mask, 116:118], -2, 2), dtype=np.float32)
            residual = np.ascontiguousarray(clipped - baseline, dtype=np.float32)
            absolute = np.ascontiguousarray(np.abs(clipped), dtype=np.float32)
            _write_float32(streams["features_c"], selected)
            for target_index in range(2):
                _write_float32(streams[f"label{target_index}"], residual[:, target_index])
                _write_float32(streams[f"weight{target_index}"], absolute[:, target_index])
            count = int(mask.sum())
            sums += absolute.sum(axis=0, dtype=np.float64)
            rows += count
            entry = {"seq_ix": int(seq), "rows": SEQUENCE_LENGTH, "scored_rows": count}
            entries.append(entry)
            digest.update(json.dumps(entry, sort_keys=True).encode("ascii"))
            digest.update(memoryview(selected)); digest.update(memoryview(clipped))
    finally:
        for stream in streams.values():
            stream.close()
    if tuple(entry["seq_ix"] for entry in entries) != tuple(ids) or rows <= 0 or np.any(sums <= 0):
        raise ValueError("training spool membership/weights invalid")
    c_path, f_path = paths.pop("features_c"), directory / "features.f.npy"
    source = np.memmap(c_path, dtype=np.float32, mode="r", shape=(rows, WIDTH))
    target_map = np.lib.format.open_memmap(
        f_path, mode="w+", dtype=np.float32, shape=(rows, WIDTH), fortran_order=True)
    try:
        for start in range(0, rows, 32768):
            stop = min(rows, start + 32768)
            target_map[start:stop] = source[start:stop]
        target_map.flush()
        if not target_map.flags.f_contiguous:
            raise ValueError("CatBoost feature spool is not Fortran-order")
    finally:
        source._mmap.close(); target_map._mmap.close()
    c_path.unlink()
    paths["features"] = f_path
    means = sums / rows
    # Normalize in bounded writable chunks, then reopen read-only for every consumer.
    batch = 1_048_576
    for target_index in range(2):
        weights = np.memmap(paths[f"weight{target_index}"], dtype=np.float32, mode="r+", shape=(rows,))
        try:
            for start in range(0, rows, batch):
                stop = min(rows, start + batch)
                weights[start:stop] = np.asarray(weights[start:stop] / means[target_index], dtype=np.float32)
            weights.flush()
        finally:
            weights._mmap.close()
    expected = {"label0": rows * 4, "label1": rows * 4,
                "weight0": rows * 4, "weight1": rows * 4}
    if any(paths[name].stat().st_size != size for name, size in expected.items()):
        raise ValueError("training spool size/layout mismatch")
    features_check = np.load(paths["features"], mmap_mode="r", allow_pickle=False)
    try:
        if features_check.shape != (rows, WIDTH) or features_check.dtype != np.float32 \
                or not features_check.flags.f_contiguous:
            raise ValueError("training feature npy layout mismatch")
    finally:
        features_check._mmap.close()
    manifest = {
        "schema": "catboost_residual_training_spool_v1", "seq_ix": list(ids), "rows": rows,
        "feature_count": WIDTH, "dtype": "float32", "fortran_order": True,
        "row_order_sha256": digest.hexdigest(),
        "weight_mean": means.tolist(), "files": {
            name: {"bytes": path.stat().st_size, "sha256": file_hash(path)} for name, path in paths.items()
        },
        "no_e": "copy-on-write mmap zeros columns 118:120; no second feature file",
    }
    write_json(directory / "manifest.json", manifest, exclusive=True)
    return TrainingSpool(
        directory, paths["features"], (paths["label0"], paths["label1"]),
        (paths["weight0"], paths["weight1"]), rows, tuple(ids),
        (float(means[0]), float(means[1])), file_hash(directory / "manifest.json"),
    )


def load_training_spool(directory: Path, ids: list[int]) -> TrainingSpool:
    """Reopen only a complete, SHA-bound training spool for the same membership."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = _read_json(manifest_path)
    rows = manifest.get("rows")
    means = manifest.get("weight_mean")
    if (manifest.get("schema") != "catboost_residual_training_spool_v1"
            or manifest.get("seq_ix") != list(ids)
            or type(rows) is not int or rows <= 0
            or manifest.get("feature_count") != WIDTH
            or manifest.get("dtype") != "float32"
            or manifest.get("fortran_order") is not True
            or not isinstance(means, list) or len(means) != 2
            or any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                   for value in means)):
        raise ValueError("training spool manifest contract changed")
    names = {
        "features": directory / "features.f.npy",
        "label0": directory / "label0.float32", "label1": directory / "label1.float32",
        "weight0": directory / "weight0.float32", "weight1": directory / "weight1.float32",
    }
    declared = manifest.get("files")
    if not isinstance(declared, dict) or set(declared) != set(names):
        raise ValueError("training spool file inventory changed")
    for name, path in names.items():
        record = declared[name]
        if (not path.is_file() or not isinstance(record, dict)
                or record.get("bytes") != path.stat().st_size
                or record.get("sha256") != file_hash(path)):
            raise ValueError(f"training spool file changed: {name}")
    expected_vector_bytes = rows * np.dtype(np.float32).itemsize
    if any(names[name].stat().st_size != expected_vector_bytes
           for name in ("label0", "label1", "weight0", "weight1")):
        raise ValueError("training spool vector size changed")
    features = np.load(names["features"], mmap_mode="r", allow_pickle=False)
    try:
        if (features.shape != (rows, WIDTH) or features.dtype != np.float32
                or not features.flags.f_contiguous):
            raise ValueError("training spool feature layout changed")
    finally:
        if getattr(features, "_mmap", None) is not None:
            features._mmap.close()
    return TrainingSpool(
        directory, names["features"], (names["label0"], names["label1"]),
        (names["weight0"], names["weight1"]), rows, tuple(ids),
        (float(means[0]), float(means[1])), file_hash(manifest_path),
    )


def _readonly_vector(path: Path, rows: int) -> np.memmap:
    if Path(path).stat().st_size != rows * 4:
        raise ValueError("label/weight vector size mismatch")
    return np.memmap(path, dtype=np.float32, mode="r", shape=(rows,))


@dataclass
class QuantizedTrainingPool:
    pool: Any
    features: np.memmap
    label: np.memmap
    weight: np.memmap
    borders_path: Path
    borders_sha256: str

    def close(self) -> None:
        for mapping in (self.features, self.label, self.weight):
            if getattr(mapping, "_mmap", None) is not None:
                mapping._mmap.close()


def construct_quantized_pool(cb, spool: TrainingSpool, target: int, *, no_e: bool,
                             borders_path: Path, input_borders: Path | None = None) -> QuantizedTrainingPool:
    """Quantize features using only the current fit's ordered training rows."""
    if target not in (0, 1):
        raise ValueError("target must be 0 or 1")
    features = np.load(spool.features, mmap_mode="c", allow_pickle=False)
    label = _readonly_vector(spool.labels[target], spool.rows)
    weight = _readonly_vector(spool.weights[target], spool.rows)
    try:
        if features.shape != (spool.rows, WIDTH) or features.dtype != np.float32 \
                or not features.flags.f_contiguous:
            raise ValueError("invalid Fortran-order CatBoost feature mapping")
        if no_e:
            features[:, E_COLUMNS] = np.float32(0)
            if np.any(features[:, E_COLUMNS] != 0):
                raise ValueError("A10C-NOE E columns are not exact zero")
        pool = cb.Pool(features, label=label, weight=weight)
        pool.quantize(border_count=63, feature_border_type="GreedyLogSum",
                      nan_mode="Forbidden", random_seed=17, task_type="CPU",
                      input_borders=None if input_borders is None else str(input_borders))
        if not pool.is_quantized():
            raise RuntimeError("CatBoost training Pool was not quantized")
        pool.save_quantization_borders(str(borders_path))
        return QuantizedTrainingPool(pool, features, label, weight, borders_path,
                                     file_hash(borders_path))
    except BaseException:
        for mapping in (features, label, weight):
            if getattr(mapping, "_mmap", None) is not None:
                mapping._mmap.close()
        raise


@dataclass
class BoosterPair:
    boosters: tuple[Any, Any]
    variant: str
    model_paths: tuple[Path, Path]

    def predict(self, values: np.ndarray, *, num_threads: int = 8) -> np.ndarray:
        values = np.asarray(values)
        if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != WIDTH:
            raise ValueError("expected float32 z120")
        if self.variant == "A10C-NOE":
            values = values.copy()
            values[:, E_COLUMNS] = np.float32(0)
        result = np.column_stack([
            booster.predict(values, thread_count=num_threads)
            for booster in self.boosters
        ]).astype(np.float32)
        if result.shape != (len(values), 2) or not np.isfinite(result).all():
            raise ValueError("invalid residual CatBoost prediction")
        return result


def _load_target_checkpoint(cb, spool: TrainingSpool, directory: Path,
                            variant: str, target: int) -> tuple[Any, Path, dict] | None:
    model_path, record_path = directory / f"t{target}.cbm", directory / f"t{target}.json"
    if not model_path.exists() and not record_path.exists():
        return None
    if not model_path.is_file() or not record_path.is_file():
        raise ValueError(f"partial target{target} checkpoint")
    record = _read_json(record_path)
    if (record.get("target") != target or record.get("variant") != variant
            or record.get("trees") != 300 or record.get("model") != model_path.name
            or record.get("model_sha256") != file_hash(model_path)
            or record.get("borders") != "borders.tsv"
            or record.get("borders_sha256") != file_hash(directory / "borders.tsv")
            or record.get("spool_manifest_sha256") != spool.manifest_sha256):
        raise ValueError(f"target{target} checkpoint binding changed")
    booster = cb.CatBoostRegressor()
    booster.load_model(str(model_path))
    if booster.tree_count_ != 300:
        raise ValueError(f"target{target} checkpoint is not iteration300")
    return booster, model_path, record


def fit_pair(cb, spool: TrainingSpool, directory: Path, variant: str, config: dict,
             *, check=lambda: None) -> BoosterPair:
    if variant not in VARIANTS:
        raise ValueError("unknown A10C variant")
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("fit attempt directory must already exist")
    params, recipe = _params(config), config["catboost"]
    boosters, paths, records, checkpoints = [], [], [], {}
    for target in (0, 1):
        checkpoints[target] = _load_target_checkpoint(cb, spool, directory, variant, target)
    for target in (0, 1):
        check()
        checkpoint = checkpoints[target]
        if checkpoint is not None:
            booster, path, record = checkpoint
            boosters.append(booster); paths.append(path); records.append(record)
            check()
            continue
        started, cpu = time.monotonic(), time.process_time()
        borders_path = directory / "borders.tsv"
        quantized = construct_quantized_pool(
            cb, spool, target, no_e=variant == "A10C-NOE", borders_path=borders_path,
            input_borders=borders_path if borders_path.exists() else None)
        try:
            check()
            class ResourceCallback:
                def after_iteration(self, info):
                    if info.iteration % 5 == 0 or info.iteration == recipe["iterations"]:
                        check()
                    return True
            booster = cb.CatBoostRegressor(**params)
            booster.fit(quantized.pool, verbose=False, callbacks=[ResourceCallback()])
        finally:
            quantized.close()
        if booster.tree_count_ != 300:
            raise RuntimeError("fixed iteration300 checkpoint not reached")
        path = directory / f"t{target}.cbm"
        booster.save_model(str(path), format="cbm")
        record = {
            "target": target, "variant": variant, "trees": booster.tree_count_,
            "model": path.name, "model_sha256": file_hash(path),
            "borders": quantized.borders_path.name,
            "borders_sha256": quantized.borders_sha256,
            "fit_wall_seconds": time.monotonic() - started,
            "fit_process_cpu_seconds": time.process_time() - cpu,
            "spool_manifest_sha256": spool.manifest_sha256,
        }
        write_json(directory / f"t{target}.json", record, exclusive=True)
        boosters.append(booster); paths.append(path); records.append(record)
        check()
        del quantized; gc.collect()
    fit_record = {
        "status": "complete", "variant": variant, "num_boost_round": 300,
        "training_sequences": list(spool.sequences), "training_rows": spool.rows,
        "weight_mean": list(spool.weight_mean), "targets": records,
    }
    fit_path = directory / "fit.json"
    if fit_path.exists():
        existing = _read_json(fit_path)
        if (existing.get("status") != "complete" or existing.get("variant") != variant
                or existing.get("num_boost_round") != 300
                or existing.get("training_sequences") != list(spool.sequences)
                or existing.get("training_rows") != spool.rows
                or existing.get("weight_mean") != list(spool.weight_mean)
                or [entry.get("model_sha256") for entry in existing.get("targets", [])]
                != [entry["model_sha256"] for entry in records]):
            raise ValueError("completed fit record changed")
    else:
        write_json(fit_path, fit_record, exclusive=True)
    return BoosterPair(tuple(boosters), variant, tuple(paths))


def load_pair(cb, directory: Path, variant: str) -> BoosterPair:
    paths = tuple(Path(directory) / f"t{target}.cbm" for target in (0, 1))
    boosters = []
    for path in paths:
        model = cb.CatBoostRegressor(); model.load_model(str(path)); boosters.append(model)
    if any(model.tree_count_ != 300 for model in boosters):
        raise ValueError("saved booster is not iteration300")
    return BoosterPair(tuple(boosters), variant, paths)


def corrected_prediction(values: np.ndarray, pair: BoosterPair) -> np.ndarray:
    correction = pair.predict(values)
    baseline = np.ascontiguousarray(np.clip(values[:, 116:118], -2, 2), dtype=np.float32)
    return np.ascontiguousarray(np.clip(baseline + correction, -2, 2), dtype=np.float32)


def _worker_pool():
    from .research_catboost_resources import CatboostCpuPool
    return CatboostCpuPool(POLICY)


def _reader_protocol(inspected: dict, *, include_confirm: bool) -> dict:
    return {
        "source_binding": inspected["source_binding"],
        "evaluation": {"seq_ix": inspected["confirm"] if include_confirm else []},
    }


def _evidence_start(inspected: dict, lease) -> None:
    lease.check()
    if not OUTPUT.exists():
        OUTPUT.mkdir(parents=True, exist_ok=False)
        write_json(OUTPUT / "protocol.json", {
            "schema": "catboost_residual_evidence_v1", "status": "running",
            "freeze_sha256": file_hash(FREEZE), "authorization_sha256": file_hash(AUTHORIZATION),
            "recipe_sha256": file_hash(CONFIG), "membership_sha256": canonical_hash(inspected["memberships"]),
            "folds_sha256": canonical_hash(inspected["folds"]),
            "comparison_membership_sha256": canonical_hash(inspected["confirm"]),
            "source_binding": inspected["source_binding"], "created_utc": utc_now(),
        }, exclusive=True)
        ledger = Ledger(OUTPUT)
        ledger.append("evidence_started", freeze_sha256=file_hash(FREEZE),
                      authorization_sha256=file_hash(AUTHORIZATION))
        ledger.close()
    protocol = _read_json(OUTPUT / "protocol.json")
    if (protocol.get("freeze_sha256") != file_hash(FREEZE)
            or protocol.get("authorization_sha256") != file_hash(AUTHORIZATION)):
        _verify_continuation_amendment(_read_json(FREEZE))


def _ledger(event: str, **details) -> None:
    ledger = Ledger(OUTPUT, append_existing=True)
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _next_attempt(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in directory.glob("attempt_*"):
        try:
            numbers.append(int(path.name.removeprefix("attempt_")))
        except ValueError:
            raise ValueError(f"unexpected attempt directory: {path}")
    attempt = directory / f"attempt_{max(numbers, default=0) + 1:03d}"
    attempt.mkdir(exist_ok=False)
    return attempt


def _resume_or_next_attempt(cb, spool: TrainingSpool, variant_dir: Path,
                            variant: str) -> tuple[Path, list[int]]:
    attempts = []
    for path in variant_dir.glob("attempt_*"):
        try:
            attempts.append((int(path.name.removeprefix("attempt_")), path))
        except ValueError:
            raise ValueError(f"unexpected attempt directory: {path}")
    for _, candidate in sorted(attempts, reverse=True):
        completed, partial = [], False
        for target in (0, 1):
            try:
                checkpoint = _load_target_checkpoint(cb, spool, candidate, variant, target)
            except ValueError as error:
                if str(error) != f"partial target{target} checkpoint":
                    raise
                partial = True
                checkpoint = None
            if checkpoint is not None:
                completed.append(target)
        if completed and completed != list(range(len(completed))):
            raise ValueError("completed target checkpoints must form a prefix")
        if completed:
            if not partial and not (candidate / "failure.json").exists():
                return candidate, completed
            resumed = _next_attempt(variant_dir)
            for target in completed:
                shutil.copy2(candidate / f"t{target}.cbm", resumed / f"t{target}.cbm")
                shutil.copy2(candidate / f"t{target}.json", resumed / f"t{target}.json")
            shutil.copy2(candidate / "borders.tsv", resumed / "borders.tsv")
            return resumed, completed
    return _next_attempt(variant_dir), []


def _load_successful_pair(cb, variant_dir: Path, variant: str) -> BoosterPair | None:
    pointer = variant_dir / "complete.json"
    if not pointer.exists():
        return None
    record = _read_json(pointer)
    attempt = variant_dir / record["attempt"]
    for target, digest in enumerate(record["models_sha256"]):
        if file_hash(attempt / f"t{target}.cbm") != digest:
            raise ValueError("completed booster changed")
    return load_pair(cb, attempt, variant)


def _fit_or_load_variant(cb, spool: TrainingSpool, fold_dir: Path, variant: str,
                         config: dict, lease) -> BoosterPair:
    variant_dir = fold_dir / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    completed = _load_successful_pair(cb, variant_dir, variant)
    if completed is not None:
        _ledger("fit_reused", stage=fold_dir.parent.name, fold=fold_dir.name, variant=variant)
        return completed
    attempt, resumed_targets = _resume_or_next_attempt(cb, spool, variant_dir, variant)
    _ledger("fit_started", stage=fold_dir.parent.name, fold=fold_dir.name,
            variant=variant, attempt=attempt.name, resumed_targets=resumed_targets)
    try:
        pair = fit_pair(cb, spool, attempt, variant, config, check=lease.check)
        record = {
            "status": "complete", "attempt": attempt.name,
            "models_sha256": [file_hash(path) for path in pair.model_paths],
            "fit_sha256": file_hash(attempt / "fit.json"), "health": lease.health_snapshot(),
            "created_utc": utc_now(),
        }
        write_json(variant_dir / "complete.json", record, exclusive=True)
        _ledger("fit_completed", stage=fold_dir.parent.name, fold=fold_dir.name,
                variant=variant, attempt=attempt.name, models_sha256=record["models_sha256"])
        return pair
    except BaseException as error:
        write_json(attempt / "failure.json", {
            "type": type(error).__name__, "message": str(error), "created_utc": utc_now(),
        }, exclusive=True)
        _ledger("fit_failed", stage=fold_dir.parent.name, fold=fold_dir.name,
                variant=variant, attempt=attempt.name, error=f"{type(error).__name__}: {error}")
        raise


def _load_fold_commit(fold_dir: Path, held_out: list[int]) -> dict | None:
    """Load one durable fold output only after all SHA-bound files committed."""
    root = fold_dir / "oof_commit"
    pointer = root / "complete.json"
    if not pointer.exists():
        return None
    record = _read_json(pointer)
    if (record.get("status") != "complete"
            or record.get("held_out_sha256") != canonical_hash(list(held_out))):
        raise ValueError("completed fold membership changed")
    if set(record.get("fit_complete_sha256", ())) != set(VARIANTS):
        raise ValueError("completed fold fit binding is incomplete")
    for variant, digest in record["fit_complete_sha256"].items():
        if variant not in VARIANTS or file_hash(fold_dir / variant / "complete.json") != digest:
            raise ValueError("completed fold fit pointer changed")
    attempt = root / record["attempt"]
    for name, digest in record["files_sha256"].items():
        if file_hash(attempt / name) != digest:
            raise ValueError("completed fold OOF artifact changed")
    predictions = {}
    for variant in VARIANTS:
        values = np.load(attempt / f"{variant}.npy", allow_pickle=False)
        if values.dtype != np.float32 or values.shape != (len(held_out), SEQUENCE_LENGTH, 2):
            raise ValueError("completed fold prediction layout changed")
        predictions[variant] = values
    with np.load(attempt / "moments.npz", allow_pickle=False) as saved:
        if (not np.array_equal(saved["seq_ix"], np.asarray(held_out, np.int64))
                or not np.array_equal(saved["names"], np.asarray(METRIC_NAMES))
                or not np.array_equal(saved["moment_names"], np.asarray(MOMENT_NAMES))):
            raise ValueError("completed fold moment binding changed")
        moments, rows = saved["moments"].copy(), saved["rows"].copy()
    if moments.shape != (len(METRIC_NAMES), len(held_out), len(MOMENT_NAMES), 2):
        raise ValueError("completed fold moment layout changed")
    if rows.shape != (len(held_out),) or rows.dtype.kind not in "iu":
        raise ValueError("completed fold scored-row layout changed")
    return {"predictions": predictions, "moments": moments, "rows": rows,
            "record_sha256": file_hash(pointer)}


def _write_fold_commit(fold_dir: Path, held_out: list[int], predictions: dict[str, np.ndarray],
                       moments: dict[str, list[np.ndarray]], rows: list[int]) -> dict:
    """Atomically publish fold predictions/metrics; partial attempts stay ignorable."""
    if _load_fold_commit(fold_dir, held_out) is not None:
        raise FileExistsError("fold OOF commit already exists")
    root = fold_dir / "oof_commit"
    attempt = _next_attempt(root)
    for variant in VARIANTS:
        values = np.asarray(predictions[variant], dtype=np.float32)
        if values.shape != (len(held_out), SEQUENCE_LENGTH, 2):
            raise ValueError("fold prediction layout changed before commit")
        np.save(attempt / f"{variant}.npy", values, allow_pickle=False)
    stacked = np.stack([np.stack(moments[name]) for name in METRIC_NAMES])
    np.savez(attempt / "moments.npz", seq_ix=np.asarray(held_out, np.int64),
             moments=stacked, rows=np.asarray(rows, np.int64), names=np.asarray(METRIC_NAMES),
             moment_names=np.asarray(MOMENT_NAMES))
    files = [*(f"{variant}.npy" for variant in VARIANTS), "moments.npz"]
    record = {
        "status": "complete", "attempt": attempt.name,
        "held_out_sha256": canonical_hash(list(held_out)),
        "fit_complete_sha256": {variant: file_hash(fold_dir / variant / "complete.json")
                                for variant in VARIANTS},
        "files_sha256": {name: file_hash(attempt / name) for name in files},
        "created_utc": utc_now(),
    }
    write_json(root / "complete.json", record, exclusive=True)
    return _load_fold_commit(fold_dir, held_out)


def run_oof() -> dict:
    """Complete 16 fixed OOF fits and pooled Meta scores, resumable by fold/variant."""
    import catboost as cb
    inspected = verify_authorization()
    pool = _worker_pool()
    with pool.acquire("oof") as lease:
        _evidence_start(inspected, lease)
        if (OUTPUT / "oof/result.json").exists():
            return _read_json(OUTPUT / "oof/result.json")
        oof_dir = OUTPUT / "oof"
        oof_dir.mkdir(exist_ok=True)
        _ledger("stage_started", stage="A10C", health=lease.health_snapshot())
        from .research_scale_compare import ExactReader

        reader = ExactReader(_reader_protocol(inspected, include_confirm=False), inspected["memberships"]["meta"])
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            scaled = SequenceView(reader, inspected["memberships"]["meta"], scaler=scaler, check=lease.check)
            meta, folds = inspected["memberships"]["meta"], inspected["folds"]
            shape = (len(meta), SEQUENCE_LENGTH, 2)
            prediction_paths = {variant: oof_dir / f"{variant}.npy" for variant in VARIANTS}
            predictions = {variant: np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=shape) for variant, path in prediction_paths.items()}
            coverage = np.zeros(len(meta), np.uint8)
            index = {seq: i for i, seq in enumerate(meta)}
            sequence_moments = {name: [None] * len(meta) for name in METRIC_NAMES}
            sequence_rows = [None] * len(meta)
            linear_oof = np.load(SCALE_RUN / "oof/LIN.npy", mmap_mode="r")
            residual_oof = np.load(SCALE_RUN / "oof/R.npy", mmap_mode="r")
            try:
                if (linear_oof.shape != shape or linear_oof.dtype != np.float32
                        or residual_oof.shape != shape or residual_oof.dtype != np.float32):
                    raise ValueError("frozen LIN/R-STD OOF layout changed")
                for fold, held_out in enumerate(folds):
                    lease.check()
                    fold_dir = oof_dir / f"fold{fold}"
                    fold_dir.mkdir(exist_ok=True)
                    commit = _load_fold_commit(fold_dir, held_out)
                    spool_dir = fold_dir / "spool"
                    if commit is None:
                        train_ids = fold_training_ids(meta, folds, fold)
                        train_view = MetaView(scaled, SCALE_RUN / "meta_predictions", meta, train_ids)
                        if spool_dir.exists():
                            spool = load_training_spool(spool_dir, train_ids)
                            _ledger("training_spool_reused", stage="oof", fold=fold,
                                    manifest_sha256=spool.manifest_sha256)
                        else:
                            spool = materialize_training(
                                train_view, train_ids, spool_dir, check=lease.check)
                        pairs = {variant: _fit_or_load_variant(
                            cb, spool, fold_dir, variant, inspected["config"], lease)
                            for variant in VARIANTS}
                        # Loader layout/reload parity on one complete sequence.
                        probe_values, _, _ = train_view.get(train_ids[0])
                        parity = {}
                        for variant, pair in pairs.items():
                            reloaded = load_pair(cb, pair.model_paths[0].parent, variant)
                            a, b = pair.predict(probe_values), reloaded.predict(probe_values)
                            parity[variant] = {"max_abs": float(np.max(np.abs(a - b))),
                                               "equal_float32": bool(np.array_equal(a, b))}
                            if not np.array_equal(a, b):
                                raise ValueError("saved Booster replay parity failed")
                        write_json(fold_dir / "parity.json", parity,
                                   exclusive=not (fold_dir / "parity.json").exists())
                        held_view = MetaView(scaled, SCALE_RUN / "meta_predictions", meta, held_out)
                        fold_predictions = {variant: np.empty(
                            (len(held_out), SEQUENCE_LENGTH, 2), np.float32) for variant in VARIANTS}
                        fold_moments = {name: [] for name in METRIC_NAMES}
                        fold_rows = []
                        for position, seq in enumerate(held_out):
                            lease.check()
                            values, target, mask = held_view.get(seq)
                            candidate = {variant: corrected_prediction(values, pair)
                                         for variant, pair in pairs.items()}
                            for variant, prediction in candidate.items():
                                fold_predictions[variant][position] = prediction
                            row = index[seq]
                            g, e = values[:, 116:118], values[:, 118:120]
                            controls = {"G": g, "E": e, "AVG": np.float32(.5) * (g + e),
                                        "LIN": np.asarray(linear_oof[row]),
                                        "A00-R-STD": np.asarray(residual_oof[row]), **candidate}
                            scored_rows = None
                            for name, prediction in controls.items():
                                one = GlobalWeightedPearson(); one.update(target, prediction, mask)
                                fold_moments[name].append(_moments(one))
                                if scored_rows is None: scored_rows = one.rows
                                elif scored_rows != one.rows: raise ValueError("scored rows differ by model")
                            fold_rows.append(scored_rows)
                        commit = _write_fold_commit(
                            fold_dir, held_out, fold_predictions, fold_moments, fold_rows)
                        _remove_owned_spool(spool_dir)
                        _ledger("fold_completed", stage="A10C", fold=fold,
                                fold_commit_sha256=commit["record_sha256"],
                                health=lease.health_snapshot(), owned_bytes=_tree_bytes(OUTPUT))
                    else:
                        if spool_dir.exists():
                            _remove_owned_spool(spool_dir)
                        _ledger("fold_reused", stage="A10C", fold=fold,
                                fold_commit_sha256=commit["record_sha256"])
                    for position, seq in enumerate(held_out):
                        row = index[seq]
                        for variant in VARIANTS:
                            predictions[variant][row] = commit["predictions"][variant][position]
                        for number, name in enumerate(METRIC_NAMES):
                            sequence_moments[name][row] = commit["moments"][number, position]
                        sequence_rows[row] = int(commit["rows"][position])
                        coverage[row] += 1
                    for mapping in predictions.values(): mapping.flush()
            finally:
                if getattr(linear_oof, "_mmap", None) is not None:
                    linear_oof._mmap.close()
                if getattr(residual_oof, "_mmap", None) is not None:
                    residual_oof._mmap.close()
            if not np.all(coverage == 1):
                raise ValueError("OOF coverage must be exactly one")
            scoring_order = [index[seq] for held_out in folds for seq in held_out]
            scores = {name: _score_sequence_moments(
                [sequence_moments[name][row] for row in scoring_order],
                [sequence_rows[row] for row in scoring_order]) for name in METRIC_NAMES}
            assigned = {"A10C": "A00-R-STD", "A10C-NOE": "G"}
            gates = {variant: {
                "control": assigned[variant],
                "delta": {key: scores[variant][key] - scores[assigned[variant]][key]
                          for key in ("wp_t0", "wp_t1", "wp")},
                "status": "pass" if scores[variant]["wp"] - scores[assigned[variant]]["wp"] >= .0005
                and all(scores[variant][key] - scores[assigned[variant]][key] >= -.001
                        for key in ("wp_t0", "wp_t1")) else "fail",
                "final_and_benchmark_required": True,
            } for variant in VARIANTS}
            moments_dir = oof_dir / "moments"; moments_dir.mkdir(exist_ok=True)
            for name in METRIC_NAMES:
                if any(value is None for value in sequence_moments[name]):
                    raise ValueError("OOF sequence moments coverage is incomplete")
                np.savez(moments_dir / f"{name}.npz", seq_ix=np.asarray(meta, np.int64),
                         moments=np.stack(sequence_moments[name]), rows=np.asarray(sequence_rows, np.int64),
                         names=np.asarray(MOMENT_NAMES))
            result = {
                "status": "complete", "scores": scores, "gates": gates,
                "coverage_sha256": hashlib.sha256(coverage.tobytes()).hexdigest(),
                "predictions_sha256": {variant: file_hash(path) for variant, path in prediction_paths.items()},
                "membership_sha256": canonical_hash(meta), "folds_sha256": canonical_hash(folds),
                "resources": lease.check(force=True), "health": lease.health_snapshot(),
                "created_utc": utc_now(),
            }
            lease.check(phase="completion", force=True)
            write_json(oof_dir / "result.json", result, exclusive=True)
            _ledger("stage_completed", stage="A10C", result_sha256=file_hash(oof_dir / "result.json"),
                    health=lease.health_snapshot())
            return result
        finally:
            reader.close()
            for name in ("predictions",):
                value = locals().get(name)
                if isinstance(value, dict):
                    for mapping in value.values():
                        mapping.flush()
                        if getattr(mapping, "_mmap", None) is not None: mapping._mmap.close()


def run_final() -> dict:
    """Fit four mandatory final boosters on all ordered Meta2048."""
    import catboost as cb
    inspected = verify_authorization()
    if not (OUTPUT / "oof/result.json").is_file():
        raise FileNotFoundError("complete OOF evidence required before final fit")
    pool = _worker_pool()
    with pool.acquire("final") as lease:
        _evidence_start(inspected, lease)
        final_dir = OUTPUT / "final"; final_dir.mkdir(exist_ok=True)
        if (final_dir / "result.json").exists():
            return _read_json(final_dir / "result.json")
        _ledger("stage_started", stage="final", health=lease.health_snapshot())
        from .research_scale_compare import ExactReader

        meta = inspected["memberships"]["meta"]
        reader = ExactReader(_reader_protocol(inspected, include_confirm=False), meta)
        spool_dir = final_dir / "spool"
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            scaled = SequenceView(reader, meta, scaler=scaler, check=lease.check)
            view = MetaView(scaled, SCALE_RUN / "meta_predictions", meta, meta)
            if spool_dir.exists():
                spool = load_training_spool(spool_dir, meta)
                _ledger("training_spool_reused", stage="final",
                        manifest_sha256=spool.manifest_sha256)
            else:
                spool = materialize_training(view, meta, spool_dir, check=lease.check)
            pairs = {variant: _fit_or_load_variant(cb, spool, final_dir, variant, inspected["config"], lease)
                     for variant in VARIANTS}
            probe, _, _ = view.get(meta[0])
            parity = {}
            for variant, pair in pairs.items():
                loaded = load_pair(cb, pair.model_paths[0].parent, variant)
                first, second = pair.predict(probe), loaded.predict(probe)
                parity[variant] = {
                    "max_abs": float(np.max(np.abs(first - second))),
                    "equal_float32": bool(np.array_equal(first, second)),
                    "model_sha256": [file_hash(path) for path in pair.model_paths],
                }
                if not np.array_equal(first, second):
                    raise ValueError("final saved Booster replay parity failed")
            write_json(final_dir / "parity.json", parity, exclusive=True)
            result = {
                "status": "complete", "training_membership_sha256": canonical_hash(meta),
                "training_sequences": len(meta), "training_rows": spool.rows,
                "spool_manifest_sha256": spool.manifest_sha256, "parity": parity,
                "resources": lease.check(force=True), "health": lease.health_snapshot(),
                "created_utc": utc_now(),
            }
            lease.check(phase="completion", force=True)
            write_json(final_dir / "result.json", result, exclusive=True)
            _remove_owned_spool(spool_dir)
            _ledger("stage_completed", stage="final", result_sha256=file_hash(final_dir / "result.json"),
                    health=lease.health_snapshot(), owned_bytes=_tree_bytes(OUTPUT))
            return result
        finally:
            reader.close()


def _load_final_pairs(cb) -> dict[str, BoosterPair]:
    if not (OUTPUT / "final/result.json").is_file():
        raise FileNotFoundError("final fit evidence missing")
    result = {}
    for variant in VARIANTS:
        pair = _load_successful_pair(cb, OUTPUT / "final" / variant, variant)
        if pair is None:
            raise FileNotFoundError(f"completed final {variant} models missing")
        result[variant] = pair
    return result


def _native_replay(reader, inspected: dict, scaler, predictors) -> dict:
    from .research_scale import routed_specialist_predictions

    meta = inspected["memberships"]["meta"]
    manifest = _read_json(SCALE_RUN / "meta_predictions/manifest.json")
    records = []
    for seq in meta[:4]:
        position = meta.index(seq)
        raw, _, _ = reader(seq)
        scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
        global_prediction = np.asarray(predictors["G"](scaled), dtype=np.float32)
        route, specialist = routed_specialist_predictions(
            raw, scaled, inspected["candidate"]["gate"],
            [predictors[name] for name in ("E1", "E2", "E3", "E4")],
        )
        path = SCALE_RUN / "meta_predictions" / f"{position}.npz"
        if file_hash(path) != manifest["files_sha256"][path.name]:
            raise ValueError("saved Meta prediction changed before replay")
        with np.load(path, allow_pickle=False) as saved:
            global_max = float(np.max(np.abs(global_prediction - saved["global_prediction"])))
            specialist_max = float(np.max(np.abs(specialist - saved["specialist"])))
            route_equal = int(saved["route"]) == int(route)
        if global_max > 1e-6 or specialist_max > 1e-6 or not route_equal:
            raise ValueError("native G/E replay differs from frozen Meta predictions")
        records.append({"seq_ix": seq, "route_equal": route_equal,
                        "global_max_abs": global_max, "specialist_max_abs": specialist_max})
    return {"status": "pass", "sequences": records,
            "kernel": "the same NativeGRUPredictor/C++ GRU used by completed A00"}


def _materialize_u512_control(directory: Path, confirm: list[int], binding: dict) -> dict:
    """Subset frozen wave2 control moments into exact U512 order and rescore them."""
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    parent = _local(binding["control"]["parent_moments"])
    with np.load(parent, allow_pickle=False) as saved:
        seq_ix = saved["seq_ix"].astype(np.int64, copy=True)
        source_moments = saved["moments"].astype(np.float64, copy=True)
        source_rows = saved["rows"].astype(np.int64, copy=True)
        names = saved["names"].copy()
    positions = {int(seq): position for position, seq in enumerate(seq_ix.tolist())}
    if (len(positions) != len(seq_ix) or any(seq not in positions for seq in confirm)
            or names.tolist() != list(MOMENT_NAMES)):
        raise ValueError("U512 control cannot be mapped to exact parent moments")
    selected = np.asarray([positions[seq] for seq in confirm], dtype=np.int64)
    moments, rows = source_moments[selected], source_rows[selected]
    if rows.tolist() != [19_901] * len(confirm):
        raise ValueError("U512 control scored-row membership changed")
    path = directory / "moments.npz"
    np.savez(path, seq_ix=np.asarray(confirm, np.int64), moments=moments,
             rows=rows, names=np.asarray(MOMENT_NAMES))
    metric = {
        **_score_sequence_moments(list(moments), rows.tolist()),
        "sequence_count": len(confirm), "membership_sha256": canonical_hash(confirm),
        "moments_sha256": file_hash(path),
        "recipe": "LightGBM + GRU17 50/50",
    }
    write_json(directory / "metrics.json", metric, exclusive=True)
    return metric


def run_benchmark() -> dict:
    """Replay native G/E and score both final variants on exact frozen U512."""
    import catboost as cb
    inspected = verify_authorization()
    _load_final_pairs(cb)
    pool = _worker_pool()
    with pool.acquire("benchmark") as lease:
        _evidence_start(inspected, lease)
        benchmark_dir = OUTPUT / "benchmark"; benchmark_dir.mkdir(exist_ok=True)
        success = benchmark_dir / "complete.json"
        if success.exists():
            return _read_json(benchmark_dir / _read_json(success)["attempt"] / "result.json")
        attempt = _next_attempt(benchmark_dir)
        _ledger("stage_started", stage="benchmark", attempt=attempt.name,
                health=lease.health_snapshot())
        from .research_scale_compare import ExactReader, _load_scale_predictors
        from .research_scale import routed_specialist_predictions

        confirm, meta = inspected["confirm"], inspected["memberships"]["meta"]
        reader = ExactReader(_reader_protocol(inspected, include_confirm=True), meta)
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            pairs = _load_final_pairs(cb)
            with ExitStack() as stack:
                predictors = _load_scale_predictors(stack)
                native = _native_replay(reader, inspected, scaler, predictors)
                write_json(attempt / "native_replay.json", native, exclusive=True)
                control = _materialize_u512_control(
                    attempt / "control", confirm, inspected["comparison_binding"])
                shape = (len(confirm), SEQUENCE_LENGTH, 2)
                mappings, totals, moments, rows = {}, {}, {}, []
                for variant in VARIANTS:
                    directory = attempt / variant; directory.mkdir()
                    mappings[variant] = np.lib.format.open_memmap(
                        directory / "predictions.npy", mode="w+", dtype=np.float32, shape=shape)
                    totals[variant], moments[variant] = GlobalWeightedPearson(), []
                try:
                    for position, seq in enumerate(confirm):
                        lease.check()
                        raw, target, mask = reader(seq)
                        scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                        global_prediction = np.asarray(predictors["G"](scaled), dtype=np.float32)
                        route, specialist = routed_specialist_predictions(
                            raw, scaled, inspected["candidate"]["gate"],
                            [predictors[name] for name in ("E1", "E2", "E3", "E4")],
                        )
                        from .research_residual import residual_features
                        values = residual_features(scaled, route, global_prediction, specialist)
                        for variant, pair in pairs.items():
                            prediction = corrected_prediction(values, pair)
                            mappings[variant][position] = prediction
                            totals[variant].update(target, prediction, mask)
                            one = GlobalWeightedPearson(); one.update(target, prediction, mask)
                            moments[variant].append(_moments(one))
                        rows.append(int(mask.sum()))
                        if (position + 1) % 16 == 0:
                            for mapping in mappings.values(): mapping.flush()
                            print(json.dumps({"U512": position + 1, "total": len(confirm)}), flush=True)
                            _ledger("benchmark_progress", sequences=position + 1,
                                    health=lease.health_snapshot(), owned_bytes=_tree_bytes(OUTPUT))
                    for mapping in mappings.values(): mapping.flush()
                finally:
                    for mapping in mappings.values():
                        mapping.flush()
                        if getattr(mapping, "_mmap", None) is not None: mapping._mmap.close()
                metrics, comparisons = {}, {}
                for variant in VARIANTS:
                    directory = attempt / variant
                    np.savez(directory / "moments.npz", seq_ix=np.asarray(confirm, np.int64),
                             moments=np.stack(moments[variant]), rows=np.asarray(rows, np.int64),
                             names=np.asarray(MOMENT_NAMES))
                    metric = {**totals[variant].result(), "sequence_count": len(confirm),
                              "predictions_sha256": file_hash(directory / "predictions.npy"),
                              "moments_sha256": file_hash(directory / "moments.npz")}
                    write_json(directory / "metrics.json", metric, exclusive=True)
                    metrics[variant] = metric
                    comparisons[variant] = {
                        "to_control": paired_comparison(directory, attempt / "control"),
                    }
                oof_result, final_result = (_read_json(OUTPUT / name) for name in
                                            ("oof/result.json", "final/result.json"))
                benchmark_resources = lease.check(force=True)
                stage_resources = {"A10C": oof_result["resources"], "final": final_result["resources"],
                                   "benchmark": benchmark_resources}
                result = {
                    "status": "complete", "cohort": "U512", "development_reused": True,
                    "independent_holdout_claim": False,
                    "membership_sha256": canonical_hash(confirm), "metrics": metrics,
                    "control": control,
                    "delta_to_control": {
                        variant: {key: metrics[variant][key] - control[key]
                                  for key in ("wp_t0", "wp_t1", "wp")}
                        for variant in VARIANTS
                    },
                    "paired": comparisons, "native_replay": native,
                    "comparison_binding_sha256": file_hash(
                        _local(inspected["config"]["comparison"]["binding_path"])),
                    "oof_result_sha256": file_hash(OUTPUT / "oof/result.json"),
                    "final_result_sha256": file_hash(OUTPUT / "final/result.json"),
                    "resources": {
                        "stages": stage_resources,
                        "cpu_seconds_sum": sum(value["cpu_seconds"] for value in stage_resources.values()),
                        "wall_seconds_sum": sum(value["wall_seconds"] for value in stage_resources.values()),
                        "peak_ram_bytes_max": max(value["peak_ram_bytes"] for value in stage_resources.values()),
                        "owned_bytes": _tree_bytes(OUTPUT),
                        "cumulative_worker_stage_expenses": _cumulative_expenses(),
                    },
                    "health": lease.health_snapshot(),
                    "created_utc": utc_now(),
                }
                lease.check(phase="completion", force=True)
                write_json(attempt / "result.json", result, exclusive=True)
                write_json(success, {"status": "complete", "attempt": attempt.name,
                                     "result_sha256": file_hash(attempt / "result.json")}, exclusive=True)
                _ledger("stage_completed", stage="benchmark", attempt=attempt.name,
                        result_sha256=file_hash(attempt / "result.json"), health=lease.health_snapshot(),
                        owned_bytes=_tree_bytes(OUTPUT))
                return result
        except BaseException as error:
            if not (attempt / "failure.json").exists():
                write_json(attempt / "failure.json", {"type": type(error).__name__, "message": str(error),
                                                       "created_utc": utc_now()}, exclusive=True)
            _ledger("stage_failed", stage="benchmark", attempt=attempt.name,
                    error=f"{type(error).__name__}: {error}")
            raise
        finally:
            reader.close()


def _decimal(value: float) -> str:
    return f"{value:+.6f}".replace(".", ",") if value else "0,000000"


def publish_results() -> dict:
    """Update only A10C rows under the shared policy document lock."""
    inspected = verify_authorization()
    complete = _read_json(OUTPUT / "benchmark/complete.json")
    result_path = OUTPUT / "benchmark" / complete["attempt"] / "result.json"
    if file_hash(result_path) != complete["result_sha256"]:
        raise ValueError("benchmark result changed before publication")
    result = _read_json(result_path)
    if result.get("status") != "complete" or result.get("membership_sha256") != canonical_hash(inspected["confirm"]):
        raise ValueError("complete exact U512 result required")
    pool = _worker_pool()
    with pool.acquire("publication") as lease:
        _evidence_start(inspected, lease)
        document = ROOT / "docs/model_results.md"
        relative = "../" + result_path.relative_to(ROOT).as_posix()
        replacements = {}
        labels = {"A10C": "CatBoost только в R", "A10C-NOE": "CatBoost-R без E"}
        for variant in VARIANTS:
            metric = result["metrics"][variant]
            delta_control = result["delta_to_control"][variant]["wp"]
            ci = result["paired"][variant]["to_control"]["ci95_delta_mean"]
            t0, t1, mean = (f"{metric[key]:.6f}".replace(".", ",") for key in ("wp_t0", "wp_t1", "wp"))
            replacements[variant] = (
                f"| [{variant}: {labels[variant]}]({relative}) | U512 "
                f"| {t0} | {t1} | **{mean}** | **{_decimal(delta_control)}** "
                f"| Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 "
                f"[{_decimal(ci[0])}; {_decimal(ci[1])}] |"
            )
        with pool.document_lock("model_results"):
            text = document.read_text(encoding="utf-8")
            lines, seen = [], set()
            for line in text.splitlines():
                matched = None
                for variant in VARIANTS:
                    if line.startswith(f"| {variant}:") or line.startswith(f"| [{variant}:"):
                        matched = variant
                        break
                if matched is not None:
                    if matched in seen:
                        raise ValueError(f"duplicate {matched} result row")
                    seen.add(matched)
                else:
                    lines.append(line)
            if seen != set(VARIANTS):
                raise ValueError("registered A10C rows not found")
            header = next((number for number, line in enumerate(lines)
                           if line.startswith("| Модель / рецепт |")), None)
            if header is None or header + 2 >= len(lines):
                raise ValueError("U512 result table header missing")
            start, end = header + 2, header + 2
            while end < len(lines) and lines[end].startswith("| ["):
                end += 1
            completed = lines[start:end] + list(replacements.values())
            def mean_wp(line: str) -> float:
                fields = line.split("|")
                if len(fields) != 9:
                    raise ValueError("unexpected U512 result row shape")
                return float(fields[5].strip().strip("*").replace(",", "."))
            completed.sort(key=mean_wp, reverse=True)
            lines[start:end] = completed
            temporary = document.with_name(document.name + f".{os.getpid()}.tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            os.replace(temporary, document)
        publication = {
            "status": "published", "document": document.relative_to(ROOT).as_posix(),
            "document_sha256": file_hash(document), "result": result_path.relative_to(ROOT).as_posix(),
            "result_sha256": file_hash(result_path), "rows": list(VARIANTS), "created_utc": utc_now(),
        }
        write_json(OUTPUT / "publication.json", publication, exclusive=True)
        _ledger("results_published", **publication)
        inventory = {path.relative_to(OUTPUT).as_posix(): {"sha256": file_hash(path), "bytes": path.stat().st_size}
                     for path in sorted(OUTPUT.rglob("*")) if path.is_file()
                     and path.name not in ("manifest.json", "completion.json")}
        manifest = {
            "schema": "catboost_residual_artifacts_v1", "status": "complete",
            "files": inventory, "files_sha256": canonical_hash(inventory),
            "ledger": verify_ledger(OUTPUT / "ledger.jsonl"), "created_utc": utc_now(),
        }
        write_json(OUTPUT / "manifest.json", manifest, exclusive=True)
        write_json(OUTPUT / "completion.json", {
            "status": "complete", "manifest_sha256": file_hash(OUTPUT / "manifest.json"),
            "publication_sha256": file_hash(OUTPUT / "publication.json"),
            "benchmark_result_sha256": file_hash(result_path), "created_utc": utc_now(),
        }, exclusive=True)
        lease.check()
        return publication

