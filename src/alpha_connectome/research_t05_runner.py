"""Fail-closed T05 LightGBM runner.

The read-only commands never open external data.  ``fit`` and ``evaluate``
require a final freeze plus a stage-specific authorization and create only the
T05 evidence/scratch roots named by that authorization.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import tomllib
from typing import Any

import numpy as np

from .features import FEATURE_NAMES, TARGET_NAMES
from .metric import GlobalWeightedPearson
from .research_t05 import (
    CANDIDATE_LAYOUTS,
    CONTROL_LAYOUTS,
    LAYOUTS,
    canonical_hash,
    feature_count,
    feature_names,
    file_hash,
    resource_projection,
    transform_sequence,
    validate_candidate,
)


SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99
DEFAULT_CONFIG = "configs/experiment_t05_relational_boosting_v1.toml"
DEFAULT_SPLIT = "configs/experiment_t05_relational_boosting_v1.split.candidate.json"
MAX_LAYOUTS = tuple(CONTROL_LAYOUTS) + tuple(CANDIDATE_LAYOUTS)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _sha256_text(value: Any) -> str:
    return canonical_hash(value)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _resolve_owned(root: Path, relative: str, expected_prefix: tuple[str, ...]) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.parts[:len(expected_prefix)] != expected_prefix:
        raise PermissionError(f"T05 path is outside its owned prefix: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError(f"T05 path escapes repository: {relative}")
    return resolved


def validate_run_authority(
    root: str | Path,
    freeze_path: str | Path,
    authorization_path: str | Path,
    stage: str,
) -> dict:
    """Bind a final freeze and explicit authorization before any data import."""
    if stage not in {"fit", "evaluate"}:
        raise ValueError("stage must be fit or evaluate")
    root = Path(root).resolve()
    freeze_path = (root / freeze_path).resolve()
    authorization_path = (root / authorization_path).resolve()
    if not freeze_path.is_relative_to(root) or not authorization_path.is_relative_to(root):
        raise PermissionError("freeze and authorization must be repository files")
    freeze, authorization = _read_json(freeze_path), _read_json(authorization_path)
    config_path, split_path = root / DEFAULT_CONFIG, root / DEFAULT_SPLIT
    code_paths = (
        root / "src/alpha_connectome/research_t05.py",
        root / "src/alpha_connectome/research_t05_runner.py",
        root / "src/alpha_connectome/metric.py",
        root / "src/alpha_connectome/features.py",
    )
    expected_code = {path.relative_to(root).as_posix(): file_hash(path) for path in code_paths}
    if freeze.get("schema") != "alpha_connectome_t05_freeze_v1" or freeze.get("status") != "frozen":
        raise PermissionError("T05 final freeze is absent")
    if freeze.get("experiment_id") != "T05-relational-multihorizon-lgb-v1":
        raise ValueError("T05 freeze experiment identity differs")
    if freeze.get("config_sha256") != file_hash(config_path):
        raise ValueError("T05 recipe config changed after freeze")
    if freeze.get("split_candidate_sha256") != file_hash(split_path):
        raise ValueError("T05 split candidate changed after freeze")
    if freeze.get("code_sha256") != expected_code:
        raise ValueError("T05 implementation/scorer binding changed after freeze")
    q_distribution = freeze.get("q_distribution")
    if not isinstance(q_distribution, dict) or set(q_distribution) != {"fit", "tune", "compare"}:
        raise PermissionError("T05 exact split q distribution is not frozen")
    for role, expected_count in (("fit", 512), ("tune", 128), ("compare", 256)):
        counts = q_distribution.get(role)
        if (not isinstance(counts, list) or len(counts) != 4
                or any(type(value) is not int or value < 0 for value in counts)
                or sum(counts) != expected_count):
            raise ValueError(f"invalid frozen q distribution for {role}")
    control = freeze.get("comparison_control", {})
    if (control.get("id") != "A16-ENS" or not _is_sha256(control.get("artifact_sha256"))
            or control.get("membership_sha256")
            != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"):
        raise PermissionError("A16 comparison artifact is not fully frozen")
    if freeze.get("leakage_review_verdict") != "PASS":
        raise PermissionError("T05 leakage/reproducibility review is not PASS")
    freeze_sha = file_hash(freeze_path)
    if (authorization.get("schema") != "alpha_connectome_t05_authorization_v1"
            or authorization.get("status") != "authorized"
            or authorization.get("experiment_id") != freeze["experiment_id"]
            or authorization.get("freeze_sha256") != freeze_sha):
        raise PermissionError("T05 authorization does not bind the final freeze")
    permissions = authorization.get("permissions", {})
    required = ("data_read", "fit") if stage == "fit" else ("data_read", "meta_prediction")
    if any(permissions.get(name) is not True for name in required):
        raise PermissionError(f"T05 {stage} permission is absent")
    if permissions.get("u512_scoring") is True:
        raise PermissionError("T05 fit/evaluate authorization must not include U512")
    if not isinstance(authorization.get("user_command"), str) or not authorization["user_command"].strip():
        raise PermissionError("T05 authorization lacks the user command")
    resources = authorization.get("resources", {})
    threads = resources.get("cpu_threads")
    ram_cap = resources.get("ram_bytes_cap")
    if type(threads) is not int or not 1 <= threads <= 6:
        raise ValueError("authorized T05 CPU threads must be 1..6")
    if type(ram_cap) is not int or not 0 < ram_cap <= 12 * 1024**3:
        raise ValueError("authorized T05 RAM cap must be at most 12 GiB")
    output = _resolve_owned(root, authorization["output_root"], ("artifacts", "runs", "research_v2", "T05"))
    scratch = _resolve_owned(root, authorization["scratch_root"], ("artifacts", "scratch", "research_v2", "T05"))
    if output == scratch or output in scratch.parents or scratch in output.parents:
        raise PermissionError("T05 durable and scratch roots must be separate")
    return {
        "root": root,
        "freeze": freeze,
        "freeze_path": freeze_path,
        "freeze_sha256": freeze_sha,
        "authorization": authorization,
        "authorization_path": authorization_path,
        "authorization_sha256": file_hash(authorization_path),
        "config_path": config_path,
        "split_path": split_path,
        "output_root": output,
        "scratch_root": scratch,
        "cpu_threads": threads,
        "ram_bytes_cap": ram_cap,
    }


def live_resources(root: str | Path) -> dict:
    """Read host resources without WMI/CIM and without reserving anything."""
    root = Path(root).resolve()
    cpu_load = None
    available_ram = total_ram = commit_available = None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", wintypes.DWORD), ("memory_load", wintypes.DWORD),
                ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        total_ram, available_ram, commit_available = (
            int(status.total_phys), int(status.avail_phys), int(status.avail_page),
        )
        idle1 = wintypes.FILETIME(); kernel1 = wintypes.FILETIME(); user1 = wintypes.FILETIME()
        idle2 = wintypes.FILETIME(); kernel2 = wintypes.FILETIME(); user2 = wintypes.FILETIME()
        if not kernel.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kernel1), ctypes.byref(user1)):
            raise ctypes.WinError(ctypes.get_last_error())
        time.sleep(0.25)
        if not kernel.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kernel2), ctypes.byref(user2)):
            raise ctypes.WinError(ctypes.get_last_error())
        def filetime(value):
            return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)
        idle = filetime(idle2) - filetime(idle1)
        total = filetime(kernel2) - filetime(kernel1) + filetime(user2) - filetime(user1)
        cpu_load = 100.0 * (1.0 - idle / total)
    disk = shutil.disk_usage(root)
    gpu = []
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        gpu = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    except (FileNotFoundError, subprocess.SubprocessError):
        gpu = ["unavailable; T05 requests no GPU"]
    return {
        "method": "kernel32 GlobalMemoryStatusEx/GetSystemTimes + shutil.disk_usage + nvidia-smi",
        "logical_cpu": os.cpu_count(),
        "cpu_load_pct": None if cpu_load is None else round(cpu_load, 1),
        "ram_total_bytes": total_ram,
        "ram_available_bytes": available_ram,
        "commit_available_bytes": commit_available,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "gpu_telemetry": gpu,
        "gpu_requested": False,
        "foreign_processes_are_telemetry_not_veto": True,
    }


class T05SequenceStore:
    """Whole-sequence reader opened only after ``validate_run_authority``."""

    def __init__(self, authority: dict):
        # LightGBM must already be imported by the caller on Windows.
        import pyarrow.parquet as pq
        from .data import footer_sha256, validate_schema
        from .paths import load_data_paths

        self.root = authority["root"]
        split_candidate = _read_json(authority["split_path"])
        source_manifest = self.root / split_candidate["source_manifest"]
        source = _read_json(source_manifest)
        if file_hash(source_manifest) != split_candidate["source_manifest_sha256"]:
            raise ValueError("T05 source split changed before data open")
        self.memberships = {
            role: list(map(int, source["memberships"][role]))
            for role in split_candidate["source_roles"]
        }
        self._role = {
            seq_ix: role for role, identifiers in self.memberships.items() for seq_ix in identifiers
        }
        if len(self._role) != sum(map(len, self.memberships.values())):
            raise ValueError("T05 memberships overlap")
        observed = source["source"]["observed"]
        self.path = load_data_paths().train
        stat = self.path.stat()
        if stat.st_size != observed["bytes"] or footer_sha256(self.path) != observed["footer_sha256"]:
            raise ValueError("T05 source train fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        census = []
        for group in range(self.parquet.num_row_groups):
            table = self.parquet.read_row_group(group, columns=["seq_ix"], use_threads=False)
            values = table["seq_ix"].to_numpy()
            if len(values) != SEQUENCE_LENGTH or np.any(values != values[0]):
                raise ValueError("T05 source row group is not one complete sequence")
            census.append([int(values[0]), group])
        if canonical_hash(census) != observed["census_sha256"]:
            raise ValueError("T05 source sequence census changed")
        self.index = dict(census)
        if any(seq_ix not in self.index for seq_ix in self._role):
            raise ValueError("T05 membership is absent from source census")
        self.source_binding = {
            "bytes": stat.st_size,
            "footer_sha256": observed["footer_sha256"],
            "census_sha256": observed["census_sha256"],
            "source_manifest_sha256": file_hash(source_manifest),
        }

    def ids(self, role: str) -> list[int]:
        if role not in self.memberships:
            raise ValueError(f"T05 role is outside the frozen split: {role}")
        return list(self.memberships[role])

    def _raw_sequence(self, seq_ix: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if seq_ix not in self._role:
            raise ValueError("sequence outside T05 memberships")
        columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_NAMES, *TARGET_NAMES]
        table = self.parquet.read_row_group(self.index[seq_ix], columns=columns, use_threads=False)
        keys = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if len(keys) != SEQUENCE_LENGTH or np.any(keys != seq_ix):
            raise ValueError("T05 source sequence key differs")
        if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype)):
            raise ValueError("T05 steps are not 0..19999")
        if mask.dtype != np.bool_ or not np.array_equal(mask, steps >= WARMUP_STEPS):
            raise ValueError("T05 need_prediction mask differs")
        raw = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]), dtype=np.float32,
        )
        targets = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]), dtype=np.float32,
        )
        if (raw.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)) or targets.shape != (SEQUENCE_LENGTH, 2)
                or not np.isfinite(raw).all() or not np.isfinite(targets[mask]).all()):
            raise ValueError("T05 sequence values are invalid")
        return raw, targets, mask

    def iter_sequences(self, role: str, representation: str):
        if representation not in LAYOUTS:
            raise ValueError("T05 representation is not frozen")
        for seq_ix in self.ids(role):
            raw, targets, mask = self._raw_sequence(seq_ix)
            yield seq_ix, transform_sequence(raw, representation), targets, mask


def _lightgbm_recipe(config: dict, threads: int) -> tuple[dict, dict]:
    section = config["lightgbm"]
    parameter_names = (
        "boosting_type", "objective", "learning_rate", "num_leaves", "max_depth",
        "min_data_in_leaf", "min_sum_hessian_in_leaf", "min_gain_to_split",
        "lambda_l1", "lambda_l2", "max_bin", "bin_construct_sample_cnt",
        "feature_fraction", "bagging_fraction", "bagging_freq", "boost_from_average",
        "linear_tree", "extra_trees", "feature_pre_filter", "zero_as_missing",
        "use_missing", "device_type", "deterministic", "force_col_wise", "seed",
        "data_random_seed", "feature_fraction_seed", "bagging_seed",
    )
    params = {name: section[name] for name in parameter_names}
    params.update(metric="None", verbosity=-1, num_threads=threads)
    recipe = {
        "num_boost_round": section["num_boost_round"],
        "early_stopping_rounds": section["early_stopping_rounds"],
        "early_stopping_min_delta": section["early_stopping_min_delta"],
    }
    return recipe, params


def _admit_layout(authority: dict, layout: str) -> dict:
    telemetry = live_resources(authority["root"])
    projection = resource_projection(layout)
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    resources = config["resources"]
    if projection["estimated_binned_ram_upper_bytes"] > authority["ram_bytes_cap"]:
        raise RuntimeError("T05 layout projection exceeds authorized RAM cap")
    free = telemetry["disk_free_bytes"]
    after = free - projection["scratch_spool_bytes"]
    if after < resources["minimum_free_disk_after_scratch_bytes"]:
        raise RuntimeError("T05 layout would cross its frozen free-disk floor")
    if telemetry["ram_available_bytes"] is not None and telemetry["ram_available_bytes"] < authority["ram_bytes_cap"]:
        raise RuntimeError("T05 authorized RAM is not currently available; refreeze a smaller stage")
    return {"telemetry": telemetry, "projection": projection, "admitted": True}


def _fit_layout(authority: dict, store: T05SequenceStore, layout: str, config: dict) -> dict:
    import lightgbm as lgb
    from . import research_lgb as shared_lgb

    admission = _admit_layout(authority, layout)
    output = authority["output_root"] / "models" / layout
    scratch = authority["scratch_root"] / "fit" / layout
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    _write_json_exclusive(output / "preflight.json", admission)
    disk_before = shutil.disk_usage(authority["root"]).free
    datasets = []
    started = time.monotonic()
    cpu_started = time.process_time()
    try:
        width = feature_count(layout)
        fit = shared_lgb._materialize(
            store, "fit", store.ids("fit"), scratch, width, representation=layout,
        )
        tune = shared_lgb._materialize(
            store, "tune", store.ids("tune"), scratch, width, representation=layout,
        )
        mean = np.abs(fit.targets).mean(axis=0, dtype=np.float64).astype(np.float32)
        if mean.shape != (2,) or not np.isfinite(mean).all() or np.any(mean <= 0):
            raise ValueError("T05 Fit target weight means are invalid")
        fit_weights = np.abs(fit.targets) / mean
        tune_weights = np.abs(tune.targets) / mean
        recipe, params = _lightgbm_recipe(config, authority["cpu_threads"])
        batch = config["lightgbm"]["sequence_batch_rows"]
        fit_dataset = shared_lgb._dataset(
            lgb, fit, fit_weights, params, sequence_batch_rows=batch,
        )
        datasets.append(fit_dataset)
        fit.path.unlink()
        tune_dataset = shared_lgb._dataset(
            lgb, tune, tune_weights, params, reference=fit_dataset, sequence_batch_rows=batch,
        )
        datasets.append(tune_dataset)
        tune.path.unlink()
        boosters, iterations, selections = shared_lgb._fit_boosters(
            lgb, layout, recipe, params, fit, tune, fit_weights, tune_weights,
            fit_dataset, tune_dataset, output,
        )
        manifest = {
            "schema": "alpha_connectome_t05_lgb_model_v1",
            "status": "fit_selected_on_tune",
            "experiment_id": authority["freeze"]["experiment_id"],
            "layout": layout,
            "feature_count": width,
            "feature_names_sha256": _sha256_text(feature_names(layout)),
            "fit_membership_sha256": _sha256_text(store.ids("fit")),
            "tune_membership_sha256": _sha256_text(store.ids("tune")),
            "fit_weight_mean": mean.tolist(),
            "fit_feature_data_sha256": fit.data_sha256,
            "tune_feature_data_sha256": tune.data_sha256,
            "recipe": recipe,
            "parameters": params,
            "targets": selections,
            "selected_tree_counts": iterations,
            "source_binding": store.source_binding,
            "freeze_sha256": authority["freeze_sha256"],
            "authorization_sha256": authority["authorization_sha256"],
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__,
                "lightgbm": lgb.__version__,
            },
            "wall_seconds": time.monotonic() - started,
            "process_cpu_seconds": time.process_time() - cpu_started,
            "compare_opened": False,
        }
        _write_json_exclusive(output / "model.json", manifest)
        # Keep boosters alive until their selected files and manifest are durable.
        del boosters
        return manifest
    finally:
        datasets.clear()
        gc.collect()
        allowed = {"fit.x.float32", "tune.x.float32"}
        if scratch.exists():
            unknown = {path.name for path in scratch.iterdir()} - allowed
            if unknown:
                raise RuntimeError(f"unknown T05 scratch files block cleanup: {sorted(unknown)}")
            deleted = []
            for name in sorted(allowed):
                path = scratch / name
                if path.exists():
                    deleted.append({"path": path.relative_to(authority["root"]).as_posix(), "bytes": path.stat().st_size})
                    path.unlink()
            scratch.rmdir()
            receipt = {
                "schema": "alpha_connectome_t05_cleanup_v1", "layout": layout,
                "deleted": deleted, "free_bytes_before": disk_before,
                "free_bytes_after": shutil.disk_usage(authority["root"]).free,
                "durable_evidence_deleted": False, "shared_cache_deleted": False,
                "resources_released": True,
            }
            if output.exists() and not (output / "cleanup.json").exists():
                _write_json_exclusive(output / "cleanup.json", receipt)


def fit_stage(authority: dict) -> dict:
    """Fit all frozen controls/ablations; never opens Compare or U512."""
    import lightgbm  # noqa: F401  # Required Windows DLL order before PyArrow.

    output = authority["output_root"]
    scratch = authority["scratch_root"]
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    _write_json_exclusive(output / "binding.json", {
        "schema": "alpha_connectome_t05_attempt_binding_v1",
        "stage": "fit", "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
        "config_sha256": file_hash(authority["config_path"]),
        "split_candidate_sha256": file_hash(authority["split_path"]),
        "layouts": list(MAX_LAYOUTS), "compare_opened": False, "u512_opened": False,
    })
    store = T05SequenceStore(authority)
    manifests = []
    for layout in MAX_LAYOUTS:
        manifests.append(_fit_layout(authority, store, layout, config))
    seal = {
        "schema": "alpha_connectome_t05_fit_seal_v1", "status": "fit_complete_compare_closed",
        "layouts": [
            {
                "layout": manifest["layout"],
                "model_manifest_sha256": file_hash(
                    output / "models" / manifest["layout"] / "model.json"
                ),
                "selected_tree_counts": manifest["selected_tree_counts"],
            }
            for manifest in manifests
        ],
        "compare_opened": False, "u512_opened": False,
    }
    _write_json_exclusive(output / "fit_seal.json", seal)
    # The per-layout scratch children are gone. Remove only empty owned parents.
    fit_scratch = scratch / "fit"
    if fit_scratch.exists() and not any(fit_scratch.iterdir()):
        fit_scratch.rmdir()
    if scratch.exists() and not any(scratch.iterdir()):
        scratch.rmdir()
    return seal


def _load_model(output: Path, layout: str, threads: int):
    import lightgbm as lgb

    manifest_path = output / "models" / layout / "model.json"
    manifest = _read_json(manifest_path)
    if (manifest.get("schema") != "alpha_connectome_t05_lgb_model_v1"
            or manifest.get("layout") != layout or manifest.get("compare_opened") is not False):
        raise ValueError(f"invalid T05 model manifest: {layout}")
    boosters, iterations = [], []
    for target, entry in enumerate(manifest["targets"]):
        path = manifest_path.parent / entry["model_file"]
        if entry["target"] != f"t{target}" or file_hash(path) != entry["model_sha256"]:
            raise ValueError(f"T05 model binding changed: {layout}/t{target}")
        booster = lgb.Booster(model_file=str(path))
        iteration = int(entry["best_iteration"])
        if booster.num_feature() != feature_count(layout) or booster.num_trees() != iteration:
            raise ValueError(f"T05 loaded model differs: {layout}/t{target}")
        boosters.append(booster); iterations.append(iteration)
    def predict(values: np.ndarray) -> np.ndarray:
        result = np.column_stack([
            booster.predict(values, num_iteration=iteration, num_threads=threads)
            for booster, iteration in zip(boosters, iterations)
        ]).astype(np.float32)
        if result.shape != (len(values), 2) or not np.isfinite(result).all():
            raise ValueError("invalid T05 prediction")
        return result
    return manifest, predict


def _evaluate_layout(authority: dict, store: T05SequenceStore, layout: str) -> dict:
    output = authority["output_root"]
    manifest, predict = _load_model(output, layout, authority["cpu_threads"])
    evaluation = output / "compare256" / layout
    evaluation.mkdir(parents=True, exist_ok=False)
    ids = store.ids("compare")
    predictions = np.lib.format.open_memmap(
        evaluation / "predictions.npy", mode="w+", dtype=np.float32,
        shape=(len(ids), SEQUENCE_LENGTH, 2),
    )
    scorer = GlobalWeightedPearson()
    feature_seconds = prediction_seconds = 0.0
    for number, seq_ix in enumerate(ids):
        raw, targets, mask = store._raw_sequence(seq_ix)
        started = time.perf_counter(); values = transform_sequence(raw, layout)
        feature_seconds += time.perf_counter() - started
        started = time.perf_counter(); current = predict(values)
        prediction_seconds += time.perf_counter() - started
        predictions[number] = current
        scorer.update(targets, current, mask)
    predictions.flush(); del predictions
    result = {
        "schema": "alpha_connectome_t05_compare_result_v1", "layout": layout,
        **scorer.result(), "membership_sha256": _sha256_text(ids),
        "predictions_sha256": file_hash(evaluation / "predictions.npy"),
        "model_manifest_sha256": file_hash(output / "models" / layout / "model.json"),
        "feature_seconds": feature_seconds, "prediction_seconds": prediction_seconds,
        "feature_microseconds_per_processed_row": feature_seconds * 1e6 / (len(ids) * SEQUENCE_LENGTH),
        "stream_state_numeric_payload_bytes": resource_projection(layout)["stream_state_numeric_payload_bytes"],
        "freeze_sha256": authority["freeze_sha256"], "development_reused": True,
    }
    if result["undefined_targets"]:
        raise ValueError("T05 Compare metric is undefined")
    _write_json_exclusive(evaluation / "metrics.json", result)
    return result


class _ErrorDiversity:
    def __init__(self):
        self.weight = np.zeros(2, np.float64)
        self.sum_a = np.zeros(2, np.float64); self.sum_b = np.zeros(2, np.float64)
        self.sum_aa = np.zeros(2, np.float64); self.sum_bb = np.zeros(2, np.float64)
        self.sum_ab = np.zeros(2, np.float64); self.sum_abs = np.zeros(2, np.float64)
        self.rows = 0

    def update(self, targets, candidate, control, mask):
        y = np.clip(np.asarray(targets, np.float32)[mask], -2, 2).astype(np.float64)
        a = np.clip(np.asarray(candidate, np.float32)[mask], -2, 2).astype(np.float64) - y
        b = np.clip(np.asarray(control, np.float32)[mask], -2, 2).astype(np.float64) - y
        if not (np.isfinite(y).all() and np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("nonfinite T05 diversity input")
        weight = np.abs(y); self.rows += len(y); self.weight += weight.sum(axis=0)
        self.sum_a += (weight * a).sum(axis=0); self.sum_b += (weight * b).sum(axis=0)
        self.sum_aa += (weight * a * a).sum(axis=0); self.sum_bb += (weight * b * b).sum(axis=0)
        self.sum_ab += (weight * a * b).sum(axis=0)
        self.sum_abs += (weight * np.abs(a - b)).sum(axis=0)

    def result(self):
        if self.rows == 0 or np.any(self.weight <= 0):
            raise ValueError("empty T05 diversity accumulator")
        mean_a, mean_b = self.sum_a / self.weight, self.sum_b / self.weight
        var_a = np.maximum(self.sum_aa / self.weight - mean_a**2, 0)
        var_b = np.maximum(self.sum_bb / self.weight - mean_b**2, 0)
        covariance = self.sum_ab / self.weight - mean_a * mean_b
        correlation = np.divide(
            covariance, np.sqrt(var_a * var_b), out=np.zeros(2), where=(var_a > 1e-16) & (var_b > 1e-16),
        )
        return {
            "rows": self.rows,
            "targets": [
                {
                    "target": f"t{index}",
                    "weighted_error_correlation": float(np.clip(correlation[index], -1, 1)),
                    "weighted_mean_absolute_disagreement": float(self.sum_abs[index] / self.weight[index]),
                    "candidate_weighted_error_rmse": float(np.sqrt(self.sum_aa[index] / self.weight[index])),
                    "control_weighted_error_rmse": float(np.sqrt(self.sum_bb[index] / self.weight[index])),
                }
                for index in range(2)
            ],
        }


def evaluate_stage(authority: dict) -> dict:
    """Open Compare once after all model selections are sealed; U512 stays closed."""
    import lightgbm  # noqa: F401

    output = authority["output_root"]
    seal_path = output / "fit_seal.json"
    seal = _read_json(seal_path)
    if seal.get("status") != "fit_complete_compare_closed" or seal.get("compare_opened") is not False:
        raise PermissionError("T05 fit selection seal is absent")
    if [item["layout"] for item in seal["layouts"]] != list(MAX_LAYOUTS):
        raise ValueError("T05 fit seal layout order changed")
    for item in seal["layouts"]:
        manifest = output / "models" / item["layout"] / "model.json"
        if file_hash(manifest) != item["model_manifest_sha256"]:
            raise ValueError("T05 model changed after fit seal")
    store = T05SequenceStore(authority)
    results = {layout: _evaluate_layout(authority, store, layout) for layout in MAX_LAYOUTS}
    ids = store.ids("compare")
    prediction_maps = {
        layout: np.load(output / "compare256" / layout / "predictions.npy", mmap_mode="r")
        for layout in MAX_LAYOUTS
    }
    control_predictions = prediction_maps["X1"]
    diversity = {layout: _ErrorDiversity() for layout in CANDIDATE_LAYOUTS}
    for number, seq_ix in enumerate(ids):
        _raw, targets, mask = store._raw_sequence(seq_ix)
        for layout, accumulator in diversity.items():
            accumulator.update(targets, prediction_maps[layout][number], control_predictions[number], mask)
    x1 = results["X1"]
    summary_rows = []
    for layout in MAX_LAYOUTS:
        result = results[layout]
        row = {
            "layout": layout, "wp_t0": result["wp_t0"], "wp_t1": result["wp_t1"],
            "wp": result["wp"], "delta_t0_vs_x1": result["wp_t0"] - x1["wp_t0"],
            "delta_t1_vs_x1": result["wp_t1"] - x1["wp_t1"],
            "delta_mean_vs_x1": result["wp"] - x1["wp"],
            "error_diversity_vs_x1": diversity[layout].result() if layout in diversity else None,
            "feature_microseconds_per_processed_row": result["feature_microseconds_per_processed_row"],
            "stream_state_numeric_payload_bytes": result["stream_state_numeric_payload_bytes"],
        }
        summary_rows.append(row)
    summary = {
        "schema": "alpha_connectome_t05_compare_summary_v1",
        "status": "compare_complete_u512_closed", "membership_sha256": _sha256_text(ids),
        "control": "X1", "rows": summary_rows, "u512_opened": False,
        "freeze_sha256": authority["freeze_sha256"],
        "selection_note": "Apply only the predeclared gates in the frozen recipe; do not combine blocks post hoc.",
    }
    _write_json_exclusive(output / "compare256_summary.json", summary)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-candidate")
    project = subparsers.add_parser("project")
    project.add_argument("--layout", choices=MAX_LAYOUTS)
    for name in ("fit", "evaluate"):
        command = subparsers.add_parser(name)
        command.add_argument("--freeze", type=Path, required=True)
        command.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "validate-candidate":
        print(json.dumps(validate_candidate(root), indent=2, ensure_ascii=False))
        return
    if args.command == "project":
        layouts = (args.layout,) if args.layout else MAX_LAYOUTS
        print(json.dumps([resource_projection(layout) for layout in layouts], indent=2))
        return
    authority = validate_run_authority(root, args.freeze, args.authorization, args.command)
    result = fit_stage(authority) if args.command == "fit" else evaluate_stage(authority)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

