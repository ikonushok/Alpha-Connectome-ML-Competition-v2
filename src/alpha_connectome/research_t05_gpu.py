"""GPU-only T05 CatBoost runner.

Read-only preparation never opens the external dataset.  Every data-bearing
stage requires a SHA-bound freeze and authorization.  Model fit and research
prediction fail closed unless CatBoost uses GPU device 0.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
import tomllib
from typing import Any

import numpy as np

from .metric import GlobalWeightedPearson
from .research_t05 import (
    CANDIDATE_LAYOUTS,
    CONTROL_LAYOUTS,
    canonical_hash,
    feature_count,
    feature_names,
    file_hash,
    resource_projection,
    transform_sequence,
)
from .research_t05_runner import T05SequenceStore, _ErrorDiversity, live_resources


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_t05_relational_boosting_gpu_v2.toml"
SPLIT = ROOT / "configs/experiment_t05_relational_boosting_v1.split.candidate.json"
U512 = ROOT / "configs/universal_compare_u512.json"
CONTROL_METRICS = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json"
LAYOUTS = tuple(CONTROL_LAYOUTS) + tuple(CANDIDATE_LAYOUTS)
MAX_LAYOUTS = LAYOUTS
SCORED_ROWS = 19_901


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _owned(root: Path, value: str, prefix: tuple[str, ...]) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:len(prefix)] != prefix:
        raise PermissionError(f"path is outside T05 ownership: {value}")
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise PermissionError(f"path escapes repository: {value}")
    return result


def _code_bindings(root: Path) -> dict[str, str]:
    paths = (
        "src/alpha_connectome/research_t05.py",
        "src/alpha_connectome/research_t05_gpu.py",
        "src/alpha_connectome/research_t05_runner.py",
        "src/alpha_connectome/metric.py",
        "src/alpha_connectome/features.py",
        "scripts/run_t05_relational_boosting_gpu.py",
    )
    return {name: file_hash(root / name) for name in paths}


def validate_authority(root: str | Path, freeze_path: str | Path, auth_path: str | Path,
                       permission: str) -> dict:
    root = Path(root).resolve()
    freeze_path = (root / freeze_path).resolve()
    auth_path = (root / auth_path).resolve()
    if not freeze_path.is_relative_to(root) or not auth_path.is_relative_to(root):
        raise PermissionError("freeze and authorization must be repository files")
    freeze, auth = _json(freeze_path), _json(auth_path)
    if freeze.get("schema") != "alpha_connectome_t05_catboost_gpu_freeze_v2" or freeze.get("status") != "frozen":
        raise PermissionError("final T05 GPU freeze is absent")
    if freeze.get("config_sha256") != file_hash(root / CONFIG.relative_to(ROOT)):
        raise ValueError("T05 GPU config changed after freeze")
    if freeze.get("split_sha256") != file_hash(root / SPLIT.relative_to(ROOT)):
        raise ValueError("T05 split changed after freeze")
    if freeze.get("code_sha256") != _code_bindings(root):
        raise ValueError("T05 GPU code changed after freeze")
    if freeze.get("u512", {}).get("membership_sha256") != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d":
        raise PermissionError("exact U512 membership is not frozen")
    if freeze.get("reviews", {}).get("leakage") not in {"PASS", "PASS_WITH_RISKS"}:
        raise PermissionError("T05 leakage review is absent")
    if freeze.get("reviews", {}).get("validation") not in {"PASS", "PASS_WITH_RISKS"}:
        raise PermissionError("T05 validation review is absent")
    freeze_sha = file_hash(freeze_path)
    if (auth.get("schema") != "alpha_connectome_t05_catboost_gpu_authorization_v2"
            or auth.get("status") != "authorized"
            or auth.get("freeze_sha256") != freeze_sha
            or auth.get("experiment_id") != freeze.get("experiment_id")):
        raise PermissionError("authorization does not bind the final T05 GPU freeze")
    if auth.get("permissions", {}).get(permission) is not True:
        raise PermissionError(f"authorization lacks {permission}")
    if not str(auth.get("user_command", "")).strip():
        raise PermissionError("authorization lacks user command")
    output = _owned(root, auth["output_root"], ("artifacts", "runs", "research_v2", "T05"))
    scratch = _owned(root, auth["scratch_root"], ("artifacts", "scratch", "research_v2", "T05"))
    if output == scratch or output in scratch.parents or scratch in output.parents:
        raise PermissionError("durable and scratch roots must be separate")
    return {
        "root": root, "freeze": freeze, "freeze_path": freeze_path,
        "freeze_sha256": freeze_sha, "authorization": auth,
        "authorization_sha256": file_hash(auth_path), "config_path": root / CONFIG.relative_to(ROOT),
        "split_path": root / SPLIT.relative_to(ROOT), "output_root": output,
        "scratch_root": scratch, "cpu_threads": int(auth["resources"]["cpu_threads"]),
    }


def load_config(path: Path = CONFIG) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _catboost_recipe(config: dict, threads: int) -> tuple[dict, dict]:
    section = config["catboost"]
    names = (
        "task_type", "devices", "loss_function", "eval_metric", "iterations",
        "learning_rate", "depth", "grow_policy", "l2_leaf_reg", "boosting_type",
        "bootstrap_type", "random_strength", "border_count", "feature_border_type",
        "nan_mode", "leaf_estimation_method", "leaf_estimation_iterations",
        "leaf_estimation_backtracking", "boost_from_average", "has_time",
        "random_seed", "gpu_ram_part", "allow_writing_files", "use_best_model",
    )
    params = {name: section[name] for name in names}
    params["thread_count"] = threads
    if params["task_type"] != "GPU" or params["devices"] != "0" or section["cpu_fallback"] is not False:
        raise ValueError("T05 CatBoost recipe must be GPU-only on device 0")
    if int(params["iterations"]) != 300 or params["use_best_model"] is not False:
        raise ValueError("T05 requires the fixed 300-tree checkpoint")
    recipe = {
        "iterations": int(section["iterations"]),
        "checkpoint_policy": section["checkpoint_policy"],
        "training_dtype": section["training_dtype"],
        "determinism": section["determinism"],
        "research_prediction_task_type": "GPU",
        "prediction_batch_rows": int(config["inference"]["prediction_batch_rows"]),
    }
    return recipe, params


def _gpu_snapshot(index: int = 0) -> dict:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,driver_version",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    records = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 8:
            raise ValueError("unexpected nvidia-smi T05 telemetry")
        records.append({
            "index": int(fields[0]), "name": fields[1], "uuid": fields[2],
            "memory_total_bytes": int(fields[3]) * 1024**2,
            "memory_used_bytes": int(fields[4]) * 1024**2,
            "memory_free_bytes": int(fields[5]) * 1024**2,
            "utilization_gpu_pct": int(fields[6]), "driver_version": fields[7],
        })
    match = [record for record in records if record["index"] == index]
    if len(match) != 1:
        raise RuntimeError(f"required T05 GPU index {index} is unavailable")
    return match[0]


def _gpu_predict_model(model, features: np.ndarray, *, threads: int,
                       batch_rows: int = 65_536) -> np.ndarray:
    prediction = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), batch_rows):
        stop = min(start + batch_rows, len(features))
        block = np.ascontiguousarray(features[start:stop], dtype=np.float32)
        value = model.predict(block, task_type="GPU", thread_count=threads)
        prediction[start:stop] = np.asarray(value, dtype=np.float32)
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite CatBoost GPU prediction")
    return prediction


def _predict(models: list, values: np.ndarray, threads: int) -> np.ndarray:
    result = np.column_stack([
        model.predict(values, task_type="GPU", thread_count=threads) for model in models
    ]).astype(np.float32)
    if result.shape != (len(values), 2) or not np.isfinite(result).all():
        raise ValueError("invalid T05 GPU prediction")
    return result


def gpu_probe(config_path: Path = CONFIG) -> dict:
    import catboost as cb

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _recipe, params = _catboost_recipe(config, 2)
    before = _gpu_snapshot(0)
    if before["memory_free_bytes"] < config["resources"]["gpu_min_free_vram_bytes"]:
        raise RuntimeError("T05 GPU probe is READY: insufficient free VRAM")
    rng = np.random.default_rng(17)
    x = rng.normal(size=(4096, max(feature_count(name) for name in LAYOUTS))).astype(np.float32)
    y = (0.2 * x[:, 0] - 0.1 * x[:, 1]).astype(np.float32)
    model = cb.CatBoostRegressor(**params)
    model.fit(x, y, verbose=False)
    prediction = _gpu_predict_model(model, x[:257], threads=2, batch_rows=128)
    if model.tree_count_ != 300 or prediction.shape != (257,) or not np.isfinite(prediction).all():
        raise RuntimeError("T05 GPU probe failed")
    return {
        "schema": "alpha_connectome_t05_gpu_probe_v2", "status": "PASS",
        "catboost": cb.__version__, "tree_count": int(model.tree_count_),
        "max_feature_count": x.shape[1], "prediction_rows": len(prediction),
        "gpu_before": before, "gpu_after": _gpu_snapshot(0), "external_data_read": False,
    }


def _preflight(authority: dict, *, gpu: bool, disk_bytes: int,
               ram_floor_key: str) -> dict:
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    observed = live_resources(authority["root"])
    if observed["disk_free_bytes"] - disk_bytes < config["resources"]["minimum_free_disk_after_scratch_bytes"]:
        raise RuntimeError("T05 stage is READY: insufficient free disk")
    minimum_ram = int(config["resources"][ram_floor_key])
    if (observed["ram_available_bytes"] is not None
            and observed["ram_available_bytes"] < minimum_ram):
        raise RuntimeError("T05 stage is READY: insufficient available RAM")
    snapshot = None
    if gpu:
        snapshot = _gpu_snapshot(0)
        if snapshot["memory_free_bytes"] < config["resources"]["gpu_min_free_vram_bytes"]:
            raise RuntimeError("T05 stage is READY: insufficient free VRAM")
    return {"resources": observed, "gpu": snapshot, "requested_disk_bytes": disk_bytes,
            "ram_floor_key": ram_floor_key, "minimum_available_ram_bytes": minimum_ram}


def _binding(authority: dict) -> None:
    output = authority["output_root"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "binding.json"
    expected = {
        "schema": "alpha_connectome_t05_gpu_binding_v2", "experiment_id": authority["freeze"]["experiment_id"],
        "freeze_sha256": authority["freeze_sha256"], "authorization_sha256": authority["authorization_sha256"],
        "layouts": list(LAYOUTS), "compare_membership_sha256": authority["freeze"]["split"]["compare_membership_sha256"],
        "u512_membership_sha256": authority["freeze"]["u512"]["membership_sha256"],
    }
    if path.exists():
        if _json(path) != expected:
            raise ValueError("existing T05 GPU output has another binding")
    else:
        _write_exclusive(path, expected)


def _receipt_path(output: Path, stem: str) -> Path:
    primary = output / f"{stem}.json"
    if not primary.exists():
        return primary
    for attempt in range(1, 1000):
        candidate = output / f"{stem}.retry{attempt}.json"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"too many T05 {stem} retry receipts")


def _validate_retry_output(output: Path) -> None:
    if not output.is_dir() or any(path.is_dir() for path in output.iterdir()):
        raise RuntimeError("T05 retry output is not a receipt-only directory")
    for path in output.iterdir():
        name = path.name
        if name in {"preflight.json", "cleanup.json"}:
            continue
        prefix, separator, suffix = name.partition(".retry")
        if (prefix not in {"preflight", "cleanup"} or separator != ".retry"
                or not suffix.endswith(".json") or not suffix[:-5].isdigit()):
            raise RuntimeError(f"unexpected file blocks T05 retry: {name}")


def _cleanup_scratch(authority: dict, scratch: Path, output: Path, names: set[str], before: int) -> None:
    if not scratch.exists():
        return
    unknown = {path.name for path in scratch.iterdir()} - names
    if unknown:
        raise RuntimeError(f"unknown T05 scratch files block cleanup: {sorted(unknown)}")
    deleted = []
    for name in sorted(names):
        path = scratch / name
        if path.exists():
            deleted.append({"path": path.relative_to(authority["root"]).as_posix(), "bytes": path.stat().st_size})
            path.unlink()
    scratch.rmdir()
    receipt = {
        "schema": "alpha_connectome_t05_gpu_cleanup_v2", "deleted": deleted,
        "free_bytes_before": before, "free_bytes_after": shutil.disk_usage(authority["root"]).free,
        "durable_evidence_deleted": False, "shared_cache_deleted": False,
    }
    if output.exists():
        _write_exclusive(_receipt_path(output, "cleanup"), receipt)


def _predict_pair(models: list, values: np.ndarray, threads: int, batch: int) -> np.ndarray:
    result = np.column_stack([
        _gpu_predict_model(model, values, threads=threads, batch_rows=batch) for model in models
    ]).astype(np.float32)
    if result.shape != (len(values), 2) or not np.isfinite(result).all():
        raise ValueError("invalid T05 GPU prediction")
    return result


def fit_layout(authority: dict, layout: str) -> dict:
    import catboost as cb
    from . import research_lgb as shared_lgb

    if layout not in LAYOUTS:
        raise ValueError("layout is not frozen")
    _binding(authority)
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    projection = resource_projection(layout)
    preflight = _preflight(
        authority, gpu=False, disk_bytes=projection["scratch_spool_bytes"],
        ram_floor_key="minimum_available_ram_before_materialization_bytes",
    )
    output = authority["output_root"] / "models" / layout
    scratch = authority["scratch_root"] / "fit" / layout
    if (output / "model.json").exists():
        return _json(output / "model.json")
    if output.exists():
        _validate_retry_output(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    _write_exclusive(_receipt_path(output, "preflight"), {"projection": projection, **preflight})
    disk_before = shutil.disk_usage(authority["root"]).free
    started = time.monotonic()
    fit_x = tune_x = feature_data = pool = None
    try:
        store = T05SequenceStore(authority)
        width = feature_count(layout)
        fit = shared_lgb._materialize(store, "fit", store.ids("fit"), scratch, width, representation=layout)
        tune = shared_lgb._materialize(store, "tune", store.ids("tune"), scratch, width, representation=layout)
        mean = np.abs(fit.targets).mean(axis=0, dtype=np.float64).astype(np.float32)
        if np.any(mean <= 0) or not np.isfinite(mean).all():
            raise ValueError("invalid Fit weight mean")
        fit_weight = np.abs(fit.targets) / mean
        recipe, params = _catboost_recipe(config, authority["cpu_threads"])
        targets = []
        gpu_preflights = []
        scorer = GlobalWeightedPearson()
        tune_prediction = np.empty_like(tune.targets)
        for target in range(2):
            fit_x = np.memmap(fit.path, dtype=np.float32, mode="r", shape=(len(fit.targets), width))
            feature_data = cb.FeaturesData(
                num_feature_data=fit_x,
                num_feature_names=list(feature_names(layout)),
            )
            pool = cb.Pool(
                feature_data, label=np.ascontiguousarray(fit.targets[:, target]),
                weight=np.ascontiguousarray(fit_weight[:, target]),
            )
            feature_data = None
            if getattr(fit_x, "_mmap", None) is not None:
                fit_x._mmap.close()
            fit_x = None
            gc.collect()
            # CPU feature preparation and Pool construction never reserve the
            # GPU.  Recheck immediately before each independent fit.
            gpu_preflights.append(_preflight(
                authority, gpu=True, disk_bytes=0,
                ram_floor_key="minimum_available_ram_before_gpu_fit_bytes",
            ))
            model = cb.CatBoostRegressor(**params)
            model.fit(pool, verbose=25)
            if int(model.tree_count_) != 300:
                raise RuntimeError("fixed CatBoost checkpoint is incomplete")
            del pool; pool = None; gc.collect()
            model_path = output / f"catboost_t{target}.cbm"
            model.save_model(model_path)
            tune_x = np.memmap(tune.path, dtype=np.float32, mode="r", shape=(len(tune.targets), width))
            tune_prediction[:, target] = _gpu_predict_model(
                model, tune_x, threads=authority["cpu_threads"],
                batch_rows=config["inference"]["prediction_batch_rows"],
            )
            if getattr(tune_x, "_mmap", None) is not None:
                tune_x._mmap.close()
            tune_x = None
            targets.append({"target": f"t{target}", "model_file": model_path.name,
                            "model_sha256": file_hash(model_path), "tree_count": int(model.tree_count_)})
            # CatBoost can retain the quantized training pool through the model
            # object.  Each target is already durably saved, so release it
            # before constructing the next target's Pool and running its fresh
            # resource admission check.
            del model
            gc.collect()
        scorer.update(tune.targets, tune_prediction, np.ones(len(tune.targets), dtype=bool))
        diagnostic = scorer.result()
        manifest = {
            "schema": "alpha_connectome_t05_catboost_gpu_model_v2", "status": "fit_fixed_300_tune_diagnostic",
            "layout": layout, "feature_count": width, "feature_names_sha256": canonical_hash(feature_names(layout)),
            "fit_membership_sha256": canonical_hash(store.ids("fit")),
            "tune_membership_sha256": canonical_hash(store.ids("tune")),
            "fit_feature_data_sha256": fit.data_sha256, "tune_feature_data_sha256": tune.data_sha256,
            "fit_weight_mean": mean.tolist(), "targets": targets, "tune_diagnostic": diagnostic,
            "recipe": recipe, "parameters": params, "source_binding": store.source_binding,
            "freeze_sha256": authority["freeze_sha256"], "authorization_sha256": authority["authorization_sha256"],
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "catboost": cb.__version__},
            "gpu_fit_preflights": gpu_preflights,
            "wall_seconds": time.monotonic() - started, "compare_opened": False,
        }
        _write_exclusive(output / "model.json", manifest)
        del tune_prediction
        for array in (fit_x, tune_x):
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()
        feature_data = None
        fit_x = tune_x = None
        return manifest
    finally:
        pool = None
        for array in (fit_x, tune_x):
            if array is not None and getattr(array, "_mmap", None) is not None:
                array._mmap.close()
        feature_data = None
        fit_x = tune_x = None
        gc.collect()
        _cleanup_scratch(authority, scratch, output, {"fit.x.float32", "tune.x.float32"}, disk_before)


def seal_fit(authority: dict) -> dict:
    _binding(authority)
    rows = []
    for layout in LAYOUTS:
        path = authority["output_root"] / "models" / layout / "model.json"
        value = _json(path)
        if value.get("layout") != layout or value.get("status") != "fit_fixed_300_tune_diagnostic":
            raise ValueError(f"invalid model manifest: {layout}")
        rows.append({"layout": layout, "model_manifest_sha256": file_hash(path)})
    result = {"schema": "alpha_connectome_t05_gpu_fit_seal_v2", "status": "fit_complete_compare_closed",
              "layouts": rows, "compare_opened": False, "u512_opened": False}
    path = authority["output_root"] / "fit_seal.json"
    if not path.exists():
        _write_exclusive(path, result)
    return result


def _load_models(authority: dict, layout: str):
    import catboost as cb

    path = authority["output_root"] / "models" / layout / "model.json"
    manifest = _json(path)
    if manifest.get("layout") != layout or manifest.get("compare_opened") is not False:
        raise ValueError("invalid model manifest")
    models = []
    for target, item in enumerate(manifest["targets"]):
        model_path = path.parent / item["model_file"]
        if item["target"] != f"t{target}" or file_hash(model_path) != item["model_sha256"]:
            raise ValueError("model binding changed")
        model = cb.CatBoostRegressor()
        model.load_model(model_path)
        if int(model.tree_count_) != 300:
            raise ValueError("model tree count changed")
        models.append(model)
    return manifest, models


def _with_u512(store: T05SequenceStore) -> None:
    ids = list(map(int, _json(U512)["ordered_seq_ix"]))
    if set(ids) & set(store._role):
        raise ValueError("U512 overlaps Fit/Tune/Compare")
    if len(ids) != 512 or len(ids) != len(set(ids)) or any(seq not in store.index for seq in ids):
        raise ValueError("invalid exact U512 membership")
    store.memberships["u512"] = ids
    store._role.update({seq: "u512" for seq in ids})


def evaluate_layout(authority: dict, layout: str, role: str = "compare") -> dict:
    if role not in {"compare", "u512"} or layout not in LAYOUTS:
        raise ValueError("invalid T05 evaluation request")
    _binding(authority)
    seal = _json(authority["output_root"] / "fit_seal.json")
    if seal.get("status") != "fit_complete_compare_closed":
        raise PermissionError("fit seal is absent")
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    _preflight(
        authority, gpu=True,
        disk_bytes=(512 if role == "u512" else 256) * 20_000 * 2 * 4,
        ram_floor_key="minimum_available_ram_before_gpu_prediction_bytes",
    )
    store = T05SequenceStore(authority)
    if role == "u512":
        _with_u512(store)
    ids = store.ids(role)
    manifest, models = _load_models(authority, layout)
    destination = authority["output_root"] / ("u512" if role == "u512" else "compare256") / layout
    if (destination / "metrics.json").exists():
        return _json(destination / "metrics.json")
    destination.mkdir(parents=True, exist_ok=False)
    predictions = np.lib.format.open_memmap(destination / "predictions.npy", mode="w+", dtype=np.float32,
                                             shape=(len(ids), 20_000, 2))
    scorer = GlobalWeightedPearson(); feature_seconds = prediction_seconds = 0.0
    for number, seq in enumerate(ids):
        raw, targets, mask = store._raw_sequence(seq)
        started = time.perf_counter(); values = transform_sequence(raw, layout)
        feature_seconds += time.perf_counter() - started
        started = time.perf_counter(); current = _predict_pair(
            models, values, authority["cpu_threads"], config["inference"]["prediction_batch_rows"])
        prediction_seconds += time.perf_counter() - started
        predictions[number] = current; scorer.update(targets, current, mask)
    predictions.flush(); del predictions, models; gc.collect()
    metrics = {
        "schema": f"alpha_connectome_t05_gpu_{role}_metrics_v2", "layout": layout, **scorer.result(),
        "sequence_count": len(ids), "membership_sha256": canonical_hash(ids),
        "predictions_sha256": file_hash(destination / "predictions.npy"),
        "model_manifest_sha256": file_hash(authority["output_root"] / "models" / layout / "model.json"),
        "feature_seconds": feature_seconds, "prediction_seconds": prediction_seconds,
        "freeze_sha256": authority["freeze_sha256"], "research_inference_device": "GPU",
        "development_reused": True,
    }
    if metrics["undefined_targets"]:
        raise ValueError("T05 metric is undefined")
    _write_exclusive(destination / "metrics.json", metrics)
    return metrics


def select_finalist(rows: list[dict]) -> dict:
    candidates = []
    for position, source in enumerate(rows):
        if source.get("layout") not in CANDIDATE_LAYOUTS:
            continue
        row = dict(source)
        diversity = row.get("error_diversity_vs_x1") or {}
        correlations = [
            float(item["weighted_error_correlation"])
            for item in diversity.get("targets", [])
            if "weighted_error_correlation" in item
        ]
        row["mean_weighted_error_correlation"] = (
            float(np.mean(correlations)) if correlations else 1.0
        )
        row["primary_gate_pass"] = (
            row["delta_mean_vs_x1"] > 0
            and row["delta_t0_vs_x1"] >= -0.001
            and row["delta_t1_vs_x1"] >= -0.001
        )
        row["diversity_gate_pass"] = (
            row["delta_mean_vs_x1"] >= -0.001
            and row["delta_t0_vs_x1"] >= -0.003
            and row["delta_t1_vs_x1"] >= -0.003
            and row["mean_weighted_error_correlation"] < 0.98
        )
        row["_frozen_order"] = position
        candidates.append(row)
    if len(candidates) != len(CANDIDATE_LAYOUTS):
        raise ValueError("Compare summary lacks the frozen T05 candidates")
    primary = [row for row in candidates if row["primary_gate_pass"]]
    cohort = primary or candidates
    selected = max(
        cohort,
        key=lambda row: (
            row["delta_mean_vs_x1"],
            -row["mean_weighted_error_correlation"],
            -row["_frozen_order"],
        ),
    )
    selected.pop("_frozen_order", None)
    return selected


def seal_compare(authority: dict) -> dict:
    results = {}
    for layout in LAYOUTS:
        path = authority["output_root"] / "compare256" / layout / "metrics.json"
        results[layout] = _json(path)
    control = results["X1"]
    store = T05SequenceStore(authority)
    ids = store.ids("compare")
    prediction_maps = {
        layout: np.load(
            authority["output_root"] / "compare256" / layout / "predictions.npy",
            mmap_mode="r",
        )
        for layout in LAYOUTS
    }
    diversity = {layout: _ErrorDiversity() for layout in CANDIDATE_LAYOUTS}
    for number, _seq in enumerate(ids):
        _raw, targets, mask = store._raw_sequence(ids[number])
        for layout, accumulator in diversity.items():
            accumulator.update(
                targets, prediction_maps[layout][number], prediction_maps["X1"][number], mask
            )
    rows = []
    for layout in LAYOUTS:
        item = results[layout]
        rows.append({"layout": layout, "wp_t0": item["wp_t0"], "wp_t1": item["wp_t1"], "wp": item["wp"],
                     "delta_t0_vs_x1": item["wp_t0"] - control["wp_t0"],
                     "delta_t1_vs_x1": item["wp_t1"] - control["wp_t1"],
                     "delta_mean_vs_x1": item["wp"] - control["wp"],
                     "error_diversity_vs_x1": diversity[layout].result() if layout in diversity else None})
    prediction_maps.clear(); gc.collect()
    finalist = select_finalist(rows)
    summary = {
        "schema": "alpha_connectome_t05_gpu_compare_summary_v2", "status": "compare_complete_u512_closed",
        "membership_sha256": results["X1"]["membership_sha256"], "control": "X1", "rows": rows,
        "selection": {"primary_passed": finalist["primary_gate_pass"], "finalist": finalist["layout"],
                      "rule": "primary pass first, otherwise highest frozen Compare256 mean delta"},
        "u512_opened": False, "freeze_sha256": authority["freeze_sha256"],
    }
    path = authority["output_root"] / "compare256_summary.json"
    if not path.exists():
        _write_exclusive(path, summary)
    return summary


def run_u512(authority: dict) -> dict:
    summary = _json(authority["output_root"] / "compare256_summary.json")
    if summary.get("status") != "compare_complete_u512_closed":
        raise PermissionError("Compare256 selection seal is absent")
    layout = summary["selection"]["finalist"]
    metrics = evaluate_layout(authority, layout, role="u512")
    control = _json(CONTROL_METRICS)
    if metrics["membership_sha256"] != control["membership_sha256"]:
        raise ValueError("candidate/control U512 memberships differ")
    result = {
        "schema": "alpha_connectome_t05_gpu_u512_result_v2", "status": "completed",
        "layout": layout, "candidate": {key: metrics[key] for key in ("wp_t0", "wp_t1", "wp")},
        "control_id": "A16-ENS", "control": {key: control[key] for key in ("wp_t0", "wp_t1", "wp")},
        "delta_t0": metrics["wp_t0"] - control["wp_t0"],
        "delta_t1": metrics["wp_t1"] - control["wp_t1"],
        "delta_mean": metrics["wp"] - control["wp"],
        "membership_sha256": metrics["membership_sha256"], "development_reused": True,
        "metrics_sha256": file_hash(authority["output_root"] / "u512" / layout / "metrics.json"),
        "docs_target": "docs/model_results_v2.md#Зарегистрированные-направления-и-результаты",
    }
    path = authority["output_root"] / "u512_result.json"
    if not path.exists():
        _write_exclusive(path, result)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe")
    for name in ("fit-layout", "evaluate-layout"):
        current = sub.add_parser(name); current.add_argument("--layout", choices=LAYOUTS, required=True)
        current.add_argument("--freeze", type=Path, required=True); current.add_argument("--authorization", type=Path, required=True)
    for name in ("seal-fit", "seal-compare", "u512"):
        current = sub.add_parser(name); current.add_argument("--freeze", type=Path, required=True)
        current.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv); root = args.root.resolve()
    if args.command == "probe":
        print(json.dumps(gpu_probe(root / CONFIG.relative_to(ROOT)), ensure_ascii=False, indent=2)); return
    permission = {"fit-layout": "fit", "seal-fit": "fit", "evaluate-layout": "compare_prediction",
                  "seal-compare": "compare_prediction", "u512": "u512_scoring"}[args.command]
    authority = validate_authority(root, args.freeze, args.authorization, permission)
    if args.command == "fit-layout": result = fit_layout(authority, args.layout)
    elif args.command == "seal-fit": result = seal_fit(authority)
    elif args.command == "evaluate-layout": result = evaluate_layout(authority, args.layout)
    elif args.command == "seal-compare": result = seal_compare(authority)
    else: result = run_u512(authority)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
