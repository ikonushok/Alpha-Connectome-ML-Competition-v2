"""Container-only LightGBM CUDA training and nvForest GPU inference worker."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _gpu_identity() -> dict:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    records = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(records) != 1:
        raise RuntimeError("T06 worker requires exactly one visible GPU")
    fields = [value.strip() for value in records[0].split(",")]
    if len(fields) != 6 or fields[0] != "0":
        raise RuntimeError(f"unexpected T06 GPU identity: {records[0]}")
    return {
        "index": 0,
        "name": fields[1],
        "uuid": fields[2],
        "driver_version": fields[3],
        "memory_total_mib": int(fields[4]),
        "compute_capability": fields[5],
    }


def _load_array(path: Path, *, ndim: int, dtype: np.dtype) -> np.ndarray:
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if value.ndim != ndim or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"invalid T06 worker array: {path}")
    return value


def train(args: argparse.Namespace) -> None:
    import lightgbm as lgb

    from alpha_connectome.research_lgb import _Rows, _dataset, _fit_boosters

    contract = _json(args.contract)
    params, recipe = contract["parameters"], contract["recipe"]
    if (
        params.get("device_type") != "cuda"
        or params.get("gpu_device_id") != 0
        or contract.get("cpu_fallback") is not False
    ):
        raise PermissionError("T06 worker requires LightGBM CUDA with no CPU fallback")
    width = int(contract["feature_count"])
    fit_targets = _load_array(args.fit_targets, ndim=2, dtype=np.dtype(np.float32))
    tune_targets = _load_array(args.tune_targets, ndim=2, dtype=np.dtype(np.float32))
    fit_weights = _load_array(args.fit_weights, ndim=2, dtype=np.dtype(np.float32))
    tune_weights = _load_array(args.tune_weights, ndim=2, dtype=np.dtype(np.float32))
    for name, value, targets in (
        ("fit weights", fit_weights, fit_targets),
        ("tune weights", tune_weights, tune_targets),
    ):
        if value.shape != targets.shape or value.shape[1] != 2 or np.any(value < 0):
            raise ValueError(f"invalid {name}")
    for path, rows in ((args.fit_features, len(fit_targets)), (args.tune_features, len(tune_targets))):
        if path.stat().st_size != rows * width * np.dtype(np.float32).itemsize:
            raise ValueError(f"feature spool size differs: {path}")

    fit = _Rows(args.fit_features, fit_targets, [], contract["fit_data_sha256"], width)
    tune = _Rows(args.tune_features, tune_targets, [], contract["tune_data_sha256"], width)
    datasets = []
    try:
        fit_dataset = _dataset(
            lgb,
            fit,
            fit_weights,
            params,
            sequence_batch_rows=int(contract["sequence_batch_rows"]),
        )
        datasets.append(fit_dataset)
        tune_dataset = _dataset(
            lgb,
            tune,
            tune_weights,
            params,
            reference=fit_dataset,
            sequence_batch_rows=int(contract["sequence_batch_rows"]),
        )
        datasets.append(tune_dataset)
        boosters, iterations, selections = _fit_boosters(
            lgb,
            contract["layout"],
            recipe,
            params,
            fit,
            tune,
            fit_weights,
            tune_weights,
            fit_dataset,
            tune_dataset,
            args.output,
        )
        if any(booster.params.get("device_type") != "cuda" for booster in boosters):
            raise RuntimeError("LightGBM booster lost device_type=cuda")
        result = {
            "schema": "alpha_connectome_t06_lgb_cuda_worker_result_v1",
            "status": "completed",
            "layout": contract["layout"],
            "feature_count": width,
            "selected_tree_counts": iterations,
            "targets": selections,
            "lightgbm": lgb.__version__,
            "device_type": "cuda",
            "gpu": _gpu_identity(),
        }
        path = args.output / "gpu_worker_result.json"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    finally:
        datasets.clear()
        gc.collect()


def _owned_npy(directory: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise ValueError("prediction path must be a string")
    relative = Path(value)
    if relative.is_absolute() or relative.name != value or relative.suffix != ".npy":
        raise PermissionError(f"prediction path leaves worker I/O directory: {value}")
    return directory / relative


def serve(args: argparse.Namespace) -> None:
    import cupy as cp
    import nvforest

    forests = []
    for target in range(2):
        forest = nvforest.load_model(
            args.model_dir / f"lgb_t{target}.txt",
            model_type="lightgbm",
            device="gpu",
            device_id=0,
            precision="double",
        )
        if not type(forest).__name__.startswith("GPUForestInference"):
            raise RuntimeError(f"nvForest selected non-GPU model: {type(forest).__name__}")
        forests.append(forest)
    print(
        json.dumps(
            {
                "status": "ready",
                "nvforest": nvforest.__version__,
                "classes": [type(value).__name__ for value in forests],
                "gpu": _gpu_identity(),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    for line in sys.stdin:
        request = json.loads(line)
        if request == {"command": "close"}:
            print('{"status":"closed"}', flush=True)
            return
        if request.get("command") != "predict":
            raise ValueError("unknown T06 GPU worker command")
        input_path = _owned_npy(args.io_dir, request.get("input"))
        output_path = _owned_npy(args.io_dir, request.get("output"))
        values = np.load(input_path, mmap_mode="r", allow_pickle=False)
        if (
            values.dtype != np.float32
            or values.ndim != 2
            or values.shape[1] != args.feature_count
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid T06 GPU inference input")
        gpu_values = cp.asarray(values)
        prediction = cp.column_stack([forest.predict(gpu_values) for forest in forests])
        cp.cuda.Stream.null.synchronize()
        if prediction.shape != (len(values), 2) or not bool(cp.isfinite(prediction).all()):
            raise RuntimeError("invalid T06 nvForest GPU prediction")
        with output_path.open("xb") as stream:
            np.save(stream, cp.asnumpy(prediction).astype(np.float32, copy=False), allow_pickle=False)
        print(
            json.dumps(
                {"status": "predicted", "rows": len(values), "output": output_path.name},
                sort_keys=True,
            ),
            flush=True,
        )
    raise EOFError("T06 GPU worker stdin closed without an explicit close command")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    fit = subparsers.add_parser("train")
    fit.add_argument("--contract", type=Path, required=True)
    fit.add_argument("--fit-features", type=Path, required=True)
    fit.add_argument("--tune-features", type=Path, required=True)
    fit.add_argument("--fit-targets", type=Path, required=True)
    fit.add_argument("--tune-targets", type=Path, required=True)
    fit.add_argument("--fit-weights", type=Path, required=True)
    fit.add_argument("--tune-weights", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    predict = subparsers.add_parser("serve")
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--io-dir", type=Path, required=True)
    predict.add_argument("--feature-count", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.mode == "train":
        train(arguments)
    else:
        serve(arguments)
