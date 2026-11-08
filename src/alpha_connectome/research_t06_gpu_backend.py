"""Pinned Docker bridge for T06 LightGBM CUDA and nvForest GPU inference."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np


IMAGE = "alpha-connectome-t06-gpu:26.10-lgb4.7.0"
IMAGE_ID = "sha256:f347f081dc5cf54409543b80cbe6d44ee3475a08130891fbc600343abbaed112"
GPU_UUID = "GPU-47b29766-c2d4-b001-4c8c-ce248bd6ce5b"
WORKER = "/workspace/scripts/t06_lgb_gpu_worker.py"


def _run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, check=True, **kwargs)


def validate_runtime() -> dict:
    image = _run(
        ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"],
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.strip()
    if image != IMAGE_ID:
        raise RuntimeError(f"T06 GPU image differs: {image}")
    line = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    records = [value for value in line.splitlines() if value.strip()]
    if len(records) != 1:
        raise RuntimeError("T06 requires exactly one visible host GPU")
    fields = [value.strip() for value in records[0].split(",")]
    if len(fields) != 7 or fields[0] != "0" or fields[2] != GPU_UUID:
        raise RuntimeError(f"T06 required GPU differs: {records[0]}")
    return {
        "image": IMAGE,
        "image_id": image,
        "gpu": {
            "index": 0,
            "name": fields[1],
            "uuid": fields[2],
            "driver_version": fields[3],
            "memory_total_mib": int(fields[4]),
            "memory_free_mib": int(fields[5]),
            "compute_capability": fields[6],
        },
    }


def _mount(source: Path, target: str, *, readonly: bool = False) -> str:
    source = source.resolve()
    value = f"type=bind,source={source},target={target}"
    if readonly:
        value += ",readonly"
    return value


def _base_command(root: Path) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--mount",
        _mount(root, "/workspace", readonly=True),
        "--entrypoint",
        "python",
        IMAGE,
        WORKER,
    ]


def run_training(root: Path, scratch: Path, output: Path) -> dict:
    runtime = validate_runtime()
    command = [
        *_base_command(root),
        "train",
        "--contract",
        "/scratch/gpu_contract.json",
        "--fit-features",
        "/scratch/fit.x.float32",
        "--tune-features",
        "/scratch/tune.x.float32",
        "--fit-targets",
        "/scratch/fit.targets.npy",
        "--tune-targets",
        "/scratch/tune.targets.npy",
        "--fit-weights",
        "/scratch/fit.weights.npy",
        "--tune-weights",
        "/scratch/tune.weights.npy",
        "--output",
        "/output",
    ]
    command[command.index("--entrypoint"):command.index("--entrypoint")] = [
        "--mount",
        _mount(scratch, "/scratch"),
        "--mount",
        _mount(output, "/output"),
    ]
    _run(command)
    result_path = output / "gpu_worker_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        result.get("status") != "completed"
        or result.get("device_type") != "cuda"
        or result.get("gpu", {}).get("uuid") != GPU_UUID
    ):
        raise RuntimeError("T06 GPU training receipt is invalid")
    return {"runtime": runtime, "worker": result}


class GPUForestServer:
    def __init__(self, root: Path, model_dir: Path, io_dir: Path, feature_count: int):
        self.root = root.resolve()
        self.model_dir = model_dir.resolve()
        self.io_dir = io_dir.resolve()
        self.feature_count = int(feature_count)
        if self.feature_count <= 0 or any(self.io_dir.iterdir()):
            raise ValueError("T06 GPU inference I/O directory must be empty")
        self.runtime = validate_runtime()
        command = [
            *_base_command(self.root),
            "serve",
            "--model-dir",
            "/models",
            "--io-dir",
            "/io",
            "--feature-count",
            str(self.feature_count),
        ]
        command[command.index("--entrypoint"):command.index("--entrypoint")] = [
            "--mount",
            _mount(self.model_dir, "/models", readonly=True),
            "--mount",
            _mount(self.io_dir, "/io"),
            "-i",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        ready = self._response()
        if (
            ready.get("status") != "ready"
            or ready.get("gpu", {}).get("uuid") != GPU_UUID
            or any(not name.startswith("GPUForestInference") for name in ready.get("classes", []))
            or len(ready.get("classes", [])) != 2
        ):
            self.close(force=True)
            raise RuntimeError("T06 nvForest worker did not start on the required GPU")
        self.receipt = ready

    def _response(self) -> dict:
        if self.process.stdout is None:
            raise RuntimeError("T06 GPU worker stdout is unavailable")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"T06 GPU worker exited with {self.process.poll()}")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise RuntimeError("T06 GPU worker returned a non-object response")
        return value

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        if (
            values.dtype != np.float32
            or values.ndim != 2
            or values.shape[1] != self.feature_count
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid T06 GPU prediction input")
        input_path, output_path = self.io_dir / "input.npy", self.io_dir / "output.npy"
        if input_path.exists() or output_path.exists():
            raise FileExistsError("stale T06 GPU inference exchange file")
        try:
            with input_path.open("xb") as stream:
                np.save(stream, np.ascontiguousarray(values), allow_pickle=False)
            request = {"command": "predict", "input": input_path.name, "output": output_path.name}
            if self.process.stdin is None:
                raise RuntimeError("T06 GPU worker stdin is unavailable")
            self.process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
            response = self._response()
            if response != {"output": output_path.name, "rows": len(values), "status": "predicted"}:
                raise RuntimeError(f"invalid T06 GPU prediction receipt: {response}")
            prediction = np.load(output_path, allow_pickle=False)
            if (
                prediction.dtype != np.float32
                or prediction.shape != (len(values), 2)
                or not np.isfinite(prediction).all()
            ):
                raise RuntimeError("invalid T06 GPU prediction output")
            return np.ascontiguousarray(prediction)
        finally:
            for path in (input_path, output_path):
                if path.exists():
                    path.unlink()

    def close(self, *, force: bool = False) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        if not force and process.stdin is not None:
            process.stdin.write('{"command":"close"}\n')
            process.stdin.flush()
            if self._response() != {"status": "closed"}:
                force = True
        if force:
            process.terminate()
        try:
            code = process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait(timeout=10)
        if not force and code != 0:
            raise RuntimeError(f"T06 GPU worker exited with {code}")

    def __enter__(self) -> "GPUForestServer":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close(force=exc is not None)

