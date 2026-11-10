"""Synthetic parity, reset, determinism and Linux timing for the A10C package."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_connectome.research_catboost_residual import load_pair  # noqa: E402
from alpha_connectome.research_gru import NativeGRUPredictor, ResearchGRU  # noqa: E402
from alpha_connectome.research_residual import residual_features  # noqa: E402
from alpha_connectome.research_scale import routed_specialist_predictions  # noqa: E402
from alpha_connectome.research_scale_experiment import inspect_candidate  # noqa: E402


SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
CAT_DIR = ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C/attempt_003"
DEFAULT_SUBMISSION = ROOT / "artifacts/submissions/a10c_first_20261103"
IMAGE = "alpha-ct20-h96x2-validation:20261027"


def _sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _reference(raw: np.ndarray) -> tuple[np.ndarray, int]:
    candidate = inspect_candidate()
    with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
        scaled = np.ascontiguousarray(
            (raw - saved["mean"]) / saved["scale"], dtype=np.float32
        )
    with ExitStack() as stack:
        predictors = {}
        for name in ("G", "E1", "E2", "E3", "E4"):
            checkpoint = torch.load(SCALE_RUN / f"{name}.pt", map_location="cpu", weights_only=True)
            model = ResearchGRU(17)
            model.load_state_dict(checkpoint["model"])
            model.eval()
            predictor = NativeGRUPredictor(model)
            stack.callback(predictor.close)
            predictors[name] = predictor
        global_prediction = np.asarray(predictors["G"](scaled), dtype=np.float32)
        route, specialist = routed_specialist_predictions(
            raw, scaled, candidate["gate"],
            [predictors[name] for name in ("E1", "E2", "E3", "E4")],
        )
    features = residual_features(scaled, route, global_prediction, specialist)
    pair = load_pair(__import__("catboost"), CAT_DIR, "A10C")
    correction = pair.predict(features)
    prediction = np.ascontiguousarray(np.clip(
        np.clip(features[:, 116:118], -2, 2) + correction, -2, 2
    ), dtype=np.float32)
    if prediction.shape != (20000, 2) or prediction.dtype != np.float32:
        raise ValueError("invalid frozen reference prediction")
    return prediction, route


def _docker(package: Path, evidence: Path) -> dict:
    runner = r'''
import ctypes
import hashlib
import json
import sys
import time
import types
from types import SimpleNamespace as Point
import numpy as np

utils = types.ModuleType("utils")
utils.DataPoint = Point
sys.modules["utils"] = utils
from solution import PredictionModel

raw = np.load("/evidence/input.npy", allow_pickle=False)
expected = np.load("/evidence/expected.npy", allow_pickle=False)
model = PredictionModel()
model._lib.ac_route.argtypes = [ctypes.c_void_p]
model._lib.ac_route.restype = ctypes.c_int

def run(seq_ix):
    output = np.zeros((20000, 2), np.float32)
    started = time.perf_counter()
    for step, row in enumerate(raw):
        value = model.predict(Point(seq_ix=seq_ix, step_in_seq=step,
                                    need_prediction=step >= 99, state=row))
        if value is not None:
            output[step] = value
    return output, time.perf_counter() - started

first, first_seconds = run(101)
route = model._lib.ac_route(model._ctx)
second, second_seconds = run(202)
delta = np.abs(first[99:].astype(np.float64) - expected[99:].astype(np.float64))
result = {
    "status": "ok",
    "route": int(route),
    "first_seconds": first_seconds,
    "second_seconds": second_seconds,
    "per_row_us": second_seconds / 20000 * 1e6,
    "estimated_1970_seconds": second_seconds * 1970,
    "max_abs": float(delta.max()),
    "mean_abs": float(delta.mean()),
    "p99_abs": float(np.quantile(delta, 0.99)),
    "count_gt_1e_4": int(np.count_nonzero(delta > 1e-4)),
    "count_gt_1e_3": int(np.count_nonzero(delta > 1e-3)),
    "different_float32": int(np.count_nonzero(first[99:] != expected[99:])),
    "deterministic": bool(np.array_equal(first, second)),
    "prediction_sha256": hashlib.sha256(first[99:].tobytes()).hexdigest(),
}
model.close()
print(json.dumps(result))
'''
    command = [
        "docker", "run", "--rm", "--cpus", "1",
        "-v", f"{package}:/app:ro", "-v", f"{evidence}:/evidence:ro",
        "-w", "/app", "--entrypoint", "python3", IMAGE, "-c", runner,
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"Linux validation failed ({completed.returncode}):\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    return {**json.loads(completed.stdout.strip()), "image": IMAGE, "command": command}


def validate(submission: Path) -> dict:
    submission = submission.resolve()
    package = submission / "package"
    archive = submission / "submission_a10c_first.zip"
    manifest = submission / "manifest.json"
    if not (package.is_dir() and archive.is_file() and manifest.is_file()):
        raise FileNotFoundError("built A10C submission is incomplete")
    evidence = submission / "synthetic_validation"
    if evidence.exists():
        raise FileExistsError(f"refusing to overwrite validation evidence: {evidence}")
    evidence.mkdir()
    rng = np.random.default_rng(20261103)
    with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as scaler:
        raw = np.asarray(
            scaler["mean"] + scaler["scale"] * rng.normal(0.0, 1.25, size=(20000, 112)),
            dtype=np.float32,
        )
    expected, expected_route = _reference(raw)
    np.save(evidence / "input.npy", raw, allow_pickle=False)
    np.save(evidence / "expected.npy", expected, allow_pickle=False)
    linux = _docker(package, evidence)
    result = {
        "schema": "a10c_submission_synthetic_validation_v1",
        "status": "pass" if (
            linux["status"] == "ok"
            and linux["route"] == expected_route
            and linux["deterministic"]
            and linux["mean_abs"] <= 2e-6
            and linux["max_abs"] <= 2e-2
        ) else "fail",
        "scope": "synthetic only; no train/valid/test read and no quality claim",
        "seed": 20261103,
        "rows": 20000,
        "expected_route": expected_route,
        "input_sha256": _sha256_array(raw),
        "reference_prediction_sha256": _sha256_array(expected[99:]),
        "linux": linux,
    }
    result_path = evidence / "result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result["status"] != "pass":
        raise AssertionError(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    args = parser.parse_args()
    print(json.dumps(validate(args.submission), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
