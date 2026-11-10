"""Independent synthetic parity and paired one-CPU speed check for A14/A10C."""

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

from alpha_connectome.research_catboost_residual import load_pair as load_catboost_pair  # noqa: E402
from alpha_connectome.research_gru import NativeGRUPredictor, ResearchGRU  # noqa: E402
from alpha_connectome.research_lgb_residual import load_pair as load_lgb_pair  # noqa: E402
from alpha_connectome.research_residual import (  # noqa: E402
    linear_residual_features,
    residual_features,
)
from alpha_connectome.research_residual_ensemble import convex_prediction  # noqa: E402
from alpha_connectome.research_scale import routed_specialist_predictions  # noqa: E402
from alpha_connectome.research_scale_experiment import inspect_candidate  # noqa: E402


SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
A10C_DIR = ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C/attempt_003"
A10L_DIR = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L/attempt_001"
LIN_PATH = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz"
DEFAULT_A14 = ROOT / "artifacts/submissions/a14_blend_legacy_v1_20261104/package"
DEFAULT_A10C = ROOT / "artifacts/submissions/a10c_legacy_builder_v3_20261103_r2/package"
DEFAULT_OUTPUT = ROOT / "artifacts/submissions/a14_blend_legacy_v1_20261104/validation"
IMAGE = "alpha-ct20-h96x2-validation:20261027"
A10C_PLATFORM_SECONDS = 16 * 60 + 52


def _array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _reference(raw: np.ndarray) -> tuple[np.ndarray, int]:
    candidate = inspect_candidate()
    with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
        scaled = np.ascontiguousarray((raw - saved["mean"]) / saved["scale"], dtype=np.float32)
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
            raw,
            scaled,
            candidate["gate"],
            [predictors[name] for name in ("E1", "E2", "E3", "E4")],
        )
    features = residual_features(scaled, route, global_prediction, specialist)
    cat_pair = load_catboost_pair(__import__("catboost"), A10C_DIR, "A10C")
    lgb_pair = load_lgb_pair(__import__("lightgbm"), A10L_DIR, "A10L")
    prediction_c = np.ascontiguousarray(
        np.clip(np.clip(features[:, 116:118], -2, 2) + cat_pair.predict(features), -2, 2),
        dtype=np.float32,
    )
    prediction_l = np.ascontiguousarray(
        np.clip(np.clip(features[:, 116:118], -2, 2) + lgb_pair.predict(features), -2, 2),
        dtype=np.float32,
    )
    with np.load(LIN_PATH, allow_pickle=False) as saved:
        parameters = {name: saved[name].copy() for name in saved.files}
    _, prediction_lin = linear_residual_features(parameters, features)
    prediction = convex_prediction(
        [prediction_c, prediction_l, prediction_lin],
        ((0.0, 0.7, 0.3), (0.1, 0.6, 0.3)),
    )
    return np.ascontiguousarray(prediction), route


def _run_package(package: Path, evidence: Path, label: str) -> dict:
    runner = r'''
import hashlib,json,sys,time,types
from types import SimpleNamespace as Point
import numpy as np
utils=types.ModuleType("utils");utils.DataPoint=Point;sys.modules["utils"]=utils
sys.path.insert(0,"/package")
from solution import PredictionModel
raw=np.load("/evidence/input.npy",allow_pickle=False)
def run(model,seq):
    output=np.zeros((len(raw),2),np.float32); started=time.perf_counter()
    for step,row in enumerate(raw):
        value=model.predict(Point(seq_ix=seq,step_in_seq=step,need_prediction=step>=99,state=row))
        if value is not None: output[step]=value
    return output,time.perf_counter()-started
model=PredictionModel()
try:
    first,first_seconds=run(model,101)
    second,second_seconds=run(model,202)
finally:model.close()
np.save("/evidence/ACTUAL.npy",second,allow_pickle=False)
print(json.dumps({
  "first_seconds":first_seconds,"second_seconds":second_seconds,
  "deterministic":bool(np.array_equal(first,second)),
  "prediction_sha256":hashlib.sha256(second[99:].tobytes()).hexdigest(),
  "finite":bool(np.isfinite(second[99:]).all()),
  "clipped":bool(np.max(np.abs(second[99:]))<=2.0),
}))
'''.replace("ACTUAL", f"actual_{label}")
    command = [
        "docker", "run", "--rm", "--network", "none", "--cpus", "1", "--memory", "1g",
        "--mount", f"type=bind,source={package},target=/package,readonly",
        "--mount", f"type=bind,source={evidence},target=/evidence",
        "--entrypoint", "python3", IMAGE, "-c", runner,
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"{label} Linux run failed:\n{completed.stdout}\n{completed.stderr}")
    return {**json.loads(completed.stdout.strip()), "command": command, "image": IMAGE}


def validate(a14: Path, a10c: Path, output: Path) -> dict:
    a14, a10c, output = a14.resolve(), a10c.resolve(), output.resolve()
    if not a14.is_dir() or not a10c.is_dir():
        raise FileNotFoundError("A14 and A10C package directories are required")
    allowed_parent = (ROOT / "artifacts/submissions").resolve()
    if allowed_parent not in output.parents:
        raise ValueError("validation output must stay under artifacts/submissions")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite validation evidence: {output}")
    output.mkdir(parents=True)

    rng = np.random.default_rng(20261104)
    with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as scaler:
        raw = np.asarray(
            scaler["mean"] + scaler["scale"] * rng.normal(0.0, 1.25, size=(20_000, 112)),
            dtype=np.float32,
        )
    expected, route = _reference(raw)
    np.save(output / "input.npy", raw, allow_pickle=False)
    np.save(output / "expected.npy", expected, allow_pickle=False)
    a14_run = _run_package(a14, output, "a14")
    a10c_run = _run_package(a10c, output, "a10c")
    actual = np.load(output / "actual_a14.npy", allow_pickle=False)
    selected = slice(99, None)
    delta = np.abs(actual[selected].astype(np.float64) - expected[selected].astype(np.float64))
    speed_ratio = a14_run["second_seconds"] / a10c_run["second_seconds"]
    parity_pass = bool(delta.mean() <= 2e-6 and delta.max() <= 2e-2)
    contract_pass = bool(
        a14_run["deterministic"] and a10c_run["deterministic"]
        and a14_run["finite"] and a14_run["clipped"]
    )
    result = {
        "schema": "a14_submission_synthetic_validation_v1",
        "status": "passed" if parity_pass and contract_pass else "failed",
        "scope": "synthetic 20,000-row sequence; no targets, train, valid or test data read",
        "rows": 20_000,
        "seed": 20261104,
        "expected_route": route,
        "input_sha256": _array_sha(raw),
        "reference_prediction_sha256": _array_sha(expected[selected]),
        "parity": {
            "status": "passed" if parity_pass else "failed",
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "p99_abs": float(np.quantile(delta, 0.99)),
            "different_float32": int(np.count_nonzero(actual[selected] != expected[selected])),
            "count_gt_1e_4": int(np.count_nonzero(delta > 1e-4)),
            "count_gt_1e_3": int(np.count_nonzero(delta > 1e-3)),
        },
        "a14": a14_run,
        "a10c": a10c_run,
        "speed": {
            "a14_over_a10c_local_ratio": speed_ratio,
            "a14_local_estimated_1970_seconds": a14_run["second_seconds"] * 1970,
            "a10c_local_estimated_1970_seconds": a10c_run["second_seconds"] * 1970,
            "a10c_observed_platform_seconds": A10C_PLATFORM_SECONDS,
            "a14_ratio_projected_platform_seconds": A10C_PLATFORM_SECONDS * speed_ratio,
            "projection_is_not_platform_evidence": True,
        },
    }
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if result["status"] != "passed":
        raise AssertionError(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a14", type=Path, default=DEFAULT_A14)
    parser.add_argument("--a10c", type=Path, default=DEFAULT_A10C)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(validate(args.a14, args.a10c, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
