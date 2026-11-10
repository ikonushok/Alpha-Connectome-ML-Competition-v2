"""Streaming W1-R0/R1 fits on already scaled ResearchStore inputs.

The shared store owns feature expansion, Fit-only scaling and data provenance.
This module never reads Tune/Compare and does not implement a scorer. Launch a
fresh process with OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS=4;
the module CLI sets these before importing NumPy.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import time
import tomllib
from dataclasses import dataclass

_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
if __name__ == "__main__":
    for _variable in _THREAD_VARIABLES:
        os.environ[_variable] = "4"

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _ROOT / "configs" / "pilot_wave1.toml"
_CHUNK_ROWS = 4096
_RECIPES = {"X0": "W1-R0", "X1": "W1-R1"}
_ARTIFACTS = ("fit_manifest.json", "moments.npz", "weights.npz", "manifest.json")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _shared_binding(store, representation: str, config_sha: str, ids: list[int]) -> dict:
    """Bind the concrete common store when it exposes its frozen evidence."""
    protocol = getattr(store, "protocol", None)
    if protocol is None:
        return {"available": False, "owner": "caller-provided store"}
    if (protocol["status"] != "frozen" or protocol["run_permission"] is not True
            or protocol["source_recipe_sha256"] != config_sha
            or protocol["memberships"]["fit"] != ids):
        raise ValueError("shared frozen protocol disagrees with ridge recipe or Fit membership")
    root = Path(store.root)
    ready = json.loads((root / "ready.json").read_text(encoding="utf-8"))
    files = {name: _sha256(root / name) for name in (
        "protocol.json", "ready.json", f"scaler_{representation}.npz", "weight_mean.npy"
    )}
    if (ready["status"] != "ready"
            or files["protocol.json"] != ready["protocol_sha256"]
            or files[f"scaler_{representation}.npz"] != ready["scaler_sha256"][representation]
            or json.loads((root / "protocol.json").read_text(encoding="utf-8")) != protocol):
        raise ValueError("shared preprocessing evidence changed")
    return {"available": True, "directory": str(root), "files": files}


class WeightedMoments:
    """Unnormalized sufficient statistics, separately weighted for t0/t1.

    Memory is O(chunk_rows * features + features**2), never O(Fit rows).
    Inputs have already undergone the shared float32 scaler. Targets are cast
    before clipping; only the supplied scored mask participates in the fit.
    """

    def __init__(self, features: int) -> None:
        if features < 1:
            raise ValueError("features must be positive")
        self.features = features
        self.rows = 0
        self.input_rows = 0
        self.sum_w = np.zeros(2, dtype=np.float64)
        self.sum_wx = np.zeros((features, 2), dtype=np.float64)
        self.sum_wy = np.zeros(2, dtype=np.float64)
        self.sum_wxx = np.zeros((2, features, features), dtype=np.float64)
        self.sum_wxy = np.zeros((features, 2), dtype=np.float64)
        self.sum_wyy = np.zeros(2, dtype=np.float64)

    def update(self, x, targets, mask) -> None:
        x = np.asarray(x)
        y = np.asarray(targets, dtype=np.float32)
        mask = np.asarray(mask)
        if x.ndim != 2 or x.shape[1] != self.features or x.dtype != np.float32:
            raise ValueError("inputs must be scaled float32 with shape (rows, features)")
        if y.shape != (len(x), 2):
            raise ValueError("targets must have shape (rows, 2)")
        if mask.shape != (len(x),) or mask.dtype != np.bool_:
            raise ValueError("mask must be a matching one-dimensional boolean array")
        if not np.isfinite(x).all():
            raise ValueError("inputs contain NaN or Inf, including unscored rows")
        y = y[mask]
        if not np.isfinite(y).all():
            raise ValueError("scored targets contain NaN or Inf")
        self.input_rows += len(x)
        self.rows += len(y)
        if not len(y):
            return
        x = x[mask].astype(np.float64)
        y = np.clip(y, -2, 2).astype(np.float64)
        w = np.abs(y)
        self.sum_w += w.sum(axis=0)
        self.sum_wy += (w * y).sum(axis=0)
        self.sum_wyy += (w * y * y).sum(axis=0)
        self.sum_wx += x.T @ w
        self.sum_wxy += x.T @ (w * y)
        for target in range(2):
            self.sum_wxx[target] += x.T @ (x * w[:, target, None])

    def arrays(self) -> dict:
        return {
            "rows": np.asarray(self.rows, dtype=np.int64),
            "input_rows": np.asarray(self.input_rows, dtype=np.int64),
            "sum_w": self.sum_w,
            "sum_wx": self.sum_wx,
            "sum_wy": self.sum_wy,
            "sum_wxx": self.sum_wxx,
            "sum_wxy": self.sum_wxy,
            "sum_wyy": self.sum_wyy,
        }

    def solve(self, ridge_lambda: float) -> tuple[np.ndarray, np.ndarray]:
        """Minimize sum(w * error**2) / sum(w) + lambda * ||coef||**2.

        Intercept is unpenalized. No jitter, alternate solver, lambda adjustment
        or retry is performed when Cholesky fails.
        """
        if not np.isfinite(ridge_lambda) or ridge_lambda < 0:
            raise ValueError("ridge_lambda must be finite and nonnegative")
        if self.rows == 0 or np.any(self.sum_w <= 0):
            raise ValueError("each target must have positive total Fit weight")
        if any(not np.isfinite(array).all() for array in self.arrays().values()):
            raise ValueError("nonfinite accumulated moments")
        coefficients = np.empty((self.features, 2), dtype=np.float64)
        intercept = np.empty(2, dtype=np.float64)
        for target in range(2):
            weight = self.sum_w[target]
            mean_x = self.sum_wx[:, target] / weight
            mean_y = self.sum_wy[target] / weight
            gram = self.sum_wxx[target] - np.outer(
                self.sum_wx[:, target], mean_x
            )
            # Remove only round-off asymmetry; do not alter eigenvalues.
            gram = (gram + gram.T) * 0.5
            gram.flat[:: self.features + 1] += ridge_lambda * weight
            rhs = self.sum_wxy[:, target] - self.sum_wx[:, target] * mean_y
            lower = np.linalg.cholesky(gram)
            coefficients[:, target] = np.linalg.solve(
                lower.T, np.linalg.solve(lower, rhs)
            )
            intercept[target] = mean_y - mean_x @ coefficients[:, target]
        if not np.isfinite(coefficients).all() or not np.isfinite(intercept).all():
            raise ValueError("nonfinite ridge solution")
        return coefficients, intercept


@dataclass
class RidgeModel:
    representation: str
    coefficients: np.ndarray
    intercept: np.ndarray

    def __post_init__(self) -> None:
        if self.representation not in _RECIPES:
            raise ValueError("representation must be X0 or X1")
        if (self.coefficients.ndim != 2 or self.coefficients.shape[1] != 2
                or self.intercept.shape != (2,)):
            raise ValueError("invalid coefficient/intercept shapes")
        if self.coefficients.dtype != np.float32 or self.intercept.dtype != np.float32:
            raise ValueError("inference weights must be float32")
        if not np.isfinite(self.coefficients).all() or not np.isfinite(self.intercept).all():
            raise ValueError("inference weights contain NaN or Inf")

    @property
    def recipe_id(self) -> str:
        return _RECIPES[self.representation]

    def predict_sequence(self, x) -> np.ndarray:
        """Predict every row; shared evaluation casts/clips and applies its mask."""
        x = np.asarray(x)
        if (x.ndim != 2 or x.shape[1] != self.coefficients.shape[0]
                or x.dtype != np.float32):
            raise ValueError("prediction inputs must be scaled float32 (rows, features)")
        if not np.isfinite(x).all():
            raise ValueError("prediction inputs contain NaN or Inf")
        prediction = x @ self.coefficients + self.intercept
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite ridge predictions")
        return prediction


def fit_ridge(store, representation: str, output_dir) -> RidgeModel:
    """Consume store.iter_sequences('fit', representation) exactly once.

    The coordinator must bind source/scaler/protocol provenance before calling.
    This function additionally saves a pre-fit recipe/code/runtime snapshot,
    original sufficient moments, the double-precision solution and float32
    inference weights. Existing artifacts are never replaced.
    """
    if representation not in _RECIPES:
        raise ValueError("representation must be X0 or X1")
    if any(os.environ.get(name) != "4" for name in _THREAD_VARIABLES):
        raise RuntimeError("set OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=4 before importing NumPy")
    config_bytes = _CONFIG.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    recipe_id = _RECIPES[representation]
    recipe = config["recipes"][recipe_id]
    if (recipe["family"] != "ridge" or recipe["representation"] != representation
            or not recipe["fit_intercept"] or recipe["intercept_penalty"] != 0
            or recipe["outputs"] != 2 or not recipe["separate_coefficients_per_target"]
            or recipe["solver"] != "weighted centered normal equations, float64 Cholesky"
            or recipe["prediction_coefficients_dtype"] != "float32"
            or recipe["prediction_arithmetic"] != "float32"):
        raise ValueError("unsupported ridge recipe contract")
    features = config["features"][representation]["dimension"]
    ids = [int(value) for value in store.ids("fit")]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Fit membership must contain unique sequence IDs")
    expected_weight_mean = np.asarray(store.weight_mean, dtype=np.float32)
    if (expected_weight_mean.shape != (2,) or not np.isfinite(expected_weight_mean).all()
            or np.any(expected_weight_mean <= 0)):
        raise ValueError("shared Fit weight_mean must be finite and positive for both targets")
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    shared_binding = _shared_binding(store, representation, config_sha, ids)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in _ARTIFACTS):
        raise FileExistsError("ridge evidence already exists; use a new attempt directory")
    prefit = {
        "schema": "research_ridge_v1", "recipe_id": recipe_id,
        "representation": representation, "features": features, "recipe": recipe,
        "stage": getattr(store, "stage", "unspecified"),
        "fit_seq_ix": ids, "fit_membership_sha256": hashlib.sha256(_json_bytes(ids)).hexdigest(),
        "config_sha256": config_sha,
        "code_sha256": _sha256(Path(__file__)),
        "feature_contract_sha256": _sha256(Path(__file__).with_name("features.py")),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "numpy_build": np.show_config(mode="dicts"),
        "thread_environment": {name: os.environ[name] for name in _THREAD_VARIABLES},
        "thread_count_observed": False,
        "chunk_rows": _CHUNK_ROWS, "shared_fit_weight_mean": expected_weight_mean.tolist(),
        "shared_scaler_and_source_binding": shared_binding,
        "accumulator_dtype": "float64", "prediction_dtype": "float32",
    }
    _write_json(output_dir / "fit_manifest.json", prefit)
    start = time.perf_counter()
    cpu_start = time.process_time()
    moments = WeightedMoments(features)
    seen = []
    for seq_ix, x, y, mask in store.iter_sequences("fit", representation):
        position = len(seen)
        if position >= len(ids) or seq_ix != ids[position]:
            raise ValueError("store sequence order differs from ordered Fit membership")
        # Expand/scale all rows in the shared store before selecting training rows.
        if len(y) != len(x) or len(mask) != len(x):
            raise ValueError("sequence inputs, targets and mask have different lengths")
        for offset in range(0, len(x), _CHUNK_ROWS):
            end = offset + _CHUNK_ROWS
            moments.update(x[offset:end], y[offset:end], mask[offset:end])
        seen.append(int(seq_ix))
    if seen != ids:
        raise ValueError("store did not yield the complete ordered Fit membership")
    if moments.rows == 0 or not np.allclose(
        moments.sum_w / max(moments.rows, 1), expected_weight_mean, rtol=2e-7, atol=0
    ):
        raise ValueError("accumulated Fit weights disagree with shared store.weight_mean")
    # Keep the original moments even when a subsequent Cholesky solve fails.
    with (output_dir / "moments.npz").open("xb") as handle:
        np.savez(handle, **moments.arrays())
    coefficients64, intercept64 = moments.solve(float(recipe["ridge_lambda"]))
    model = RidgeModel(representation, coefficients64.astype(np.float32), intercept64.astype(np.float32))
    with (output_dir / "weights.npz").open("xb") as handle:
        np.savez(handle, coefficients=model.coefficients, intercept=model.intercept,
                 coefficients_float64=coefficients64, intercept_float64=intercept64)
    result = {
        "schema": "research_ridge_v1", "status": "complete",
        "recipe_id": recipe_id, "representation": representation, "features": features,
        "fit_sequences": len(seen), "fit_rows": moments.rows,
        "input_rows": moments.input_rows, "ridge_lambda": float(recipe["ridge_lambda"]),
        "fit_weight_sum": moments.sum_w.tolist(), "checkpoint": recipe["checkpoint"],
        "wall_seconds": time.perf_counter() - start, "process_cpu_seconds": time.process_time() - cpu_start,
        "files": {name: _sha256(output_dir / name) for name in _ARTIFACTS[:-1]},
    }
    _write_json(output_dir / "manifest.json", result)
    return model


def load_ridge(output_dir) -> RidgeModel:
    """Load a completed fit, checking saved evidence hashes and float32 weights."""
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "research_ridge_v1" or manifest.get("status") != "complete":
        raise ValueError("ridge fit is not complete or uses an unsupported schema")
    for name in _ARTIFACTS[:-1]:
        if _sha256(output_dir / name) != manifest["files"][name]:
            raise ValueError(f"ridge artifact checksum mismatch: {name}")
    with np.load(output_dir / "weights.npz", allow_pickle=False) as weights:
        model = RidgeModel(manifest["representation"], weights["coefficients"], weights["intercept"])
    if model.coefficients.shape != (manifest["features"], 2) or model.recipe_id != manifest["recipe_id"]:
        raise ValueError("ridge manifest and weights disagree")
    return model


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=tuple(_RECIPES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    from .research import ResearchStore

    model = fit_ridge(ResearchStore(stage="P1"), args.representation, args.output_dir)
    print(json.dumps({"recipe_id": model.recipe_id, "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
