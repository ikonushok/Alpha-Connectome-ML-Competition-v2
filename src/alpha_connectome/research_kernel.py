"""F10: fixed RFF RBF features plus a raw-X0 skip and weighted ridge readout.

SPEC is the recipe, fixed before any data access. This is an approximate
RBF-plus-linear kernel ridge experiment, not SVR or a Gaussian process.
ResearchStore owns all causal X1 history, sequence resets and Fit-only scaling.
This module consumes every X1 row and only opens the Fit role.

The coordinator must freeze a separate binding.json in output_dir before a
real fit. Its required fields are checked by _binding below; the W1 protocol
alone does not authorize this extension. No CLI or common-driver edits here.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from .research_ridge import WeightedMoments


SPEC = {
    "recipe_id": "F10-RFF256",
    "family": "approximate RBF plus raw-X0 linear kernel ridge",
    "representation": "X1",
    "input_features": 448,
    "raw_skip_features": 112,
    "random_features": 256,
    "readout_features": 368,
    "gamma": 1.0 / 448,
    "seed": 17,
    "rng": "numpy.random.Generator(PCG64(17))",
    "draw_order": "W=normal(0,sqrt(2*gamma),(448,256)); b=uniform(0,2*pi,256)",
    "random_map_dtype": "draw float64, then store float32",
    "feature_map": "concat(X1[:,:112], sqrt(2/256)*cos(X1@W+b))",
    "feature_arithmetic": "float32; no second scaler or learned projection",
    "ridge_lambda": 0.001,
    "objective_per_target": "sum(abs(y_clip)*(prediction-y_clip)^2)/sum(abs(y_clip)) + lambda*sum(coef^2)",
    "targets": "float32 then clip [-2,2], mask supplied by shared store",
    "outputs": 2,
    "separate_target_weights": True,
    "intercept_penalty": 0,
    "solver": "WeightedMoments, float64 centered normal equations and Cholesky",
    "prediction_dtype": "float32, unclipped; shared evaluator owns clipping",
    "chunk_rows": 4096,
    "cpu_threads": 4,
    "checkpoint": "single analytical solve; no Tune selection",
    "controls": ["W1-R1", "W1-LGB"],
    "selection": "no bandwidth, width, lambda or seed tuning",
    "context": "none beyond shared causal X1; all rows including warm-up",
}

_INPUT = 448
_RAW = 112
_RFF = 256
_READOUT = _RAW + _RFF
_CHUNK = 4096
_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
_ARTIFACTS = ("fit_manifest.json", "moments.npz", "weights.npz", "manifest.json")
_ROOT = Path(__file__).resolve().parents[2]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_hash(path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_json(path, value) -> None:
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def spec_sha256() -> str:
    """Canonical recipe hash for the coordinator's extension binding."""
    return _digest(SPEC)


def make_random_map() -> tuple[np.ndarray, np.ndarray]:
    """Draw once from a local fixed generator; never inspect data or global RNG."""
    rng = np.random.Generator(np.random.PCG64(17))
    frequencies = rng.normal(0.0, np.sqrt(2.0 / _INPUT), (_INPUT, _RFF))
    phases = rng.uniform(0.0, 2.0 * np.pi, _RFF)
    return frequencies.astype(np.float32), phases.astype(np.float32)


def _check_x(x) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != _INPUT or x.dtype != np.float32:
        raise ValueError("inputs must be shared scaled float32 with shape (rows, 448)")
    if not np.isfinite(x).all():
        raise ValueError("inputs contain NaN or Inf, including unscored rows")
    return x


def _features(x, frequencies, phases) -> np.ndarray:
    x = _check_x(x)
    angles = x @ frequencies
    angles += phases
    if not np.isfinite(angles).all():
        raise ValueError("nonfinite random projection")
    np.cos(angles, out=angles)
    angles *= np.float32(np.sqrt(2.0 / _RFF))
    return np.concatenate((x[:, :_RAW], angles), axis=1)


@dataclass
class KernelModel:
    frequencies: np.ndarray
    phases: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray

    def __post_init__(self) -> None:
        for name, shape in (("frequencies", (_INPUT, _RFF)), ("phases", (_RFF,)),
                            ("coefficients", (_READOUT, 2)), ("intercept", (2,))):
            array = getattr(self, name)
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"{name} must be float32 with shape {shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"nonfinite {name}")

    @property
    def recipe_id(self) -> str:
        return SPEC["recipe_id"]

    @property
    def representation(self) -> str:
        return "X1"

    def transform(self, x) -> np.ndarray:
        """Stateless readout features; caller bounds memory for this operation."""
        return _features(x, self.frequencies, self.phases)

    def predict_sequence(self, x, *, chunk_rows: int = _CHUNK) -> np.ndarray:
        """Predict every row of an already expanded/scaled sequence, without clip.

        Chunk size controls temporary memory only. BLAS rounding may differ
        slightly between chunk sizes; there is no recurrent model state.
        """
        x = _check_x(x)
        if not isinstance(chunk_rows, int) or isinstance(chunk_rows, bool) or chunk_rows < 1:
            raise ValueError("chunk_rows must be a positive integer")
        prediction = np.empty((len(x), 2), dtype=np.float32)
        for offset in range(0, len(x), chunk_rows):
            end = offset + chunk_rows
            prediction[offset:end] = self.transform(x[offset:end]) @ self.coefficients + self.intercept
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite kernel predictions")
        return prediction


def estimate_cost(sequences: int, rows_per_sequence: int = 20_000) -> dict:
    """Analytical upper bound with all rows scored; excludes store I/O/scaling.

    Counts multiply and add as two FLOPs. Cosines and small vector operations
    are reported separately/omitted; this is not a measured runtime or RSS.
    """
    for value in (sequences, rows_per_sequence):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("cost dimensions must be positive integers")
    rows = sequences * rows_per_sequence
    projection = rows * 2 * _INPUT * _RFF
    gram = rows * 4 * _READOUT**2  # independent weighted Gram for each target
    readout = rows * 4 * _READOUT
    return {
        "sequences": sequences, "rows": rows,
        "projection_float32_flops": projection,
        "fit_gram_float64_flops_upper_bound": gram,
        "fit_dominant_flops_upper_bound": projection + gram,
        "prediction_dominant_float32_flops": projection + readout,
        "cosine_evaluations": rows * _RFF,
        "inference_array_bytes": (_INPUT * _RFF + _RFF + _READOUT * 2 + 2) * 4,
        "moment_array_bytes": sum(v.nbytes for v in WeightedMoments(_READOUT).arrays().values()),
        "one_sequence_X1_bytes": rows_per_sequence * _INPUT * 4,
        "chunk_readout_float32_bytes": min(_CHUNK, rows_per_sequence) * _READOUT * 4,
        "memory_note": "also needs bounded float64 moment temporaries, store buffers and BLAS workspace",
        "excluded": "shared preprocessing/cache, disk I/O, vector ops, solve, process startup; no measured wall/RSS",
    }


def _binding(store, output_dir: Path, ids: list[int]) -> dict:
    """Reject an unbound real extension before reading Fit values or writing files."""
    protocol = getattr(store, "protocol", None)
    if protocol is None:
        if getattr(store, "stage", None) != "synthetic-contract-test":
            raise ValueError("real kernel fit requires a frozen shared protocol and extension binding")
        return {"synthetic_only": True}
    if (getattr(store, "stage", None) != "P1" or protocol.get("status") != "frozen"
            or protocol.get("run_permission") is not True
            or protocol.get("memberships", {}).get("fit") != ids):
        raise ValueError("shared frozen P1 protocol disagrees with Fit membership")
    root = Path(store.root)
    ready = json.loads((root / "ready.json").read_text(encoding="utf-8"))
    files = {name: _file_hash(root / name) for name in (
        "protocol.json", "ready.json", "scaler_X1.npz", "weight_mean.npy"
    )}
    if (ready.get("status") != "ready"
            or files["protocol.json"] != ready["protocol_sha256"]
            or files["scaler_X1.npz"] != ready["scaler_sha256"]["X1"]
            or json.loads((root / "protocol.json").read_text(encoding="utf-8")) != protocol
            or not np.array_equal(np.load(root / "weight_mean.npy", allow_pickle=False), store.weight_mean)
            or protocol["preprocessing_code_sha256"] != _file_hash(Path(__file__).with_name("research.py"))):
        raise ValueError("shared preprocessing evidence changed")
    code = {str(path.relative_to(_ROOT)).replace("\\", "/"): _file_hash(path) for path in (
        Path(__file__).resolve(), Path(__file__).with_name("research_ridge.py").resolve()
    )}
    expected = {
        "status": "frozen", "run_permission": True, "recipe_id": SPEC["recipe_id"],
        "spec_sha256": spec_sha256(), "protocol_sha256": files["protocol.json"],
        "scaler_sha256": {"X1": files["scaler_X1.npz"]},
        "fit_weight_mean_sha256": files["weight_mean.npy"], "code_sha256": code,
    }
    path = output_dir / "binding.json"
    if not path.is_file():
        raise ValueError("coordinator must freeze extension binding.json before kernel fit")
    binding = json.loads(path.read_text(encoding="utf-8"))
    if any(binding.get(key) != value for key, value in expected.items()):
        raise ValueError("kernel extension binding disagrees with recipe, code or shared evidence")
    return {"synthetic_only": False, "directory": str(root), "files": files,
            "extension": binding, "extension_sha256": _file_hash(path)}


def fit_kernel(store, output_dir) -> KernelModel:
    """Single Fit pass; independent weighted readouts using shared WeightedMoments.

    Launch with OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=4 before
    importing NumPy. A synthetic store must declare stage=synthetic-contract-test.
    Real stores need the coordinator's frozen binding.json; no Tune/Compare read.
    """
    if any(os.environ.get(name) != "4" for name in _THREADS):
        raise RuntimeError("set OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=4 before importing NumPy")
    ids = [int(value) for value in store.ids("fit")]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Fit membership must contain unique sequence IDs")
    expected_weight_mean = np.asarray(store.weight_mean, dtype=np.float32)
    if (expected_weight_mean.shape != (2,) or not np.isfinite(expected_weight_mean).all()
            or np.any(expected_weight_mean <= 0)):
        raise ValueError("shared Fit weight_mean must be finite and positive for both targets")
    output_dir = Path(output_dir)
    if any((output_dir / name).exists() for name in _ARTIFACTS):
        raise FileExistsError("kernel evidence already exists; use a new attempt directory")
    binding = _binding(store, output_dir, ids)
    frequencies, phases = make_random_map()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "fit_manifest.json", {
        "schema": "research_kernel_v1", "spec": SPEC, "spec_sha256": spec_sha256(),
        "stage": store.stage, "fit_seq_ix": ids, "fit_membership_sha256": _digest(ids),
        "code_sha256": _file_hash(__file__),
        "weighted_moments_code_sha256": _file_hash(Path(__file__).with_name("research_ridge.py")),
        "shared_binding": binding, "shared_fit_weight_mean": expected_weight_mean.tolist(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "numpy_build": np.show_config(mode="dicts"),
        "thread_environment": {name: os.environ[name] for name in _THREADS},
        "thread_count_observed": False,
    })
    start = time.perf_counter()
    cpu_start = time.process_time()
    moments = WeightedMoments(_READOUT)
    seen = []
    for seq_ix, x, y, mask in store.iter_sequences("fit", "X1"):
        if len(seen) >= len(ids) or seq_ix != ids[len(seen)]:
            raise ValueError("store sequence order differs from ordered Fit membership")
        x = _check_x(x)
        if len(y) != len(x) or len(mask) != len(x):
            raise ValueError("sequence inputs, targets and mask have different lengths")
        for offset in range(0, len(x), _CHUNK):
            end = offset + _CHUNK
            # Transform every row, including warm-up and masked rows.
            moments.update(_features(x[offset:end], frequencies, phases), y[offset:end], mask[offset:end])
        seen.append(int(seq_ix))
    if seen != ids:
        raise ValueError("store did not yield the complete ordered Fit membership")
    if moments.rows == 0 or not np.allclose(
        moments.sum_w / max(moments.rows, 1), expected_weight_mean, rtol=2e-7, atol=0
    ):
        raise ValueError("accumulated Fit weights disagree with shared store.weight_mean")
    with (output_dir / "moments.npz").open("xb") as handle:
        np.savez(handle, **moments.arrays())
    coefficients64, intercept64 = moments.solve(0.001)
    model = KernelModel(frequencies, phases, coefficients64.astype(np.float32), intercept64.astype(np.float32))
    with (output_dir / "weights.npz").open("xb") as handle:
        np.savez(handle, frequencies=frequencies, phases=phases,
                 coefficients=model.coefficients, intercept=model.intercept,
                 coefficients_float64=coefficients64, intercept_float64=intercept64)
    _write_json(output_dir / "manifest.json", {
        "schema": "research_kernel_v1", "status": "complete", "recipe_id": model.recipe_id,
        "spec_sha256": spec_sha256(), "fit_sequences": len(seen), "fit_rows": moments.rows,
        "input_rows": moments.input_rows, "fit_weight_sum": moments.sum_w.tolist(),
        "wall_seconds": time.perf_counter() - start, "process_cpu_seconds": time.process_time() - cpu_start,
        "files": {name: _file_hash(output_dir / name) for name in _ARTIFACTS[:-1]},
    })
    return model


def load_kernel(output_dir) -> KernelModel:
    """Check artifact hashes, the fixed recipe and saved float32 map/readout."""
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != "research_kernel_v1" or manifest.get("status") != "complete"
            or manifest.get("recipe_id") != SPEC["recipe_id"]
            or manifest.get("spec_sha256") != spec_sha256()):
        raise ValueError("kernel fit is incomplete or uses a different recipe")
    for name in _ARTIFACTS[:-1]:
        if _file_hash(output_dir / name) != manifest["files"][name]:
            raise ValueError(f"kernel artifact checksum mismatch: {name}")
    prefit = json.loads((output_dir / "fit_manifest.json").read_text(encoding="utf-8"))
    if prefit["spec"] != SPEC or prefit["spec_sha256"] != spec_sha256():
        raise ValueError("kernel pre-fit recipe disagrees with manifest")
    with np.load(output_dir / "weights.npz", allow_pickle=False) as weights:
        model = KernelModel(weights["frequencies"], weights["phases"], weights["coefficients"], weights["intercept"])
    expected_w, expected_b = make_random_map()
    if not np.array_equal(model.frequencies, expected_w) or not np.array_equal(model.phases, expected_b):
        raise ValueError("saved random map disagrees with the fixed seed recipe")
    return model
