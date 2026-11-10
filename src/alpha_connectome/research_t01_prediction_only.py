"""T01 prediction-only replay for frozen MG14 and A16.

This module deliberately has no scoring or fitting entry point.  Dataset reads
request only service columns plus the canonical 112 features; target columns
are never requested.  MG14 is replayed with its retained Linux package, while
A16 is reconstructed from the already frozen v2 artifacts.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Iterable, Mapping

# Set process-wide limits before NumPy or any model runtime is imported.
for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS",
):
    os.environ[_thread_variable] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

from .features import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/runs/research_v2/T01/prediction_only_20261106"
CANDIDATE = ROOT / "artifacts/runs/research_v2/T01/candidate_freeze_20261106"
MEMBERSHIPS = CANDIDATE / "memberships.candidate.json"
CANDIDATE_MANIFEST = CANDIDATE / "manifest.json"
AUTHORIZATION = OUTPUT / "authorization.json"
MG14_RUNTIME = OUTPUT / "mg14_container_runtime.json"
FREEZE = OUTPUT / "protocol.freeze.r2.json"
PREFLIGHT = OUTPUT / "preflight.r2.json"
PARITY = OUTPUT / "a16_u512_sample_parity.r2.json"
LEDGER = OUTPUT / "ledger.jsonl"

LEGACY_PACKAGE = Path(
    r"C:\Users\Ilya\PycharmProjects\Alpha-Connectome-ML-Competition"
    r"\artifacts\runs\submission22_MG14_20261025\final\package"
)
SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99
MAX_CPU_THREADS = 2
MAX_RAM_BYTES = 4 * 2**30
PARITY_POSITIONS = (0, 127, 255, 511)
EXPECTED_CANDIDATE_SHA = "2b09492e38c4662f625d231782b830e2b2d729cc0f6612b01b12258d9fabe696"
EXPECTED_BINDING_SHA = "c2cee9c12e183c5f47ffa3dba345bebcb85f398ce8262da1ef191f81ec5b8d9b"
EXPECTED_MEMBERSHIP_SHA = {
    "selection": "8ee2e4fd93d3b040af576ccc78fc4f142f59d4af4bd71eb1757944a281355c08",
    "evaluation": "7e04465336a2b332757d775536b61af51fe043fa2844ba60e27373f469d3a2a7",
}
EXPECTED_COUNTS = {"selection": 122, "evaluation": 146}

A14_SAVED = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/predictions.npy"
A11_SAVED = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-LIN/predictions.npy"
A16_SAVED = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/predictions.npy"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
SOURCE_INDEX = ROOT / "artifacts/runs/research_20261101/source_index.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
        allow_nan=False,
    ).encode()).hexdigest()


def _file_hash(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(array)).hexdigest()


def _write_json_atomic(path: Path | str, value: Mapping) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, target)


def _append_ledger(event: str, **details) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous, index = "0" * 64, 0
    if LEDGER.exists():
        for expected, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines()):
            record = json.loads(line)
            digest = record.pop("sha256")
            if (record.get("index") != expected or record.get("previous_sha256") != previous
                    or _canonical_hash(record) != digest):
                raise ValueError("T01 ledger hash chain changed")
            previous, index = digest, expected + 1
    record = {
        "index": index,
        "previous_sha256": previous,
        "created_utc": _now(),
        "event": event,
        **details,
    }
    record["sha256"] = _canonical_hash(record)
    with LEDGER.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def feature_columns() -> tuple[str, ...]:
    """The only columns admitted by the prediction-only reader."""
    return ("seq_ix", "step_in_seq", "need_prediction", *FEATURE_NAMES)


def verify_authorization() -> tuple[dict, dict]:
    if _file_hash(CANDIDATE_MANIFEST) != EXPECTED_CANDIDATE_SHA:
        raise PermissionError("accepted T01 candidate manifest changed")
    manifest = _read_json(CANDIDATE_MANIFEST)
    for name, digest in manifest.get("files_sha256", {}).items():
        if _file_hash(CANDIDATE / name) != digest:
            raise ValueError(f"candidate artifact changed: {name}")
    memberships = _read_json(MEMBERSHIPS)
    authorization = _read_json(AUTHORIZATION)
    permission = authorization.get("permission", {})
    required_true = {
        "implement_prediction_only_adapter", "read_bound_legacy_and_v2_artifacts",
        "read_bound_feature_rows", "generate_aligned_predictions",
        "saved_u512_prediction_parity_read_only",
    }
    required_false = {
        "open_target_columns", "fit", "score", "submission",
        "u512_generation_or_scoring",
    }
    if (authorization.get("schema") != "research_v2_t01_prediction_authorization_v1"
            or authorization.get("status") != "authorized"
            or authorization.get("accepted_candidate_manifest_sha256") != EXPECTED_CANDIDATE_SHA
            or authorization.get("accepted_membership_binding_sha256") != EXPECTED_BINDING_SHA
            or any(permission.get(name) is not True for name in required_true)
            or any(permission.get(name) is not False for name in required_false)
            or memberships.get("membership_binding_sha256") != EXPECTED_BINDING_SHA):
        raise PermissionError("prediction-only authorization differs from accepted binding")
    for role, count in EXPECTED_COUNTS.items():
        value = memberships.get(role, {})
        ids, groups = value.get("ordered_seq_ix", []), value.get("ordered_row_groups", [])
        if (value.get("sequence_count") != count or len(ids) != count or len(groups) != count
                or len(set(ids)) != count or len(set(groups)) != count
                or value.get("membership_sha256") != EXPECTED_MEMBERSHIP_SHA[role]
                or _canonical_hash(ids) != EXPECTED_MEMBERSHIP_SHA[role]
                or value.get("processed_rows") != count * SEQUENCE_LENGTH
                or value.get("scored_rows") != count * (SEQUENCE_LENGTH - WARMUP_STEPS)):
            raise ValueError(f"frozen {role} membership changed")
    if set(memberships["selection"]["ordered_seq_ix"]) & set(
            memberships["evaluation"]["ordered_seq_ix"]):
        raise ValueError("selection/evaluation overlap")
    return memberships, authorization


def bind_mg14_runtime(*, image_name: str, image_id: str, python_version: str,
                      numpy_version: str, pyarrow_version: str,
                      platform_string: str, machine: str) -> dict:
    """Freeze the exact local Linux image before any MG14 prediction replay."""
    if (not image_name or not image_id.startswith("sha256:") or len(image_id) != 71
            or not all((python_version, numpy_version, pyarrow_version,
                        platform_string, machine))):
        raise ValueError("incomplete MG14 container runtime identity")
    record = {
        "schema": "research_v2_t01_mg14_container_runtime_v1",
        "status": "frozen_before_generation",
        "created_utc": _now(),
        "image_name": image_name,
        "image_id": image_id,
        "python": python_version,
        "numpy": numpy_version,
        "pyarrow": pyarrow_version,
        "platform": platform_string,
        "machine": machine,
        "execution": {"network": "none", "read_only_root": True,
                      "logical_cpus": MAX_CPU_THREADS, "ram_bytes": MAX_RAM_BYTES,
                      "gpu": False},
        "supersedes_unbound_environment_freeze": "protocol.freeze.json",
    }
    if MG14_RUNTIME.exists():
        existing = _read_json(MG14_RUNTIME)
        comparable = {key: value for key, value in existing.items() if key != "created_utc"}
        expected = {key: value for key, value in record.items() if key != "created_utc"}
        if comparable != expected:
            raise ValueError("MG14 container runtime was already bound differently")
        return existing
    _write_json_atomic(MG14_RUNTIME, record)
    _append_ledger("mg14_container_runtime_frozen", image_id=image_id,
                   runtime_sha256=_file_hash(MG14_RUNTIME))
    return record


def verify_mg14_runtime() -> dict:
    record = _read_json(MG14_RUNTIME)
    if (record.get("schema") != "research_v2_t01_mg14_container_runtime_v1"
            or record.get("status") != "frozen_before_generation"
            or record.get("execution") != {"network": "none", "read_only_root": True,
                                            "logical_cpus": MAX_CPU_THREADS,
                                            "ram_bytes": MAX_RAM_BYTES, "gpu": False}):
        raise ValueError("invalid frozen MG14 container runtime")
    if os.name != "nt":
        if os.environ.get("T01_CONTAINER_IMAGE_ID") != record["image_id"]:
            raise PermissionError("running MG14 image differs from exact frozen image ID")
        observed = {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "pyarrow": importlib.metadata.version("pyarrow"),
            "platform": platform.platform(),
            "machine": platform.machine(),
        }
        if any(record.get(name) != value for name, value in observed.items()):
            raise ValueError("MG14 container runtime versions differ from freeze")
    return record


class FeatureOnlyReader:
    """Read exact row groups without ever requesting target columns."""

    def __init__(self, memberships: Mapping, data_path: Path | str | None = None):
        # Lazy import preserves the proven LightGBM-before-Torch Windows order in
        # A16 processes and keeps the Linux MG14 worker minimal.
        import pyarrow.parquet as pq
        from .data import footer_sha256, validate_schema
        from .paths import load_data_paths

        self.memberships = memberships
        self.path = Path(data_path).resolve() if data_path else load_data_paths().train.resolve()
        expected = memberships["dataset"]
        self.stat = self.path.stat()
        if (self.stat.st_size != expected["bytes"]
                or footer_sha256(self.path) != expected["footer_sha256"]):
            raise ValueError("train.parquet identity differs from T01 freeze")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        if (self.parquet.num_row_groups != expected["row_groups"]
                or self.parquet.metadata.num_rows != expected["rows"]):
            raise ValueError("train.parquet dimensions differ from T01 freeze")
        self._columns = feature_columns()
        if len(self._columns) != 3 + len(FEATURE_NAMES):
            raise AssertionError("feature-only column inventory changed")

    def read_exact(self, row_group: int, seq_ix: int) -> tuple[np.ndarray, np.ndarray]:
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("train.parquet changed during prediction replay")
        table = self.parquet.read_row_group(
            int(row_group), columns=list(self._columns), use_threads=False,
        )
        seq = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        need = table["need_prediction"].to_numpy()
        if (len(table) != SEQUENCE_LENGTH or np.any(seq != int(seq_ix))
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype))
                or need.dtype != np.bool_
                or not np.array_equal(need, steps >= WARMUP_STEPS)):
            raise ValueError(f"row group {row_group}: key/order/mask changed")
        raw = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]),
            dtype=np.float32,
        )
        if raw.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)) or not np.isfinite(raw).all():
            raise ValueError(f"row group {row_group}: invalid feature matrix")
        return raw, np.ascontiguousarray(need, dtype=np.bool_)

    def read_role(self, role: str, position: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        value = self.memberships[role]
        if not 0 <= position < value["sequence_count"]:
            raise IndexError(position)
        seq_ix = int(value["ordered_seq_ix"][position])
        row_group = int(value["ordered_row_groups"][position])
        raw, need = self.read_exact(row_group, seq_ix)
        return seq_ix, row_group, raw, need

    def close(self) -> None:
        self.parquet.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def predict_mg14_sequence(model, raw: np.ndarray, seq_ix: int,
                          need_prediction: np.ndarray) -> np.ndarray:
    values = np.asarray(raw)
    need = np.asarray(need_prediction)
    if (values.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES))
            or values.dtype != np.float32 or not np.isfinite(values).all()
            or need.shape != (SEQUENCE_LENGTH,) or need.dtype != np.bool_):
        raise ValueError("invalid complete MG14 feature sequence")

    @dataclass(slots=True)
    class Point:
        state: np.ndarray
        seq_ix: int
        need_prediction: bool

    result = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
    for row in range(SEQUENCE_LENGTH):
        prediction = model.predict(Point(values[row], int(seq_ix), bool(need[row])))
        if prediction is None:
            if need[row]:
                raise ValueError("MG14 omitted a scored-row prediction")
            continue
        if not need[row]:
            raise ValueError("MG14 returned a warmup prediction")
        prediction = np.asarray(prediction)
        if prediction.shape != (2,) or prediction.dtype != np.float32 \
                or not np.isfinite(prediction).all():
            raise ValueError("MG14 returned an invalid prediction")
        result[row] = prediction
    return result


def _load_legacy_model(package: Path | str):
    directory = Path(package).resolve()
    solution = directory / "solution.py"
    if not solution.is_file() or not (directory / "BUILD.json").is_file():
        raise FileNotFoundError("retained MG14 package is incomplete")
    module_name = "_t01_retained_mg14_solution"
    spec = importlib.util.spec_from_file_location(module_name, solution)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load retained MG14 solution")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.PredictionModel()


class A16Predictor:
    """Exact frozen arbitrary-cohort A16 replay; no fitting or scoring."""

    def __init__(self):
        # This order is required by the proven Windows DLL environment.
        import lightgbm as lgb
        import torch
        torch.set_num_threads(MAX_CPU_THREADS)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        import catboost as cb

        from . import research_catboost_residual as cat
        from . import research_lgb_residual as lgb_res
        from . import research_lgb_specialists as lgb_specialists
        from .research_residual_ensemble import _completed_attempt
        from .research_shared import _load_linear
        from .research_x1_specialists import (
            load_scale_gate, load_shared_x1_scaler, load_x0_scaler,
        )

        self.stack = ExitStack()
        try:
            from .research_scale_compare import _load_scale_predictors
            self.scale_predictors = _load_scale_predictors(self.stack)
            scaler_path = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/scaler.npz"
            with np.load(scaler_path, allow_pickle=False) as saved:
                self.x0_scaler = (saved["mean"].copy(), saved["scale"].copy())
            self.gate = load_scale_gate()
            self.cat_pair = cat.load_pair(
                cb,
                _completed_attempt(ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C"),
                "A10C",
            )
            self.lgb_pair = lgb_res.load_pair(
                lgb,
                _completed_attempt(ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L"),
                "A10L",
            )
            self.a14_linear = _load_linear(
                ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz"
            )
            leaders = _read_json(
                ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/meta_selection/leaders.json"
            )
            raw_leaders = [entry for entry in leaders["leaders"] if entry["family"] == "BLEND-RAW"]
            if len(raw_leaders) != 1:
                raise ValueError("frozen A14 BLEND-RAW leader missing")
            self.a14_weights = np.asarray(raw_leaders[0]["coefficients"]["weights"], np.float32)
            expected_a14 = np.asarray([[0, .7, .3], [.1, .6, .3]], np.float32)
            if not np.array_equal(self.a14_weights, expected_a14):
                raise ValueError("A14 BLEND-RAW weights changed")

            a09 = ROOT / "artifacts/runs/x1_a09_a09s_20261103"
            a11 = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103"
            self.x1_scaler, _, _ = load_shared_x1_scaler(a09 / "shared_scaler", recipe="A09S")
            x0_check = load_x0_scaler()
            if not all(np.array_equal(left, right) for left, right in zip(self.x0_scaler, x0_check)):
                raise ValueError("A14/A11 X0 scaler mismatch")
            specialist_pairs = [
                lgb_specialists.load_pair(lgb, a11 / "A11L/base" / name)
                for name in ("E1", "E2", "E3", "E4")
            ]
            self.a11_fast = []
            for pair in specialist_pairs:
                predictor, _ = lgb_specialists.native_fast_pair(pair)
                self.stack.callback(predictor.close)
                self.a11_fast.append(predictor)
            self.a11_global = lgb_specialists._load_a09s_global()
            self.stack.callback(self.a11_global.close)
            _, self.a11_linear = lgb_specialists._load_final_predictors(
                self.stack, recipe="A11L", variant="full",
            )
            selection = _read_json(
                ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/meta/selection.json"
            )
            self.a16_weights = np.asarray(selection["final_weights"], np.float32)
            expected_a16 = np.asarray([0.5400000214576721, 0.47999998927116394], np.float32)
            if not np.array_equal(self.a16_weights, expected_a16):
                raise ValueError("A16 final weights changed")
        except BaseException:
            self.stack.close()
            raise

    def predict_components(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from .research import expanded_features
        from .research_a16_pair_blend import pair_prediction
        from .research_residual import predict_linear_residual, residual_features
        from .research_residual_ensemble import alpha_prediction, convex_prediction
        from .research_scale import routed_specialist_predictions

        values = np.asarray(raw)
        if (values.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES))
                or values.dtype != np.float32 or not np.isfinite(values).all()):
            raise ValueError("A16 requires one finite float32 complete sequence")
        scaled = np.ascontiguousarray(
            (values - self.x0_scaler[0]) / self.x0_scaler[1], dtype=np.float32,
        )
        global_prediction = np.asarray(self.scale_predictors["G"](scaled), dtype=np.float32)
        route, specialist = routed_specialist_predictions(
            values, scaled, self.gate,
            [self.scale_predictors[name] for name in ("E1", "E2", "E3", "E4")],
        )
        a14_features = residual_features(scaled, route, global_prediction, specialist)
        base = np.ascontiguousarray(np.clip(a14_features[:, 116:118], -2, 2), dtype=np.float32)
        raw_c = alpha_prediction(base, self.cat_pair.predict(a14_features, num_threads=2), [1, 1])
        raw_l = alpha_prediction(base, self.lgb_pair.predict(a14_features, num_threads=2), [1, 1])
        linear = predict_linear_residual(self.a14_linear, a14_features)
        a14 = convex_prediction([raw_c, raw_l, linear], self.a14_weights)

        x1 = np.ascontiguousarray(
            (expanded_features(values, "X1") - self.x1_scaler[0]) / self.x1_scaler[1],
            dtype=np.float32,
        )
        a11_global = np.asarray(self.a11_global(x1), dtype=np.float32)
        a11_route = int(self.gate.route(values))
        selected = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
        selected[WARMUP_STEPS:] = np.stack([
            self.a11_fast[a11_route].predict_row(row) for row in x1[WARMUP_STEPS:]
        ])
        a11_features = residual_features(scaled, a11_route, a11_global, selected)
        a11 = predict_linear_residual(self.a11_linear, a11_features)
        a16 = pair_prediction(a14, a11, self.a16_weights)
        for name, prediction in (("A14", a14), ("A11L-LIN", a11), ("A16", a16)):
            if (prediction.shape != (SEQUENCE_LENGTH, 2) or prediction.dtype != np.float32
                    or not np.isfinite(prediction).all()):
                raise ValueError(f"invalid {name} prediction")
        return a14, a11, a16

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return self.predict_components(raw)[2]

    def close(self) -> None:
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _set_windows_affinity(count: int = MAX_CPU_THREADS) -> int | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                              ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    handle = kernel.GetCurrentProcess()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    bits = [1 << index for index in range(ctypes.sizeof(ctypes.c_size_t) * 8)
            if process.value & (1 << index)]
    if len(bits) < count:
        raise RuntimeError("fewer than two admitted logical CPUs")
    mask = sum(bits[:count])
    if not kernel.SetProcessAffinityMask(handle, mask):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(mask)


class ResourceMonitor:
    """Enforce the accepted 2-logical-CPU/4-GiB/no-GPU execution scope."""

    def __init__(self):
        self.affinity_mask = _set_windows_affinity()
        self.job = None
        if os.name == "nt":
            from .research_parallel import _WindowsJob
            self.job = _WindowsJob(MAX_RAM_BYTES)
        else:
            limits = self._cgroup_limits()
            memory_max = limits.get("memory_max_bytes")
            cpu_max = limits.get("cpu_max_logical")
            if memory_max is None or memory_max > MAX_RAM_BYTES:
                raise RuntimeError("Linux worker lacks the frozen 4-GiB cgroup cap")
            if cpu_max is None or cpu_max > MAX_CPU_THREADS + 1e-9:
                raise RuntimeError("Linux worker lacks the frozen two-CPU cgroup cap")

    @staticmethod
    def _cgroup_limits() -> dict:
        root = Path("/sys/fs/cgroup")
        result = {}
        memory = root / "memory.max"
        cpu = root / "cpu.max"
        if memory.is_file():
            value = memory.read_text().strip()
            result["memory_max_bytes"] = None if value == "max" else int(value)
        if cpu.is_file():
            quota, period = cpu.read_text().split()
            result["cpu_max_logical"] = None if quota == "max" else int(quota) / int(period)
        return result

    def sample(self) -> dict:
        if self.job is not None:
            usage = self.job.usage()
            peak = int(usage["peak_ram_bytes"])
        else:
            import resource
            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            usage = {"peak_ram_bytes": peak, "active_processes": 1}
        if peak > MAX_RAM_BYTES:
            raise MemoryError("T01 process exceeded 4 GiB")
        return {
            **usage,
            "max_cpu_threads": MAX_CPU_THREADS,
            "max_ram_bytes": MAX_RAM_BYTES,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "windows_affinity_mask": self.affinity_mask,
            "cgroup": self._cgroup_limits() if os.name != "nt" else None,
            "free_disk_bytes": shutil.disk_usage(OUTPUT).free,
        }


class PredictionWriter:
    def __init__(self, memberships: Mapping, role: str, model: str):
        if role not in EXPECTED_COUNTS or model not in ("MG14", "A16"):
            raise ValueError("unknown T01 prediction identity")
        self.role, self.model = role, model
        self.membership = memberships[role]
        self.shape = (self.membership["sequence_count"], SEQUENCE_LENGTH, 2)
        self.directory = OUTPUT / "predictions" / role
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / f"{model}.npy"
        self.progress_path = self.directory / f"{model}.progress.json"
        self.complete_path = self.directory / f"{model}.complete.json"
        if self.complete_path.exists():
            complete = _read_json(self.complete_path)
            if (complete.get("membership_sha256") != self.membership["membership_sha256"]
                    or complete.get("predictions_sha256") != _file_hash(self.path)):
                raise ValueError(f"completed {role}/{model} binding changed")
            self.mapping = None
            self.next_position = self.shape[0]
            self.digests = complete["sequence_prediction_sha256"]
            return
        if self.progress_path.exists():
            progress = _read_json(self.progress_path)
            self.mapping = np.load(self.path, mmap_mode="r+", allow_pickle=False)
            self.digests = list(progress.get("sequence_prediction_sha256", []))
            self.next_position = int(progress.get("next_position", -1))
            if (progress.get("role") != role or progress.get("model") != model
                    or progress.get("membership_sha256") != self.membership["membership_sha256"]
                    or self.mapping.shape != self.shape or self.mapping.dtype != np.float32
                    or self.next_position != len(self.digests)
                    or not 0 <= self.next_position <= self.shape[0]):
                raise ValueError(f"invalid {role}/{model} resume state")
            for position, digest in enumerate(self.digests):
                if _array_hash(self.mapping[position]) != digest:
                    raise ValueError(f"changed {role}/{model} completed prefix")
        else:
            if self.path.exists():
                raise FileExistsError(f"unbound partial prediction file: {self.path}")
            self.mapping = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=np.float32, shape=self.shape,
            )
            self.digests, self.next_position = [], 0
            self._save_progress()

    def _save_progress(self) -> None:
        _write_json_atomic(self.progress_path, {
            "schema": "research_v2_t01_prediction_progress_v1",
            "role": self.role,
            "model": self.model,
            "membership_sha256": self.membership["membership_sha256"],
            "next_position": self.next_position,
            "last_seq_ix": (self.membership["ordered_seq_ix"][self.next_position - 1]
                            if self.next_position else None),
            "sequence_prediction_sha256": self.digests,
            "updated_utc": _now(),
        })

    def write(self, position: int, prediction: np.ndarray) -> None:
        if self.mapping is None or position != self.next_position:
            raise ValueError("prediction write is not the exact next frozen position")
        value = np.asarray(prediction)
        if (value.shape != (SEQUENCE_LENGTH, 2) or value.dtype != np.float32
                or not np.isfinite(value).all()):
            raise ValueError("invalid aligned prediction array")
        self.mapping[position] = value
        self.mapping.flush()
        self.digests.append(_array_hash(self.mapping[position]))
        self.next_position += 1
        self._save_progress()

    def complete(self, resources: Mapping) -> dict:
        if self.next_position != self.shape[0]:
            raise ValueError("cannot seal incomplete prediction array")
        if self.mapping is not None:
            self.mapping.flush()
            mmap = getattr(self.mapping, "_mmap", None)
            if mmap is not None:
                mmap.close()
            self.mapping = None
        record = {
            "schema": "research_v2_t01_prediction_complete_v1",
            "status": "complete",
            "role": self.role,
            "model": self.model,
            "membership_sha256": self.membership["membership_sha256"],
            "sequence_count": self.shape[0],
            "processed_rows": self.shape[0] * SEQUENCE_LENGTH,
            "shape": list(self.shape),
            "dtype": "float32",
            "predictions": self.path.relative_to(ROOT).as_posix(),
            "predictions_sha256": _file_hash(self.path),
            "sequence_prediction_sha256": self.digests,
            "feature_columns": list(feature_columns()),
            "target_columns_read": False,
            "fit": False,
            "score": False,
            "resources": dict(resources),
            "created_utc": _now(),
        }
        _write_json_atomic(self.complete_path, record)
        return record


def _prediction_roles(role: str) -> tuple[str, ...]:
    if role == "all":
        return ("selection", "evaluation")
    if role not in EXPECTED_COUNTS:
        raise ValueError("role must be selection, evaluation, or all")
    return (role,)


def _verify_execution_ready(*, legacy_package: Path | str | None = None) -> tuple[dict, dict]:
    memberships, authorization = verify_authorization()
    verify_freeze(legacy_package=legacy_package)
    preflight = _read_json(PREFLIGHT)
    if (preflight.get("status") != "PASS"
            or preflight.get("freeze_sha256") != _file_hash(FREEZE)
            or preflight.get("membership_binding_sha256") != EXPECTED_BINDING_SHA
            or preflight.get("target_columns_read") is not False):
        raise PermissionError("exact prediction-only preflight is not PASS")
    return memberships, authorization


def generate_mg14(role: str, *, data_path: Path | str | None = None,
                  legacy_package: Path | str = LEGACY_PACKAGE) -> dict:
    memberships, _ = _verify_execution_ready(legacy_package=legacy_package)
    runtime = verify_mg14_runtime()
    monitor = ResourceMonitor()
    _append_ledger("mg14_generation_started", roles=list(_prediction_roles(role)),
                   resources=monitor.sample(), platform=platform.platform(),
                   image_id=runtime["image_id"])
    model = _load_legacy_model(legacy_package)
    results = {}
    try:
        with FeatureOnlyReader(memberships, data_path) as reader:
            for current_role in _prediction_roles(role):
                writer = PredictionWriter(memberships, current_role, "MG14")
                for position in range(writer.next_position, EXPECTED_COUNTS[current_role]):
                    seq_ix, _, raw, need = reader.read_role(current_role, position)
                    writer.write(position, predict_mg14_sequence(model, raw, seq_ix, need))
                    if (position + 1) % 8 == 0 or position + 1 == EXPECTED_COUNTS[current_role]:
                        _append_ledger("mg14_progress", role=current_role,
                                       next_position=position + 1, resources=monitor.sample())
                results[current_role] = writer.complete(monitor.sample())
    finally:
        model.close()
    _append_ledger("mg14_generation_completed", roles=list(results),
                   prediction_sha256={key: value["predictions_sha256"] for key, value in results.items()},
                   resources=monitor.sample())
    return results


def generate_a16(role: str, *, data_path: Path | str | None = None) -> dict:
    memberships, _ = _verify_execution_ready()
    monitor = ResourceMonitor()
    _append_ledger("a16_generation_started", roles=list(_prediction_roles(role)),
                   resources=monitor.sample(), platform=platform.platform())
    results = {}
    with A16Predictor() as predictor, FeatureOnlyReader(memberships, data_path) as reader:
        for current_role in _prediction_roles(role):
            writer = PredictionWriter(memberships, current_role, "A16")
            for position in range(writer.next_position, EXPECTED_COUNTS[current_role]):
                _, _, raw, _ = reader.read_role(current_role, position)
                writer.write(position, predictor.predict(raw))
                if (position + 1) % 4 == 0 or position + 1 == EXPECTED_COUNTS[current_role]:
                    _append_ledger("a16_progress", role=current_role,
                                   next_position=position + 1, resources=monitor.sample())
                gc.collect()
            results[current_role] = writer.complete(monitor.sample())
    _append_ledger("a16_generation_completed", roles=list(results),
                   prediction_sha256={key: value["predictions_sha256"] for key, value in results.items()},
                   resources=monitor.sample())
    return results


def run_a16_sample_parity(*, data_path: Path | str | None = None) -> dict:
    memberships, authorization = verify_authorization()
    if authorization["permission"].get("saved_u512_prediction_parity_read_only") is not True:
        raise PermissionError("saved U512 parity was not authorized")
    if PARITY.exists():
        existing = _read_json(PARITY)
        if existing.get("status") != "PASS":
            raise ValueError("existing A16 parity is not PASS")
        return existing
    u512 = _read_json(U512_CONFIG)
    ordered = u512["ordered_seq_ix"]
    if (len(ordered) != 512
            or _canonical_hash(ordered) != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"):
        raise ValueError("U512 membership changed")
    census = dict(_read_json(SOURCE_INDEX)["census"])
    saved = {
        "A14": np.load(A14_SAVED, mmap_mode="r", allow_pickle=False),
        "A11L-LIN": np.load(A11_SAVED, mmap_mode="r", allow_pickle=False),
        "A16": np.load(A16_SAVED, mmap_mode="r", allow_pickle=False),
    }
    if any(value.shape != (512, SEQUENCE_LENGTH, 2) or value.dtype != np.float32
           for value in saved.values()):
        raise ValueError("saved U512 parity arrays changed shape/dtype")
    monitor = ResourceMonitor()
    records = []
    try:
        with A16Predictor() as predictor, FeatureOnlyReader(memberships, data_path) as reader:
            for position in PARITY_POSITIONS:
                seq_ix = int(ordered[position])
                raw, _ = reader.read_exact(int(census[seq_ix]), seq_ix)
                replay = dict(zip(("A14", "A11L-LIN", "A16"), predictor.predict_components(raw)))
                comparisons = {}
                for name, value in replay.items():
                    reference = np.asarray(saved[name][position])
                    exact = np.array_equal(value, reference)
                    comparisons[name] = {
                        "exact": exact,
                        "replay_sha256": _array_hash(value),
                        "saved_sha256": _array_hash(reference),
                        "max_abs_error": float(np.max(np.abs(value - reference))),
                    }
                    if not exact:
                        raise ValueError(f"A16 source parity failed: {name} position {position}")
                records.append({"position": position, "seq_ix": seq_ix,
                                "row_group": int(census[seq_ix]), "comparisons": comparisons})
    finally:
        for value in saved.values():
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()
    result = {
        "schema": "research_v2_t01_a16_saved_u512_sample_parity_v1",
        "status": "PASS",
        "scope": "ephemeral replay at four predeclared positions; no U512 output array and no scoring",
        "positions": list(PARITY_POSITIONS),
        "records": records,
        "saved_arrays_sha256": {"A14": _file_hash(A14_SAVED), "A11L-LIN": _file_hash(A11_SAVED),
                                "A16": _file_hash(A16_SAVED)},
        "target_columns_read": False,
        "resources": monitor.sample(),
        "created_utc": _now(),
    }
    _write_json_atomic(PARITY, result)
    _append_ledger("a16_saved_u512_sample_parity", status="PASS",
                   parity_sha256=_file_hash(PARITY), resources=result["resources"])
    return result


def _repo_files_in(directory: Path) -> Iterable[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file())


def _artifact_paths(legacy_package: Path | str = LEGACY_PACKAGE) -> dict[str, Path]:
    legacy = Path(legacy_package).resolve()
    paths: dict[str, Path] = {}

    def add_repo(path: Path):
        path = path.resolve()
        paths["repo:" + path.relative_to(ROOT.resolve()).as_posix()] = path

    def add_legacy(path: Path):
        path = path.resolve()
        paths["legacy:" + path.relative_to(legacy).as_posix()] = path

    for path in (
        CANDIDATE_MANIFEST, MEMBERSHIPS, CANDIDATE / "protocol.candidate.json",
        CANDIDATE / "leakage_review.json", CANDIDATE / "validation_review.json", AUTHORIZATION,
        MG14_RUNTIME,
        Path(__file__), ROOT / "scripts/run_t01_prediction_only.py",
        ROOT / "tests/test_research_t01_prediction_only.py",
        ROOT / "src/alpha_connectome/data.py", ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/paths.py", ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_a16_pair_blend.py",
        ROOT / "src/alpha_connectome/research_catboost_residual.py",
        ROOT / "src/alpha_connectome/research_lgb_residual.py",
        ROOT / "src/alpha_connectome/research_lgb_specialists.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_residual_ensemble.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_runtime.py",
        ROOT / "src/alpha_connectome/research_shared.py",
        ROOT / "src/alpha_connectome/research_x1_specialists.py",
        ROOT / "configs/universal_compare_u512.json", SOURCE_INDEX,
        ROOT / "artifacts/runs/research_v2/T00/legacy_lineage_20261106/manifest.json",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/scaler.npz",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz",
        ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/comparable_confirm_v4/LIN.npz",
        ROOT / "artifacts/runs/native_gru_v2_20261103/native_gru_v2.dll",
        ROOT / "artifacts/runs/native_gru_v2_20261103/native_gru_v2.build.json",
        ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/meta_selection/leaders.json",
        ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/meta/selection.json",
        A14_SAVED, A11_SAVED, A16_SAVED, PARITY,
    ):
        add_repo(path)
    scale = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
    for name in ("G.pt", "E1.pt", "E2.pt", "E3.pt", "E4.pt"):
        add_repo(scale / name)
    directories = [
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/shared_scaler",
        ROOT / "artifacts/runs/x1_a09_a09s_20261103/A09S/base/G",
        *(ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/base" / name
          for name in ("E1", "E2", "E3", "E4")),
        ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/final/full",
    ]
    for directory in directories:
        for path in _repo_files_in(directory):
            add_repo(path)
    for root in (
        ROOT / "artifacts/runs/residual_catboost_a10c_20261102/final/A10C",
        ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/final/A10L",
    ):
        complete = _read_json(root / "complete.json")
        add_repo(root / "complete.json")
        for path in _repo_files_in(root / complete["attempt"]):
            add_repo(path)
    for path in _repo_files_in(legacy):
        add_legacy(path)
    return paths


def freeze_protocol(*, legacy_package: Path | str = LEGACY_PACKAGE) -> dict:
    memberships, authorization = verify_authorization()
    verify_mg14_runtime()
    parity = _read_json(PARITY)
    if parity.get("status") != "PASS" or parity.get("target_columns_read") is not False:
        raise PermissionError("exact saved-source A16 sample parity must pass before freeze")
    if FREEZE.exists():
        return verify_freeze(legacy_package=legacy_package)
    paths = _artifact_paths(legacy_package)
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("T01 freeze sources missing: " + ", ".join(missing))
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pyarrow", "torch", "lightgbm", "catboost", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    freeze = {
        "schema": "research_v2_t01_prediction_only_freeze_v1",
        "status": "frozen",
        "created_utc": _now(),
        "objective": "sealed aligned MG14/A16 predictions only; no targets, fit, scoring, blend selection, U512 output, or submission",
        "membership_binding_sha256": EXPECTED_BINDING_SHA,
        "memberships": {role: {"count": EXPECTED_COUNTS[role],
                               "sha256": EXPECTED_MEMBERSHIP_SHA[role]}
                        for role in EXPECTED_COUNTS},
        "candidate_manifest_sha256": EXPECTED_CANDIDATE_SHA,
        "authorization_sha256": _file_hash(AUTHORIZATION),
        "parity_sha256": _file_hash(PARITY),
        "feature_columns": list(feature_columns()),
        "target_columns_read": False,
        "output": {"shape": "[sequence_count,20000,2]", "dtype": "float32"},
        "resource_limits": {"logical_cpus": MAX_CPU_THREADS, "ram_bytes": MAX_RAM_BYTES,
                            "gpu": False},
        "versions": versions,
        "files_sha256": {name: _file_hash(path) for name, path in paths.items()},
        "permissions": {"prediction_generation": True, "fit": False, "score": False,
                        "blend_selection": False, "submission": False,
                        "u512_generation_or_scoring": False},
    }
    freeze["payload_sha256"] = _canonical_hash(freeze)
    _write_json_atomic(FREEZE, freeze)
    _append_ledger("prediction_only_protocol_frozen", freeze_sha256=_file_hash(FREEZE),
                   payload_sha256=freeze["payload_sha256"], files=len(paths))
    return freeze


def verify_freeze(*, legacy_package: Path | str | None = None) -> dict:
    freeze = _read_json(FREEZE)
    payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if (freeze.get("schema") != "research_v2_t01_prediction_only_freeze_v1"
            or freeze.get("status") != "frozen"
            or freeze.get("membership_binding_sha256") != EXPECTED_BINDING_SHA
            or freeze.get("target_columns_read") is not False
            or freeze.get("permissions", {}).get("prediction_generation") is not True
            or any(freeze.get("permissions", {}).get(name) is not False
                   for name in ("fit", "score", "blend_selection", "submission",
                                "u512_generation_or_scoring"))
            or _canonical_hash(payload) != freeze.get("payload_sha256")):
        raise ValueError("T01 prediction-only freeze changed")
    legacy = Path(legacy_package).resolve() if legacy_package else None
    for name, digest in freeze["files_sha256"].items():
        if name.startswith("repo:"):
            path = ROOT / name.removeprefix("repo:")
        elif legacy is not None and name.startswith("legacy:"):
            path = legacy / name.removeprefix("legacy:")
        else:
            continue
        if not path.is_file() or _file_hash(path) != digest:
            raise ValueError(f"frozen T01 source changed: {name}")
    return freeze


def preflight(*, data_path: Path | str | None = None,
              legacy_package: Path | str = LEGACY_PACKAGE) -> dict:
    memberships, _ = verify_authorization()
    freeze = verify_freeze(legacy_package=legacy_package)
    if PREFLIGHT.exists():
        existing = _read_json(PREFLIGHT)
        if existing.get("freeze_sha256") != _file_hash(FREEZE):
            raise ValueError("existing T01 preflight binds another freeze")
        return existing
    # Metadata/footer only. No row-group data pages are read here.
    with FeatureOnlyReader(memberships, data_path):
        pass
    OUTPUT.mkdir(parents=True, exist_ok=True)
    projected = sum(EXPECTED_COUNTS.values()) * SEQUENCE_LENGTH * 2 * 4 * 2
    if os.name == "nt":
        from .research_parallel import _process_details
        from .research_scale_resources import windows_health_snapshot
        health = windows_health_snapshot(OUTPUT)
        process = _process_details(os.getpid())
        if health["ram_available_bytes"] < MAX_RAM_BYTES:
            raise RuntimeError("less than the admitted 4 GiB RAM is available")
    else:
        health = {"ram_available_bytes": None, "disk_free_bytes": shutil.disk_usage(OUTPUT).free,
                  "foreign_processes": [], "telemetry_warnings": []}
        process = {}
    if health["disk_free_bytes"] < projected:
        raise RuntimeError("insufficient disk for frozen prediction outputs")
    result = {
        "schema": "research_v2_t01_prediction_only_preflight_v1",
        "status": "PASS",
        "created_utc": _now(),
        "freeze_sha256": _file_hash(FREEZE),
        "freeze_payload_sha256": freeze["payload_sha256"],
        "membership_binding_sha256": EXPECTED_BINDING_SHA,
        "dataset": memberships["dataset"],
        "dataset_check": "size/footer/schema/row counts only",
        "projected_prediction_bytes": projected,
        "resource_limits": freeze["resource_limits"],
        "host_health": health,
        "preflight_process": process,
        "execution_enforcement": {
            "windows_a16": "process affinity=2 plus Windows Job 4-GiB cap",
            "linux_mg14": "Docker --cpus 2 --memory 4g --network none",
            "gpu": "CUDA_VISIBLE_DEVICES=-1 and no CUDA inference path",
        },
        "feature_columns": list(feature_columns()),
        "target_columns_read": False,
        "fit": False,
        "score": False,
        "submission": False,
    }
    _write_json_atomic(PREFLIGHT, result)
    _append_ledger("prediction_only_preflight", status="PASS",
                   preflight_sha256=_file_hash(PREFLIGHT), host_health=health)
    return result


def inspect() -> dict:
    memberships, authorization = verify_authorization()
    result = {
        "status": "authorized",
        "membership_binding_sha256": memberships["membership_binding_sha256"],
        "authorization_sha256": _file_hash(AUTHORIZATION),
        "roles": {role: EXPECTED_COUNTS[role] for role in EXPECTED_COUNTS},
        "feature_column_count": len(FEATURE_NAMES),
        "target_columns_read": False,
        "fit": authorization["permission"]["fit"],
        "score": authorization["permission"]["score"],
        "submission": authorization["permission"]["submission"],
    }
    _append_ledger("prediction_only_inspected", **result)
    return result


def seal() -> dict:
    memberships, _ = _verify_execution_ready(legacy_package=LEGACY_PACKAGE)
    if (OUTPUT / "manifest.json").exists():
        existing = _read_json(OUTPUT / "manifest.json")
        if existing.get("status") != "complete":
            raise ValueError("existing T01 manifest is not complete")
        return existing
    predictions = {}
    mask = np.arange(SEQUENCE_LENGTH) >= WARMUP_STEPS
    for role in EXPECTED_COUNTS:
        predictions[role] = {}
        for model in ("MG14", "A16"):
            complete_path = OUTPUT / "predictions" / role / f"{model}.complete.json"
            complete = _read_json(complete_path)
            path = ROOT / complete["predictions"]
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                if (complete.get("membership_sha256") != EXPECTED_MEMBERSHIP_SHA[role]
                        or complete.get("target_columns_read") is not False
                        or complete.get("fit") is not False or complete.get("score") is not False
                        or array.shape != (EXPECTED_COUNTS[role], SEQUENCE_LENGTH, 2)
                        or array.dtype != np.float32 or not np.isfinite(array).all()
                        or complete.get("predictions_sha256") != _file_hash(path)):
                    raise ValueError(f"invalid completed {role}/{model} predictions")
            finally:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None:
                    mmap.close()
            predictions[role][model] = {
                "path": complete["predictions"],
                "sha256": complete["predictions_sha256"],
                "complete_sha256": _file_hash(complete_path),
            }
        predictions[role]["alignment"] = {
            "ordered_seq_ix_sha256": _canonical_hash(memberships[role]["ordered_seq_ix"]),
            "ordered_row_groups_sha256": _canonical_hash(memberships[role]["ordered_row_groups"]),
            "need_prediction_mask_sha256": _array_hash(mask),
            "processed_rows": memberships[role]["processed_rows"],
        }
    leakage = {
        "schema": "research_v2_t01_prediction_only_leakage_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "checked": [
            "selection/evaluation disjointness and frozen order",
            "zero overlap with all declared MG14/A16 fit/meta cohorts",
            "feature-only Parquet projection; no target columns",
            "complete ordered sequences and causal frozen inference replays",
            "no fit, scoring, blend selection, U512 output, or submission",
        ],
        "residual_risk": "MG14 original ZIP SHA is unavailable; retained package members are T00 SHA-verified. U512 remains non-comparable.",
        "target_columns_read": False,
        "created_utc": _now(),
    }
    _write_json_atomic(OUTPUT / "leakage_review.json", leakage)
    validation = {
        "schema": "research_v2_t01_prediction_only_validation_review_v1",
        "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L1",
        "scope": "prediction-only generation and sealing; no model-quality claim",
        "evidence": [
            "unit contracts",
            "exact four-position saved A14/A11L-LIN/A16 replay parity",
            "full Selection122/Evaluation146 finite float32 prediction arrays",
            "resource-capped execution records and SHA bindings",
        ],
        "missing_checks": ["target scoring", "blend selection", "U512 scoring", "submission validation"],
        "target_columns_read": False,
        "created_utc": _now(),
    }
    _write_json_atomic(OUTPUT / "validation_review.json", validation)
    ledger = _append_ledger("prediction_only_sealed", prediction_sha256={
        role: {model: predictions[role][model]["sha256"] for model in ("MG14", "A16")}
        for role in EXPECTED_COUNTS
    })
    manifest = {
        "schema": "research_v2_t01_prediction_only_manifest_v1",
        "status": "complete",
        "created_utc": _now(),
        "freeze_sha256": _file_hash(FREEZE),
        "preflight_sha256": _file_hash(PREFLIGHT),
        "parity_sha256": _file_hash(PARITY),
        "membership_binding_sha256": EXPECTED_BINDING_SHA,
        "predictions": predictions,
        "leakage_review_sha256": _file_hash(OUTPUT / "leakage_review.json"),
        "validation_review_sha256": _file_hash(OUTPUT / "validation_review.json"),
        "ledger_last_event_sha256": ledger["sha256"],
        "permissions_exercised": {"prediction_generation": True, "target_read": False,
                                  "fit": False, "score": False, "submission": False},
        "next_gate": "separate authorization is required before opening Selection targets or selecting blend weights",
    }
    _write_json_atomic(OUTPUT / "manifest.json", manifest)
    return manifest
